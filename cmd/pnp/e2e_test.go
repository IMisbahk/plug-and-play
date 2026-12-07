package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestProxyCLIEndToEnd(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, "ok")
		case "/metrics":
			fmt.Fprint(w, "llamacpp:requests_processing 0\n")
		case "/slots":
			fmt.Fprint(w, "[]")
		case "/v1/embeddings":
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"data":[{"embedding":[0.1,0.2]}]}`)
		case "/v1/chat/completions":
			b, _ := io.ReadAll(r.Body)
			if bytes.Contains(b, []byte(`"stream":true`)) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n")
				return
			}
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"choices":[{"message":{"content":"hello"}}],"usage":{"prompt_tokens":1,"completion_tokens":2}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "unavailable", http.StatusServiceUnavailable)
	}))
	defer bad.Close()
	temp := t.TempDir()
	binary := filepath.Join(temp, "pnp")
	build := exec.Command("go", "build", "-o", binary, ".")
	if out, e := build.CombinedOutput(); e != nil {
		t.Fatalf("build: %v %s", e, out)
	}
	run := func(args ...string) []byte {
		t.Helper()
		cmd := exec.Command(binary, append([]string{"--data-dir", temp, "--json"}, args...)...)
		out, e := cmd.CombinedOutput()
		if e != nil {
			t.Fatalf("pnp command failed: %v %s", e, out)
		}
		if bytes.Contains(out, []byte("\x1b")) {
			t.Fatal("ANSI in JSON")
		}
		return out
	}
	var creds struct {
		Key struct {
			ID string `json:"id"`
		} `json:"key"`
		Secret string `json:"secret"`
	}
	if e := json.Unmarshal(run("key", "create", "--name", "e2e", "--rpm", "1"), &creds); e != nil {
		t.Fatal(e)
	}
	listener, e := net.Listen("tcp", "127.0.0.1:0")
	if e != nil {
		t.Fatal(e)
	}
	addr := listener.Addr().String()
	listener.Close()
	cmd := exec.Command(binary, "--data-dir", temp, "proxy", "--listen", addr, "--upstream", bad.URL, "--upstream", server.URL)
	var output bytes.Buffer
	cmd.Stdout = &output
	cmd.Stderr = &output
	if e = cmd.Start(); e != nil {
		t.Fatal(e)
	}
	defer func() {
		if cmd.ProcessState == nil {
			_ = cmd.Process.Signal(os.Interrupt)
			_ = cmd.Wait()
		}
	}()
	deadline := time.Now().Add(8 * time.Second)
	for {
		conn, err := net.DialTimeout("tcp", addr, 100*time.Millisecond)
		if err == nil {
			conn.Close()
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("proxy startup: %s", output.String())
		}
		time.Sleep(20 * time.Millisecond)
	}
	post := func(key string) int {
		req, _ := http.NewRequest("POST", "http://"+addr+"/v1/chat/completions", strings.NewReader(`{"model":"test","stream":true,"max_tokens":5,"messages":[{"role":"user","content":"hello"}]}`))
		req.Header.Set("Authorization", "Bearer "+key)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		io.Copy(io.Discard, resp.Body)
		return resp.StatusCode
	}
	if n := post("invalid"); n != 401 {
		t.Fatalf("unauthorized %d", n)
	}
	if n := post(creds.Secret); n != 200 {
		t.Fatalf("authorized %d", n)
	}
	if n := post(creds.Secret); n != 429 {
		t.Fatalf("rate limit %d", n)
	}
	var limited struct {
		Secret string `json:"secret"`
	}
	if e = json.Unmarshal(run("key", "create", "--name", "tpm", "--tpm", "1"), &limited); e != nil {
		t.Fatal(e)
	}
	if n := post(limited.Secret); n != 429 {
		t.Fatalf("token limit %d", n)
	}
	stats := run("stats")
	for _, field := range []string{"p50_ms", "p95_ms", "p99_ms"} {
		if !bytes.Contains(stats, []byte(field)) {
			t.Fatalf("telemetry missing %s", field)
		}
	}
	if bytes.Contains(stats, []byte(creds.Secret)) {
		t.Fatal("secret in telemetry")
	}
	run("key", "revoke", creds.Key.ID)
	if n := post(creds.Secret); n != 401 {
		t.Fatalf("revoked %d", n)
	}
	var second struct {
		Secret string `json:"secret"`
	}
	if e = json.Unmarshal(run("key", "create", "--name", "interactive"), &second); e != nil {
		t.Fatal(e)
	}
	ask := run("--endpoint", "http://"+addr, "--key", second.Secret, "ask", "hi")
	if !bytes.Contains(ask, []byte("hello")) {
		t.Fatalf("ask: %s", ask)
	}
	embedding := run("--endpoint", "http://"+addr, "--key", second.Secret, "embed", "hi")
	if !bytes.Contains(embedding, []byte("embedding")) {
		t.Fatalf("embed: %s", embedding)
	}
	run("--endpoint", "http://"+addr, "--key", second.Secret, "bench", "--model", "test", "--requests", "1", "--concurrency", "1")
}
