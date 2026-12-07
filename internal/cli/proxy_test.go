package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/IMisbahk/plug-and-play/internal/keys"
	"github.com/IMisbahk/plug-and-play/internal/proxy"
)

func TestProxyKeyIntegration(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(200)
			return
		}
		if strings.HasPrefix(r.URL.Path, "/v1/") {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n")
			return
		}
		w.WriteHeader(200)
	}))
	defer upstream.Close()
	a := &app{dataDir: t.TempDir()}
	s, e := a.store()
	if e != nil {
		t.Fatal(e)
	}
	v, e := s.CreateKey(context.Background(), keys.CreateRequest{Name: "test", RPM: 1, TPM: 10000, MonthlyTokenBudget: 10000})
	if e != nil {
		t.Fatal(e)
	}
	s.Close()
	cfg, s, e := a.proxyConfig(context.Background(), []string{upstream.URL}, "127.0.0.1:0", "upstream-secret")
	if e != nil {
		t.Fatal(e)
	}
	defer s.Close()
	p, e := proxy.New(cfg)
	if e != nil {
		t.Fatal(e)
	}
	if e = p.Start(context.Background()); e != nil {
		t.Fatal(e)
	}
	defer p.Shutdown(context.Background())
	call := func(token string) int {
		req, _ := http.NewRequest("POST", "http://"+p.Addr()+"/v1/chat/completions", strings.NewReader(`{"model":"test","stream":true,"max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Authorization", "Bearer "+token)
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		io.Copy(io.Discard, res.Body)
		return res.StatusCode
	}
	if got := call("wrong"); got != 401 {
		t.Fatalf("bad key: %d", got)
	}
	if got := call(v.Secret); got != 200 {
		t.Fatalf("valid key: %d", got)
	}
	if got := call(v.Secret); got != 429 {
		t.Fatalf("rate limit: %d", got)
	}
	resp, e := a.control(context.Background(), "GET", "/v1/telemetry?window=5m")
	if e != nil {
		t.Fatal(e)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if bytes.Contains(raw, []byte(v.Secret)) || bytes.Contains(raw, []byte("upstream-secret")) {
		t.Fatal("secret in telemetry")
	}
	var payload proxy.Telemetry
	if e = json.Unmarshal(raw, &payload); e != nil {
		t.Fatal(e)
	}
	// Settlement is synchronous, while the response may return just before the handler's defer completes.
	deadline := time.Now().Add(time.Second)
	for {
		u, err := s.UsageForMonth(context.Background(), v.Key.ID, time.Now())
		if err != nil {
			t.Fatal(err)
		}
		if u.Requests == 1 && u.TotalTokens == 3 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("usage: %+v", u)
		}
		time.Sleep(time.Millisecond)
	}
}
func TestPipedHelpHasNoANSI(t *testing.T) {
	var out bytes.Buffer
	c := New()
	c.SetOut(&out)
	c.SetErr(&out)
	c.SetArgs([]string{"--json"})
	if e := c.Execute(); e != nil {
		t.Fatal(e)
	}
	if bytes.Contains(out.Bytes(), []byte("\x1b")) {
		t.Fatal("ANSI output")
	}
}
