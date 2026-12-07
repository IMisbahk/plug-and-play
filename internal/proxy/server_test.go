package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestServerStreamsWithoutBufferingOrClientToken(t *testing.T) {
	const clientToken = "sk-pnp-CLIENTSECRET"
	const upstreamKey = "upstream-secret"
	first := make(chan struct{})
	release := make(chan struct{})
	var saw atomic.Value
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		saw.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Echo", "Bearer "+upstreamKey)
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n")
		flusher.Flush()
		close(first)
		<-release
		_, _ = io.WriteString(w, "data: {\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer up.Close()
	proxySrv := newProxy(t, Config{
		Upstreams:      []UpstreamSpec{{ID: "local", URL: up.URL}},
		UpstreamAPIKey: upstreamKey,
		Authenticator: AuthFunc(func(context.Context, string) (Principal, error) {
			return Principal{KeyID: "tenant"}, nil
		}),
	})
	ts := httptest.NewServer(proxySrv.Handler())
	defer ts.Close()
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", stringsReader(`{"stream":true,"model":"qwen"}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+clientToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	buf := make([]byte, 128)
	readDone := make(chan error, 1)
	go func() {
		_, readErr := resp.Body.Read(buf)
		readDone <- readErr
	}()
	select {
	case err := <-readDone:
		if err != nil && err != io.EOF {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("proxy buffered the sse response")
	}
	if resp.Header.Get("X-Echo") != "" {
		t.Fatalf("upstream secret header echoed: %s", resp.Header.Get("X-Echo"))
	}
	close(release)
	rest, _ := io.ReadAll(resp.Body)
	blob := append(buf, rest...)
	if bytes.Contains(blob, []byte(upstreamKey)) || bytes.Contains(blob, []byte(clientToken)) {
		t.Fatalf("response leaked secrets: %s", blob)
	}
	if auth, _ := saw.Load().(string); auth != "Bearer "+upstreamKey {
		t.Fatalf("upstream auth %q", auth)
	}
	snap, err := proxySrv.metrics.Snapshot(WindowAll)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Requests != 1 || snap.Recent[0].Model != "qwen" || snap.Recent[0].OutputTokens != 1 || !snap.Recent[0].UsageReported {
		t.Fatalf("metrics %+v recent %+v", snap, snap.Recent)
	}
	raw, _ := json.Marshal(snap)
	if bytes.Contains(raw, []byte(clientToken)) || bytes.Contains(raw, []byte{0x1b}) {
		t.Fatalf("telemetry leaked: %s", raw)
	}
}

func TestServerReservationIdentitySurvivesOutOfOrderCompletion(t *testing.T) {
	ledger := newIDLedger()
	releaseFirst := make(chan struct{})
	releaseSecond := make(chan struct{})
	var admitted atomic.Int32
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		admitted.Add(1)
		n := r.URL.Query().Get("n")
		if n == "1" {
			<-releaseFirst
		}
		if n == "2" {
			<-releaseSecond
		}
		tokens := "11"
		if n == "2" {
			tokens = "22"
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"usage":{"prompt_tokens":1,"completion_tokens":`+tokens+`}}`)
	}))
	defer up.Close()
	proxySrv := newProxy(t, Config{
		Anonymous: true,
		Upstreams: []UpstreamSpec{{ID: "local", URL: up.URL}},
		Limiter: LimiterFunc(func(_ context.Context, principal Principal, estimate int64) (Decision, error) {
			return Decision{Allowed: true, Reservation: ledger.admit(principal.KeyID, estimate)}, nil
		}),
		Settler: ledger,
		UsageSink: UsageSinkFunc(func(context.Context, UsageRecord) error {
			t.Errorf("usage sink called for a held reservation")
			return nil
		}),
	})
	ts := httptest.NewServer(proxySrv.Handler())
	defer ts.Close()
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		postJSON(t, ts.URL+"/v1/chat/completions?n=1", `{"max_tokens":11,"model":"qwen"}`)
	}()
	waitAdmitted(t, &admitted, 1)
	go func() {
		defer wg.Done()
		postJSON(t, ts.URL+"/v1/chat/completions?n=2", `{"max_tokens":22,"model":"qwen"}`)
	}()
	waitAdmitted(t, &admitted, 2)
	close(releaseSecond)
	deadline := time.Now().Add(2 * time.Second)
	for ledger.reconcileCalls.Load() < 1 {
		if time.Now().After(deadline) {
			t.Fatal("later request did not reconcile first")
		}
		time.Sleep(5 * time.Millisecond)
	}
	close(releaseFirst)
	wg.Wait()
	deadline = time.Now().Add(2 * time.Second)
	for ledger.reconcileCalls.Load() < 2 {
		if time.Now().After(deadline) {
			t.Fatal("both reservations were not reconciled")
		}
		time.Sleep(5 * time.Millisecond)
	}
	ledger.mu.Lock()
	defer ledger.mu.Unlock()
	if len(ledger.holds) != 0 {
		t.Fatalf("holds left %+v", ledger.holds)
	}
	if ledger.reconciled["anonymous-1"].OutputTokens != 11 || ledger.reconciled["anonymous-2"].OutputTokens != 22 {
		t.Fatalf("reconciled %+v", ledger.reconciled)
	}
	if ledger.reconcileCalls.Load() != 2 || ledger.releaseCalls.Load() != 0 {
		t.Fatalf("calls reconcile=%d release=%d", ledger.reconcileCalls.Load(), ledger.releaseCalls.Load())
	}
}

func TestServerAuthRateLimitAndRelease(t *testing.T) {
	const token = "sk-pnp-CLIENTSECRET"
	var hits atomic.Int32
	var releases atomic.Int32
	up := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits.Add(1) }))
	defer up.Close()
	proxySrv := newProxy(t, Config{
		Upstreams: []UpstreamSpec{{ID: "local", URL: up.URL}},
		Authenticator: AuthFunc(func(context.Context, string) (Principal, error) {
			return Principal{}, ErrUnauthorized
		}),
		Limiter: LimiterFunc(func(context.Context, Principal, int64) (Decision, error) {
			t.Fatal("limiter ran before auth")
			return Decision{}, nil
		}),
	})
	ts := httptest.NewServer(proxySrv.Handler())
	defer ts.Close()
	res := postAuth(t, ts.URL+"/v1/chat/completions", `{"model":"qwen"}`, token)
	if res.StatusCode != http.StatusUnauthorized || bytes.Contains(readAll(t, res), []byte(token)) {
		t.Fatalf("auth status %d", res.StatusCode)
	}
	if hits.Load() != 0 {
		t.Fatal("upstream called")
	}

	limited := newProxy(t, Config{
		Anonymous: true,
		Upstreams: []UpstreamSpec{{ID: "local", URL: up.URL}},
		Limiter: LimiterFunc(func(context.Context, Principal, int64) (Decision, error) {
			return Decision{Allowed: false, RetryAfter: 1500 * time.Millisecond, LimitRequests: 2, Reservation: Reservation{ID: "deny-1", KeyID: "anonymous", Estimate: 1}}, nil
		}),
		Settler: SettlerFuncs{ReleaseFn: func(context.Context, Reservation) error {
			releases.Add(1)
			return nil
		}},
	})
	limitedSrv := httptest.NewServer(limited.Handler())
	defer limitedSrv.Close()
	res = postAuth(t, limitedSrv.URL+"/v1/chat/completions", `{"messages":[{"role":"user","content":"12345678"}],"max_tokens":10}`, "")
	if res.StatusCode != http.StatusTooManyRequests || res.Header.Get("Retry-After") != "2" {
		t.Fatalf("limit %d retry %q", res.StatusCode, res.Header.Get("Retry-After"))
	}
	if releases.Load() != 1 || hits.Load() != 0 {
		t.Fatalf("releases %d hits %d", releases.Load(), hits.Load())
	}
}

func TestServerFailoverEstimateAndAsyncUsage(t *testing.T) {
	var estimated atomic.Int64
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"usage":{"prompt_tokens":4,"completion_tokens":6}}`)
	}))
	defer good.Close()
	ln, err := listenClosed()
	if err != nil {
		t.Fatal(err)
	}
	block := make(chan struct{})
	queued := make(chan struct{})
	proxySrv := newProxy(t, Config{
		Anonymous: true,
		Upstreams: []UpstreamSpec{{ID: "a", URL: "http://" + ln}, {ID: "b", URL: good.URL}},
		Limiter: LimiterFunc(func(_ context.Context, _ Principal, estimate int64) (Decision, error) {
			estimated.Store(estimate)
			return Decision{Allowed: true}, nil
		}),
		UsageSink: UsageSinkFunc(func(context.Context, UsageRecord) error {
			close(queued)
			<-block
			return nil
		}),
	})
	ts := httptest.NewServer(proxySrv.Handler())
	defer ts.Close()
	done := make(chan struct{})
	go func() {
		res := postAuth(t, ts.URL+"/v1/embeddings", `{"model":"embed","input":"hello","max_tokens":0}`, "")
		body := readAll(t, res)
		if res.StatusCode != http.StatusOK || !bytes.Contains(body, []byte("completion_tokens")) {
			t.Errorf("failover %d %s", res.StatusCode, body)
		}
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("usage sink blocked the response")
	}
	select {
	case <-queued:
	case <-time.After(2 * time.Second):
		t.Fatal("usage record was not queued")
	}
	close(block)
	if estimated.Load() != 1 {
		t.Fatalf("estimate %d", estimated.Load())
	}
	snap, err := proxySrv.metrics.Snapshot(WindowAll)
	if err != nil || snap.Recent[0].Upstream != "b" || snap.OutputTokens != 6 {
		t.Fatalf("snap %+v err %v", snap, err)
	}
}

func TestServerRejectsPublicBindAndOversizedBody(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer up.Close()
	proxySrv, err := New(Config{Anonymous: true, Addr: "0.0.0.0:9", Upstreams: []UpstreamSpec{{ID: "a", URL: up.URL}}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = proxySrv.Shutdown(context.Background()) })
	if err := proxySrv.Start(context.Background()); err == nil {
		t.Fatal("public bind accepted")
	}
	if _, err := New(Config{Upstreams: []UpstreamSpec{{ID: "a", URL: up.URL}}}); err == nil {
		t.Fatal("missing authenticator")
	}
	small := newProxy(t, Config{Anonymous: true, MaxBody: 8, Upstreams: []UpstreamSpec{{ID: "a", URL: up.URL}}})
	ts := httptest.NewServer(small.Handler())
	defer ts.Close()
	res := postAuth(t, ts.URL+"/v1/chat/completions", `{"model":"qwen-too-big"}`, "")
	if res.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("body %d", res.StatusCode)
	}
	health, err := http.Get(ts.URL + "/healthz")
	if err != nil || health.StatusCode != http.StatusOK {
		t.Fatalf("health %v", err)
	}
	_ = health.Body.Close()
}

func newProxy(t *testing.T, cfg Config) *Server {
	t.Helper()
	srv, err := New(cfg)
	if err != nil {
		t.Fatalf("new: %v", err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	})
	return srv
}

func postJSON(t *testing.T, url, body string) {
	t.Helper()
	res := postAuth(t, url, body, "")
	blob := readAll(t, res)
	if res.StatusCode != http.StatusOK {
		t.Errorf("POST %s -> %d %s", url, res.StatusCode, blob)
	}
}

func postAuth(t *testing.T, url, body, token string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, stringsReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func readAll(t *testing.T, res *http.Response) []byte {
	t.Helper()
	defer res.Body.Close()
	b, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func stringsReader(s string) *bytes.Reader { return bytes.NewReader([]byte(s)) }

func waitAdmitted(t *testing.T, n *atomic.Int32, want int32) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for n.Load() < want {
		if time.Now().After(deadline) {
			t.Fatalf("admitted %d want %d", n.Load(), want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func listenClosed() (string, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	return addr, nil
}
