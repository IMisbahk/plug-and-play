package bench

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func sseOK(cached int) string {
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
	body += "data: {\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":" + itoa(cached) + "}}}\n\n"
	body += "data: [DONE]\n\n"
	return body
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [16]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

func TestRunLoadMeasuresSSE(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("path = %s", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer sk-pnp-testkey" {
			t.Errorf("authorization = %q", got)
		}
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode: %v", err)
		}
		if req.Temperature != 0 || req.CachePrompt || !req.Stream || !req.StreamOptions.IncludeUsage {
			t.Errorf("request flags = %+v", req)
		}
		if !strings.Contains(req.Messages[0].Content, "[pnp-bench 0]") {
			t.Errorf("prompt = %q", req.Messages[0].Content)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseOK(0))
	}))
	defer srv.Close()

	var ticks atomic.Int32
	base := time.Unix(1_700_000_000, 0)
	now := func() time.Time {
		n := ticks.Add(1)
		return base.Add(time.Duration(n) * 10 * time.Millisecond)
	}
	report, err := RunLoad(context.Background(), Config{
		BaseURL:     srv.URL,
		APIKey:      "sk-pnp-testkey",
		Model:       "qwen",
		Requests:    1,
		Concurrency: 1,
		MaxTokens:   8,
		Now:         now,
	})
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 1 || len(report.Samples) != 1 || !report.Samples[0].OK {
		t.Fatalf("report = %+v", report)
	}
	s := report.Samples[0]
	if math.Abs(s.TTFTMS-10) > 0.01 || math.Abs(s.TotalMS-20) > 0.01 || s.CompletionTokens != 5 || s.PromptTokens != 11 || math.Abs(s.TPOTMS-2.5) > 0.01 || math.Abs(s.TokensPerSec-250) > 0.01 {
		t.Fatalf("sample = %+v", s)
	}
	if report.CompletionTokens != 5 || report.Failures != 0 {
		t.Fatalf("aggregate = %+v", report)
	}
	text, err := report.Render(false, nil, nil)
	if err != nil || strings.Contains(text, "\x1b") || strings.Contains(text, "sk-pnp-testkey") {
		t.Fatalf("text = %q (%v)", text, err)
	}
	js, err := report.Render(true, os.Stdin, os.Stdout)
	if err != nil || !strings.HasPrefix(js, "{") || strings.Contains(js, "sk-pnp-testkey") {
		t.Fatalf("json = %s (%v)", js, err)
	}
}

func TestRunLoadBoundsConcurrencyAndOrdersSamples(t *testing.T) {
	var inFlight, maxFlight atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cur := inFlight.Add(1)
		for {
			old := maxFlight.Load()
			if cur <= old || maxFlight.CompareAndSwap(old, cur) {
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
		inFlight.Add(-1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseOK(0))
	}))
	defer srv.Close()

	report, err := RunLoad(context.Background(), Config{
		BaseURL:     srv.URL + "/v1",
		Model:       "qwen",
		Requests:    6,
		Concurrency: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if maxFlight.Load() > 2 {
		t.Fatalf("max in flight = %d", maxFlight.Load())
	}
	if len(report.Samples) != 6 || report.Concurrency != 2 {
		t.Fatalf("report = %+v", report)
	}
	for i, s := range report.Samples {
		if s.Index != i || !s.OK {
			t.Fatalf("sample %d = %+v", i, s)
		}
	}
}

func TestRunLoadRedactsAndRejectsRedirects(t *testing.T) {
	const secret = "sk-pnp-supersecret"
	var hits atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if strings.Contains(r.Header.Get("Authorization"), secret) {
			hits.Add(10)
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+"/v1/chat/completions", http.StatusFound)
	}))
	defer srv.Close()

	report, err := RunLoad(context.Background(), Config{
		BaseURL:     srv.URL,
		APIKey:      secret,
		Model:       "qwen",
		Requests:    1,
		Concurrency: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if hits.Load() != 0 || report.Failures != 1 {
		t.Fatalf("hits=%d report=%+v", hits.Load(), report)
	}
	blob := report.Samples[0].Error + strings.Join(report.Errors, " ")
	if strings.Contains(blob, secret) || strings.Contains(blob, "\x1b") {
		t.Fatalf("leaked: %q", blob)
	}

	rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return nil, errors.New("boom \x1b[31mBearer " + secret + "\x1b[0m")
	})
	report, err = RunLoad(context.Background(), Config{
		BaseURL:     srv.URL,
		APIKey:      secret,
		Model:       "qwen",
		Requests:    1,
		Concurrency: 1,
		Client:      &http.Client{Transport: rt},
	})
	if err != nil {
		t.Fatal(err)
	}
	blob = report.Samples[0].Error
	if strings.Contains(blob, secret) || strings.Contains(blob, "\x1b") || !strings.Contains(blob, "[REDACTED]") {
		t.Fatalf("scrubbed error = %q", blob)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestRunLoadHTTPErrorAndCancel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, "sk-pnp-should-not-appear")
	}))
	defer srv.Close()
	report, err := RunLoad(context.Background(), Config{
		BaseURL: srv.URL, Model: "qwen", Requests: 1, Concurrency: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.Failures != 1 || report.Samples[0].Error != "upstream HTTP 401" {
		t.Fatalf("sample = %+v", report.Samples[0])
	}
	if strings.Contains(report.Samples[0].Error, "should-not") {
		t.Fatalf("body leaked: %q", report.Samples[0].Error)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = RunLoad(ctx, Config{BaseURL: srv.URL, Model: "qwen", Requests: 1, Concurrency: 1})
	if err == nil || !strings.Contains(err.Error(), "canceled") {
		t.Fatalf("err = %v", err)
	}
}

func TestNormalizeRejectsBadInput(t *testing.T) {
	cases := []Config{
		{},
		{BaseURL: "ftp://example.com", Model: "m"},
		{BaseURL: "http://user:pass@example.com", Model: "m"},
		{BaseURL: "http://127.0.0.1:9", Model: "m", Requests: -1},
		{BaseURL: "http://127.0.0.1:9", Model: "m", Requests: maxRequests + 1},
		{BaseURL: "http://127.0.0.1:9", Model: strings.Repeat("a", maxModelLen+1)},
		{BaseURL: "http://127.0.0.1:9/a\nb", Model: "m"},
	}
	for _, cfg := range cases {
		if _, err := RunLoad(context.Background(), cfg); err == nil {
			t.Fatalf("accepted %#v", cfg.BaseURL)
		}
	}
}

func TestParseStream(t *testing.T) {
	start := time.Unix(0, 0)
	now := func() time.Time { return start.Add(5 * time.Millisecond) }
	raw := strings.Join([]string{
		": keep-alive",
		"event: message",
		"data: {not-json}",
		`data: {"choices":[{"delta":{"reasoning_content":"think"}}]}`,
		`data: {"choices":[{"delta":{"content":"ok"}}]}`,
		`data: {"usage":{"prompt_tokens":4,"completion_tokens":2,"prompt_cache_hit_tokens":4}}`,
		"data: [DONE]",
	}, "\n")
	got, err := parseStream(strings.NewReader(raw), start, now)
	if err != nil {
		t.Fatal(err)
	}
	if got.Chunks != 2 || got.CompletionTokens != 2 || got.PromptTokens != 4 || got.CachedTokens != 4 || got.TTFT != 5*time.Millisecond {
		t.Fatalf("parsed = %+v", got)
	}
	_, err = parseStream(strings.NewReader("data: {\"choices\":[{\"delta\":{}}]}\ndata: [DONE]\n"), start, now)
	if !errors.Is(err, ErrNoTokens) {
		t.Fatalf("err = %v", err)
	}
}

func TestRunKVCountsCacheHits(t *testing.T) {
	seen := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode: %v", err)
		}
		if !req.CachePrompt {
			t.Errorf("cache_prompt = false")
		}
		seen[req.Messages[0].Content]++
		cached := 0
		if seen[req.Messages[0].Content] > 1 {
			cached = 20
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseOK(cached))
	}))
	defer srv.Close()

	report, err := RunKV(context.Background(), KVConfig{
		BaseURL: srv.URL, Model: "qwen", Runs: 2, MaxTokens: 8, Prefix: "prefix",
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.Runs != 2 || report.CacheHits != 2 || report.CachedTokens != 40 || len(report.Samples) != 2 {
		t.Fatalf("kv = %+v", report)
	}
	text, err := report.Render(false, nil, nil)
	if err != nil || strings.Contains(text, "\x1b") || !strings.Contains(text, "cache_hits=2") {
		t.Fatalf("text = %q (%v)", text, err)
	}
	if report.Samples[0].Warm.CachedTokens != 20 || report.Samples[0].Cold.CachedTokens != 0 {
		t.Fatalf("pair = %+v", report.Samples[0])
	}
}

func TestInteractiveRequiresTerminal(t *testing.T) {
	if Interactive(true, os.Stdin, os.Stdout) {
		t.Fatal("JSON output was treated as interactive")
	}
	if Interactive(false, nil, nil) {
		t.Fatal("nil files were treated as interactive")
	}
}
