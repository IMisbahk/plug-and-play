package proxy

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"
	"time"
)

func TestScraperMetricsSlotsAndRedaction(t *testing.T) {
	const secret = "scrape-secret"
	const prompt = "SUPER-SECRET-PROMPT"
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+secret {
			http.Error(w, secret, http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/metrics":
			_, _ = w.Write([]byte("# HELP llama_tokens\nllama_tokens{id=\"0\"} 10 1700000000\nllama_tokens{id=\"1\"} 5\nother 1.5\nbad NaN\n"))
		case "/slots":
			_, _ = w.Write([]byte(`[{"id":1,"prompt":"` + prompt + `","n_ctx":2048,"n_past":10,"is_processing":true}]`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer up.Close()
	parsed, err := url.Parse(up.URL)
	if err != nil {
		t.Fatal(err)
	}
	scraper, err := NewScraper(ScraperOptions{Target: func() *url.URL { return parsed }, APIKey: secret, Now: func() time.Time { return time.Unix(10, 0) }})
	if err != nil {
		t.Fatal(err)
	}
	got := scraper.Scrape(context.Background())
	if !got.MetricsOK || got.Metrics["llama_tokens"] != 15 || got.Metrics["other"] != 1.5 {
		t.Fatalf("metrics %+v err %s", got.Metrics, got.MetricsError)
	}
	if !got.SlotsOK || len(got.Slots) != 1 || got.Slots[0].PromptChars != len(prompt) || got.Slots[0].NCtx != 2048 {
		t.Fatalf("slots %+v err %s", got.Slots, got.SlotsError)
	}
	raw := scrapeJSON(got)
	if bytes.Contains(raw, []byte(prompt)) || bytes.Contains(raw, []byte(secret)) {
		t.Fatalf("scrape leaked: %s", raw)
	}
}

func TestScraperHidesBodyOnFailure(t *testing.T) {
	const leak = "sk-pnp-BODYSECRET"
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, leak, http.StatusInternalServerError)
	}))
	defer up.Close()
	parsed, _ := url.Parse(up.URL)
	scraper, err := NewScraper(ScraperOptions{Target: func() *url.URL { return parsed }})
	if err != nil {
		t.Fatal(err)
	}
	got := scraper.Scrape(context.Background())
	raw := scrapeJSON(got)
	if bytes.Contains(raw, []byte(leak)) || bytes.Contains(raw, []byte("sk-pnp-")) {
		t.Fatalf("error leaked: %s", raw)
	}
	if got.MetricsError != "metrics status 500" {
		t.Fatalf("metrics error %q", got.MetricsError)
	}
}
