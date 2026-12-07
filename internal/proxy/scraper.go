package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	// DefaultScrapeInterval is the one-second cadence used by the live cockpit.
	DefaultScrapeInterval = time.Second
	scrapeMetricsPath     = "/metrics"
	scrapeSlotsPath       = "/slots"
	maxScrapeMetricBytes  = 1 << 20
	maxScrapeSlotsBytes   = 4 << 20
	maxScrapeMetricNames  = 512
	maxScrapeSlots        = 1024
)

// Slot is the sanitized view of one llama-server slot. Prompts are never
// copied into telemetry.
type Slot struct {
	ID           int    `json:"id"`
	State        string `json:"state,omitempty"`
	NCtx         int    `json:"n_ctx,omitempty"`
	NPast        int    `json:"n_past,omitempty"`
	PromptTokens int    `json:"n_prompt_tokens,omitempty"`
	PromptChars  int    `json:"prompt_chars,omitempty"`
	IsProcessing bool   `json:"is_processing"`
	Speculative  bool   `json:"speculative,omitempty"`
	TaskID       int    `json:"id_task,omitempty"`
}

// Scrape is the latest one-second /metrics + /slots observation.
type Scrape struct {
	At           time.Time          `json:"at"`
	MetricsOK    bool               `json:"metrics_ok"`
	SlotsOK      bool               `json:"slots_ok"`
	Metrics      map[string]float64 `json:"metrics,omitempty"`
	Slots        []Slot             `json:"slots,omitempty"`
	MetricsError string             `json:"metrics_error,omitempty"`
	SlotsError   string             `json:"slots_error,omitempty"`
}

// ScraperOptions configures the telemetry scraper.
type ScraperOptions struct {
	Target   func() *url.URL
	Client   *http.Client
	Interval time.Duration
	Now      func() time.Time
	OnScrape func(*Scrape)
	// APIKey is the internal llama-server secret. It is sent as a bearer token
	// and never copied into scrape errors or JSON.
	APIKey string
}

// Scraper polls /metrics and /slots without ever blocking request handling.
type Scraper struct {
	target   func() *url.URL
	client   *http.Client
	interval time.Duration
	now      func() time.Time
	onScrape func(*Scrape)
	apiKey   string

	latest atomic.Pointer[Scrape]

	mu      sync.Mutex
	started bool
	cancel  context.CancelFunc
	done    chan struct{}
}

// NewScraper validates options and creates a stopped scraper.
func NewScraper(opts ScraperOptions) (*Scraper, error) {
	if opts.Target == nil {
		return nil, errors.New("proxy: scraper requires a target provider")
	}
	if opts.Client == nil {
		opts.Client = NewHTTPClient()
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	if opts.Interval <= 0 {
		opts.Interval = DefaultScrapeInterval
	}
	if opts.Interval < 20*time.Millisecond {
		opts.Interval = 20 * time.Millisecond
	}
	return &Scraper{
		target:   opts.Target,
		client:   opts.Client,
		interval: opts.Interval,
		now:      opts.Now,
		onScrape: opts.OnScrape,
		apiKey:   opts.APIKey,
	}, nil
}

// Start begins polling immediately and then on the configured interval.
func (s *Scraper) Start(ctx context.Context) {
	s.mu.Lock()
	if s.started {
		s.mu.Unlock()
		return
	}
	s.started = true
	runCtx, cancel := context.WithCancel(ctx)
	s.cancel = cancel
	s.done = make(chan struct{})
	done := s.done
	s.mu.Unlock()

	go func() {
		defer close(done)
		s.scrapeAndStore(runCtx)
		ticker := time.NewTicker(s.interval)
		defer ticker.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
				s.scrapeAndStore(runCtx)
			}
		}
	}()
}

// Stop halts polling and waits for the loop to exit.
func (s *Scraper) Stop() {
	s.mu.Lock()
	cancel := s.cancel
	done := s.done
	s.started = false
	s.cancel = nil
	s.done = nil
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if done != nil {
		<-done
	}
}

func (s *Scraper) scrapeAndStore(ctx context.Context) {
	scrape := s.Scrape(ctx)
	if scrape == nil {
		return
	}
	s.latest.Store(scrape)
	if s.onScrape != nil {
		s.onScrape(scrape)
	}
}

// Snapshot returns the latest scrape, or nil before the first pass.
func (s *Scraper) Snapshot() *Scrape { return s.latest.Load() }

// Scrape performs one bounded poll. Context cancellation is reported but never
// includes credentials or response bodies in the telemetry error fields.
func (s *Scraper) Scrape(ctx context.Context) *Scrape {
	base := s.target()
	out := &Scrape{At: s.now(), Metrics: map[string]float64{}, Slots: []Slot{}}
	if base == nil {
		out.MetricsError = "no upstream"
		out.SlotsError = "no upstream"
		return out
	}
	timeout := s.interval
	if timeout > 2*time.Second {
		timeout = 2 * time.Second
	}
	if timeout < 250*time.Millisecond {
		timeout = 250 * time.Millisecond
	}

	metricsCtx, cancel := context.WithTimeout(ctx, timeout)
	metrics, err := s.fetchMetrics(metricsCtx, base)
	cancel()
	if err != nil {
		out.MetricsError = safeScrapeError(err, s.apiKey)
	} else {
		out.MetricsOK = true
		out.Metrics = metrics
	}

	slotsCtx, cancel := context.WithTimeout(ctx, timeout)
	slots, err := s.fetchSlots(slotsCtx, base)
	cancel()
	if err != nil {
		out.SlotsError = safeScrapeError(err, s.apiKey)
	} else {
		out.SlotsOK = true
		out.Slots = slots
	}
	return out
}

func (s *Scraper) fetchMetrics(ctx context.Context, base *url.URL) (map[string]float64, error) {
	u := *base
	u.Path = joinURLPath(base.Path, scrapeMetricsPath)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, err
	}
	s.authorize(req)
	resp, err := s.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4<<10))
		return nil, fmt.Errorf("metrics status %d", resp.StatusCode)
	}
	return parsePrometheus(io.LimitReader(resp.Body, maxScrapeMetricBytes))
}

type slotWire struct {
	ID            int    `json:"id"`
	IDTask        int    `json:"id_task"`
	State         string `json:"state"`
	NCtx          int    `json:"n_ctx"`
	NPast         int    `json:"n_past"`
	NPromptTokens int    `json:"n_prompt_tokens"`
	IsProcessing  bool   `json:"is_processing"`
	Speculative   bool   `json:"speculative"`
	Prompt        string `json:"prompt"`
}

func (s *Scraper) fetchSlots(ctx context.Context, base *url.URL) ([]Slot, error) {
	u := *base
	u.Path = joinURLPath(base.Path, scrapeSlotsPath)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, err
	}
	s.authorize(req)
	resp, err := s.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4<<10))
		return nil, fmt.Errorf("slots status %d", resp.StatusCode)
	}
	wire, err := decodeSlots(io.LimitReader(resp.Body, maxScrapeSlotsBytes))
	if err != nil {
		return nil, err
	}
	if len(wire) > maxScrapeSlots {
		wire = wire[:maxScrapeSlots]
	}
	out := make([]Slot, 0, len(wire))
	for _, w := range wire {
		out = append(out, Slot{
			ID:           w.ID,
			State:        w.State,
			NCtx:         w.NCtx,
			NPast:        w.NPast,
			PromptTokens: w.NPromptTokens,
			PromptChars:  len(w.Prompt),
			IsProcessing: w.IsProcessing,
			Speculative:  w.Speculative,
			TaskID:       w.IDTask,
		})
	}
	return out, nil
}

// parsePrometheus reads the small subset of the text exposition format needed
// by the cockpit. Label sets are summed per metric name.
func parsePrometheus(r io.Reader) (map[string]float64, error) {
	out := make(map[string]float64, 32)
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, value, ok := parseMetricLine(line)
		if !ok {
			continue
		}
		if _, seen := out[name]; !seen && len(out) >= maxScrapeMetricNames {
			continue
		}
		out[name] += value
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

func parseMetricLine(line string) (string, float64, bool) {
	line = strings.TrimSpace(line)
	if line == "" || strings.HasPrefix(line, "#") {
		return "", 0, false
	}
	name := line
	rest := ""
	if brace := strings.IndexByte(line, '{'); brace >= 0 {
		name = strings.TrimSpace(line[:brace])
		end := strings.IndexByte(line, '}')
		if end < 0 || end < brace {
			return "", 0, false
		}
		rest = strings.TrimSpace(line[end+1:])
	} else {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return "", 0, false
		}
		name = fields[0]
		rest = fields[1]
	}
	if name == "" || strings.ContainsAny(name, " {}") {
		return "", 0, false
	}
	fields := strings.Fields(rest)
	if len(fields) < 1 {
		return "", 0, false
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return "", 0, false
	}
	return name, v, true
}

func (s *Scraper) authorize(req *http.Request) {
	if s != nil && s.apiKey != "" && req != nil {
		req.Header.Set("Authorization", "Bearer "+s.apiKey)
	}
}

func decodeSlots(r io.Reader) ([]slotWire, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	data = bytes.TrimSpace(data)
	if len(data) == 0 {
		return nil, nil
	}
	if data[0] == '[' {
		var wire []slotWire
		if err := json.Unmarshal(data, &wire); err != nil {
			return nil, err
		}
		return wire, nil
	}
	var wrap struct {
		Slots []slotWire `json:"slots"`
		Data  []slotWire `json:"data"`
	}
	if err := json.Unmarshal(data, &wrap); err != nil {
		return nil, err
	}
	if wrap.Slots != nil {
		return wrap.Slots, nil
	}
	return wrap.Data, nil
}

func safeScrapeError(err error, secret string) string {
	return clip(redactAll(classifyScrapeError(err), secret), 200)
}

func classifyScrapeError(err error) string {
	if err == nil {
		return ""
	}
	if errors.Is(err, context.Canceled) {
		return "canceled"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "timeout"
	}
	msg := err.Error()
	if strings.HasPrefix(msg, "metrics status ") || strings.HasPrefix(msg, "slots status ") {
		return msg
	}
	return "unreachable"
}

// scrapeJSON is a test/control helper that renders a scrape without prompts.
func scrapeJSON(s *Scrape) []byte {
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(s); err != nil {
		return []byte("{}")
	}
	return buf.Bytes()
}
