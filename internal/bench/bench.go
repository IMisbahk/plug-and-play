// Package bench measures streaming inference latency and throughput against an
// OpenAI-compatible llama-server endpoint.
package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"time"
)

const (
	defaultRequests       = 4
	defaultConcurrency    = 2
	defaultMaxTokens      = 64
	defaultRequestTimeout = 60 * time.Second
	defaultPrompt         = "Reply with one short sentence about low-latency inference."

	maxRequests    = 4096
	maxConcurrency = 64
	maxTokens      = 8192
	maxPromptBytes = 1 << 20
	maxModelLen    = 256
	maxKVRuns      = 32
)

// Config controls a streaming load benchmark.
type Config struct {
	BaseURL     string
	APIKey      string
	Model       string
	Prompt      string
	MaxTokens   int
	Requests    int
	Concurrency int
	Timeout     time.Duration
	Client      *http.Client
	// Now is the clock used for latency. Nil means time.Now.
	Now func() time.Time
}

// Sample is one measured request. Errors never contain credentials.
type Sample struct {
	Index            int     `json:"index"`
	OK               bool    `json:"ok"`
	TTFTMS           float64 `json:"ttft_ms"`
	TotalMS          float64 `json:"total_ms"`
	TPOTMS           float64 `json:"tpot_ms"`
	CompletionTokens int     `json:"completion_tokens"`
	PromptTokens     int     `json:"prompt_tokens"`
	CachedTokens     int     `json:"cached_tokens,omitempty"`
	TokensPerSec     float64 `json:"tokens_per_sec"`
	Error            string  `json:"error,omitempty"`
}

// Report summarizes a completed load benchmark.
type Report struct {
	BaseURL          string   `json:"base_url"`
	Model            string   `json:"model"`
	Requests         int      `json:"requests"`
	Concurrency      int      `json:"concurrency"`
	WallMS           float64  `json:"wall_ms"`
	ThroughputTPS    float64  `json:"throughput_tokens_per_sec"`
	CompletionTokens int      `json:"completion_tokens"`
	PromptTokens     int      `json:"prompt_tokens"`
	Failures         int      `json:"failures"`
	TTFT             Dist     `json:"ttft"`
	TPOT             Dist     `json:"tpot"`
	Latency          Dist     `json:"latency"`
	TokensPerSec     Dist     `json:"tokens_per_sec"`
	Errors           []string `json:"errors,omitempty"`
	Samples          []Sample `json:"samples"`
}

// JSON encodes the report as indented JSON.
func (r Report) JSON() ([]byte, error) {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("bench: encode report: %w", err)
	}
	return append(b, '\n'), nil
}

type plan struct {
	baseURL   string
	apiKey    string
	model     string
	prompt    string
	maxTokens int
	timeout   time.Duration
	client    *http.Client
	now       func() time.Time
}

func normalize(cfg Config) (Config, error) {
	base, err := normalizeBase(cfg.BaseURL)
	if err != nil {
		return Config{}, err
	}
	cfg.BaseURL = base
	cfg.Model = strings.TrimSpace(cfg.Model)
	if cfg.Model == "" || strings.ContainsAny(cfg.Model, "\r\n") || len(cfg.Model) > maxModelLen {
		return Config{}, fmt.Errorf("bench: model is required")
	}
	if strings.ContainsAny(cfg.APIKey, "\r\n\x1b") {
		return Config{}, fmt.Errorf("bench: invalid API key")
	}
	if cfg.Prompt == "" {
		cfg.Prompt = defaultPrompt
	}
	if cfg.Requests < 0 || cfg.Concurrency < 0 || cfg.MaxTokens < 0 {
		return Config{}, fmt.Errorf("bench: negative request parameters")
	}
	if cfg.Requests == 0 {
		cfg.Requests = defaultRequests
	}
	if cfg.MaxTokens == 0 {
		cfg.MaxTokens = defaultMaxTokens
	}
	if cfg.Concurrency == 0 {
		cfg.Concurrency = defaultConcurrency
	}
	if cfg.Concurrency > cfg.Requests {
		cfg.Concurrency = cfg.Requests
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = defaultRequestTimeout
	}
	if cfg.Requests > maxRequests || cfg.Concurrency > maxConcurrency || cfg.MaxTokens > maxTokens || len(cfg.Prompt) > maxPromptBytes {
		return Config{}, fmt.Errorf("bench: request parameters exceed limits")
	}
	return cfg, nil
}

func newPlan(cfg Config) plan {
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	return plan{
		baseURL:   cfg.BaseURL,
		apiKey:    cfg.APIKey,
		model:     cfg.Model,
		prompt:    cfg.Prompt,
		maxTokens: cfg.MaxTokens,
		timeout:   cfg.Timeout,
		client:    safeClient(cfg.Client),
		now:       now,
	}
}

// RunLoad issues cfg.Requests streaming chat completions with bounded
// concurrency and returns ordered, deterministic statistics.
func RunLoad(ctx context.Context, cfg Config) (Report, error) {
	norm, err := normalize(cfg)
	if err != nil {
		return Report{}, err
	}
	p := newPlan(norm)
	samples := make([]Sample, norm.Requests)

	start := time.Now()
	var next int64
	var mu sync.Mutex
	var wg sync.WaitGroup
	workers := norm.Concurrency
	if workers > norm.Requests {
		workers = norm.Requests
	}
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				idx := int(next)
				next++
				mu.Unlock()
				if idx >= norm.Requests {
					return
				}
				samples[idx] = p.do(ctx, fmt.Sprintf("%s\n\n[pnp-bench %d]", p.prompt, idx), idx, false)
			}
		}()
	}
	wg.Wait()
	wall := time.Since(start)

	report := aggregate(norm, samples, wall)
	if err := ctx.Err(); err != nil {
		return report, fmt.Errorf("bench: load: %w", err)
	}
	return report, nil
}

func aggregate(cfg Config, samples []Sample, wall time.Duration) Report {
	report := Report{
		BaseURL:     cfg.BaseURL,
		Model:       cfg.Model,
		Requests:    cfg.Requests,
		Concurrency: cfg.Concurrency,
		WallMS:      durationMS(wall),
		Samples:     samples,
	}
	var ttft, tpot, latency, tps []float64
	seenErr := make(map[string]struct{})
	for _, s := range samples {
		if !s.OK {
			report.Failures++
			if s.Error != "" {
				if _, ok := seenErr[s.Error]; !ok {
					seenErr[s.Error] = struct{}{}
					report.Errors = append(report.Errors, s.Error)
				}
			}
			continue
		}
		report.CompletionTokens += s.CompletionTokens
		report.PromptTokens += s.PromptTokens
		ttft = append(ttft, s.TTFTMS)
		latency = append(latency, s.TotalMS)
		if s.TPOTMS > 0 {
			tpot = append(tpot, s.TPOTMS)
		}
		if s.TokensPerSec > 0 {
			tps = append(tps, s.TokensPerSec)
		}
	}
	report.TTFT = buildDist(ttft)
	report.TPOT = buildDist(tpot)
	report.Latency = buildDist(latency)
	report.TokensPerSec = buildDist(tps)
	if wall > 0 {
		report.ThroughputTPS = float64(report.CompletionTokens) / wall.Seconds()
	}
	return report
}

type chatRequest struct {
	Model         string        `json:"model"`
	Messages      []chatMessage `json:"messages"`
	MaxTokens     int           `json:"max_tokens"`
	Temperature   float64       `json:"temperature"`
	Stream        bool          `json:"stream"`
	StreamOptions streamOptions `json:"stream_options"`
	CachePrompt   bool          `json:"cache_prompt"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

func (p plan) do(ctx context.Context, prompt string, index int, cachePrompt bool) Sample {
	now := p.now
	if now == nil {
		now = time.Now
	}
	start := now()
	sample := Sample{Index: index}
	body, err := json.Marshal(chatRequest{
		Model:         p.model,
		Messages:      []chatMessage{{Role: "user", Content: prompt}},
		MaxTokens:     p.maxTokens,
		Temperature:   0,
		Stream:        true,
		StreamOptions: streamOptions{IncludeUsage: true},
		CachePrompt:   cachePrompt,
	})
	if err != nil {
		sample.Error = p.scrub(fmt.Sprintf("encode request: %v", err))
		return sample
	}
	reqCtx, cancel := context.WithTimeout(ctx, p.timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, p.endpoint("chat/completions"), bytes.NewReader(body))
	if err != nil {
		sample.Error = p.scrub(fmt.Sprintf("build request: %v", err))
		sample.TotalMS = durationMS(now().Sub(start))
		return sample
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if p.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.apiKey)
	}
	resp, err := p.client.Do(req)
	if err != nil {
		sample.Error = p.scrub(fmt.Sprintf("request failed: %v", err))
		sample.TotalMS = durationMS(now().Sub(start))
		return sample
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		sample.Error = fmt.Sprintf("upstream HTTP %d", resp.StatusCode)
		sample.TotalMS = durationMS(now().Sub(start))
		return sample
	}
	result, err := parseStream(resp.Body, start, now)
	total := now().Sub(start)
	sample.TotalMS = durationMS(total)
	if err != nil {
		sample.Error = p.scrub(err.Error())
		return sample
	}
	sample.OK = true
	sample.TTFTMS = durationMS(result.TTFT)
	if sample.TTFTMS <= 0 {
		sample.TTFTMS = sample.TotalMS
	}
	sample.CompletionTokens = result.CompletionTokens
	sample.PromptTokens = result.PromptTokens
	sample.CachedTokens = result.CachedTokens
	if result.CompletionTokens > 1 {
		sample.TPOTMS = ((total - result.TTFT).Seconds() * 1000) / float64(result.CompletionTokens-1)
		if sample.TPOTMS < 0 {
			sample.TPOTMS = 0
		}
	}
	if total > 0 {
		sample.TokensPerSec = float64(result.CompletionTokens) / total.Seconds()
	}
	return sample
}

func (p plan) endpoint(path string) string {
	base := strings.TrimRight(p.baseURL, "/")
	if strings.HasSuffix(base, "/v1") {
		return base + "/" + path
	}
	return base + "/v1/" + path
}

func (p plan) scrub(s string) string {
	s = cleanText(s)
	if p.apiKey != "" {
		s = strings.ReplaceAll(s, p.apiKey, "[REDACTED]")
	}
	return scrubSecrets(s)
}

func safeClient(base *http.Client) *http.Client {
	if base == nil {
		base = &http.Client{}
	}
	cp := *base
	if cp.CheckRedirect == nil {
		cp.CheckRedirect = func(req *http.Request, via []*http.Request) error {
			if len(via) == 0 || req.URL == nil || via[0].URL == nil {
				return nil
			}
			if !strings.EqualFold(req.URL.Host, via[0].URL.Host) {
				return fmt.Errorf("bench: refused cross-host redirect")
			}
			if len(via) >= 2 {
				return fmt.Errorf("bench: too many redirects")
			}
			return nil
		}
	}
	return &cp
}

var secretRE = regexp.MustCompile(`sk-pnp-[A-Za-z0-9._~-]+|(?i)bearer\s+[A-Za-z0-9._~+/=-]+`)

func scrubSecrets(s string) string {
	return secretRE.ReplaceAllStringFunc(s, func(match string) string {
		if strings.HasPrefix(strings.ToLower(match), "bearer") {
			return "Bearer [REDACTED]"
		}
		return "sk-pnp-[REDACTED]"
	})
}

func normalizeBase(raw string) (string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.ContainsAny(raw, " \t\r\n\"'`$\\") {
		return "", fmt.Errorf("bench: invalid base URL")
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return "", fmt.Errorf("bench: invalid base URL")
	}
	u.Path = strings.TrimRight(u.Path, "/")
	return u.String(), nil
}

func durationMS(d time.Duration) float64 {
	return float64(d.Microseconds()) / 1000
}
