package bench

import (
	"context"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const defaultKVMaxTokens = 32

// KVConfig controls a prompt-prefix cache benchmark.
type KVConfig struct {
	BaseURL   string
	APIKey    string
	Model     string
	Prefix    string
	MaxTokens int
	Runs      int
	Timeout   time.Duration
	Client    *http.Client
	// Now is the clock used for latency. Nil means time.Now.
	Now func() time.Time
}

// KVRun pairs a cold and a warm request that share an exact prompt.
type KVRun struct {
	Cold Sample `json:"cold"`
	Warm Sample `json:"warm"`
}

// KVReport summarizes prefix-cache effectiveness. Speedup is cold mean TTFT
// divided by warm mean TTFT; values above 1 indicate a cache win.
type KVReport struct {
	BaseURL      string  `json:"base_url"`
	Model        string  `json:"model"`
	Runs         int     `json:"runs"`
	CacheHits    int     `json:"cache_hits"`
	ColdTTFT     Dist    `json:"cold_ttft"`
	WarmTTFT     Dist    `json:"warm_ttft"`
	ColdTokens   int     `json:"cold_completion_tokens"`
	WarmTokens   int     `json:"warm_completion_tokens"`
	CachedTokens int     `json:"cached_prompt_tokens"`
	Speedup      float64 `json:"speedup"`
	Samples      []KVRun `json:"samples,omitempty"`
}

// RunKV measures cold versus warm time-to-first-token for an identical prompt.
// Each cold prompt begins with a unique nonce so prior server cache entries
// cannot be mistaken for a cold miss.
func RunKV(ctx context.Context, cfg KVConfig) (KVReport, error) {
	base, err := normalizeBase(cfg.BaseURL)
	if err != nil {
		return KVReport{}, err
	}
	model := strings.TrimSpace(cfg.Model)
	if model == "" || strings.ContainsAny(model, "\r\n") {
		return KVReport{}, fmt.Errorf("bench: model is required")
	}
	if strings.ContainsAny(cfg.APIKey, "\r\n\x1b") {
		return KVReport{}, fmt.Errorf("bench: invalid API key")
	}
	if cfg.Runs < 0 || cfg.MaxTokens < 0 {
		return KVReport{}, fmt.Errorf("bench: negative request parameters")
	}
	if cfg.Runs == 0 {
		cfg.Runs = 3
	}
	if cfg.MaxTokens == 0 {
		cfg.MaxTokens = defaultKVMaxTokens
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = defaultRequestTimeout
	}
	prefix := cfg.Prefix
	if prefix == "" {
		prefix = strings.Repeat("Plug-and-play prefix cache probe. Latency hides in the prefill phase. ", 128)
	}
	if cfg.Runs > maxKVRuns || cfg.MaxTokens > maxTokens || len(prefix) > maxPromptBytes || len(model) > maxModelLen {
		return KVReport{}, fmt.Errorf("bench: request parameters exceed limits")
	}
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	p := plan{
		baseURL:   base,
		apiKey:    cfg.APIKey,
		model:     model,
		maxTokens: cfg.MaxTokens,
		timeout:   cfg.Timeout,
		client:    safeClient(cfg.Client),
		now:       now,
	}
	report := KVReport{BaseURL: base, Model: model, Runs: cfg.Runs}
	nonce := strconv.FormatInt(time.Now().UnixNano(), 36)
	var coldTTFT, warmTTFT []float64
	for i := 0; i < cfg.Runs; i++ {
		prompt := fmt.Sprintf("[[pnp-kv-%s-%d]]\n%s\nSummarize the context above in one word.", nonce, i, prefix)
		cold := p.do(ctx, prompt, i*2, true)
		if !cold.OK {
			return report, fmt.Errorf("bench: kv cold run %d: %s", i, cold.Error)
		}
		warm := p.do(ctx, prompt, i*2+1, true)
		if !warm.OK {
			return report, fmt.Errorf("bench: kv warm run %d: %s", i, warm.Error)
		}
		coldTTFT = append(coldTTFT, cold.TTFTMS)
		warmTTFT = append(warmTTFT, warm.TTFTMS)
		report.ColdTokens += cold.CompletionTokens
		report.WarmTokens += warm.CompletionTokens
		report.CachedTokens += warm.CachedTokens
		if warm.CachedTokens > 0 || (cold.TTFTMS > 0 && warm.TTFTMS < cold.TTFTMS*0.8) {
			report.CacheHits++
		}
		report.Samples = append(report.Samples, KVRun{Cold: cold, Warm: warm})
	}
	report.ColdTTFT = buildDist(coldTTFT)
	report.WarmTTFT = buildDist(warmTTFT)
	if report.WarmTTFT.MeanMS > 0 {
		report.Speedup = report.ColdTTFT.MeanMS / report.WarmTTFT.MeanMS
	}
	if err := ctx.Err(); err != nil {
		return report, fmt.Errorf("bench: kv: %w", err)
	}
	return report, nil
}
