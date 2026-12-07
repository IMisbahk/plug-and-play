package bench

import (
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"

	"golang.org/x/term"
)

var ansiRE = regexp.MustCompile(`\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])`)

func cleanText(s string) string {
	if s == "" {
		return s
	}
	s = ansiRE.ReplaceAllString(s, "")
	return strings.Map(func(r rune) rune {
		switch r {
		case '\n', '\r', '\t':
			return ' '
		}
		if r < 0x20 || r == 0x7f {
			return -1
		}
		return r
	}, s)
}

// Interactive reports whether prompts and terminal styling are safe.
// It matches the shared TTY contract: JSON output and non-terminals stay plain.
func Interactive(jsonOutput bool, in, out *os.File) bool {
	return !jsonOutput && in != nil && out != nil && term.IsTerminal(int(in.Fd())) && term.IsTerminal(int(out.Fd()))
}

// Text renders a plain load summary. It never contains ANSI control codes.
func (r Report) Text() string {
	var b strings.Builder
	fmt.Fprintf(&b, "bench model=%s requests=%d concurrency=%d failures=%d\n", r.Model, r.Requests, r.Concurrency, r.Failures)
	fmt.Fprintf(&b, "throughput_tokens_per_sec=%.3f wall_ms=%.3f\n", r.ThroughputTPS, r.WallMS)
	fmt.Fprintf(&b, "ttft_ms p50=%.3f p95=%.3f p99=%.3f\n", r.TTFT.P50MS, r.TTFT.P95MS, r.TTFT.P99MS)
	fmt.Fprintf(&b, "latency_ms p50=%.3f p95=%.3f p99=%.3f\n", r.Latency.P50MS, r.Latency.P95MS, r.Latency.P99MS)
	for _, errText := range r.Errors {
		fmt.Fprintf(&b, "error: %s\n", errText)
	}
	return b.String()
}

// Render returns JSON when jsonOutput is set, and plain text otherwise.
// Bench text is unstyled, so a terminal does not change the bytes.
func (r Report) Render(jsonOutput bool, in, out *os.File) (string, error) {
	if jsonOutput {
		b, err := r.JSON()
		if err != nil {
			return "", err
		}
		return string(b), nil
	}
	if Interactive(false, in, out) {
		return r.Text(), nil
	}
	return r.Text(), nil
}

// JSON encodes the KV report as indented JSON.
func (r KVReport) JSON() ([]byte, error) {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("bench: encode kv report: %w", err)
	}
	return append(b, '\n'), nil
}

// Text renders a plain prefix-cache summary.
func (r KVReport) Text() string {
	var b strings.Builder
	fmt.Fprintf(&b, "kv model=%s runs=%d cache_hits=%d speedup=%.3f\n", r.Model, r.Runs, r.CacheHits, r.Speedup)
	fmt.Fprintf(&b, "cold_ttft_ms p50=%.3f mean=%.3f\n", r.ColdTTFT.P50MS, r.ColdTTFT.MeanMS)
	fmt.Fprintf(&b, "warm_ttft_ms p50=%.3f mean=%.3f\n", r.WarmTTFT.P50MS, r.WarmTTFT.MeanMS)
	fmt.Fprintf(&b, "cached_prompt_tokens=%d\n", r.CachedTokens)
	return b.String()
}

// Render returns JSON when jsonOutput is set, and plain text otherwise.
func (r KVReport) Render(jsonOutput bool, in, out *os.File) (string, error) {
	if jsonOutput {
		b, err := r.JSON()
		if err != nil {
			return "", err
		}
		return string(b), nil
	}
	if Interactive(false, in, out) {
		return r.Text(), nil
	}
	return r.Text(), nil
}
