package bench

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"
)

// ErrNoTokens indicates a stream completed without any content or usage.
var ErrNoTokens = errors.New("bench: stream produced no tokens")

type usageInfo struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	TotalTokens         int `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	PromptCacheHitTokens int `json:"prompt_cache_hit_tokens"`
}

func (u *usageInfo) cached() int {
	if u.PromptTokensDetails.CachedTokens > 0 {
		return u.PromptTokensDetails.CachedTokens
	}
	return u.PromptCacheHitTokens
}

type streamEvent struct {
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *usageInfo `json:"usage"`
}

type streamResult struct {
	TTFT             time.Duration
	CompletionTokens int
	PromptTokens     int
	CachedTokens     int
	Chunks           int
	HasUsage         bool
}

// parseStream consumes OpenAI-compatible SSE data lines without buffering the
// whole response. Malformed keep-alive frames are skipped so one stray line
// does not invalidate an otherwise healthy benchmark.
func parseStream(r io.Reader, start time.Time, now func() time.Time) (streamResult, error) {
	if now == nil {
		now = time.Now
	}
	var out streamResult
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 32*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSuffix(sc.Text(), "\r")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, ":") {
			continue
		}
		if !strings.HasPrefix(trimmed, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
		if payload == "" {
			continue
		}
		if payload == "[DONE]" {
			break
		}
		var ev streamEvent
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			continue
		}
		if ev.Usage != nil {
			out.HasUsage = true
			if ev.Usage.PromptTokens > 0 {
				out.PromptTokens = ev.Usage.PromptTokens
			}
			if ev.Usage.CompletionTokens > 0 {
				out.CompletionTokens = ev.Usage.CompletionTokens
			}
			if c := ev.Usage.cached(); c > 0 {
				out.CachedTokens = c
			}
		}
		for _, choice := range ev.Choices {
			text := choice.Delta.Content
			if text == "" {
				text = choice.Delta.ReasoningContent
			}
			if text == "" {
				text = choice.Delta.Reasoning
			}
			if text == "" {
				continue
			}
			if out.TTFT == 0 {
				out.TTFT = now().Sub(start)
			}
			out.Chunks++
		}
	}
	if err := sc.Err(); err != nil {
		return out, fmt.Errorf("bench: read stream: %w", err)
	}
	if out.Chunks == 0 && out.CompletionTokens == 0 {
		return out, ErrNoTokens
	}
	if out.CompletionTokens == 0 {
		out.CompletionTokens = out.Chunks
	}
	return out, nil
}
