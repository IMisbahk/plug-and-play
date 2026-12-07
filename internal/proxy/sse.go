package proxy

import (
	"bytes"
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"time"
)

const (
	// maxSSELine bounds a single SSE line. Content deltas are normally tiny;
	// the ceiling prevents an untrusted upstream from growing memory without
	// bound while still allowing very large JSON tool-call payloads.
	maxSSELine = 8 << 20
	// maxSSEData bounds one concatenated event payload.
	maxSSEData = 8 << 20
	// maxUsagePrefix bounds how much of a non-streaming JSON body is retained
	// to extract usage accounting. Only the prefix is buffered; bytes are still
	// forwarded to the client as they arrive.
	maxUsagePrefix = 2 << 20
)

// TapResult is the zero-buffer tap's summary of one assisted response.
type TapResult struct {
	TTFT          time.Duration
	TPOT          time.Duration
	Duration      time.Duration
	InputTokens   int64
	OutputTokens  int64
	UsageReported bool
	Reasoning     bool
	ContentBytes  int
	TokenEvents   int64
}

// Tap incrementally parses an SSE stream without retaining it. Observe may be
// called with arbitrarily split byte chunks; response bytes are written to the
// client independently so the tap never adds buffering to the hot path.
type Tap struct {
	start time.Time
	now   func() time.Time

	firstToken time.Time
	lastToken  time.Time
	tokenCount int64

	contentBytes int
	reasoning    bool

	inputTokens   int64
	completion    int64
	usageReported bool
	inThink       bool

	line     []byte
	data     []byte
	event    string
	overflow bool
	finished bool
}

// NewTap creates a tap anchored at start. now is injectable for deterministic
// tests; pass nil for time.Now.
func NewTap(start time.Time, now func() time.Time) *Tap {
	if now == nil {
		now = time.Now
	}
	return &Tap{start: start, now: now}
}

func (t *Tap) resetEvent() {
	t.data = t.data[:0]
	t.event = ""
	t.overflow = false
}

func (t *Tap) dispatch() {
	if len(t.data) == 0 {
		t.resetEvent()
		return
	}
	if !t.overflow {
		t.observeEvent(t.data)
	}
	t.resetEvent()
}

func (t *Tap) endLine() {
	if len(t.line) == 0 {
		t.dispatch()
		return
	}
	line := string(t.line)
	t.line = t.line[:0]
	switch {
	case strings.HasPrefix(line, ":"):
		// SSE comment/heartbeat.
	case strings.HasPrefix(line, "data:"):
		value := strings.TrimPrefix(line, "data:")
		value = strings.TrimPrefix(value, " ")
		if len(t.data) > 0 {
			if len(t.data)+1+len(value) > maxSSEData {
				t.overflow = true
				t.data = t.data[:0]
				return
			}
			t.data = append(t.data, '\n')
		} else if len(value) > maxSSEData {
			t.overflow = true
			return
		}
		t.data = append(t.data, value...)
	case strings.HasPrefix(line, "event:"):
		t.event = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
	}
}

// Observe consumes one chunk of an SSE byte stream.
func (t *Tap) Observe(chunk []byte) {
	if t.finished {
		return
	}
	for _, b := range chunk {
		switch b {
		case '\n':
			t.endLine()
		case '\r':
			// Accept CRLF without storing the CR.
		default:
			if len(t.line) < maxSSELine {
				t.line = append(t.line, b)
			} else {
				t.overflow = true
			}
		}
	}
}

// Finish flushes any unterminated event and returns the observation summary.
func (t *Tap) Finish(end time.Time) TapResult {
	if t.finished {
		return t.result(end)
	}
	t.finished = true
	if len(t.line) > 0 {
		t.endLine()
	}
	t.dispatch()
	return t.result(end)
}

func (t *Tap) result(end time.Time) TapResult {
	if end.IsZero() {
		end = t.now()
	}
	out := TapResult{
		Duration:      end.Sub(t.start),
		InputTokens:   t.inputTokens,
		OutputTokens:  t.completion,
		UsageReported: t.usageReported,
		Reasoning:     t.reasoning,
		ContentBytes:  t.contentBytes,
		TokenEvents:   t.tokenCount,
	}
	if t.usageReported && t.completion > 0 {
		out.OutputTokens = t.completion
	} else {
		out.OutputTokens = t.tokenCount
	}
	if !t.firstToken.IsZero() {
		out.TTFT = t.firstToken.Sub(t.start)
		if t.tokenCount > 1 && !t.lastToken.Before(t.firstToken) {
			out.TPOT = t.lastToken.Sub(t.firstToken) / time.Duration(t.tokenCount-1)
		}
	}
	return out
}

func (t *Tap) markToken(text string, reasoning bool) {
	if text == "" {
		return
	}
	now := t.now()
	if t.firstToken.IsZero() {
		t.firstToken = now
	}
	t.lastToken = now
	t.tokenCount++
	t.contentBytes += len(text)
	if reasoning {
		t.reasoning = true
	}
}

// noteText records one content or reasoning delta. <think> blocks count as
// reasoning even when the server emits them inside content.
func (t *Tap) noteText(text string, reasoning bool) {
	if text == "" {
		return
	}
	lower := strings.ToLower(text)
	if strings.Contains(lower, "<think>") {
		t.inThink = true
	}
	if t.inThink || strings.Contains(lower, "</think>") {
		reasoning = true
	}
	closing := strings.Contains(lower, "</think>")
	t.markToken(text, reasoning)
	if closing {
		t.inThink = false
	}
}

func (t *Tap) setUsage(input, output float64, reported bool) {
	if !reported {
		return
	}
	if in := roundTokens(input); in > 0 {
		t.inputTokens = in
	}
	if out := roundTokens(output); out > 0 {
		t.completion = out
	}
	t.usageReported = true
}

func roundTokens(v float64) int64 {
	if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
		return 0
	}
	return int64(math.Round(v))
}

type openAIUsage struct {
	PromptTokens     float64 `json:"prompt_tokens"`
	CompletionTokens float64 `json:"completion_tokens"`
}

type openAIDelta struct {
	Content          json.RawMessage `json:"content"`
	ReasoningContent string          `json:"reasoning_content"`
	Reasoning        string          `json:"reasoning"`
}

type openAIChunk struct {
	Choices []struct {
		Delta openAIDelta `json:"delta"`
		Text  string      `json:"text"`
	} `json:"choices"`
	Usage *openAIUsage `json:"usage"`
}

type anthropicUsage struct {
	InputTokens  float64 `json:"input_tokens"`
	OutputTokens float64 `json:"output_tokens"`
}

type anthropicChunk struct {
	Type    string `json:"type"`
	Message struct {
		Usage *anthropicUsage `json:"usage"`
	} `json:"message"`
	Usage *anthropicUsage `json:"usage"`
	Delta struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		Thinking string `json:"thinking"`
	} `json:"delta"`
}

func (t *Tap) observeEvent(payload []byte) {
	payload = bytes.TrimSpace(payload)
	if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return
	}
	var probe struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(payload, &probe); err != nil {
		return
	}
	switch probe.Type {
	case "message_start":
		var chunk anthropicChunk
		if json.Unmarshal(payload, &chunk) == nil && chunk.Message.Usage != nil {
			t.setUsage(chunk.Message.Usage.InputTokens, chunk.Message.Usage.OutputTokens, true)
		}
	case "content_block_delta":
		var chunk anthropicChunk
		if json.Unmarshal(payload, &chunk) != nil {
			return
		}
		switch chunk.Delta.Type {
		case "thinking_delta":
			t.noteText(chunk.Delta.Thinking, true)
		case "text_delta":
			t.noteText(chunk.Delta.Text, false)
		}
	case "message_delta":
		var chunk anthropicChunk
		if json.Unmarshal(payload, &chunk) == nil && chunk.Usage != nil {
			t.setUsage(chunk.Usage.InputTokens, chunk.Usage.OutputTokens, true)
		}
	case "message_stop", "content_block_start", "content_block_stop", "ping":
		// No token payload.
	default:
		var chunk openAIChunk
		if json.Unmarshal(payload, &chunk) != nil {
			return
		}
		if chunk.Usage != nil {
			t.setUsage(chunk.Usage.PromptTokens, chunk.Usage.CompletionTokens, true)
		}
		for _, choice := range chunk.Choices {
			if text := rawContentText(choice.Delta.Content); text != "" {
				t.noteText(text, false)
			}
			if choice.Delta.ReasoningContent != "" {
				t.noteText(choice.Delta.ReasoningContent, true)
			}
			if choice.Delta.Reasoning != "" {
				t.noteText(choice.Delta.Reasoning, true)
			}
			if choice.Text != "" {
				t.noteText(choice.Text, false)
			}
		}
	}
}

// rawContentText handles both string deltas and array-of-parts deltas emitted
// by different OpenAI-compatible servers.
func rawContentText(raw json.RawMessage) string {
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			if p.Text != "" {
				b.WriteString(p.Text)
			}
		}
		return b.String()
	}
	return ""
}

// usageFromJSON extracts usage from a complete non-streaming JSON response.
// It intentionally tolerates OpenAI and Anthropic shapes.
func usageFromJSON(body []byte) (input, output int64, reported bool) {
	dec := json.NewDecoder(bytes.NewReader(body))
	var oa openAIChunk
	if err := dec.Decode(&oa); err == nil && oa.Usage != nil {
		in := roundTokens(oa.Usage.PromptTokens)
		out := roundTokens(oa.Usage.CompletionTokens)
		if in > 0 || out > 0 {
			return in, out, true
		}
	}
	dec = json.NewDecoder(bytes.NewReader(body))
	var an anthropicChunk
	if err := dec.Decode(&an); err == nil {
		if an.Usage != nil {
			in := roundTokens(an.Usage.InputTokens)
			out := roundTokens(an.Usage.OutputTokens)
			if in > 0 || out > 0 {
				return in, out, true
			}
		}
		if an.Message.Usage != nil {
			in := roundTokens(an.Message.Usage.InputTokens)
			out := roundTokens(an.Message.Usage.OutputTokens)
			if in > 0 || out > 0 {
				return in, out, true
			}
		}
	}
	return 0, 0, false
}

// usageFromTail reads usage from a response body or from its trailing window.
// The tail may be an incomplete JSON document, so numeric fields are scanned
// when a full decode fails.
func usageFromTail(body []byte) (input, output int64, reported bool) {
	if in, out, ok := usageFromJSON(body); ok {
		return in, out, true
	}
	in, inOK := lastJSONNumber(body, "prompt_tokens")
	out, outOK := lastJSONNumber(body, "completion_tokens")
	if !inOK && !outOK {
		in, inOK = lastJSONNumber(body, "input_tokens")
		out, outOK = lastJSONNumber(body, "output_tokens")
	}
	if inOK || outOK {
		return in, out, true
	}
	return 0, 0, false
}

func lastJSONNumber(buf []byte, key string) (int64, bool) {
	needle := []byte(`"` + key + `"`)
	idx := bytes.LastIndex(buf, needle)
	if idx < 0 {
		return 0, false
	}
	rest := bytes.TrimLeft(buf[idx+len(needle):], " \t\r\n:")
	if len(rest) == 0 || rest[0] == '-' {
		return 0, false
	}
	i := 0
	for i < len(rest) && (rest[i] == '.' || rest[i] == '+' || rest[i] == 'e' || rest[i] == 'E' || (rest[i] >= '0' && rest[i] <= '9')) {
		i++
	}
	if i == 0 {
		return 0, false
	}
	f, err := strconv.ParseFloat(string(rest[:i]), 64)
	if err != nil {
		return 0, false
	}
	n := roundTokens(f)
	if n == 0 && f != 0 {
		return 0, false
	}
	return n, true
}
