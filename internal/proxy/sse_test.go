package proxy

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func TestTapOpenAIStreamByteAtATime(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	times := []time.Time{start.Add(15 * time.Millisecond), start.Add(45 * time.Millisecond)}
	n := 0
	now := func() time.Time {
		if n >= len(times) {
			return times[len(times)-1]
		}
		cur := times[n]
		n++
		return cur
	}
	payload := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"Hello"}}]}`,
		``,
		`data: {"choices":[{"delta":{"reasoning_content":"think"}}]}`,
		``,
		`data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}`,
		``,
		`data: [DONE]`,
		``,
		``,
	}, "\n")
	tap := NewTap(start, now)
	raw := []byte(payload)
	for i := range raw {
		tap.Observe(raw[i : i+1])
	}
	got := tap.Finish(start.Add(50 * time.Millisecond))
	again := tap.Finish(start.Add(time.Second))
	if got.TTFT != 15*time.Millisecond || got.TPOT != 30*time.Millisecond {
		t.Fatalf("timing ttft=%s tpot=%s", got.TTFT, got.TPOT)
	}
	if got.InputTokens != 3 || got.OutputTokens != 2 || !got.UsageReported || !got.Reasoning || got.TokenEvents != 2 {
		t.Fatalf("%+v", got)
	}
	if again.TokenEvents != got.TokenEvents || again.OutputTokens != got.OutputTokens {
		t.Fatalf("second finish changed result: %+v", again)
	}
}

func TestTapAnthropicAndThinkTags(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	var n int
	now := func() time.Time {
		n++
		return start.Add(time.Duration(n) * 10 * time.Millisecond)
	}
	var buf bytes.Buffer
	buf.WriteString("event: message_start\r\n")
	buf.WriteString("data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\r\n\r\n")
	buf.WriteString("event: content_block_delta\r\n")
	buf.WriteString("data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hmm\"}}\r\n\r\n")
	buf.WriteString("event: content_block_delta\r\n")
	buf.WriteString("data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\r\n\r\n")
	buf.WriteString("event: message_delta\r\n")
	buf.WriteString("data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":2}}\r\n\r\n")
	tap := NewTap(start, now)
	tap.Observe(buf.Bytes())
	got := tap.Finish(start.Add(40 * time.Millisecond))
	if got.InputTokens != 5 || got.OutputTokens != 2 || !got.UsageReported || !got.Reasoning || got.TokenEvents != 2 {
		t.Fatalf("anthropic %+v", got)
	}
	if got.TTFT != 10*time.Millisecond || got.TPOT != 10*time.Millisecond {
		t.Fatalf("anthropic timing %+v", got)
	}

	think := NewTap(start, now)
	think.Observe([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"<think>\"}}]}\n\n"))
	think.Observe([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"secret\"}}]}\n\n"))
	think.Observe([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"</think>\"}}]}\n\n"))
	think.Observe([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n"))
	got = think.Finish(start.Add(time.Second))
	if !got.Reasoning || got.TokenEvents != 4 {
		t.Fatalf("think %+v", got)
	}
}

func TestTapOverflowThenNextEvent(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	var buf bytes.Buffer
	buf.WriteString("data: ")
	buf.Write(bytes.Repeat([]byte("A"), maxSSELine+8))
	buf.WriteString("\n\n")
	buf.WriteString("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
	tap := NewTap(start, func() time.Time { return start.Add(5 * time.Millisecond) })
	tap.Observe(buf.Bytes())
	got := tap.Finish(start.Add(5 * time.Millisecond))
	if got.TokenEvents != 1 || got.ContentBytes != 2 || got.TTFT != 5*time.Millisecond {
		t.Fatalf("%+v", got)
	}
}

func TestUsageFromTailShapes(t *testing.T) {
	in, out, ok := usageFromJSON([]byte(`{"usage":{"prompt_tokens":4,"completion_tokens":9}}`))
	if !ok || in != 4 || out != 9 {
		t.Fatalf("openai %d %d %v", in, out, ok)
	}
	in, out, ok = usageFromTail([]byte(`{"type":"message","usage":{"input_tokens":8,"output_tokens":3}}`))
	if !ok || in != 8 || out != 3 {
		t.Fatalf("anthropic %d %d %v", in, out, ok)
	}
	in, out, ok = usageFromTail([]byte(`xx "prompt_tokens": 6, "completion_tokens": 1`))
	if !ok || in != 6 || out != 1 {
		t.Fatalf("tail %d %d %v", in, out, ok)
	}
	_, _, ok = usageFromTail([]byte(`{"id":"x"}`))
	if ok {
		t.Fatal("expected no usage")
	}
}
