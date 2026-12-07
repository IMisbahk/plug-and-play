package tui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"charm.land/bubbletea/v2"
)

type fakeChatClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeChatClock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeChatClock) set(t time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = t
}

type fakeChatStreamer struct {
	ch  <-chan ChatDelta
	err error

	mu  sync.Mutex
	req ChatRequest
	ctx context.Context
}

func (f *fakeChatStreamer) Stream(ctx context.Context, req ChatRequest) (<-chan ChatDelta, error) {
	f.mu.Lock()
	f.req = req
	f.ctx = ctx
	f.mu.Unlock()
	if f.err != nil {
		return nil, f.err
	}
	return f.ch, nil
}

func (f *fakeChatStreamer) request() ChatRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.req
}

func (f *fakeChatStreamer) context() context.Context {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.ctx
}

func chatKey(code rune, text string) tea.KeyPressMsg {
	return tea.KeyPressMsg{Code: code, Text: text}
}

func chatCtrl(code rune) tea.KeyPressMsg {
	return tea.KeyPressMsg{Code: code, Mod: tea.ModCtrl}
}

func updateChat(t *testing.T, m *ChatModel, msg tea.Msg) tea.Cmd {
	t.Helper()
	model, cmd := m.Update(msg)
	if model != m {
		t.Fatalf("Update returned a different model: %T", model)
	}
	return cmd
}

func typeChat(t *testing.T, m *ChatModel, text string) {
	t.Helper()
	for _, r := range text {
		updateChat(t, m, chatKey(r, string(r)))
	}
}

func submitChat(t *testing.T, m *ChatModel) tea.Cmd {
	t.Helper()
	return updateChat(t, m, tea.KeyPressMsg{Code: tea.KeyEnter})
}

type chatFlowResult struct {
	start chatStreamStartMsg
	view  string
}

// runChatFlow drives a full submit/stream/close cycle, advancing the fake
// clock once per message delivery.
func runChatFlow(t *testing.T, m *ChatModel, clock *fakeChatClock, times []time.Duration) chatFlowResult {
	t.Helper()
	typeChat(t, m, "hello")
	cmd := submitChat(t, m)
	if cmd == nil {
		t.Fatal("submit returned no command")
	}
	start, ok := cmd().(chatStreamStartMsg)
	if !ok {
		t.Fatalf("expected chatStreamStartMsg, got %T", start)
	}
	cmd = updateChat(t, m, start)
	begin := clock.now()
	for i, d := range times {
		clock.set(begin.Add(d))
		if cmd == nil {
			t.Fatalf("step %d: no pending command", i)
		}
		msg := cmd()
		cmd = updateChat(t, m, msg)
	}
	if cmd != nil {
		// Drain any message that closed but did not clear the command.
		updateChat(t, m, cmd())
	}
	return chatFlowResult{start: start, view: m.View().Content}
}

func TestChatStreamingStateAndFooter(t *testing.T) {
	base := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)
	clock := &fakeChatClock{t: base}
	ch := make(chan ChatDelta, 4)
	ch <- ChatDelta{Reasoning: "thinking"}
	ch <- ChatDelta{Content: "hello world"}
	ch <- ChatDelta{Usage: &ChatUsage{PromptTokens: 1000, CompletionTokens: 20, CachedTokens: 250}}
	close(ch)

	fake := &fakeChatStreamer{ch: ch}
	var copied string
	m := NewChatModel(ChatConfig{
		APIKey:        "sk-pnp-super-secret",
		Model:         "qwen-test",
		SystemPrompt:  "be helpful",
		ContextWindow: 32768,
		Streamer:      fake,
		Now:           clock.now,
		Clipboard:     func(s string) error { copied = s; return nil },
	})
	updateChat(t, m, tea.WindowSizeMsg{Width: 90, Height: 28})

	result := runChatFlow(t, m, clock, []time.Duration{
		100 * time.Millisecond,
		200 * time.Millisecond,
		500 * time.Millisecond,
		2000 * time.Millisecond,
	})
	if result.start.err != nil {
		t.Fatalf("stream start error: %v", result.start.err)
	}

	msgs := m.Messages()
	if len(msgs) != 2 {
		t.Fatalf("messages = %d, want 2", len(msgs))
	}
	if msgs[0].Role != ChatRoleUser || msgs[0].Content != "hello" {
		t.Fatalf("user message = %#v", msgs[0])
	}
	if msgs[1].Role != ChatRoleAssistant || msgs[1].Content != "hello world" || msgs[1].Reasoning != "thinking" {
		t.Fatalf("assistant message = %#v", msgs[1])
	}

	stats := m.Stats()
	if stats.TTFT != 100*time.Millisecond {
		t.Fatalf("TTFT = %v, want 100ms", stats.TTFT)
	}
	if stats.CompletionTokens != 20 || stats.PromptTokens != 1000 || stats.CachedTokens != 250 {
		t.Fatalf("usage = %#v", stats)
	}
	if stats.TokPerSec != 10 {
		t.Fatalf("tok/s = %v, want 10", stats.TokPerSec)
	}
	if stats.CtxPercent < 3 || stats.CtxPercent >= 4 {
		t.Fatalf("ctx%% = %v, want ~3.1", stats.CtxPercent)
	}
	if stats.CachePercent != 25 {
		t.Fatalf("cache%% = %v, want 25", stats.CachePercent)
	}

	view := m.View().Content
	for _, want := range []string{"TTFT 100ms", "10.0 tok/s", "ctx 3%", "cache 25%", "ctrl+t to expand"} {
		if !strings.Contains(view, want) {
			t.Fatalf("view missing %q:\n%s", want, view)
		}
	}
	if strings.Contains(view, "sk-pnp-super-secret") {
		t.Fatal("view leaked the API key")
	}
	if fake.context() == nil || fake.context().Err() == nil {
		t.Fatal("completed stream context was not cancelled")
	}

	req := fake.request()
	if req.Model != "qwen-test" || req.SystemPrompt != "be helpful" || req.Temperature != 0.7 {
		t.Fatalf("request = %#v", req)
	}
	if len(req.Messages) != 1 || req.Messages[0].Role != ChatRoleUser || req.Messages[0].Content != "hello" {
		t.Fatalf("wire messages = %#v", req.Messages)
	}

	// Reasoning drawer toggles with ctrl+t and exposes the reasoning text.
	updateChat(t, m, chatCtrl('t'))
	expanded := m.View().Content
	if !strings.Contains(expanded, "thinking") || !strings.Contains(expanded, "ctrl+t to collapse") {
		t.Fatalf("expanded reasoning missing:\n%s", expanded)
	}

	// /copy works against the injected clipboard.
	m.input = []rune("/copy")
	submitChat(t, m)
	if copied != "hello world" {
		t.Fatalf("clipboard = %q, want last response", copied)
	}
}

func TestChatSlashCommands(t *testing.T) {
	fake := &fakeChatStreamer{}
	var copied string
	m := NewChatModel(ChatConfig{
		Model:     "start",
		Streamer:  fake,
		Clipboard: func(s string) error { copied = s; return nil },
		Now:       func() time.Time { return time.Unix(0, 0) },
	})
	m.messages = []ChatMessage{
		{Role: ChatRoleUser, Content: "question"},
		{Role: ChatRoleAssistant, Content: "answer"},
	}

	m.handleSlash("/model llama3")
	if m.ModelName() != "llama3" || !strings.Contains(m.status, "llama3") {
		t.Fatalf("model: %q / %q", m.ModelName(), m.status)
	}
	m.handleSlash("/model qwen test")
	if m.ModelName() != "qwen test" {
		t.Fatalf("model name = %q", m.ModelName())
	}
	m.handleSlash("/temp 1.25")
	if m.Temperature() != 1.25 || !strings.Contains(m.status, "1.25") {
		t.Fatalf("temp: %v / %q", m.Temperature(), m.status)
	}
	m.handleSlash("/temp nope")
	if m.Temperature() != 1.25 || !strings.Contains(m.status, "invalid") {
		t.Fatalf("invalid temp: %v / %q", m.Temperature(), m.status)
	}
	m.handleSlash("/temp 9")
	if m.Temperature() != 1.25 || !strings.Contains(m.status, "between") {
		t.Fatalf("out-of-range temp: %v / %q", m.Temperature(), m.status)
	}
	m.stats = ChatStats{TTFT: 42 * time.Millisecond, TokPerSec: 12.5, CtxPercent: 8, CachePercent: 50}
	m.handleSlash("/stats")
	if !strings.Contains(m.status, "TTFT 42ms") || !strings.Contains(m.status, "12.5 tok/s") || !strings.Contains(m.status, "cache 50%") {
		t.Fatalf("stats: %q", m.status)
	}
	m.handleSlash("/copy")
	if copied != "answer" || !strings.Contains(m.status, "copied") {
		t.Fatalf("copy: %q / %q", copied, m.status)
	}
	m.handleSlash("/bogus")
	if !strings.Contains(m.status, "unknown command") {
		t.Fatalf("unknown: %q", m.status)
	}
	m.handleSlash("/clear")
	if len(m.Messages()) != 0 || len(m.input) != 0 {
		t.Fatalf("clear left state: %#v %q", m.Messages(), string(m.input))
	}
}

func TestChatSlashCopyErrorAndEmpty(t *testing.T) {
	m := NewChatModel(ChatConfig{
		Streamer:  &fakeChatStreamer{},
		Clipboard: func(string) error { return errors.New("clipboard unavailable") },
	})
	m.handleSlash("/copy")
	if !strings.Contains(m.status, "nothing to copy") {
		t.Fatalf("empty copy status = %q", m.status)
	}
	m.messages = []ChatMessage{{Role: ChatRoleAssistant, Content: "hi"}}
	m.handleSlash("/copy")
	if !strings.Contains(m.status, "clipboard unavailable") {
		t.Fatalf("copy error status = %q", m.status)
	}
}

func TestChatEscapeCancelsStream(t *testing.T) {
	ch := make(chan ChatDelta)
	fake := &fakeChatStreamer{ch: ch}
	m := NewChatModel(ChatConfig{Streamer: fake, Now: func() time.Time { return time.Unix(0, 0) }})
	typeChat(t, m, "hi")
	cmd := submitChat(t, m)
	start := cmd().(chatStreamStartMsg)
	updateChat(t, m, start)
	if !m.streaming {
		t.Fatal("expected streaming")
	}
	ctx := fake.context()
	updateChat(t, m, tea.KeyPressMsg{Code: tea.KeyEsc})
	if m.streaming {
		t.Fatal("esc did not stop streaming")
	}
	if !strings.Contains(m.status, "cancelled") {
		t.Fatalf("status = %q", m.status)
	}
	if ctx == nil || ctx.Err() == nil {
		t.Fatal("stream context was not cancelled")
	}
}

func TestChatClearCancelsAndIgnoresLateDeltas(t *testing.T) {
	ch := make(chan ChatDelta, 1)
	fake := &fakeChatStreamer{ch: ch}
	m := NewChatModel(ChatConfig{Streamer: fake, Now: func() time.Time { return time.Unix(0, 0) }})
	typeChat(t, m, "hi")
	start := submitChat(t, m)().(chatStreamStartMsg)
	updateChat(t, m, start)
	ctx := fake.context()

	m.input = []rune("/clear")
	submitChat(t, m)
	if m.streaming || len(m.Messages()) != 0 {
		t.Fatalf("clear left streaming=%v messages=%d", m.streaming, len(m.Messages()))
	}
	if ctx == nil || ctx.Err() == nil {
		t.Fatal("clear did not cancel the stream")
	}

	// Late messages from the cancelled stream must not resurrect state.
	updateChat(t, m, chatStreamDeltaMsg(ChatDelta{Content: "late"}))
	updateChat(t, m, chatStreamClosedMsg{})
	if len(m.Messages()) != 0 || m.Stats().CompletionTokens != 0 {
		t.Fatalf("late delta changed state: %#v %#v", m.Messages(), m.Stats())
	}
}

func TestChatSubmitWhileStreamingIsRejected(t *testing.T) {
	ch := make(chan ChatDelta)
	m := NewChatModel(ChatConfig{Streamer: &fakeChatStreamer{ch: ch}})
	typeChat(t, m, "one")
	cmd := submitChat(t, m)
	start := cmd().(chatStreamStartMsg)
	updateChat(t, m, start)
	typeChat(t, m, "two")
	cmd = submitChat(t, m)
	if cmd != nil || !strings.Contains(m.status, "wait for the current response") {
		t.Fatalf("second submit: cmd=%v status=%q", cmd, m.status)
	}
	if string(m.input) != "two" {
		t.Fatalf("input dropped while streaming: %q", string(m.input))
	}
	if len(m.Messages()) != 2 {
		t.Fatalf("messages = %d, want 2", len(m.Messages()))
	}
}

func TestChatInputEditingAndPaste(t *testing.T) {
	m := NewChatModel(ChatConfig{Streamer: &fakeChatStreamer{}})
	typeChat(t, m, "abc")
	updateChat(t, m, tea.KeyPressMsg{Code: tea.KeyBackspace})
	if string(m.input) != "ab" {
		t.Fatalf("backspace = %q", string(m.input))
	}
	updateChat(t, m, tea.PasteMsg{Content: "-pasted"})
	if string(m.input) != "ab-pasted" {
		t.Fatalf("paste = %q", string(m.input))
	}
	updateChat(t, m, tea.KeyPressMsg{Code: tea.KeyEscape})
	if len(m.input) != 0 {
		t.Fatalf("esc did not clear input: %q", string(m.input))
	}
}

func TestChatStreamErrorIsSurfaced(t *testing.T) {
	fake := &fakeChatStreamer{err: errors.New("chat: upstream status 401")}
	m := NewChatModel(ChatConfig{Streamer: fake})
	typeChat(t, m, "hi")
	cmd := submitChat(t, m)
	start := cmd().(chatStreamStartMsg)
	updateChat(t, m, start)
	if m.streaming {
		t.Fatal("streaming should be false after start error")
	}
	if !strings.Contains(m.View().Content, "upstream status 401") {
		t.Fatalf("error not rendered:\n%s", m.View().Content)
	}
}

func TestChatHTTPStreamer(t *testing.T) {
	type record struct {
		auth   string
		accept string
		body   chatWireRequest
	}
	var (
		mu  sync.Mutex
		rec record
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body chatWireRequest
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		rec = record{auth: r.Header.Get("Authorization"), accept: r.Header.Get("Accept"), body: body}
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		frames := []string{
			`data: {"choices":[{"delta":{"reasoning_content":"ponder"}}]}`,
			`data: {"choices":[{"delta":{"reasoning_content":"ing"}}]}`,
			`data: {"choices":[{"delta":{"content":"Hello"}}]}`,
			`data: {"choices":[{"delta":{"content":" world"}}],"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9,"prompt_tokens_details":{"cached_tokens":3}}}`,
			`data: [DONE]`,
		}
		for _, f := range frames {
			_, _ = fmt.Fprintln(w, f)
			_, _ = fmt.Fprintln(w)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer srv.Close()

	streamer := &ChatHTTPStreamer{Endpoint: srv.URL, APIKey: "sk-pnp-test", Client: srv.Client()}
	ch, err := streamer.Stream(context.Background(), ChatRequest{
		Model:        "m",
		Temperature:  0.3,
		SystemPrompt: "sys",
		Messages:     []ChatMessage{{Role: ChatRoleUser, Content: "hi"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	var content, reasoning strings.Builder
	var usage *ChatUsage
	for d := range ch {
		if d.Err != nil {
			t.Fatalf("delta error: %v", d.Err)
		}
		content.WriteString(d.Content)
		reasoning.WriteString(d.Reasoning)
		if d.Usage != nil {
			u := *d.Usage
			usage = &u
		}
	}
	if content.String() != "Hello world" || reasoning.String() != "pondering" {
		t.Fatalf("content=%q reasoning=%q", content.String(), reasoning.String())
	}
	if usage == nil || usage.PromptTokens != 7 || usage.CompletionTokens != 2 || usage.CachedTokens != 3 || usage.TotalTokens != 9 {
		t.Fatalf("usage = %#v", usage)
	}

	mu.Lock()
	defer mu.Unlock()
	if rec.auth != "Bearer sk-pnp-test" || rec.accept != "text/event-stream" {
		t.Fatalf("headers = %#v", rec)
	}
	if rec.body.Model != "m" || !rec.body.Stream || rec.body.StreamOptions == nil || !rec.body.StreamOptions.IncludeUsage {
		t.Fatalf("wire body = %#v", rec.body)
	}
	if len(rec.body.Messages) != 2 || rec.body.Messages[0].Role != "system" || rec.body.Messages[1].Content != "hi" {
		t.Fatalf("wire messages = %#v", rec.body.Messages)
	}
}

func TestChatHTTPStreamerErrorOmitsSecret(t *testing.T) {
	const secret = "sk-pnp-must-not-leak"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte("invalid key " + secret))
	}))
	defer srv.Close()

	streamer := &ChatHTTPStreamer{Endpoint: srv.URL, APIKey: secret, Client: srv.Client()}
	_, err := streamer.Stream(context.Background(), ChatRequest{Model: "m"})
	if err == nil {
		t.Fatal("expected error")
	}
	if strings.Contains(err.Error(), secret) {
		t.Fatalf("error leaked secret: %v", err)
	}
	if !strings.Contains(err.Error(), "401") {
		t.Fatalf("error missing status: %v", err)
	}
}

func TestParseChatSSEAnthropicShapeAndKeepalives(t *testing.T) {
	body := strings.Join([]string{
		": keep-alive",
		"event: content_block_delta",
		`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hello "}}`,
		"",
		`data: {"type":"message_delta","usage":{"input_tokens":11,"output_tokens":3}}`,
		"",
		"data: not-json",
		"",
	}, "\n")
	ch := make(chan ChatDelta, 8)
	parseChatSSE(context.Background(), strings.NewReader(body), ch)
	close(ch)

	var content strings.Builder
	var usage *ChatUsage
	for d := range ch {
		if d.Err != nil {
			t.Fatalf("delta error: %v", d.Err)
		}
		content.WriteString(d.Content)
		if d.Usage != nil {
			u := *d.Usage
			usage = &u
		}
	}
	if content.String() != "hello " {
		t.Fatalf("content = %q", content.String())
	}
	if usage == nil || usage.PromptTokens != 11 || usage.CompletionTokens != 3 || usage.TotalTokens != 14 {
		t.Fatalf("usage = %#v", usage)
	}
}

func TestChatCompletionURL(t *testing.T) {
	cases := map[string]string{
		"http://127.0.0.1:8081":                       "http://127.0.0.1:8081/v1/chat/completions",
		"http://127.0.0.1:8081/":                      "http://127.0.0.1:8081/v1/chat/completions",
		"http://127.0.0.1:8081/v1":                    "http://127.0.0.1:8081/v1/chat/completions",
		"https://api.example.org/v1/chat/completions": "https://api.example.org/v1/chat/completions",
		"https://api.example.org/chat/completions":    "https://api.example.org/chat/completions",
	}
	for in, want := range cases {
		if got := chatCompletionURL(in); got != want {
			t.Fatalf("chatCompletionURL(%q) = %q, want %q", in, got, want)
		}
	}
}

var chatANSIPattern = regexp.MustCompile(`\x1b\[[0-9;]*m`)

func chatPlain(s string) string { return chatANSIPattern.ReplaceAllString(s, "") }

func TestRenderChatMarkdown(t *testing.T) {
	src := "# Title\n\n**bold** and `code`\n\n- item one\n- item two\n\n```go\nfmt.Println(\"hi\")\n```"
	joined := chatPlain(strings.Join(renderChatMarkdown(src, 40, NewTheme(false)), "\n"))
	for _, want := range []string{"Title", "bold and code", "• item one", "fmt.Println(\"hi\")"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("markdown missing %q:\n%s", want, joined)
		}
	}
	for _, forbidden := range []string{"**", "```", "# Title"} {
		if strings.Contains(joined, forbidden) {
			t.Fatalf("markdown left marker %q:\n%s", forbidden, joined)
		}
	}
}

func TestChatWrapAndTokenEstimate(t *testing.T) {
	lines := chatWrap("the quick brown fox jumps over the lazy dog", 12)
	for _, l := range lines {
		if len([]rune(l)) > 12 {
			t.Fatalf("line %q exceeds width", l)
		}
	}
	if got := strings.Join(lines, " "); got != "the quick brown fox jumps over the lazy dog" {
		t.Fatalf("wrap lost words: %q", got)
	}
	if n := chatEstimateTokens("abcdefgh"); n != 2 {
		t.Fatalf("estimate = %d, want 2", n)
	}
	if n := chatEstimateTokens(""); n != 0 {
		t.Fatalf("empty estimate = %d", n)
	}
}

func TestChatViewWithoutStats(t *testing.T) {
	m := NewChatModel(ChatConfig{Streamer: &fakeChatStreamer{}})
	updateChat(t, m, tea.WindowSizeMsg{Width: 60, Height: 20})
	content := m.View().Content
	for _, want := range []string{"pnp chat", "TTFT —", "0.0 tok/s", "ctx 0%", "cache 0%", "›"} {
		if !strings.Contains(content, want) {
			t.Fatalf("view missing %q:\n%s", want, content)
		}
	}
}

type scriptedChatStreamer struct {
	mu     sync.Mutex
	reqs   []ChatRequest
	script [][]ChatDelta
}

func (s *scriptedChatStreamer) Stream(ctx context.Context, req ChatRequest) (<-chan ChatDelta, error) {
	_ = ctx
	copied := req
	copied.Messages = append([]ChatMessage(nil), req.Messages...)
	s.mu.Lock()
	s.reqs = append(s.reqs, copied)
	var deltas []ChatDelta
	if len(s.script) > 0 {
		deltas = s.script[0]
		s.script = s.script[1:]
	}
	s.mu.Unlock()
	ch := make(chan ChatDelta, len(deltas))
	for _, delta := range deltas {
		ch <- delta
	}
	close(ch)
	return ch, nil
}

func (s *scriptedChatStreamer) requests() []ChatRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]ChatRequest, len(s.reqs))
	copy(out, s.reqs)
	return out
}

func drainChat(t *testing.T, m *ChatModel, cmd tea.Cmd) {
	t.Helper()
	for i := 0; cmd != nil; i++ {
		if i > 32 {
			t.Fatal("chat command chain did not finish")
		}
		cmd = updateChat(t, m, cmd())
	}
}

func TestChatThinkTagsStayOutOfContext(t *testing.T) {
	script := &scriptedChatStreamer{script: [][]ChatDelta{
		{
			{Content: "<thi"},
			{Content: "nk>hidden-plan</think>\nShown"},
		},
		{{Content: "ok"}},
	}}
	var copied string
	m := NewChatModel(ChatConfig{
		Streamer:  script,
		Clipboard: func(s string) error { copied = s; return nil },
		Now:       func() time.Time { return time.Unix(10, 0) },
	})
	updateChat(t, m, tea.WindowSizeMsg{Width: 80, Height: 24})
	typeChat(t, m, "hi")
	drainChat(t, m, submitChat(t, m))

	msgs := m.Messages()
	if len(msgs) != 2 || msgs[1].Content != "Shown" || msgs[1].Reasoning != "hidden-plan" {
		t.Fatalf("turn = %#v", msgs)
	}
	collapsed := chatPlain(m.View().Content)
	if strings.Contains(collapsed, "hidden-plan") || strings.Contains(collapsed, "<think>") || !strings.Contains(collapsed, "Shown") {
		t.Fatalf("collapsed view:\n%s", collapsed)
	}
	updateChat(t, m, chatCtrl('t'))
	if !strings.Contains(chatPlain(m.View().Content), "hidden-plan") {
		t.Fatal("expanded drawer hid the reasoning")
	}
	m.input = []rune("/copy")
	submitChat(t, m)
	if copied != "Shown" {
		t.Fatalf("copy = %q", copied)
	}

	typeChat(t, m, "next")
	drainChat(t, m, submitChat(t, m))
	reqs := script.requests()
	if len(reqs) != 2 {
		t.Fatalf("requests = %d", len(reqs))
	}
	follow := reqs[1]
	for _, msg := range follow.Messages {
		if strings.Contains(msg.Content, "hidden-plan") || strings.Contains(msg.Content, "<think>") {
			t.Fatalf("reasoning leaked into context: %#v", follow.Messages)
		}
	}
	if len(follow.Messages) != 3 || follow.Messages[1].Content != "Shown" || follow.Messages[2].Content != "next" {
		t.Fatalf("follow-up messages = %#v", follow.Messages)
	}
}

func TestSplitThinkImplicitAndPartial(t *testing.T) {
	content, reasoning := splitThink("quiet plan</think>\nShown", true)
	if content != "Shown" || reasoning != "quiet plan" {
		t.Fatalf("implicit = %q / %q", content, reasoning)
	}
	content, reasoning = splitThink("Answer <thi", false)
	if strings.Contains(content, "<") || !strings.Contains(content, "Answer") || reasoning != "" {
		t.Fatalf("partial = %q / %q", content, reasoning)
	}
	content, reasoning = splitThink("Answer <thi", true)
	if content != "Answer <thi" {
		t.Fatalf("final partial = %q", content)
	}
}

func TestChatLiveFooterDuringStream(t *testing.T) {
	base := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)
	clock := &fakeChatClock{t: base}
	ch := make(chan ChatDelta, 1)
	m := NewChatModel(ChatConfig{
		Streamer:      &fakeChatStreamer{ch: ch},
		Now:           clock.now,
		ContextWindow: 32768,
	})
	typeChat(t, m, "hello")
	cmd := submitChat(t, m)
	start := cmd().(chatStreamStartMsg)
	cmd = updateChat(t, m, start)
	clock.set(base.Add(250 * time.Millisecond))
	ch <- ChatDelta{Content: "hello world"}
	updateChat(t, m, cmd())
	if !m.streaming {
		t.Fatal("stream ended before close")
	}
	stats := m.Stats()
	if stats.TTFT != 250*time.Millisecond {
		t.Fatalf("live TTFT = %v", stats.TTFT)
	}
	if stats.TokPerSec != 12 {
		t.Fatalf("live tok/s = %v, want 12", stats.TokPerSec)
	}
	view := m.View().Content
	for _, want := range []string{"TTFT 250ms", "12.0 tok/s"} {
		if !strings.Contains(view, want) {
			t.Fatalf("live footer missing %q:\n%s", want, view)
		}
	}
	close(ch)
}

func TestParseChatSSEThinkingMultilineAndSecret(t *testing.T) {
	const secret = "sk-pnp-SECRETVALUE"
	body := strings.Join([]string{
		`data: {"choices":[{"delta":`,
		`data: {"content":"ab"}}]}`,
		"",
		`data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hmm"}}`,
		"",
		`data: {"type":"message_start","message":{"usage":{"input_tokens":4,"output_tokens":1}}}`,
		"",
		`data: {"choices":[{"delta":{"content":[{"type":"text","text":"yo"},{"type":"thinking","thinking":"zz"}]}}]}`,
		"",
		`data: {"error":{"message":"bad ` + secret + `"}}`,
		"",
	}, "\n")
	ch := make(chan ChatDelta, 8)
	parseChatSSE(context.Background(), strings.NewReader(body), ch)
	close(ch)

	var got []ChatDelta
	for delta := range ch {
		got = append(got, delta)
	}
	if len(got) != 5 {
		t.Fatalf("deltas = %#v", got)
	}
	if got[0].Content != "ab" {
		t.Fatalf("joined content = %#v", got[0])
	}
	if got[1].Reasoning != "hmm" || got[1].Content != "" {
		t.Fatalf("thinking = %#v", got[1])
	}
	if got[2].Usage == nil || got[2].Usage.PromptTokens != 4 || got[2].Usage.CompletionTokens != 1 || got[2].Usage.TotalTokens != 5 {
		t.Fatalf("nested usage = %#v", got[2].Usage)
	}
	if got[3].Content != "yo" || got[3].Reasoning != "zz" {
		t.Fatalf("parts = %#v", got[3])
	}
	if got[4].Err == nil || strings.Contains(got[4].Err.Error(), secret) || !strings.Contains(got[4].Err.Error(), "error frame") {
		t.Fatalf("error frame = %v", got[4].Err)
	}
}

type chatRoundTripFunc func(*http.Request) (*http.Response, error)

func (f chatRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestChatHTTPStreamerScrubsTransportSecret(t *testing.T) {
	const secret = "sk-pnp-SECRETVALUE"
	client := &http.Client{Transport: chatRoundTripFunc(func(*http.Request) (*http.Response, error) {
		return nil, errors.New("Get \"http://user:" + secret + "@127.0.0.1/v1/chat/completions\": dial failed")
	})}
	streamer := &ChatHTTPStreamer{Endpoint: "http://127.0.0.1:8081", APIKey: secret, Client: client}
	_, err := streamer.Stream(context.Background(), ChatRequest{Model: "m"})
	if err == nil {
		t.Fatal("expected error")
	}
	if strings.Contains(err.Error(), secret) || strings.Contains(err.Error(), "user:") {
		t.Fatalf("error leaked secret: %v", err)
	}
	if !strings.Contains(err.Error(), "request failed") {
		t.Fatalf("error = %v", err)
	}
}

func TestChatParentCancelQuits(t *testing.T) {
	m := NewChatModel(ChatConfig{Streamer: &fakeChatStreamer{}})
	if m.Init() != nil {
		t.Fatal("background context started a waiter")
	}
	ctx, cancel := context.WithCancel(context.Background())
	m.SetContext(ctx)
	cmd := m.Init()
	if cmd == nil {
		t.Fatal("cancellable context did not start a waiter")
	}
	cancel()
	next := updateChat(t, m, cmd())
	if next == nil {
		t.Fatal("parent cancel did not quit")
	}
	if _, ok := next().(tea.QuitMsg); !ok {
		t.Fatalf("quit message = %T", next())
	}
}

func TestRunChatRequiresTTY(t *testing.T) {
	if Interactive(false, os.Stdin, os.Stdout) {
		t.Skip("a real terminal is attached")
	}
	err := RunChat(context.Background(), ChatConfig{Streamer: &fakeChatStreamer{}})
	if err == nil || !strings.Contains(err.Error(), "interactive terminal required") {
		t.Fatalf("RunChat = %v", err)
	}
}

func TestRenderChatMarkdownCodeIndentAndOrderedList(t *testing.T) {
	src := "1. first item\n\n```\n    indented\n```\n\n**very bold** words"
	joined := chatPlain(strings.Join(renderChatMarkdown(src, 40, NewTheme(false)), "\n"))
	for _, want := range []string{"1. first item", "    indented", "very bold words"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("markdown missing %q:\n%s", want, joined)
		}
	}
	if strings.Contains(joined, "**") || strings.Contains(joined, "```") {
		t.Fatalf("markdown left a marker:\n%s", joined)
	}
	wrapped := chatPlain(strings.Join(renderChatMarkdown("**bold words**", 6, NewTheme(true)), "\n"))
	if strings.Contains(wrapped, "**") || !strings.Contains(wrapped, "bold") || !strings.Contains(wrapped, "words") {
		t.Fatalf("wrapped bold = %q", wrapped)
	}
}
