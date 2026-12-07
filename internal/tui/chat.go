package tui

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/atotto/clipboard"
)

// ChatRole identifies who authored a chat message.
type ChatRole string

const (
	ChatRoleSystem    ChatRole = "system"
	ChatRoleUser      ChatRole = "user"
	ChatRoleAssistant ChatRole = "assistant"
)

// ChatMessage is one turn in a conversation. Reasoning holds streamed
// <think> blocks and reasoning_content. It is rendered in the drawer and is
// never sent back to the model.
type ChatMessage struct {
	Role      ChatRole
	Content   string
	Reasoning string
}

// ChatUsage is token accounting reported by the upstream server.
type ChatUsage struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	CachedTokens     int
}

// ChatDelta is one increment of a streaming completion. Err reports a stream
// failure without terminating the channel abruptly.
type ChatDelta struct {
	Content   string
	Reasoning string
	Usage     *ChatUsage
	Err       error
}

// ChatRequest is the provider-neutral request handed to a ChatStreamer.
type ChatRequest struct {
	Model        string
	Messages     []ChatMessage
	Temperature  float64
	SystemPrompt string
}

// ChatStreamer streams completion deltas. Implementations must close the
// channel when the response is complete. The returned error covers failure
// before any streaming began.
type ChatStreamer interface {
	Stream(ctx context.Context, req ChatRequest) (<-chan ChatDelta, error)
}

// ChatStats summarises the most recent response for the footer.
type ChatStats struct {
	TTFT             time.Duration
	Elapsed          time.Duration
	PromptTokens     int
	CompletionTokens int
	CachedTokens     int
	TokPerSec        float64
	CtxPercent       float64
	CachePercent     float64
}

// ChatConfig configures the terminal chat client. Every external dependency
// is injectable so the view can be tested without a terminal or network.
type ChatConfig struct {
	Endpoint      string
	APIKey        string
	Model         string
	Temperature   float64 // zero selects the default 0.7; /temp can set 0 later
	SystemPrompt  string
	ContextWindow int
	HTTPClient    *http.Client
	Streamer      ChatStreamer
	Clipboard     func(string) error
	Now           func() time.Time
	Theme         *Theme
}

// ChatModel is the full-screen streaming chat view.
type ChatModel struct {
	cfg            ChatConfig
	streamer       ChatStreamer
	theme          Theme
	now            func() time.Time
	clipboard      func(string) error
	baseCtx        context.Context
	messages       []ChatMessage
	input          []rune
	width          int
	height         int
	streaming      bool
	reasoningOpen  bool
	stats          ChatStats
	status         string
	lastErr        error
	requestAt      time.Time
	firstToken     bool
	stream         <-chan ChatDelta
	cancel         context.CancelFunc
	thinkRaw       strings.Builder
	extraReasoning strings.Builder
}

var _ tea.Model = (*ChatModel)(nil)

// NewChatModel builds a chat model with sane local defaults.
func NewChatModel(cfg ChatConfig) *ChatModel {
	if cfg.Endpoint == "" {
		cfg.Endpoint = "http://127.0.0.1:8081"
	}
	if cfg.Model == "" {
		cfg.Model = "default"
	}
	if cfg.Temperature == 0 {
		cfg.Temperature = 0.7
	}
	if cfg.ContextWindow <= 0 {
		cfg.ContextWindow = 32768
	}
	if cfg.HTTPClient == nil {
		cfg.HTTPClient = &http.Client{}
	}
	theme := NewTheme(true)
	if cfg.Theme != nil {
		theme = *cfg.Theme
	}
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	clip := cfg.Clipboard
	if clip == nil {
		clip = func(s string) error { return clipboard.WriteAll(s) }
	}
	streamer := cfg.Streamer
	if streamer == nil {
		streamer = &ChatHTTPStreamer{
			Endpoint: cfg.Endpoint,
			APIKey:   cfg.APIKey,
			Client:   cfg.HTTPClient,
		}
	}
	return &ChatModel{
		cfg:       cfg,
		streamer:  streamer,
		theme:     theme,
		now:       now,
		clipboard: clip,
		baseCtx:   context.Background(),
	}
}

// SetContext sets the parent context used for streaming requests.
func (m *ChatModel) SetContext(ctx context.Context) {
	if ctx != nil {
		m.baseCtx = ctx
	}
}

// Messages returns a copy of the conversation history.
func (m *ChatModel) Messages() []ChatMessage {
	out := make([]ChatMessage, len(m.messages))
	copy(out, m.messages)
	return out
}

// Stats returns the most recent response statistics.
func (m *ChatModel) Stats() ChatStats { return m.stats }

// ModelName returns the currently selected model.
func (m *ChatModel) ModelName() string { return m.cfg.Model }

// Temperature returns the current sampling temperature.
func (m *ChatModel) Temperature() float64 { return m.cfg.Temperature }

// RunChat starts the Bubble Tea program. It is the entry point used by the CLI
// layer; callers must only invoke it on a real TTY.
func RunChat(ctx context.Context, cfg ChatConfig) error {
	if !Interactive(false, os.Stdin, os.Stdout) {
		return errors.New("chat: interactive terminal required")
	}
	m := NewChatModel(cfg)
	m.SetContext(ctx)
	_, err := tea.NewProgram(m).Run()
	if err != nil {
		return fmt.Errorf("chat: run: %w", err)
	}
	return nil
}

// Init implements tea.Model. A cancellable parent context ends the session
// without a goroutine leak: context.Background has a nil Done channel.
func (m *ChatModel) Init() tea.Cmd {
	if m.baseCtx == nil || m.baseCtx.Done() == nil {
		return nil
	}
	ctx := m.baseCtx
	return func() tea.Msg {
		<-ctx.Done()
		return chatParentDoneMsg{}
	}
}

// Update implements tea.Model.
func (m *ChatModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		return m, nil
	case tea.PasteMsg:
		m.input = append(m.input, []rune(msg.Content)...)
		return m, nil
	case tea.KeyPressMsg:
		return m.handleKey(msg)
	case chatStreamStartMsg:
		if msg.err != nil {
			m.streaming = false
			m.lastErr = errors.New(chatScrubSecrets(msg.err.Error()))
			m.cancel = nil
			return m, nil
		}
		m.cancel = msg.cancel
		m.stream = msg.ch
		return m, waitChatDelta(msg.ch)
	case chatStreamDeltaMsg:
		if !m.streaming {
			return m, nil
		}
		if msg.Err != nil {
			m.lastErr = errors.New(chatScrubSecrets(msg.Err.Error()))
			m.finishStream()
			return m, nil
		}
		m.applyDelta(ChatDelta(msg))
		return m, waitChatDelta(m.stream)
	case chatStreamClosedMsg:
		if !m.streaming {
			return m, nil
		}
		m.finishStream()
		return m, nil
	case chatParentDoneMsg:
		if m.streaming {
			m.finishStream()
		}
		return m, tea.Quit
	}
	return m, nil
}

type chatStreamStartMsg struct {
	ch     <-chan ChatDelta
	cancel context.CancelFunc
	err    error
}

type chatStreamDeltaMsg ChatDelta

type chatStreamClosedMsg struct{}

type chatParentDoneMsg struct{}

func waitChatDelta(ch <-chan ChatDelta) tea.Cmd {
	return func() tea.Msg {
		d, ok := <-ch
		if !ok {
			return chatStreamClosedMsg{}
		}
		return chatStreamDeltaMsg(d)
	}
}

func (m *ChatModel) handleKey(msg tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	switch msg.String() {
	case "ctrl+c":
		if m.cancel != nil {
			m.cancel()
		}
		return m, tea.Quit
	case "ctrl+t":
		m.reasoningOpen = !m.reasoningOpen
		return m, nil
	case "ctrl+l":
		m.clearConversation()
		m.status = "conversation cleared"
		return m, nil
	case "esc":
		if m.streaming {
			m.finishStream()
			m.status = "response cancelled"
		} else {
			m.input = nil
		}
		return m, nil
	case "enter", "ctrl+j":
		line := strings.TrimSpace(string(m.input))
		if line == "" {
			return m, nil
		}
		if strings.HasPrefix(line, "/") {
			m.input = nil
			return m, m.handleSlash(line)
		}
		if m.streaming {
			m.status = "wait for the current response or press esc"
			return m, nil
		}
		m.input = nil
		return m, m.send(line)
	case "shift+enter", "alt+enter":
		m.input = append(m.input, '\n')
		return m, nil
	case "backspace":
		if len(m.input) > 0 {
			m.input = m.input[:len(m.input)-1]
		}
		return m, nil
	}
	key := msg.Key()
	if key.Text != "" && !key.Mod.Contains(tea.ModCtrl) && !key.Mod.Contains(tea.ModAlt) {
		m.input = append(m.input, []rune(key.Text)...)
	}
	return m, nil
}

func (m *ChatModel) clearConversation() {
	if m.cancel != nil {
		cancel := m.cancel
		m.cancel = nil
		cancel()
	}
	m.messages = nil
	m.input = nil
	m.stats = ChatStats{}
	m.lastErr = nil
	m.status = ""
	m.streaming = false
	m.stream = nil
	m.reasoningOpen = false
	m.firstToken = true
	m.requestAt = time.Time{}
	m.resetThink()
}

func (m *ChatModel) resetThink() {
	m.thinkRaw.Reset()
	m.extraReasoning.Reset()
}

func (m *ChatModel) send(prompt string) tea.Cmd {
	m.messages = append(m.messages, ChatMessage{Role: ChatRoleUser, Content: prompt})
	m.messages = append(m.messages, ChatMessage{Role: ChatRoleAssistant})
	m.resetThink()
	m.streaming = true
	m.stats = ChatStats{}
	m.lastErr = nil
	m.status = ""
	m.requestAt = m.now()
	m.firstToken = true
	return m.startStream(m.buildRequest())
}

func (m *ChatModel) buildRequest() ChatRequest {
	req := ChatRequest{
		Model:        m.cfg.Model,
		Temperature:  m.cfg.Temperature,
		SystemPrompt: m.cfg.SystemPrompt,
	}
	for _, msg := range m.messages {
		if msg.Content == "" {
			continue
		}
		req.Messages = append(req.Messages, ChatMessage{
			Role:    msg.Role,
			Content: msg.Content,
		})
	}
	return req
}

func (m *ChatModel) startStream(req ChatRequest) tea.Cmd {
	streamer := m.streamer
	parent := m.baseCtx
	return func() tea.Msg {
		ctx, cancel := context.WithCancel(parent)
		ch, err := streamer.Stream(ctx, req)
		if err != nil {
			cancel()
			return chatStreamStartMsg{err: err}
		}
		return chatStreamStartMsg{ch: ch, cancel: cancel}
	}
}

func (m *ChatModel) applyDelta(d ChatDelta) {
	if d.Content != "" {
		m.thinkRaw.WriteString(d.Content)
	}
	if d.Reasoning != "" {
		m.extraReasoning.WriteString(d.Reasoning)
	}
	m.projectThink(false)
	if d.Usage != nil {
		m.stats.PromptTokens = d.Usage.PromptTokens
		m.stats.CompletionTokens = d.Usage.CompletionTokens
		m.stats.CachedTokens = d.Usage.CachedTokens
	}
	m.refreshStats(false)
}

// projectThink writes the visible answer and the reasoning drawer from the
// raw token buffer. Incomplete tags stay hidden until final is set.
func (m *ChatModel) projectThink(final bool) {
	content, reasoning := splitThink(m.thinkRaw.String(), final)
	if extra := m.extraReasoning.String(); extra != "" {
		if reasoning != "" {
			reasoning = extra + reasoning
		} else {
			reasoning = extra
		}
	}
	if (content != "" || reasoning != "") && m.firstToken {
		m.stats.TTFT = m.now().Sub(m.requestAt)
		m.firstToken = false
	}
	if len(m.messages) == 0 {
		return
	}
	reply := &m.messages[len(m.messages)-1]
	if reply.Role != ChatRoleAssistant {
		return
	}
	reply.Content = content
	reply.Reasoning = reasoning
}

func (m *ChatModel) refreshStats(commitEstimate bool) {
	if m.requestAt.IsZero() {
		return
	}
	elapsed := m.now().Sub(m.requestAt)
	if elapsed < 0 {
		elapsed = 0
	}
	m.stats.Elapsed = elapsed
	completion := m.stats.CompletionTokens
	if completion == 0 && len(m.messages) > 0 {
		estimate := chatEstimateTokens(m.messages[len(m.messages)-1].Content)
		if commitEstimate {
			m.stats.CompletionTokens = estimate
		}
		completion = estimate
	}
	if secs := elapsed.Seconds(); secs > 0 && completion > 0 {
		m.stats.TokPerSec = float64(completion) / secs
	}
	total := m.stats.PromptTokens + completion
	if m.cfg.ContextWindow > 0 && total > 0 {
		m.stats.CtxPercent = 100 * float64(total) / float64(m.cfg.ContextWindow)
	}
	if m.stats.PromptTokens > 0 {
		m.stats.CachePercent = 100 * float64(m.stats.CachedTokens) / float64(m.stats.PromptTokens)
	}
}

func (m *ChatModel) finishStream() {
	m.streaming = false
	m.stream = nil
	if m.cancel != nil {
		cancel := m.cancel
		m.cancel = nil
		cancel()
	}
	m.projectThink(true)
	m.refreshStats(true)
}

func (m *ChatModel) handleSlash(line string) tea.Cmd {
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return nil
	}
	cmd := fields[0]
	switch cmd {
	case "/clear":
		m.clearConversation()
		m.status = "conversation cleared"
	case "/model":
		name := strings.TrimSpace(strings.TrimPrefix(line, "/model"))
		if name == "" {
			m.status = "usage: /model <name>"
			break
		}
		m.cfg.Model = name
		m.status = "model → " + m.cfg.Model
	case "/temp":
		if len(fields) < 2 {
			m.status = "usage: /temp <0.0–2.0>"
			break
		}
		v, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			m.status = "temperature: invalid number " + fields[1]
			break
		}
		if v < 0 || v > 2 {
			m.status = "temperature: must be between 0.0 and 2.0"
			break
		}
		m.cfg.Temperature = v
		m.status = fmt.Sprintf("temperature → %.2f", v)
	case "/copy":
		text := m.lastAssistantContent()
		if text == "" {
			m.status = "nothing to copy"
			break
		}
		if err := m.clipboard(text); err != nil {
			m.status = "copy: " + chatScrubSecrets(err.Error())
			break
		}
		m.status = "copied last response"
	case "/stats":
		m.status = m.statsLine()
	case "/help":
		m.status = "/clear · /model <name> · /temp <0–2> · /copy · /stats · ctrl+t reasoning · esc cancel"
	default:
		m.status = "unknown command " + cmd + " (try /help)"
	}
	return nil
}

func (m *ChatModel) lastAssistantContent() string {
	for i := len(m.messages) - 1; i >= 0; i-- {
		if m.messages[i].Role == ChatRoleAssistant && m.messages[i].Content != "" {
			return m.messages[i].Content
		}
	}
	return ""
}

func (m *ChatModel) statsLine() string {
	return fmt.Sprintf(
		"TTFT %s · %.1f tok/s · ctx %.0f%% · cache %.0f%%",
		chatFormatDuration(m.stats.TTFT),
		m.stats.TokPerSec,
		m.stats.CtxPercent,
		m.stats.CachePercent,
	)
}

// View implements tea.Model. It renders a full-screen transcript, an input
// line, and the live TTFT/tok-s/context/cache footer.
func (m *ChatModel) View() tea.View {
	width, height := m.width, m.height
	if width <= 0 {
		width = 80
	}
	if height <= 0 {
		height = 24
	}
	header := m.theme.Title.Render("pnp chat") +
		m.theme.Muted.Render(fmt.Sprintf(" · %s · temp %.2f", m.cfg.Model, m.cfg.Temperature))

	maxTranscript := height - 5
	if maxTranscript < 3 {
		maxTranscript = 3
	}
	lines := m.transcriptLines(width - 2)
	if len(lines) > maxTranscript {
		lines = lines[len(lines)-maxTranscript:]
	}
	transcript := strings.Join(lines, "\n")

	cursor := "▌"
	if m.streaming {
		cursor = "…"
	}
	input := m.theme.Accent.Render("› ") + strings.ReplaceAll(string(m.input), "\n", "⏎") + cursor
	footer := m.theme.Muted.Render(m.statsLine())
	status := m.status
	if m.lastErr != nil {
		status = m.theme.Error.Render("error: " + m.lastErr.Error())
	} else if status != "" {
		status = m.theme.Muted.Render(status)
	}

	parts := []string{header, transcript, input, footer}
	if status != "" {
		parts = append(parts, status)
	}
	body := lipgloss.JoinVertical(lipgloss.Left, parts...)
	frameWidth := width - 2
	if frameWidth < 8 {
		frameWidth = width
	}
	body = m.theme.Border.Width(frameWidth).Render(body)
	v := tea.NewView(body)
	v.AltScreen = true
	v.WindowTitle = "pnp chat"
	return v
}

func (m *ChatModel) transcriptLines(width int) []string {
	if width < 16 {
		width = 16
	}
	var lines []string
	for _, msg := range m.messages {
		switch msg.Role {
		case ChatRoleUser:
			wrapped := chatWrap(msg.Content, width-6)
			for i, l := range wrapped {
				if i == 0 {
					lines = append(lines, m.theme.Accent.Render("you ▸ ")+l)
				} else {
					lines = append(lines, "      "+l)
				}
			}
		case ChatRoleAssistant:
			lines = append(lines, m.theme.Success.Render("pnp ▸"))
			if msg.Reasoning != "" {
				if m.reasoningOpen {
					lines = append(lines, m.theme.Muted.Render(
						fmt.Sprintf("  ┌ reasoning · %d chars · ctrl+t to collapse", utf8.RuneCountInString(msg.Reasoning))))
					for _, rl := range chatWrap(msg.Reasoning, width-4) {
						lines = append(lines, m.theme.Muted.Render("  │ "+rl))
					}
					lines = append(lines, m.theme.Muted.Render("  └"))
				} else {
					lines = append(lines, m.theme.Muted.Render(
						fmt.Sprintf("  ▸ reasoning · %d chars · ctrl+t to expand", utf8.RuneCountInString(msg.Reasoning))))
				}
			}
			text := msg.Content
			if text == "" && m.streaming {
				text = "…"
			}
			for _, ml := range renderChatMarkdown(text, width-2, m.theme) {
				lines = append(lines, "  "+ml)
			}
		case ChatRoleSystem:
			for _, l := range chatWrap(msg.Content, width-2) {
				lines = append(lines, m.theme.Muted.Render("· "+l))
			}
		}
		lines = append(lines, "")
	}
	return lines
}

// ChatHTTPStreamer streams OpenAI-compatible chat completions, tolerating the
// Anthropic content_block_delta shape for forward compatibility.
type ChatHTTPStreamer struct {
	Endpoint string
	APIKey   string
	Client   *http.Client
}

type chatWireMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatWireRequest struct {
	Model         string            `json:"model"`
	Messages      []chatWireMessage `json:"messages"`
	Temperature   float64           `json:"temperature"`
	Stream        bool              `json:"stream"`
	StreamOptions *chatStreamOption `json:"stream_options,omitempty"`
}

type chatStreamOption struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatWireDelta struct {
	Content          json.RawMessage `json:"content"`
	ReasoningContent string          `json:"reasoning_content"`
	Reasoning        string          `json:"reasoning"`
	Thinking         string          `json:"thinking"`
	Text             string          `json:"text"`
	Type             string          `json:"type"`
}

type chatWireChoice struct {
	Delta   chatWireDelta `json:"delta"`
	Message chatWireDelta `json:"message"`
}

type chatWireUsage struct {
	PromptTokens         int `json:"prompt_tokens"`
	CompletionTokens     int `json:"completion_tokens"`
	TotalTokens          int `json:"total_tokens"`
	InputTokens          int `json:"input_tokens"`
	OutputTokens         int `json:"output_tokens"`
	CacheReadInputTokens int `json:"cache_read_input_tokens"`
	PromptTokensDetails  struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type chatWireChunk struct {
	Choices []chatWireChoice `json:"choices"`
	Delta   chatWireDelta    `json:"delta"`
	Usage   *chatWireUsage   `json:"usage"`
	Message struct {
		Usage *chatWireUsage `json:"usage"`
	} `json:"message"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

// Stream implements ChatStreamer.
func (h *ChatHTTPStreamer) Stream(ctx context.Context, req ChatRequest) (<-chan ChatDelta, error) {
	wire := chatWireRequest{
		Model:         req.Model,
		Temperature:   req.Temperature,
		Stream:        true,
		StreamOptions: &chatStreamOption{IncludeUsage: true},
	}
	if req.SystemPrompt != "" {
		wire.Messages = append(wire.Messages, chatWireMessage{Role: string(ChatRoleSystem), Content: req.SystemPrompt})
	}
	for _, msg := range req.Messages {
		wire.Messages = append(wire.Messages, chatWireMessage{Role: string(msg.Role), Content: msg.Content})
	}
	body, err := json.Marshal(wire)
	if err != nil {
		return nil, fmt.Errorf("chat: encode request: %w", err)
	}
	url := chatCompletionURL(h.Endpoint)
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("chat: build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	if h.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+h.APIKey)
	}
	client := h.Client
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("chat: request failed: %s", chatScrubSecrets(err.Error()))
	}
	if resp.StatusCode != http.StatusOK {
		// Deliberately omit the response body: it may echo credentials.
		_ = resp.Body.Close()
		return nil, fmt.Errorf("chat: upstream status %d", resp.StatusCode)
	}
	ch := make(chan ChatDelta)
	go func() {
		defer close(ch)
		defer resp.Body.Close()
		parseChatSSE(ctx, resp.Body, ch)
	}()
	return ch, nil
}

func chatCompletionURL(endpoint string) string {
	e := strings.TrimRight(endpoint, "/")
	if e == "" {
		return "/v1/chat/completions"
	}
	if strings.HasSuffix(e, "/v1/chat/completions") || strings.HasSuffix(e, "/chat/completions") {
		return e
	}
	if strings.HasSuffix(e, "/v1") {
		return e + "/chat/completions"
	}
	return e + "/v1/chat/completions"
}

func parseChatSSE(ctx context.Context, r io.Reader, out chan<- ChatDelta) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 8<<20)
	var data []string
	stop := false
	flush := func() {
		if stop || len(data) == 0 {
			data = data[:0]
			return
		}
		payload := strings.Join(data, "\n")
		data = data[:0]
		if !emitChatPayload(ctx, payload, out) {
			stop = true
		}
	}
	for !stop && scanner.Scan() {
		if ctx.Err() != nil {
			return
		}
		line := strings.TrimRight(scanner.Text(), "\r")
		if strings.TrimSpace(line) == "" {
			flush()
			continue
		}
		trimmed := strings.TrimLeft(line, " \t")
		switch {
		case strings.HasPrefix(trimmed, ":"), strings.HasPrefix(trimmed, "event:"):
			continue
		case strings.HasPrefix(trimmed, "data:"):
			data = append(data, strings.TrimSpace(strings.TrimPrefix(trimmed, "data:")))
		}
	}
	if !stop && ctx.Err() == nil {
		flush()
	}
	if err := scanner.Err(); err != nil && ctx.Err() == nil && !stop {
		sendChatDelta(ctx, out, ChatDelta{Err: fmt.Errorf("chat: read stream: %s", chatScrubSecrets(err.Error()))})
	}
}

func emitChatPayload(ctx context.Context, payload string, out chan<- ChatDelta) bool {
	payload = strings.TrimSpace(payload)
	if payload == "" {
		return true
	}
	if payload == "[DONE]" {
		return false
	}
	var chunk chatWireChunk
	if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
		return true
	}
	if chunk.Error != nil {
		// The provider message can echo the bearer token. Keep the frame generic.
		return sendChatDelta(ctx, out, ChatDelta{Err: errors.New("chat: upstream returned an error frame")})
	}
	delta := chatDeltaFromChunk(chunk)
	if delta.Content == "" && delta.Reasoning == "" && delta.Usage == nil {
		return true
	}
	return sendChatDelta(ctx, out, delta)
}

func sendChatDelta(ctx context.Context, out chan<- ChatDelta, delta ChatDelta) bool {
	select {
	case out <- delta:
		return delta.Err == nil
	case <-ctx.Done():
		return false
	}
}

func chatDeltaFromChunk(chunk chatWireChunk) ChatDelta {
	var content, reasoning string
	if len(chunk.Choices) > 0 {
		choice := chunk.Choices[0]
		content, reasoning = chatFieldsFromDelta(choice.Delta)
		if content == "" && reasoning == "" {
			content, reasoning = chatFieldsFromDelta(choice.Message)
		}
	} else {
		content, reasoning = chatFieldsFromDelta(chunk.Delta)
	}
	out := ChatDelta{Content: content, Reasoning: reasoning}
	usage := chunk.Usage
	if usage == nil {
		usage = chunk.Message.Usage
	}
	if usage != nil {
		out.Usage = chatUsageFromWire(usage)
	}
	return out
}

func chatFieldsFromDelta(d chatWireDelta) (string, string) {
	text, thought := chatDecodeText(d.Content)
	switch d.Type {
	case "thinking_delta":
		return "", firstNonEmpty(d.Thinking, d.Text, text, thought)
	case "text_delta":
		return firstNonEmpty(d.Text, text), ""
	default:
		content := text
		if content == "" {
			content = d.Text
		}
		reasoning := thought
		if extra := firstNonEmpty(d.ReasoningContent, d.Reasoning, d.Thinking); extra != "" {
			reasoning += extra
		}
		return content, reasoning
	}
}

func chatDecodeText(raw json.RawMessage) (content, reasoning string) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return "", ""
	}
	if raw[0] == '"' {
		var text string
		if err := json.Unmarshal(raw, &text); err != nil {
			return "", ""
		}
		return text, ""
	}
	if raw[0] == '[' {
		var parts []struct {
			Text     string `json:"text"`
			Thinking string `json:"thinking"`
		}
		if err := json.Unmarshal(raw, &parts); err != nil {
			return "", ""
		}
		var visible, thought strings.Builder
		for _, part := range parts {
			visible.WriteString(part.Text)
			thought.WriteString(part.Thinking)
		}
		return visible.String(), thought.String()
	}
	return "", ""
}

func chatUsageFromWire(w *chatWireUsage) *ChatUsage {
	prompt := w.PromptTokens
	if prompt == 0 {
		prompt = w.InputTokens
	}
	completion := w.CompletionTokens
	if completion == 0 {
		completion = w.OutputTokens
	}
	total := w.TotalTokens
	if total == 0 {
		total = prompt + completion
	}
	cached := w.PromptTokensDetails.CachedTokens
	if cached == 0 {
		cached = w.CacheReadInputTokens
	}
	return &ChatUsage{
		PromptTokens:     prompt,
		CompletionTokens: completion,
		TotalTokens:      total,
		CachedTokens:     cached,
	}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func renderChatMarkdown(src string, width int, th Theme) []string {
	if width < 8 {
		width = 8
	}
	if src == "" {
		return nil
	}
	var out []string
	inCode := false
	bold := lipgloss.NewStyle().Bold(true)
	for _, raw := range strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n") {
		trimmed := strings.TrimSpace(raw)
		if strings.HasPrefix(trimmed, "```") {
			if inCode {
				inCode = false
				out = append(out, th.Muted.Render("  ╰─"))
			} else {
				inCode = true
				lang := strings.TrimSpace(strings.TrimPrefix(trimmed, "```"))
				if lang != "" {
					out = append(out, th.Muted.Render("  ╭─ "+lang))
				} else {
					out = append(out, th.Muted.Render("  ╭─"))
				}
			}
			continue
		}
		if inCode {
			for _, l := range chatWrapRunes(raw, width-2) {
				out = append(out, th.Muted.Render("  "+l))
			}
			continue
		}
		if marker, body, ok := chatOrderedItem(trimmed); ok {
			pad := strings.Repeat(" ", utf8.RuneCountInString(marker)+2)
			itemWidth := width - utf8.RuneCountInString(marker) - 2
			out = append(out, prefixChatLines(marker+". ", pad, renderChatProse(body, itemWidth, th, bold))...)
			continue
		}
		switch {
		case trimmed == "":
			out = append(out, "")
		case strings.HasPrefix(trimmed, "#"):
			text := strings.TrimSpace(strings.TrimLeft(trimmed, "#"))
			for _, l := range chatWrap(text, width) {
				out = append(out, th.Title.Render(l))
			}
		case strings.HasPrefix(trimmed, "- "), strings.HasPrefix(trimmed, "* "):
			out = append(out, prefixChatLines("• ", "  ", renderChatProse(trimmed[2:], width-2, th, bold))...)
		case strings.HasPrefix(trimmed, ">"):
			for _, l := range chatWrap(strings.TrimSpace(strings.TrimPrefix(trimmed, ">")), width-2) {
				out = append(out, th.Muted.Render("│ "+l))
			}
		default:
			out = append(out, renderChatProse(trimmed, width, th, bold)...)
		}
	}
	return out
}

const (
	chatSpanPlain = iota
	chatSpanBold
	chatSpanCode
)

type chatSpan struct {
	text string
	kind int
}

func renderChatProse(s string, width int, th Theme, bold lipgloss.Style) []string {
	if width < 1 {
		width = 1
	}
	spans := parseChatSpans(s)
	if len(spans) == 0 {
		return nil
	}
	type piece struct {
		text  string
		kind  int
		space bool
	}
	var pieces []piece
	for _, span := range spans {
		parts := strings.Split(span.text, " ")
		for i, part := range parts {
			if i > 0 {
				pieces = append(pieces, piece{kind: span.kind, space: true})
			}
			if part != "" {
				pieces = append(pieces, piece{text: part, kind: span.kind})
			}
		}
	}
	styleOf := func(kind int, text string) string {
		switch kind {
		case chatSpanCode:
			return th.Accent.Render(text)
		case chatSpanBold:
			return bold.Render(text)
		default:
			return text
		}
	}
	var lines []string
	var b strings.Builder
	col := 0
	flush := func() {
		lines = append(lines, b.String())
		b.Reset()
		col = 0
	}
	for _, piece := range pieces {
		if piece.space {
			if col > 0 && col+1 > width {
				flush()
				continue
			}
			if col > 0 {
				b.WriteByte(' ')
				col++
			}
			continue
		}
		runes := []rune(piece.text)
		if col > 0 && col+len(runes) > width {
			flush()
		}
		for len(runes) > 0 {
			room := width - col
			if room <= 0 {
				flush()
				room = width
			}
			n := room
			if n > len(runes) {
				n = len(runes)
			}
			b.WriteString(styleOf(piece.kind, string(runes[:n])))
			col += n
			runes = runes[n:]
			if len(runes) > 0 {
				flush()
			}
		}
	}
	if b.Len() > 0 || len(lines) == 0 {
		lines = append(lines, b.String())
	}
	return lines
}

func parseChatSpans(s string) []chatSpan {
	var spans []chatSpan
	var b strings.Builder
	kind := chatSpanPlain
	flush := func() {
		if b.Len() == 0 {
			return
		}
		spans = append(spans, chatSpan{text: b.String(), kind: kind})
		b.Reset()
	}
	for i := 0; i < len(s); {
		if kind != chatSpanCode && strings.HasPrefix(s[i:], "**") {
			flush()
			if kind == chatSpanBold {
				kind = chatSpanPlain
			} else {
				kind = chatSpanBold
			}
			i += 2
			continue
		}
		if strings.HasPrefix(s[i:], "`") {
			flush()
			if kind == chatSpanCode {
				kind = chatSpanPlain
			} else {
				kind = chatSpanCode
			}
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		b.WriteRune(r)
		i += size
	}
	flush()
	return spans
}

func prefixChatLines(first, rest string, lines []string) []string {
	if len(lines) == 0 {
		return []string{first}
	}
	out := make([]string, len(lines))
	for i, line := range lines {
		if i == 0 {
			out[i] = first + line
			continue
		}
		out[i] = rest + line
	}
	return out
}

func chatOrderedItem(s string) (marker, body string, ok bool) {
	i := 0
	for i < len(s) && s[i] >= '0' && s[i] <= '9' {
		i++
	}
	if i == 0 || i > 4 || i+2 > len(s) || s[i] != '.' || s[i+1] != ' ' {
		return "", "", false
	}
	return s[:i], s[i+2:], true
}

func chatWrap(s string, width int) []string {
	if width < 1 {
		width = 1
	}
	if s == "" {
		return []string{""}
	}
	var lines []string
	var cur []rune
	flush := func() {
		lines = append(lines, string(cur))
		cur = cur[:0]
	}
	for _, word := range strings.Fields(s) {
		runes := []rune(word)
		if len(cur) > 0 && len(cur)+1+len(runes) > width {
			flush()
		}
		if len(cur) > 0 {
			cur = append(cur, ' ')
		}
		for _, r := range runes {
			if len(cur) >= width {
				flush()
			}
			cur = append(cur, r)
		}
	}
	if len(cur) > 0 || len(lines) == 0 {
		lines = append(lines, string(cur))
	}
	return lines
}

func chatEstimateTokens(s string) int {
	if s == "" {
		return 0
	}
	return (utf8.RuneCountInString(s) + 3) / 4
}

func chatFormatDuration(d time.Duration) string {
	if d <= 0 {
		return "—"
	}
	if d < time.Millisecond {
		return fmt.Sprintf("%dµs", d.Microseconds())
	}
	if d < time.Second {
		return fmt.Sprintf("%dms", d.Milliseconds())
	}
	return fmt.Sprintf("%.1fs", d.Seconds())
}

func chatWrapRunes(s string, width int) []string {
	if width < 1 {
		width = 1
	}
	if s == "" {
		return []string{""}
	}
	runes := []rune(s)
	lines := make([]string, 0, (len(runes)/width)+1)
	for len(runes) > 0 {
		n := width
		if n > len(runes) {
			n = len(runes)
		}
		lines = append(lines, string(runes[:n]))
		runes = runes[n:]
	}
	return lines
}

const (
	thinkOpen  = "<think>"
	thinkClose = "</think>"
)

var (
	chatSecretRE   = regexp.MustCompile(`sk-pnp-[A-Za-z0-9_-]+`)
	chatUserInfoRE = regexp.MustCompile(`://[^/\s:@]+:[^/\s@]+@`)
)

func chatScrubSecrets(s string) string {
	s = chatSecretRE.ReplaceAllString(s, "sk-pnp-redacted")
	return chatUserInfoRE.ReplaceAllString(s, "://")
}

// splitThink pulls explicit <think> blocks, and a leading implicit reasoning
// prefix closed by </think>, out of model content. When final is false, a
// trailing incomplete tag is withheld so it is not shown mid-stream.
func splitThink(raw string, final bool) (content, reasoning string) {
	var visible, thought strings.Builder
	s := raw
	implicit := true
	for len(s) > 0 {
		open := strings.Index(s, thinkOpen)
		close := strings.Index(s, thinkClose)
		switch {
		case open >= 0 && (close < 0 || open < close):
			implicit = false
			visible.WriteString(s[:open])
			s = s[open+len(thinkOpen):]
			end := strings.Index(s, thinkClose)
			if end < 0 {
				rest := s
				if !final {
					rest = chatTrimPartialTag(s, thinkClose)
				}
				thought.WriteString(rest)
				s = ""
				continue
			}
			thought.WriteString(s[:end])
			s = trimOneNewline(s[end+len(thinkClose):])
		case close >= 0 && implicit:
			thought.WriteString(s[:close])
			s = trimOneNewline(s[close+len(thinkClose):])
			implicit = false
		case close >= 0:
			visible.WriteString(s[:close+len(thinkClose)])
			s = s[close+len(thinkClose):]
		default:
			rest := s
			if !final {
				rest = chatTrimPartialTag(s, thinkOpen)
				rest = chatTrimPartialTag(rest, thinkClose)
			}
			visible.WriteString(rest)
			s = ""
		}
	}
	return visible.String(), strings.Trim(thought.String(), "\n")
}

func trimOneNewline(s string) string {
	if strings.HasPrefix(s, "\r\n") {
		return s[2:]
	}
	if strings.HasPrefix(s, "\n") {
		return s[1:]
	}
	return s
}

func chatTrimPartialTag(s, tag string) string {
	n := chatPartialSuffix(s, tag)
	if n == 0 {
		return s
	}
	return s[:len(s)-n]
}

func chatPartialSuffix(s, tag string) int {
	maxLen := len(tag) - 1
	if maxLen > len(s) {
		maxLen = len(s)
	}
	for n := maxLen; n > 0; n-- {
		if strings.HasPrefix(tag, s[len(s)-n:]) {
			return n
		}
	}
	return 0
}
