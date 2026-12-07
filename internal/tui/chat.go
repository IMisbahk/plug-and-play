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
// <think>/reasoning_content output that is kept out of the model context.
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
	Temperature   float64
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
	cfg           ChatConfig
	streamer      ChatStreamer
	theme         Theme
	now           func() time.Time
	clipboard     func(string) error
	baseCtx       context.Context
	messages      []ChatMessage
	input         []rune
	width         int
	height        int
	streaming     bool
	reasoningOpen bool
	stats         ChatStats
	status        string
	lastErr       error
	requestAt     time.Time
	firstToken    bool
	stream        <-chan ChatDelta
	cancel        context.CancelFunc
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
	m := NewChatModel(cfg)
	m.SetContext(ctx)
	_, err := tea.NewProgram(m).Run()
	if err != nil {
		return fmt.Errorf("chat: run: %w", err)
	}
	return nil
}

// Init implements tea.Model.
func (m *ChatModel) Init() tea.Cmd { return nil }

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
			m.lastErr = msg.err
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
			m.lastErr = msg.Err
			m.streaming = false
			if m.cancel != nil {
				m.cancel()
				m.cancel = nil
			}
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
			if m.cancel != nil {
				m.cancel()
				m.cancel = nil
			}
			m.streaming = false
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
		m.input = nil
		if strings.HasPrefix(line, "/") {
			return m, m.handleSlash(line)
		}
		if m.streaming {
			m.status = "wait for the current response or press esc"
			return m, nil
		}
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
	m.messages = nil
	m.input = nil
	m.stats = ChatStats{}
	m.lastErr = nil
	m.status = ""
	m.streaming = false
	if m.cancel != nil {
		m.cancel()
		m.cancel = nil
	}
	m.stream = nil
}

func (m *ChatModel) send(prompt string) tea.Cmd {
	m.messages = append(m.messages, ChatMessage{Role: ChatRoleUser, Content: prompt})
	m.messages = append(m.messages, ChatMessage{Role: ChatRoleAssistant})
	m.streaming = true
	m.reasoningOpen = false
	m.stats = ChatStats{}
	m.lastErr = nil
	m.status = ""
	m.requestAt = m.now()
	m.firstToken = true
	req := m.buildRequest()
	return m.startStream(req)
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
	if d.Content != "" || d.Reasoning != "" {
		if m.firstToken {
			m.stats.TTFT = m.now().Sub(m.requestAt)
			m.firstToken = false
		}
		if len(m.messages) > 0 {
			reply := &m.messages[len(m.messages)-1]
			reply.Content += d.Content
			reply.Reasoning += d.Reasoning
		}
	}
	if d.Usage != nil {
		m.stats.PromptTokens = d.Usage.PromptTokens
		m.stats.CompletionTokens = d.Usage.CompletionTokens
		m.stats.CachedTokens = d.Usage.CachedTokens
	}
}

func (m *ChatModel) finishStream() {
	m.streaming = false
	m.stream = nil
	m.cancel = nil
	m.stats.Elapsed = m.now().Sub(m.requestAt)
	completion := m.stats.CompletionTokens
	if completion == 0 && len(m.messages) > 0 {
		completion = chatEstimateTokens(m.messages[len(m.messages)-1].Content)
		m.stats.CompletionTokens = completion
	}
	if secs := m.stats.Elapsed.Seconds(); secs > 0 {
		m.stats.TokPerSec = float64(completion) / secs
	}
	total := m.stats.PromptTokens + completion
	if m.cfg.ContextWindow > 0 {
		m.stats.CtxPercent = 100 * float64(total) / float64(m.cfg.ContextWindow)
	}
	if m.stats.PromptTokens > 0 {
		m.stats.CachePercent = 100 * float64(m.stats.CachedTokens) / float64(m.stats.PromptTokens)
	}
}

func (m *ChatModel) handleSlash(line string) tea.Cmd {
	fields := strings.Fields(line)
	cmd := fields[0]
	switch cmd {
	case "/clear":
		m.clearConversation()
		m.status = "conversation cleared"
	case "/model":
		if len(fields) < 2 {
			m.status = "usage: /model <name>"
			break
		}
		m.cfg.Model = fields[1]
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
			m.status = "copy: " + err.Error()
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

	content := lipgloss.JoinVertical(lipgloss.Left, header, transcript, input, footer, status)
	v := tea.NewView(content)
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
	Content          string `json:"content"`
	ReasoningContent string `json:"reasoning_content"`
	Reasoning        string `json:"reasoning"`
	Text             string `json:"text"`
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
	Error   *struct {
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
		return nil, fmt.Errorf("chat: request failed: %w", err)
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
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, ":") || strings.HasPrefix(line, "event:") {
			continue
		}
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" {
			continue
		}
		if data == "[DONE]" {
			return
		}
		var chunk chatWireChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue // tolerate keep-alives and provider-specific frames
		}
		if chunk.Error != nil {
			select {
			case out <- ChatDelta{Err: errors.New("chat: upstream returned an error frame")}:
			case <-ctx.Done():
			}
			return
		}
		delta := ChatDelta{}
		if len(chunk.Choices) > 0 {
			choice := chunk.Choices[0]
			delta.Content = firstNonEmpty(choice.Delta.Content, choice.Delta.Text, choice.Message.Content)
			delta.Reasoning = firstNonEmpty(choice.Delta.ReasoningContent, choice.Delta.Reasoning, choice.Message.ReasoningContent)
		} else {
			delta.Content = firstNonEmpty(chunk.Delta.Content, chunk.Delta.Text)
			delta.Reasoning = firstNonEmpty(chunk.Delta.ReasoningContent, chunk.Delta.Reasoning)
		}
		if chunk.Usage != nil {
			delta.Usage = chatUsageFromWire(chunk.Usage)
		}
		if delta.Content == "" && delta.Reasoning == "" && delta.Usage == nil {
			continue
		}
		select {
		case out <- delta:
		case <-ctx.Done():
			return
		}
	}
	if err := scanner.Err(); err != nil && ctx.Err() == nil {
		select {
		case out <- ChatDelta{Err: fmt.Errorf("chat: read stream: %w", err)}:
		case <-ctx.Done():
		}
	}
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
			for _, l := range chatWrap(raw, width-2) {
				out = append(out, th.Muted.Render("  "+l))
			}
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
			for i, l := range chatWrap(trimmed[2:], width-2) {
				prefix := "  "
				if i == 0 {
					prefix = "• "
				}
				out = append(out, prefix+renderChatInline(l, th, bold))
			}
		case strings.HasPrefix(trimmed, ">"):
			for _, l := range chatWrap(strings.TrimSpace(strings.TrimPrefix(trimmed, ">")), width-2) {
				out = append(out, th.Muted.Render("│ "+l))
			}
		default:
			for _, l := range chatWrap(trimmed, width) {
				out = append(out, renderChatInline(l, th, bold))
			}
		}
	}
	return out
}

func renderChatInline(s string, th Theme, bold lipgloss.Style) string {
	var b strings.Builder
	inBold, inCode := false, false
	for i := 0; i < len(s); {
		if !inCode && strings.HasPrefix(s[i:], "**") {
			inBold = !inBold
			i += 2
			continue
		}
		if strings.HasPrefix(s[i:], "`") {
			inCode = !inCode
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		i += size
		chunk := string(r)
		switch {
		case inCode:
			b.WriteString(th.Accent.Render(chunk))
		case inBold:
			b.WriteString(bold.Render(chunk))
		default:
			b.WriteString(chunk)
		}
	}
	return b.String()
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
