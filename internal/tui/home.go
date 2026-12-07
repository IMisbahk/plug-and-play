package tui

import (
	"fmt"
	"regexp"
	"strings"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
)

// PaletteCommand describes one entry in the bare `pnp` Command Palette. IDs
// deliberately mirror the Cobra command paths so the CLI can dispatch a
// selection without importing the Cobra tree here.
type PaletteCommand struct {
	ID          string
	Title       string
	Description string
	Category    string
	Badge       string
	Shortcut    string
}

// DefaultPaletteCommands is the curated palette shown by a bare `pnp`.
func DefaultPaletteCommands() []PaletteCommand {
	return []PaletteCommand{
		{ID: "init", Title: "Initialize node", Description: "Probe hardware, solve flags, and deploy the stack", Category: "Deploy", Shortcut: "pnp init"},
		{ID: "top", Title: "Open live cockpit", Description: "Requests, percentiles, keys, hardware, and logs", Category: "Observe", Shortcut: "pnp top"},
		{ID: "doctor", Title: "Run diagnostics", Description: "GPU, RAM, disk, ports, DNS, TLS, Docker, auth", Category: "Observe", Shortcut: "pnp doctor"},
		{ID: "bench", Title: "Benchmark inference", Description: "TTFT, tok/s, and HDR p50/p95/p99", Category: "Observe", Shortcut: "pnp bench"},
		{ID: "tune", Title: "Tune MoE and MTP", Description: "Bounded parameter sweep with preset apply", Category: "Observe", Shortcut: "pnp tune"},
		{ID: "stats", Title: "Inspect usage", Description: "Windowed telemetry and tenant ledger", Category: "Observe", Shortcut: "pnp stats"},
		{ID: "chat", Title: "Chat in the terminal", Description: "Streaming chat with collapsible reasoning", Category: "Interact", Shortcut: "pnp chat"},
		{ID: "model list", Title: "Browse models", Description: "Split-pane catalog browser and Solver X-Ray", Category: "Models", Shortcut: "pnp model list"},
		{ID: "model add", Title: "Add a Hugging Face model", Description: "Resolve arbitrary GGUF repositories", Category: "Models", Shortcut: "pnp model add --hf"},
		{ID: "model download", Title: "Download weights", Description: "Resumable multi-shard GGUF transfer", Category: "Models", Shortcut: "pnp model download"},
		{ID: "key create", Title: "Mint an API key", Description: "Scoped keys with RPM/TPM limits", Category: "Access", Shortcut: "pnp key create"},
		{ID: "connect", Title: "Connect a client", Description: "Claude Code, Codex, Cursor, Cline, curl", Category: "Access", Shortcut: "pnp connect"},
		{ID: "update", Title: "Update pnp", Description: "Fetch the latest signed release", Category: "Maintain", Shortcut: "pnp update"},
		{ID: "version", Title: "Show version", Description: "Build metadata and catalog revision", Category: "Maintain", Shortcut: "pnp version"},
	}
}

// HomeOptions configures the Command Palette.
type HomeOptions struct {
	Theme    Theme
	Commands []PaletteCommand
	Width    int
	Height   int
	Title    string
}

// HomeModel is the bubbletea v2 model for the bare `pnp` Command Palette.
type HomeModel struct {
	theme     Theme
	title     string
	all       []PaletteCommand
	visible   []PaletteCommand
	filter    textinput.Model
	cursor    int
	width     int
	height    int
	selected  int
	quitting  bool
	committed bool
}

// NewHomeModel builds a Command Palette. Filtering, navigation, and selection
// are synchronous so the model is fully deterministic under test.
func NewHomeModel(opts HomeOptions) HomeModel {
	theme := coreTheme(opts.Theme)
	commands := opts.Commands
	if commands == nil {
		commands = DefaultPaletteCommands()
	}
	width, height := opts.Width, opts.Height
	if width <= 0 {
		width = 78
	}
	if height <= 0 {
		height = 22
	}
	title := opts.Title
	if title == "" {
		title = "Plug-and-Play"
	}

	input := textinput.New()
	input.Placeholder = "Filter commands…"
	input.CharLimit = 96
	input.SetWidth(coreMaxInt(24, width-8))
	_ = input.Focus()

	m := HomeModel{
		theme:    theme,
		title:    title,
		all:      append([]PaletteCommand(nil), commands...),
		filter:   input,
		width:    width,
		height:   height,
		selected: -1,
	}
	m.refilter()
	return m
}

// Init focuses the filter input.
func (m HomeModel) Init() tea.Cmd { return m.filter.Focus() }

// Update implements tea.Model.
func (m HomeModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = coreMaxInt(40, msg.Width)
		m.height = coreMaxInt(8, msg.Height)
		m.filter.SetWidth(coreMaxInt(20, m.width-8))
		return m, nil

	case tea.KeyPressMsg:
		switch msg.String() {
		case "ctrl+c", "esc":
			m.quitting = true
			return m, tea.Quit
		case "enter":
			if len(m.visible) > 0 {
				m.selected = m.indexInAll(m.visible[m.cursor])
				m.committed = true
				return m, tea.Quit
			}
			return m, nil
		case "up", "ctrl+p":
			m.move(-1)
			return m, nil
		case "down", "ctrl+n":
			m.move(1)
			return m, nil
		case "home":
			m.cursor = 0
			return m, nil
		case "end":
			if len(m.visible) > 0 {
				m.cursor = len(m.visible) - 1
			}
			return m, nil
		}
	}

	previous := m.filter.Value()
	var cmd tea.Cmd
	m.filter, cmd = m.filter.Update(msg)
	m.refilter()
	if m.filter.Value() != previous {
		m.cursor = 0
	}
	return m, cmd
}

// View implements tea.Model.
func (m HomeModel) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "pnp · Command Palette"
	return v
}

// Selected returns the committed command, if the user pressed enter.
func (m HomeModel) Selected() (PaletteCommand, bool) {
	if m.selected < 0 || m.selected >= len(m.all) {
		return PaletteCommand{}, false
	}
	return m.all[m.selected], true
}

// Quitting reports whether the palette requested an exit.
func (m HomeModel) Quitting() bool { return m.quitting || m.committed }

// Cursor returns the visible cursor index (for tests and integrations).
func (m HomeModel) Cursor() int { return m.cursor }

// VisibleCommands returns the currently filtered command slice.
func (m HomeModel) VisibleCommands() []PaletteCommand {
	return append([]PaletteCommand(nil), m.visible...)
}

// SetFilter programmatically updates the query. Useful for scripted entry.
func (m *HomeModel) SetFilter(query string) {
	m.filter.SetValue(query)
	m.refilter()
	m.cursor = 0
}

func (m *HomeModel) move(delta int) {
	if len(m.visible) == 0 {
		m.cursor = 0
		return
	}
	m.cursor = (m.cursor + delta + len(m.visible)) % len(m.visible)
}

func (m *HomeModel) refilter() {
	query := strings.TrimSpace(m.filter.Value())
	tokens := strings.Fields(strings.ToLower(query))
	m.visible = m.visible[:0]
	for _, cmd := range m.all {
		haystack := strings.ToLower(strings.Join([]string{cmd.ID, cmd.Title, cmd.Description, cmd.Category, cmd.Badge}, " "))
		if paletteMatches(haystack, tokens) {
			m.visible = append(m.visible, cmd)
		}
	}
	if len(m.visible) == 0 {
		m.cursor = 0
		return
	}
	if m.cursor >= len(m.visible) {
		m.cursor = len(m.visible) - 1
	}
	if m.cursor < 0 {
		m.cursor = 0
	}
}

func paletteMatches(haystack string, tokens []string) bool {
	for _, token := range tokens {
		if !strings.Contains(haystack, token) {
			return false
		}
	}
	return true
}

func (m HomeModel) indexInAll(target PaletteCommand) int {
	for i, cmd := range m.all {
		if cmd.ID == target.ID {
			return i
		}
	}
	return -1
}

func (m HomeModel) render() string {
	header := []string{
		m.theme.Title.Render("pnp · " + m.title),
		m.theme.Muted.Render("Command Palette — type to filter, ↑/↓ to move, enter to run"),
		"",
		m.theme.Muted.Render("❯ ") + m.filter.View(),
		"",
	}
	footer := m.theme.Muted.Render("↑/↓ move · enter run · esc quit") +
		"  " + m.theme.Muted.Render(fmt.Sprintf("%d/%d commands", len(m.visible), len(m.all)))

	list, focus := m.commandLines()
	// Border and padding consume four rows; header and footer stay pinned.
	budget := m.height - 4 - len(header) - 2
	if budget < 3 {
		budget = 3
	}
	list = m.windowLines(list, focus, budget)

	lines := make([]string, 0, len(header)+len(list)+2)
	lines = append(lines, header...)
	lines = append(lines, list...)
	lines = append(lines, "", footer)
	return m.theme.Border.Width(m.width).Padding(1, 2).Render(strings.Join(lines, "\n"))
}

func (m HomeModel) commandLines() (lines []string, focus int) {
	if len(m.visible) == 0 {
		return []string{m.theme.Warning.Render("  no commands match \"" + m.filter.Value() + "\"")}, 0
	}
	lastCategory := ""
	for i, cmd := range m.visible {
		if cmd.Category != lastCategory {
			if lastCategory != "" {
				lines = append(lines, "")
			}
			lines = append(lines, m.theme.Muted.Render(strings.ToUpper(cmd.Category)))
			lastCategory = cmd.Category
		}
		if i == m.cursor {
			focus = len(lines)
		}
		lines = append(lines, strings.Split(m.renderRow(i, cmd), "\n")...)
	}
	return lines, focus
}

func (m HomeModel) windowLines(lines []string, focus, budget int) []string {
	if len(lines) == 0 || len(lines) <= budget {
		return lines
	}
	if budget < 1 {
		budget = 1
	}
	start := focus - budget/3
	if start < 0 {
		start = 0
	}
	if start+budget > len(lines) {
		start = len(lines) - budget
	}
	if focus < start {
		start = focus
	}
	if focus >= start+budget {
		start = focus - budget + 1
	}
	if start < 0 {
		start = 0
	}
	end := start + budget
	if end > len(lines) {
		end = len(lines)
	}
	window := append([]string(nil), lines[start:end]...)
	if start > 0 && start != focus && len(window) > 0 {
		window[0] = m.theme.Muted.Render(fmt.Sprintf("↑ %d more", start))
	}
	if end < len(lines) && end-1 != focus && len(window) > 1 {
		window[len(window)-1] = m.theme.Muted.Render(fmt.Sprintf("↓ %d more", len(lines)-end))
	}
	return window
}

func (m HomeModel) renderRow(i int, cmd PaletteCommand) string {
	marker := "  "
	titleStyle := m.theme.Title
	if i == m.cursor {
		marker = m.theme.Accent.Render("▸ ")
		titleStyle = m.theme.Accent.Bold(true)
	}
	badge := ""
	if cmd.Badge != "" {
		badge = " " + m.theme.Warning.Render(cmd.Badge)
	}
	title := titleStyle.Render(cmd.Title)
	if cmd.Shortcut != "" {
		title += "  " + m.theme.Muted.Render(cmd.Shortcut)
	}
	return marker + title + badge + "\n   " + m.theme.Muted.Render(cmd.Description)
}

func coreTheme(theme Theme) Theme {
	if theme.Title.Value() == "" && theme.Muted.Value() == "" && theme.Accent.Value() == "" {
		return NewTheme(true)
	}
	return theme
}

// secret patterns are specific enough that ordinary hostnames and model ids
// stay readable. Matched secrets are replaced before any view is drawn.
var (
	coreSecretToken  = regexp.MustCompile(`(?i)\b(?:sk-pnp-[a-z0-9_-]{4,}|hf_[a-z0-9]{8,}|sk-[a-z0-9]{16,})\b`)
	coreSecretBearer = regexp.MustCompile(`(?i)\bbearer\s+[a-z0-9._~+/-]{8,}`)
)

func coreRedactSecrets(s string) string {
	if s == "" {
		return s
	}
	s = coreSecretToken.ReplaceAllString(s, "[redacted]")
	return coreSecretBearer.ReplaceAllString(s, "Bearer [redacted]")
}

func coreMaxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func coreMinInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func coreClampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
