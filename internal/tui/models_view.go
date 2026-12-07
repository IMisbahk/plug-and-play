package tui

import (
	"fmt"
	"strings"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
)

// ModelInfo is the TUI-local view of a catalog entry. It intentionally avoids a
// direct dependency on internal/catalog so both packages can evolve in
// parallel; the CLI adapts catalog.Model into this shape.
type ModelInfo struct {
	ID            string
	Name          string
	Repo          string
	Role          string
	Quant         string
	ParamsB       float64
	ContextTokens int
	MinVRAMGB     float64
	Description   string
	Tags          []string
}

// MemoryBreakdown is the Solver X-Ray memory accounting for one fit.
type MemoryBreakdown struct {
	WeightsGB   float64
	KVCacheGB   float64
	HostNGRAMGB float64
	EmbedderGB  float64
	OverheadGB  float64
}

// TotalGB returns the summed memory estimate.
func (m MemoryBreakdown) TotalGB() float64 {
	return m.WeightsGB + m.KVCacheGB + m.HostNGRAMGB + m.EmbedderGB + m.OverheadGB
}

// ModelFit is the solver verdict shown in the right-hand X-Ray pane.
type ModelFit struct {
	Fit          bool
	Fast         bool
	Offload      bool
	TooBig       bool
	MTP          bool
	VRAMGB       float64
	TokensPerSec float64
	Memory       MemoryBreakdown
	Flags        []string
	Reason       string
}

// ModelSolver is the only integration point into the concurrent solver
// package. Implementations should be pure and fast; the view calls Solve on
// selection changes so rendering stays deterministic.
type ModelSolver interface {
	Solve(ModelInfo) (ModelFit, error)
}

// ModelSolverFunc adapts a function to ModelSolver.
type ModelSolverFunc func(ModelInfo) (ModelFit, error)

// Solve implements ModelSolver.
func (f ModelSolverFunc) Solve(info ModelInfo) (ModelFit, error) { return f(info) }

// ModelsViewOptions configures the split-pane model browser.
type ModelsViewOptions struct {
	Theme  Theme
	Models []ModelInfo
	Solver ModelSolver
	Width  int
	Height int
}

// ModelsViewModel is the split-pane catalog browser and Solver X-Ray.
type ModelsViewModel struct {
	theme    Theme
	all      []ModelInfo
	filtered []ModelInfo
	solver   ModelSolver
	width    int
	height   int
	cursor   int
	fit      ModelFit
	solveErr error
	showFlag bool

	filtering bool
	filter    textinput.Model
	quitting  bool
}

// NewModelsViewModel builds the model browser.
func NewModelsViewModel(opts ModelsViewOptions) ModelsViewModel {
	theme := coreTheme(opts.Theme)
	width, height := opts.Width, opts.Height
	if width <= 0 {
		width = 112
	}
	if height <= 0 {
		height = 30
	}
	input := textinput.New()
	input.Placeholder = "name, repo, tag…"
	input.CharLimit = 96
	input.SetWidth(24)

	m := ModelsViewModel{
		theme:    theme,
		all:      append([]ModelInfo(nil), opts.Models...),
		solver:   opts.Solver,
		width:    width,
		height:   height,
		filter:   input,
		filtered: append([]ModelInfo(nil), opts.Models...),
	}
	m.refilter()
	m.solve()
	return m
}

// Init implements tea.Model.
func (m ModelsViewModel) Init() tea.Cmd { return nil }

// Update implements tea.Model.
func (m ModelsViewModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = coreMaxInt(60, msg.Width)
		m.height = coreMaxInt(12, msg.Height)
		return m, nil

	case tea.KeyPressMsg:
		if m.filtering {
			switch msg.String() {
			case "esc":
				m.filtering = false
				m.filter.SetValue("")
				m.refilter()
				m.cursor = 0
				m.solve()
				return m, nil
			case "enter":
				m.filtering = false
				return m, nil
			}
			var cmd tea.Cmd
			m.filter, cmd = m.filter.Update(msg)
			m.refilter()
			m.cursor = 0
			m.solve()
			return m, cmd
		}

		switch msg.String() {
		case "ctrl+c", "esc", "q":
			m.quitting = true
			return m, tea.Quit
		case "up", "k":
			m.move(-1)
			return m, nil
		case "down", "j":
			m.move(1)
			return m, nil
		case "pgup":
			m.move(-pageModelStep(m.height))
			return m, nil
		case "pgdown":
			m.move(pageModelStep(m.height))
			return m, nil
		case "home", "g":
			m.cursor = 0
			m.solve()
			return m, nil
		case "end", "G":
			if len(m.filtered) > 0 {
				m.cursor = len(m.filtered) - 1
			}
			m.solve()
			return m, nil
		case "/":
			m.filtering = true
			_ = m.filter.Focus()
			return m, textinput.Blink
		case "f":
			m.showFlag = !m.showFlag
			return m, nil
		case "r":
			m.solve()
			return m, nil
		}
	}
	return m, nil
}

// View implements tea.Model.
func (m ModelsViewModel) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "pnp · Models"
	return v
}

// Selected returns the highlighted model.
func (m ModelsViewModel) Selected() (ModelInfo, bool) {
	if m.cursor < 0 || m.cursor >= len(m.filtered) {
		return ModelInfo{}, false
	}
	return m.filtered[m.cursor], true
}

// Fit returns the most recent Solver X-Ray result.
func (m ModelsViewModel) Fit() (ModelFit, error) { return m.fit, m.solveErr }

// Quitting reports whether the browser asked to exit.
func (m ModelsViewModel) Quitting() bool { return m.quitting }

// Filtering reports whether filter input has focus.
func (m ModelsViewModel) Filtering() bool { return m.filtering }

// SetFilter applies a filter programmatically.
func (m *ModelsViewModel) SetFilter(query string) {
	m.filter.SetValue(query)
	m.refilter()
	m.cursor = 0
	m.solve()
}

func (m *ModelsViewModel) move(delta int) {
	if len(m.filtered) == 0 {
		m.cursor = 0
		return
	}
	m.cursor = coreClampInt(m.cursor+delta, 0, len(m.filtered)-1)
	m.solve()
}

func (m *ModelsViewModel) solve() {
	if len(m.filtered) == 0 {
		m.fit = ModelFit{}
		m.solveErr = nil
		return
	}
	info := m.filtered[m.cursor]
	if m.solver == nil {
		m.fit = ModelFit{}
		m.solveErr = fmt.Errorf("no solver attached")
		return
	}
	fit, err := m.solver.Solve(info)
	m.fit = fit
	m.solveErr = err
}

func (m *ModelsViewModel) refilter() {
	tokens := strings.Fields(strings.ToLower(m.filter.Value()))
	m.filtered = m.filtered[:0]
	for _, info := range m.all {
		haystack := strings.ToLower(strings.Join([]string{
			info.ID, info.Name, info.Repo, info.Role, info.Quant, strings.Join(info.Tags, " "),
		}, " "))
		if paletteMatches(haystack, tokens) {
			m.filtered = append(m.filtered, info)
		}
	}
	if len(m.filtered) == 0 {
		m.cursor = 0
	} else if m.cursor >= len(m.filtered) {
		m.cursor = len(m.filtered) - 1
	}
}

func pageModelStep(height int) int { return coreMaxInt(3, height/3) }

func (m ModelsViewModel) render() string {
	leftWidth := coreClampInt(m.width/3, 28, 40)
	rightWidth := coreMaxInt(30, m.width-leftWidth-4)
	left := m.renderList(leftWidth)
	right := m.renderXRay(rightWidth)
	body := lipgloss.JoinHorizontal(lipgloss.Top, left, "  ", right)
	return m.theme.Border.Width(m.width).Padding(1, 2).Render(body)
}

func (m ModelsViewModel) renderList(width int) string {
	lines := []string{
		m.theme.Title.Render("MODELS"),
		m.theme.Muted.Render(fmt.Sprintf("%d/%d · / filter · enter x-ray", len(m.filtered), len(m.all))),
	}
	if m.filtering {
		lines = append(lines, m.theme.Accent.Render("❯ ")+m.filter.View())
	} else {
		lines = append(lines, m.theme.Muted.Render("❯ / to filter"))
	}
	lines = append(lines, "")

	if len(m.filtered) == 0 {
		lines = append(lines, m.theme.Warning.Render("no models match"))
		return lipgloss.NewStyle().Width(width).Render(strings.Join(lines, "\n"))
	}

	maxRows := coreMaxInt(4, m.height-8)
	start, end := modelWindow(m.cursor, len(m.filtered), maxRows)
	if start > 0 {
		lines = append(lines, m.theme.Muted.Render(fmt.Sprintf("  ↑ %d more", start)))
	}
	for i := start; i < end; i++ {
		info := m.filtered[i]
		marker := "  "
		nameStyle := m.theme.Title
		if i == m.cursor {
			marker = m.theme.Accent.Render("▸ ")
			nameStyle = m.theme.Accent.Bold(true)
		}
		role := info.Role
		if role == "" {
			role = "chat"
		}
		meta := info.Quant
		if meta == "" {
			meta = "unspecified"
		} else if quantBelowFloor(meta) {
			meta += " · below floor"
		}
		name := modelTruncate(info.Name, width-4)
		lines = append(lines,
			marker+nameStyle.Render(name),
			"   "+m.theme.Muted.Render(fmt.Sprintf("%s · %s · %.1fB", role, meta, info.ParamsB)),
		)
	}
	if end < len(m.filtered) {
		lines = append(lines, m.theme.Muted.Render(fmt.Sprintf("  ↓ %d more", len(m.filtered)-end)))
	}
	return lipgloss.NewStyle().Width(width).Render(strings.Join(lines, "\n"))
}

func (m ModelsViewModel) renderXRay(width int) string {
	info, ok := m.Selected()
	if !ok {
		return lipgloss.NewStyle().Width(width).Render(
			m.theme.Muted.Render("Select a model to inspect its memory X-Ray."))
	}
	fit := m.fit
	belowFloor := quantBelowFloor(info.Quant)
	if belowFloor {
		fit.Fast = false
		fit.Offload = false
		fit.MTP = false
		if fit.Reason == "" {
			fit.Reason = "quantization is below the IQ4_XS intelligence floor"
		}
	}
	role := info.Role
	if role == "" {
		role = "chat"
	}
	quant := info.Quant
	if quant == "" {
		quant = "unspecified"
	}
	lines := []string{
		m.theme.Title.Render(info.Name),
		m.theme.Muted.Render(info.Repo),
		m.theme.Muted.Render(fmt.Sprintf("%s · %s · %dK context", role, quant, info.ContextTokens/1000)),
		"",
		modelWrap(coreRedactSecrets(info.Description), width),
		"",
	}

	badges := modelFitBadges(fit, belowFloor, m.theme)
	if badges != "" {
		lines = append(lines, badges, "")
	}
	if m.solveErr != nil {
		lines = append(lines, m.theme.Error.Render("solver: "+coreRedactSecrets(m.solveErr.Error())))
	}
	if fit.Reason != "" {
		lines = append(lines, m.theme.Muted.Render(coreRedactSecrets(fit.Reason)), "")
	}

	lines = append(lines, m.theme.Title.Render("SOLVER X-RAY"))
	mem := fit.Memory
	rows := [][2]string{
		{"weights", modelsGB(mem.WeightsGB)},
		{"KV cache (q8_0)", modelsGB(mem.KVCacheGB)},
		{"N-gram table", modelsGB(mem.HostNGRAMGB)},
		{"co-resident embedder", modelsGB(mem.EmbedderGB)},
		{"runtime overhead", modelsGB(mem.OverheadGB)},
	}
	for _, row := range rows {
		lines = append(lines, "  "+m.theme.Muted.Render(fmt.Sprintf("%-22s", row[0]))+row[1])
	}
	lines = append(lines,
		"  "+m.theme.Muted.Render(fmt.Sprintf("%-22s", "total"))+
			m.theme.Accent.Render(modelsGB(mem.TotalGB())),
		"  "+m.theme.Muted.Render(fmt.Sprintf("%-22s", "VRAM budget"))+
			modelsGB(fit.VRAMGB),
	)
	if fit.TokensPerSec > 0 {
		lines = append(lines, "", m.theme.Success.Render(fmt.Sprintf("estimated %.1f tok/s", fit.TokensPerSec)))
	}
	if fit.TooBig {
		lines = append(lines, m.theme.Error.Render("does not fit this host"))
	}
	if info.MinVRAMGB > 0 && mem.TotalGB() > 0 && mem.TotalGB() < info.MinVRAMGB {
		lines = append(lines, m.theme.Warning.Render(fmt.Sprintf("below catalog floor (%.1f GB)", info.MinVRAMGB)))
	}
	if m.showFlag {
		lines = append(lines, "", m.theme.Title.Render("FLAGS"))
		flags := sanitizeDisplayedFlags(fit.Flags)
		if len(flags) == 0 {
			lines = append(lines, m.theme.Muted.Render("  no flags resolved"))
		}
		for _, flag := range flags {
			lines = append(lines, m.theme.Muted.Render("  "+flag))
		}
	} else {
		lines = append(lines, "", m.theme.Muted.Render("f toggle flags · r re-solve · j/k browse"))
	}
	return lipgloss.NewStyle().Width(width).Render(strings.Join(lines, "\n"))
}

func modelFitBadges(fit ModelFit, belowFloor bool, theme Theme) string {
	badges := make([]string, 0, 4)
	if belowFloor {
		badges = append(badges, theme.Error.Render("below IQ4_XS"))
	}
	switch {
	case fit.TooBig:
		badges = append(badges, theme.Error.Render(BadgeTooBig))
	case !belowFloor && fit.Fast:
		badges = append(badges, theme.Success.Render(BadgeFast))
	case !belowFloor && fit.Offload:
		badges = append(badges, theme.Warning.Render(BadgeOffload))
	}
	if fit.MTP && !belowFloor {
		badges = append(badges, theme.Accent.Render(BadgeMTP))
	}
	return strings.Join(badges, " ")
}

// quantFloorRank is the quality rank of IQ4_XS. Ranks mirror the catalog
// floor so the X-Ray can reject weaker quants without importing catalog.
const quantFloorRank = 400

var quantFloorRanks = map[string]int{
	"IQ1_S": 80, "IQ1_M": 82,
	"IQ2_XXS": 90, "IQ2_XS": 92, "IQ2_S": 95, "IQ2_M": 97,
	"Q2_K": 100, "Q2_K_S": 101,
	"IQ3_XS": 107, "IQ3_XXS": 108, "Q3_K_S": 110, "Q3_K_M": 112,
	"IQ3_S": 113, "IQ3_M": 113, "Q3_K_L": 114,
	"Q4_0": 380, "Q4_0_4_4": 381, "Q4_0_4_8": 382, "Q4_0_8_8": 382,
	"Q4_1": 385, "Q4_K_S": 390, "Q4_K": 395,
	"IQ4_XS": 400, "IQ4_NL": 410, "Q4_K_M": 440,
	"Q5_0": 460, "Q5_1": 465, "Q5_K_S": 480, "Q5_K_M": 500,
	"Q6_K": 550, "Q8_0": 700, "F16": 800, "BF16": 800, "F32": 900,
}

var quantFloorNames = func() []string {
	names := make([]string, 0, len(quantFloorRanks))
	for name := range quantFloorRanks {
		names = append(names, name)
	}
	sortQuantNames(names)
	return names
}()

func sortQuantNames(names []string) {
	for i := 1; i < len(names); i++ {
		item := names[i]
		j := i
		for j > 0 && quantNameLess(item, names[j-1]) {
			names[j] = names[j-1]
			j--
		}
		names[j] = item
	}
}

func quantNameLess(a, b string) bool {
	if len(a) != len(b) {
		return len(a) > len(b)
	}
	return a < b
}

func quantBelowFloor(s string) bool {
	rank, ok := bestQuantRank(s)
	return ok && rank < quantFloorRank
}

func bestQuantRank(s string) (int, bool) {
	upper := strings.ToUpper(s)
	best, found := -1, false
	for _, name := range quantFloorNames {
		for from := 0; from <= len(upper)-len(name); {
			idx := strings.Index(upper[from:], name)
			if idx < 0 {
				break
			}
			pos := from + idx
			if quantTokenBoundary(upper, pos, len(name)) {
				if rank := quantFloorRanks[name]; rank > best {
					best, found = rank, true
				}
			}
			from = pos + 1
		}
	}
	return best, found
}

func quantTokenBoundary(s string, pos, n int) bool {
	if pos > 0 && isQuantAlphaNum(s[pos-1]) {
		return false
	}
	end := pos + n
	if end < len(s) && isQuantAlphaNum(s[end]) {
		return false
	}
	return true
}

func isQuantAlphaNum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func sanitizeDisplayedFlags(flags []string) []string {
	if len(flags) == 0 {
		return nil
	}
	out := make([]string, 0, len(flags))
	for _, flag := range flags {
		cleaned := redactFlagSecrets(stripRemovedLlamaFlags(flag))
		cleaned = strings.TrimSpace(coreRedactSecrets(cleaned))
		if cleaned == "" {
			continue
		}
		out = append(out, cleaned)
	}
	return out
}

func stripRemovedLlamaFlags(flag string) string {
	parts := strings.Fields(flag)
	kept := make([]string, 0, len(parts))
	for _, part := range parts {
		switch strings.ToLower(part) {
		case "--no-mmap", "--mlock", "--defrag-thold":
			continue
		default:
			kept = append(kept, part)
		}
	}
	return strings.Join(kept, " ")
}

func redactFlagSecrets(flag string) string {
	parts := strings.Fields(flag)
	for i := 0; i < len(parts); i++ {
		lower := strings.ToLower(parts[i])
		switch {
		case lower == "--api-key" || lower == "--hf-token" || lower == "--token":
			if i+1 < len(parts) && !strings.HasPrefix(parts[i+1], "-") {
				parts[i+1] = "[redacted]"
				i++
			}
		case strings.HasPrefix(lower, "--api-key="),
			strings.HasPrefix(lower, "--hf-token="),
			strings.HasPrefix(lower, "--token="):
			eq := strings.IndexByte(parts[i], '=')
			parts[i] = parts[i][:eq+1] + "[redacted]"
		}
	}
	return strings.Join(parts, " ")
}

func modelWindow(cursor, total, maxRows int) (int, int) {
	if total <= maxRows {
		return 0, total
	}
	start := cursor - maxRows/2
	if start < 0 {
		start = 0
	}
	if start+maxRows > total {
		start = total - maxRows
	}
	return start, start + maxRows
}

func modelTruncate(s string, limit int) string {
	if limit <= 0 || lipgloss.Width(s) <= limit {
		return s
	}
	runes := []rune(s)
	if len(runes) <= limit-1 {
		return s
	}
	return string(runes[:limit-1]) + "…"
}

func modelWrap(s string, width int) string {
	if width <= 0 || s == "" {
		return s
	}
	return lipgloss.NewStyle().Width(width).Render(s)
}

func modelsGB(v float64) string {
	if v <= 0 {
		return "—"
	}
	return fmt.Sprintf("%.2f GB", v)
}
