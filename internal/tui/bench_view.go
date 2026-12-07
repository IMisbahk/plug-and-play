package tui

import (
	"fmt"
	"sort"
	"strings"

	"charm.land/bubbles/v2/table"
	tea "charm.land/bubbletea/v2"
)

// BenchStatus is the lifecycle of a single benchmark or tune row.
type BenchStatus int

const (
	BenchPending BenchStatus = iota
	BenchRunning
	BenchComplete
	BenchFailed
)

// Label returns a short human label.
func (s BenchStatus) Label() string {
	switch s {
	case BenchRunning:
		return "running"
	case BenchComplete:
		return "ok"
	case BenchFailed:
		return "failed"
	default:
		return "pending"
	}
}

// BenchResult is one model/preset row in the live results table.
type BenchResult struct {
	Label        string
	Model        string
	MoE          string
	MTP          string
	TTFTms       float64
	TokensPerSec float64
	P50ms        float64
	P95ms        float64
	P99ms        float64
	Requests     int
	Errors       int
	Status       BenchStatus
	Note         string
}

// BenchSnapshot is an immutable benchmark/tune update.
type BenchSnapshot struct {
	Mode     string
	Phase    string
	Progress float64
	Results  []BenchResult
	Running  bool
	Err      string
}

// BenchSnapshotMsg applies a benchmark or tune snapshot.
type BenchSnapshotMsg struct{ Snapshot BenchSnapshot }

// Bench modes.
const (
	BenchModeBench = "bench"
	BenchModeTune  = "tune"
)

// BenchViewOptions configures the live results table.
type BenchViewOptions struct {
	Theme   Theme
	Width   int
	Height  int
	Mode    string
	Title   string
	Results []BenchResult
}

// BenchViewModel is the live `pnp bench` / `pnp tune` results table.
type BenchViewModel struct {
	theme       Theme
	title       string
	width       int
	height      int
	mode        string
	results     []BenchResult
	table       table.Model
	phase       string
	progress    float64
	running     bool
	err         string
	sortBySpeed bool
	quitting    bool
	original    []BenchResult
}

// NewBenchViewModel builds the live benchmark table.
func NewBenchViewModel(opts BenchViewOptions) BenchViewModel {
	theme := coreTheme(opts.Theme)
	width, height := opts.Width, opts.Height
	if width <= 0 {
		width = 100
	}
	if height <= 0 {
		height = 28
	}
	mode := opts.Mode
	if mode == "" {
		mode = BenchModeBench
	}
	title := opts.Title
	if title == "" {
		title = "pnp " + mode
	}
	results := redactBenchResults(opts.Results)
	m := BenchViewModel{
		theme:    theme,
		title:    title,
		width:    width,
		height:   height,
		mode:     mode,
		results:  results,
		original: append([]BenchResult(nil), results...),
		table:    table.New(table.WithFocused(true)),
	}
	m.applyTableStyles()
	m.rebuild()
	return m
}

// Init implements tea.Model.
func (m BenchViewModel) Init() tea.Cmd { return nil }

// Update implements tea.Model.
func (m BenchViewModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = coreMaxInt(60, msg.Width)
		m.height = coreMaxInt(12, msg.Height)
		m.resizeTable()
		return m, nil

	case BenchSnapshotMsg:
		snap := msg.Snapshot
		if snap.Mode != "" && snap.Mode != m.mode {
			m.mode = snap.Mode
			if m.title == "pnp bench" || m.title == "pnp tune" {
				m.title = "pnp " + m.mode
			}
		}
		m.phase = snap.Phase
		m.progress = coreClampFloat(snap.Progress, 0, 1)
		m.running = snap.Running
		m.err = coreRedactSecrets(snap.Err)
		m.results = redactBenchResults(snap.Results)
		m.original = append([]BenchResult(nil), m.results...)
		m.sortBySpeed = false
		m.rebuild()
		return m, nil

	case tea.KeyPressMsg:
		switch msg.String() {
		case "ctrl+c", "q", "esc":
			m.quitting = true
			return m, tea.Quit
		case "enter":
			if !m.running {
				m.quitting = true
				return m, tea.Quit
			}
			return m, nil
		case "s":
			m.sortBySpeed = !m.sortBySpeed
			m.rebuild()
			return m, nil
		case "g":
			m.table.GotoTop()
			return m, nil
		case "G":
			m.table.GotoBottom()
			return m, nil
		}
	}
	var cmd tea.Cmd
	m.table, cmd = m.table.Update(msg)
	return m, cmd
}

// View implements tea.Model.
func (m BenchViewModel) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "pnp · " + m.mode
	return v
}

// Results returns a copy of the current rows in display order.
func (m BenchViewModel) Results() []BenchResult {
	return append([]BenchResult(nil), m.results...)
}

// SelectedResult returns the highlighted row.
func (m BenchViewModel) SelectedResult() (BenchResult, bool) {
	idx := m.table.Cursor()
	if idx < 0 || idx >= len(m.results) {
		return BenchResult{}, false
	}
	return m.results[idx], true
}

// SortedBySpeed reports the active sort mode.
func (m BenchViewModel) SortedBySpeed() bool { return m.sortBySpeed }

// Quitting reports whether the view asked to exit.
func (m BenchViewModel) Quitting() bool { return m.quitting }

// ApplySnapshot updates the model without a bubbletea message.
func (m *BenchViewModel) ApplySnapshot(snap BenchSnapshot) {
	updated, _ := m.Update(BenchSnapshotMsg{Snapshot: snap})
	if next, ok := updated.(BenchViewModel); ok {
		*m = next
	}
}

func (m *BenchViewModel) applyTableStyles() {
	styles := table.DefaultStyles()
	styles.Header = m.theme.Title.Padding(0, 1)
	styles.Cell = m.theme.Muted.Padding(0, 1)
	styles.Selected = m.theme.Accent.Bold(true).Padding(0, 1)
	m.table.SetStyles(styles)
	m.resizeTable()
}

func (m *BenchViewModel) resizeTable() {
	m.table.SetWidth(coreMaxInt(40, m.width-6))
	m.table.SetHeight(coreMaxInt(4, m.height-11))
}

func (m *BenchViewModel) rebuild() {
	columns, rows, ordered := m.tableData()
	m.results = ordered
	m.table.SetColumns(columns)
	m.table.SetRows(rows)
	m.resizeTable()
}

func (m BenchViewModel) tableData() ([]table.Column, []table.Row, []BenchResult) {
	ordered := append([]BenchResult(nil), m.original...)
	if m.sortBySpeed {
		sort.SliceStable(ordered, func(i, j int) bool {
			return ordered[i].TokensPerSec > ordered[j].TokensPerSec
		})
	}
	if m.mode == BenchModeTune {
		columns := []table.Column{
			{Title: "PRESET", Width: 24},
			{Title: "MOE", Width: 12},
			{Title: "MTP", Width: 10},
			{Title: "TOK/S", Width: 9},
			{Title: "P95", Width: 9},
			{Title: "ERR", Width: 6},
			{Title: "STATUS", Width: 9},
		}
		rows := make([]table.Row, 0, len(ordered))
		for _, result := range ordered {
			label := result.Label
			if label == "" {
				label = result.Model
			}
			rows = append(rows, table.Row{
				label,
				benchOrDash(result.MoE),
				benchOrDash(result.MTP),
				benchSpeed(result.TokensPerSec),
				benchMS(result.P95ms),
				fmt.Sprintf("%d", result.Errors),
				result.Status.Label(),
			})
		}
		return columns, rows, ordered
	}

	columns := []table.Column{
		{Title: "MODEL", Width: 26},
		{Title: "REQ", Width: 6},
		{Title: "TTFT", Width: 9},
		{Title: "TOK/S", Width: 9},
		{Title: "P50", Width: 9},
		{Title: "P95", Width: 9},
		{Title: "P99", Width: 9},
		{Title: "STATUS", Width: 9},
	}
	rows := make([]table.Row, 0, len(ordered))
	for _, result := range ordered {
		label := result.Label
		if label == "" {
			label = result.Model
		}
		rows = append(rows, table.Row{
			label,
			fmt.Sprintf("%d", result.Requests),
			benchMS(result.TTFTms),
			benchSpeed(result.TokensPerSec),
			benchMS(result.P50ms),
			benchMS(result.P95ms),
			benchMS(result.P99ms),
			result.Status.Label(),
		})
	}
	return columns, rows, ordered
}

func (m BenchViewModel) render() string {
	best := 0.0
	errors := 0
	completed := 0
	for _, result := range m.results {
		if result.TokensPerSec > best {
			best = result.TokensPerSec
		}
		errors += result.Errors
		if result.Status == BenchComplete {
			completed++
		}
	}

	phase := m.phase
	if phase == "" {
		if m.running {
			phase = "running"
		} else if len(m.results) > 0 {
			phase = "complete"
		} else {
			phase = "waiting"
		}
	}
	statusLine := m.theme.Accent.Render(strings.ToUpper(phase)) +
		"  " + m.theme.Muted.Render(fmt.Sprintf("%d/%d rows · best %.1f tok/s · %d error(s)",
		completed, len(m.results), best, errors))

	barWidth := coreClampInt(m.width-14, 16, 52)
	lines := []string{
		m.theme.Title.Render(m.title),
		m.theme.Muted.Render(benchSubtitle(m.mode)),
		"",
		statusLine,
		downloadBar(m.progress, barWidth, m.theme.Accent),
		"",
	}

	if len(m.results) == 0 {
		lines = append(lines, m.theme.Muted.Render("Waiting for the first streaming sample…"))
	} else {
		lines = append(lines, m.table.View())
		if selected, ok := m.SelectedResult(); ok && selected.Note != "" {
			lines = append(lines, m.theme.Muted.Render(selected.Note))
		}
	}
	if m.err != "" {
		lines = append(lines, "", m.theme.Error.Render(m.err))
	}

	sortHint := "s sort by tok/s"
	if m.sortBySpeed {
		sortHint = "s original order"
	}
	footer := "j/k move · " + sortHint + " · q quit"
	if !m.running && len(m.results) > 0 {
		footer = "j/k move · " + sortHint + " · enter close"
	}
	lines = append(lines, "", m.theme.Muted.Render(footer))
	return m.theme.Border.Width(m.width).Padding(1, 2).Render(strings.Join(lines, "\n"))
}

func benchSubtitle(mode string) string {
	if mode == BenchModeTune {
		return "Bounded MoE/MTP sweep · live preset results"
	}
	return "Zero-buffering SSE load · TTFT and HDR p50/p95/p99"
}

func benchOrDash(value string) string {
	if strings.TrimSpace(value) == "" {
		return "—"
	}
	return value
}

func benchMS(v float64) string {
	if v <= 0 {
		return "—"
	}
	if v >= 1000 {
		return fmt.Sprintf("%.1fs", v/1000)
	}
	return fmt.Sprintf("%.0fms", v)
}

func benchSpeed(v float64) string {
	if v <= 0 {
		return "—"
	}
	return fmt.Sprintf("%.1f", v)
}

func redactBenchResults(results []BenchResult) []BenchResult {
	out := append([]BenchResult(nil), results...)
	for i := range out {
		out[i].Note = coreRedactSecrets(out[i].Note)
		out[i].Label = coreRedactSecrets(out[i].Label)
		out[i].Model = coreRedactSecrets(out[i].Model)
	}
	return out
}
