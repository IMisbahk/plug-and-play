package tui

import (
	"fmt"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"
)

// DoctorState is the outcome of one diagnostic check.
type DoctorState int

const (
	DoctorPending DoctorState = iota
	DoctorRunning
	DoctorOK
	DoctorWarn
	DoctorFail
	DoctorSkipped
)

// Label returns the short status label for a diagnostic.
func (s DoctorState) Label() string {
	switch s {
	case DoctorRunning:
		return "running"
	case DoctorOK:
		return "ok"
	case DoctorWarn:
		return "warn"
	case DoctorFail:
		return "fail"
	case DoctorSkipped:
		return "skipped"
	default:
		return "pending"
	}
}

// DoctorCheck is one row in the animated `pnp doctor` checklist.
type DoctorCheck struct {
	ID       string
	Name     string
	Detail   string
	State    DoctorState
	Duration time.Duration
	Critical bool
	Hint     string
}

// DoctorSnapshot is an immutable diagnostic snapshot.
type DoctorSnapshot struct {
	Checks   []DoctorCheck
	Complete bool
	Err      string
}

// DoctorSnapshotMsg applies a diagnostic snapshot.
type DoctorSnapshotMsg struct{ Snapshot DoctorSnapshot }

// DoctorTickMsg advances the local animation frame.
type DoctorTickMsg struct{}

// DoctorViewOptions configures the doctor checklist.
type DoctorViewOptions struct {
	Theme  Theme
	Width  int
	Height int
	Checks []DoctorCheck
	Rerun  func() tea.Cmd
	Title  string
}

// DoctorViewModel is the animated diagnostics checklist.
type DoctorViewModel struct {
	theme    Theme
	title    string
	width    int
	height   int
	checks   []DoctorCheck
	complete bool
	err      string
	frame    int
	rerun    func() tea.Cmd
	quitting bool
}

const doctorTickRate = 100 * time.Millisecond

var doctorSpinFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

// NewDoctorViewModel builds the checklist.
func NewDoctorViewModel(opts DoctorViewOptions) DoctorViewModel {
	theme := coreTheme(opts.Theme)
	width, height := opts.Width, opts.Height
	if width <= 0 {
		width = 84
	}
	if height <= 0 {
		height = 26
	}
	title := opts.Title
	if title == "" {
		title = "pnp doctor"
	}
	checks := opts.Checks
	if checks == nil {
		checks = DefaultDoctorChecks()
	}
	return DoctorViewModel{
		theme:  theme,
		title:  title,
		width:  width,
		height: height,
		checks: redactDoctorChecks(checks),
		rerun:  opts.Rerun,
	}
}

// DefaultDoctorChecks is the pending checklist shown before the first snapshot.
// IDs match the diagnostics runner so a later snapshot can replace them in order.
func DefaultDoctorChecks() []DoctorCheck {
	rows := []struct{ id, name string }{
		{"gpu", "GPU"},
		{"memory", "Memory"},
		{"disk", "Disk"},
		{"ports", "Ports"},
		{"dns", "DNS"},
		{"tls", "TLS"},
		{"docker", "Docker"},
		{"auth", "Auth"},
		{"config", "Config permissions"},
	}
	out := make([]DoctorCheck, len(rows))
	for i, row := range rows {
		out[i] = DoctorCheck{ID: row.id, Name: row.name, State: DoctorPending}
	}
	return out
}

// Init starts the spinner when diagnostics are still in flight.
func (m DoctorViewModel) Init() tea.Cmd {
	if m.complete {
		return nil
	}
	return doctorTickCmd()
}

// Update implements tea.Model.
func (m DoctorViewModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = coreMaxInt(50, msg.Width)
		m.height = coreMaxInt(10, msg.Height)
		return m, nil

	case DoctorSnapshotMsg:
		m.checks = redactDoctorChecks(msg.Snapshot.Checks)
		m.complete = msg.Snapshot.Complete
		m.err = coreRedactSecrets(msg.Snapshot.Err)
		return m, nil

	case DoctorTickMsg:
		if m.complete {
			return m, nil
		}
		m.frame++
		return m, doctorTickCmd()

	case tea.KeyPressMsg:
		switch msg.String() {
		case "ctrl+c", "q", "esc":
			m.quitting = true
			return m, tea.Quit
		case "enter":
			if m.complete {
				m.quitting = true
				return m, tea.Quit
			}
			return m, nil
		case "r":
			if m.rerun != nil {
				m.complete = false
				m.err = ""
				m.frame = 0
				return m, tea.Batch(m.rerun(), doctorTickCmd())
			}
			return m, nil
		}
	}
	return m, nil
}

// View implements tea.Model.
func (m DoctorViewModel) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "pnp · Doctor"
	return v
}

// Checks returns a copy of the current checklist.
func (m DoctorViewModel) Checks() []DoctorCheck {
	return append([]DoctorCheck(nil), m.checks...)
}

// Complete reports whether the diagnostic run finished.
func (m DoctorViewModel) Complete() bool { return m.complete }

// Quitting reports whether the view asked to exit.
func (m DoctorViewModel) Quitting() bool { return m.quitting }

// Counts returns ok, warn, fail, and pending/running check counts.
func (m DoctorViewModel) Counts() (ok, warn, fail, pending int) {
	for _, check := range m.checks {
		switch check.State {
		case DoctorOK:
			ok++
		case DoctorWarn:
			warn++
		case DoctorFail:
			fail++
		case DoctorPending, DoctorRunning:
			pending++
		}
	}
	return ok, warn, fail, pending
}

func (m DoctorViewModel) render() string {
	ok, warn, fail, pending := m.Counts()
	overall := m.theme.Accent.Render("RUNNING")
	switch {
	case len(m.checks) == 0:
		overall = m.theme.Muted.Render("IDLE")
	case fail > 0:
		overall = m.theme.Error.Render("ATTENTION")
	case m.complete && warn > 0:
		overall = m.theme.Warning.Render("PASS WITH WARNINGS")
	case m.complete:
		overall = m.theme.Success.Render("ALL CLEAR")
	}

	header := []string{
		m.theme.Title.Render(m.title),
		m.theme.Muted.Render(fmt.Sprintf("%d checks · %d ok · %d warn · %d fail · %d pending",
			len(m.checks), ok, warn, fail, pending)) + "  " + overall,
		"",
	}
	var body []string
	if len(m.checks) == 0 {
		body = append(body, m.theme.Muted.Render("No checks registered. Run pnp init first."))
	}
	for _, check := range m.checks {
		body = append(body, strings.Split(m.renderCheck(check), "\n")...)
	}
	if m.err != "" {
		body = append(body, "", m.theme.Error.Render(m.err))
	}
	footer := "r rerun · q quit"
	if m.complete {
		footer = "r rerun · enter close"
	}
	budget := m.height - 4 - len(header) - 2
	if budget < 3 {
		budget = 3
	}
	if len(body) > budget {
		hidden := len(body) - (budget - 1)
		body = append(append([]string{}, body[:budget-1]...), m.theme.Muted.Render(fmt.Sprintf("… %d more", hidden)))
	}
	lines := append(header, body...)
	lines = append(lines, "", m.theme.Muted.Render(footer))
	return m.theme.Border.Width(m.width).Padding(1, 2).Render(strings.Join(lines, "\n"))
}

func (m DoctorViewModel) renderCheck(check DoctorCheck) string {
	icon := m.doctorIcon(check)
	name := m.theme.Title.Render(check.Name)
	if check.Critical && check.State == DoctorFail {
		name = m.theme.Error.Bold(true).Render(check.Name)
	}
	meta := m.theme.Muted.Render(check.State.Label())
	if check.Duration > 0 {
		meta += " " + m.theme.Muted.Render(doctorDuration(check.Duration))
	}
	line := icon + " " + name + "  " + meta
	if check.Detail != "" {
		line += "\n    " + m.theme.Muted.Render(doctorTruncate(check.Detail, coreMaxInt(20, m.width-10)))
	}
	if check.State == DoctorFail && check.Hint != "" {
		line += "\n    " + m.theme.Warning.Render("hint: "+doctorTruncate(check.Hint, coreMaxInt(18, m.width-14)))
	}
	return line
}

func redactDoctorChecks(checks []DoctorCheck) []DoctorCheck {
	out := append([]DoctorCheck(nil), checks...)
	for i := range out {
		out[i].Name = coreRedactSecrets(out[i].Name)
		out[i].Detail = coreRedactSecrets(out[i].Detail)
		out[i].Hint = coreRedactSecrets(out[i].Hint)
	}
	return out
}

func (m DoctorViewModel) doctorIcon(check DoctorCheck) string {
	switch check.State {
	case DoctorRunning:
		return m.theme.Accent.Render(doctorSpinFrames[m.frame%len(doctorSpinFrames)])
	case DoctorOK:
		return m.theme.Success.Render("✓")
	case DoctorWarn:
		return m.theme.Warning.Render("!")
	case DoctorFail:
		return m.theme.Error.Render("✗")
	case DoctorSkipped:
		return m.theme.Muted.Render("–")
	default:
		return m.theme.Muted.Render("○")
	}
}

func doctorTickCmd() tea.Cmd {
	return tea.Tick(doctorTickRate, func(time.Time) tea.Msg { return DoctorTickMsg{} })
}

func doctorDuration(d time.Duration) string {
	if d < time.Millisecond {
		return d.String()
	}
	if d < time.Second {
		return fmt.Sprintf("%dms", d.Milliseconds())
	}
	return fmt.Sprintf("%.1fs", d.Seconds())
}

func doctorTruncate(s string, limit int) string {
	if limit <= 0 || len(s) <= limit {
		return s
	}
	if limit <= 1 {
		return s[:limit]
	}
	return s[:limit-1] + "…"
}
