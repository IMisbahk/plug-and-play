package top

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"time"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/NimbleMarkets/ntcharts/v2/canvas/runes"
	"github.com/NimbleMarkets/ntcharts/v2/linechart/streamlinechart"
	"github.com/charmbracelet/x/ansi"

	"github.com/IMisbahk/plug-and-play/internal/tui"
)

const (
	defaultWidth      = 100
	defaultHeight     = 30
	chartHeight       = 8
	defaultHistory    = 60
	defaultPoll       = time.Second
	defaultReqTimeout = 3 * time.Second
	defaultRPM        = 60
	defaultTPM        = 200_000
)

// Options configures the cockpit.
type Options struct {
	Theme          tui.Theme
	PollInterval   time.Duration
	RequestTimeout time.Duration
	History        int
	KeyAdmin       KeyAdmin
}

// Option mutates cockpit options.
type Option func(*Options)

// WithTheme overrides the shared adaptive theme.
func WithTheme(theme tui.Theme) Option { return func(o *Options) { o.Theme = theme } }

// WithPollInterval overrides the telemetry refresh cadence.
func WithPollInterval(d time.Duration) Option {
	return func(o *Options) {
		if d > 0 {
			o.PollInterval = d
		}
	}
}

// WithRequestTimeout overrides the per-call telemetry/control timeout.
func WithRequestTimeout(d time.Duration) Option {
	return func(o *Options) {
		if d > 0 {
			o.RequestTimeout = d
		}
	}
}

// WithHistory sets how many one-second throughput samples the chart retains.
func WithHistory(n int) Option {
	return func(o *Options) {
		if n > 0 {
			o.History = n
		}
	}
}

// WithKeyAdmin enables the inline mint/revoke controls. Read-only deployments
// can omit it.
func WithKeyAdmin(admin KeyAdmin) Option { return func(o *Options) { o.KeyAdmin = admin } }

type modalMode int

const (
	modalNone modalMode = iota
	modalMint
	modalMintResult
	modalRevoke
)

type tickMsg time.Time

type snapshotMsg struct {
	snap Snapshot
	err  error
}

type mintResultMsg struct {
	key MintedKey
	err error
}

type revokeResultMsg struct {
	id  string
	err error
}

// Model is the pnp top cockpit model. It is driven exclusively by Bubble Tea
// messages; Update owns all mutation so no locks are required.
type Model struct {
	source TelemetrySource
	admin  KeyAdmin
	opts   Options
	styles styles
	input  textinput.Model

	width, height int
	tab           Tab
	window        Window

	snap       Snapshot
	lastUpdate time.Time
	loading    bool
	err        error

	history []float64
	chart   streamlinechart.Model

	received bool

	reqCursor int
	drawerID  string

	keyCursor     int
	modal         modalMode
	minted        MintedKey
	pendingRevoke KeyRecord
	notice        string
	noticeOK      bool

	logCursor int
	logFilter string

	slotCursor int
}

// New constructs the cockpit. It is safe to call with a nil source (the view
// then renders a waiting state without polling).
func New(source TelemetrySource, opts ...Option) *Model {
	cfg := Options{
		Theme:          tui.NewTheme(true),
		PollInterval:   defaultPoll,
		RequestTimeout: defaultReqTimeout,
		History:        defaultHistory,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.History < 1 {
		cfg.History = defaultHistory
	}
	if cfg.History > 600 {
		cfg.History = 600
	}
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = defaultPoll
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = defaultReqTimeout
	}

	input := textinput.New()
	input.Prompt = "name › "
	input.Placeholder = "e.g. laptop"
	input.CharLimit = 48
	input.SetWidth(36)
	input.SetStyles(inputStyles(cfg.Theme))

	m := &Model{
		source: source,
		admin:  cfg.KeyAdmin,
		opts:   cfg,
		styles: newStyles(cfg.Theme),
		input:  input,
		width:  defaultWidth,
		height: defaultHeight,
		tab:    TabOverview,
		window: Window5m,
	}
	m.rebuildChart()
	return m
}

// Init starts the telemetry poller and the once-per-interval tick.
func (m *Model) Init() tea.Cmd {
	if m.source == nil {
		return nil
	}
	m.loading = true
	return tea.Batch(m.fetchCmd(), m.tickCmd())
}

// Update implements tea.Model.
func (m *Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		if msg.Width > 0 {
			m.width = msg.Width
		}
		if msg.Height > 0 {
			m.height = msg.Height
		}
		m.rebuildChart()
		return m, nil

	case tickMsg:
		cmds := []tea.Cmd{m.tickCmd()}
		if m.source != nil && !m.loading {
			m.loading = true
			cmds = append(cmds, m.fetchCmd())
		}
		return m, tea.Batch(cmds...)

	case snapshotMsg:
		m.loading = false
		if msg.err != nil {
			m.err = msg.err
		} else {
			m.err = nil
			m.applySnapshot(msg.snap)
		}
		return m, nil

	case mintResultMsg:
		if msg.err != nil {
			m.modal = modalNone
			m.setNotice("mint failed: "+redactSecrets(msg.err.Error()), false)
			return m, nil
		}
		m.minted = msg.key
		m.modal = modalMintResult
		m.setNotice("key minted: "+msg.key.Prefix, true)
		return m, m.refreshCmd()

	case revokeResultMsg:
		if msg.err != nil {
			m.setNotice("revoke failed: "+redactSecrets(msg.err.Error()), false)
			return m, nil
		}
		m.setNotice("key revoked: "+msg.id, true)
		return m, m.refreshCmd()

	case tea.KeyPressMsg:
		return m, m.handleKey(msg)

	default:
		if m.modal == modalMint {
			var cmd tea.Cmd
			m.input, cmd = m.input.Update(msg)
			return m, cmd
		}
	}
	return m, nil
}

// View implements tea.Model.
func (m *Model) View() tea.View {
	view := tea.NewView(m.render())
	view.AltScreen = true
	view.WindowTitle = "pnp top · plug-and-play"
	return view
}

func (m *Model) tickCmd() tea.Cmd {
	interval := m.opts.PollInterval
	return tea.Tick(interval, func(t time.Time) tea.Msg { return tickMsg(t) })
}

func (m *Model) fetchCmd() tea.Cmd {
	source := m.source
	if source == nil {
		return nil
	}
	timeout := m.opts.RequestTimeout
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		snap, err := source.Snapshot(ctx)
		if err != nil {
			return snapshotMsg{err: fmt.Errorf("top: telemetry snapshot: %w", err)}
		}
		return snapshotMsg{snap: snap}
	}
}

func (m *Model) refreshCmd() tea.Cmd {
	if m.source == nil || m.loading {
		return nil
	}
	m.loading = true
	return m.fetchCmd()
}

func (m *Model) mintCmd(name string) tea.Cmd {
	admin := m.admin
	if admin == nil {
		m.setNotice("key admin unavailable in this build", false)
		return nil
	}
	timeout := m.opts.RequestTimeout
	spec := KeySpec{Name: name, RPM: defaultRPM, TPM: defaultTPM}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		key, err := admin.MintKey(ctx, spec)
		if err != nil {
			return mintResultMsg{err: fmt.Errorf("top: mint key: %w", err)}
		}
		return mintResultMsg{key: key}
	}
}

func (m *Model) revokeCmd(id string) tea.Cmd {
	admin := m.admin
	if admin == nil {
		m.setNotice("key admin unavailable in this build", false)
		return nil
	}
	timeout := m.opts.RequestTimeout
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		if err := admin.RevokeKey(ctx, id); err != nil {
			return revokeResultMsg{id: id, err: fmt.Errorf("top: revoke key: %w", err)}
		}
		return revokeResultMsg{id: id}
	}
}

func (m *Model) applySnapshot(snap Snapshot) {
	followLogs := m.logAtTail()
	snap = sanitizeSnapshot(snap)
	if snap.At.IsZero() {
		snap.At = m.lastUpdate
	} else {
		m.lastUpdate = snap.At
	}
	m.received = true
	// Newest requests first, independent of backend ordering.
	sort.SliceStable(snap.Requests, func(i, j int) bool {
		return snap.Requests[i].At.After(snap.Requests[j].At)
	})
	m.snap = snap
	if followLogs {
		if n := len(m.filteredLogs()); n > 0 {
			m.logCursor = n - 1
		} else {
			m.logCursor = 0
		}
	}
	m.clampCursors()
	m.appendHistory(snap.Throughput)
	m.rebuildChart()

	if m.drawerID != "" && m.findRequest(m.drawerID) < 0 {
		m.drawerID = ""
	}
}

func (m *Model) clampCursors() {
	m.reqCursor = clampInt(m.reqCursor, 0, maxInt(0, len(m.snap.Requests)-1))
	m.keyCursor = clampInt(m.keyCursor, 0, maxInt(0, len(m.snap.Keys)-1))
	m.logCursor = clampInt(m.logCursor, 0, maxInt(0, len(m.filteredLogs())-1))
	m.slotCursor = clampInt(m.slotCursor, 0, maxInt(0, len(m.snap.Slots)-1))
}

func (m *Model) appendHistory(samples []float64) {
	if len(samples) == 0 {
		return
	}
	clean := make([]float64, len(samples))
	for i, v := range samples {
		clean[i] = sanitiseRate(v)
	}
	// A single tick extends the chart. A full window replaces it so repeated
	// polls of the same series do not duplicate samples.
	if len(clean) == 1 {
		m.history = append(m.history, clean[0])
	} else {
		m.history = clean
	}
	if len(m.history) > m.opts.History {
		m.history = append([]float64(nil), m.history[len(m.history)-m.opts.History:]...)
	}
}

func (m *Model) rebuildChart() {
	width := maxInt(10, m.width-2)
	chart := streamlinechart.New(width, chartHeight,
		streamlinechart.WithStyles(runes.ArcLineStyle, m.styles.accent),
	)
	for _, v := range m.history {
		chart.Push(v)
	}
	chart.Draw()
	m.chart = chart
}

func (m *Model) setNotice(text string, ok bool) {
	m.notice = text
	m.noticeOK = ok
}

func (m *Model) setTab(tab Tab) {
	if tab < 0 || tab >= tabCount {
		return
	}
	if tab != m.tab {
		m.notice = ""
	}
	m.tab = tab
}

func (m *Model) handleKey(msg tea.KeyPressMsg) tea.Cmd {
	key := msg.String()
	if len([]rune(key)) == 1 {
		key = strings.ToLower(key)
	}
	if key == "ctrl+c" {
		return tea.Quit
	}
	if m.modal != modalNone {
		return m.handleModalKey(msg, key)
	}

	switch key {
	case "q":
		return tea.Quit
	case "tab", "right", "l":
		m.setTab((m.tab + 1) % tabCount)
		return nil
	case "shift+tab", "left", "h":
		m.setTab((m.tab + tabCount - 1) % tabCount)
		return nil
	case "1", "2", "3", "4", "5":
		m.setTab(Tab(key[0] - '1'))
		return nil
	case "p":
		m.window = m.window.Next()
		return nil
	case "r":
		return m.refreshCmd()
	}

	switch m.tab {
	case TabRequests:
		return m.handleRequestsKey(key)
	case TabKeys:
		return m.handleKeysKey(key)
	case TabHardware:
		return m.handleHardwareKey(key)
	case TabLogs:
		return m.handleLogsKey(key)
	}
	return nil
}

func (m *Model) render() string {
	width, height := m.width, m.height
	if width <= 0 {
		width = defaultWidth
	}
	if height <= 0 {
		height = defaultHeight
	}

	errLines := 0
	if m.err != nil {
		errLines = 1
	}
	bodyHeight := maxInt(1, height-4-errLines)

	parts := []string{m.renderHeader(width), m.renderTabs(width)}
	if m.err != nil {
		parts = append(parts, m.renderError(width))
	}

	body := m.renderBody(width, bodyHeight)
	if m.modal != modalNone {
		body = m.renderModal(width, bodyHeight)
	}
	parts = append(parts, body, m.renderFooter(width))

	return clipBlock(lipgloss.JoinVertical(lipgloss.Left, parts...), width, height)
}

func (m *Model) renderBody(width, height int) string {
	switch m.tab {
	case TabRequests:
		return m.renderRequests(width, height)
	case TabKeys:
		return m.renderKeys(width, height)
	case TabHardware:
		return m.renderHardware(width, height)
	case TabLogs:
		return m.renderLogs(width, height)
	default:
		return m.renderOverview(width, height)
	}
}

func (m *Model) renderHeader(width int) string {
	left := m.styles.title.Render("pnp top")
	right := m.styles.muted.Render(m.headerStatus())
	return fitSides(left, right, width)
}

func (m *Model) headerStatus() string {
	if !m.received {
		if m.err != nil {
			return "telemetry offline"
		}
		return "waiting for telemetry…"
	}
	parts := make([]string, 0, 4)
	if m.snap.Proxy.Addr != "" {
		parts = append(parts, "proxy "+m.snap.Proxy.Addr)
	}
	if p := m.snap.Proxy.Upstreams; len(p) > 0 {
		parts = append(parts, fmt.Sprintf("upstreams %d/%d", m.snap.Proxy.HealthyUpstreams(), len(p)))
	}
	if m.snap.Proxy.Uptime > 0 {
		parts = append(parts, "up "+formatDuration(m.snap.Proxy.Uptime))
	}
	if !m.lastUpdate.IsZero() {
		parts = append(parts, "as of "+formatClock(m.lastUpdate))
	} else {
		parts = append(parts, "live")
	}
	return strings.Join(parts, "  ·  ")
}

func (m *Model) renderTabs(width int) string {
	parts := make([]string, 0, tabCount)
	for tab := Tab(0); tab < tabCount; tab++ {
		label := fmt.Sprintf(" %d %s ", int(tab)+1, tab.Label())
		if tab == m.tab {
			parts = append(parts, m.styles.tabActive.Render(label))
		} else {
			parts = append(parts, m.styles.tab.Render(label))
		}
	}
	left := lipgloss.JoinHorizontal(lipgloss.Left, parts...)
	right := m.styles.muted.Render("window " + m.window.String() + "  ·  p to cycle")
	return fitSides(left, right, width)
}

func (m *Model) renderError(width int) string {
	msg := "telemetry: connection error"
	if m.err != nil {
		msg = "telemetry: " + redactSecrets(m.err.Error())
	}
	return m.styles.danger.Render(truncate(msg, width))
}

func (m *Model) renderFooter(width int) string {
	sep := m.styles.separator.Render(strings.Repeat("─", maxInt(1, width)))
	hints := m.footerHints()
	line := m.styles.hint.Render(truncate(hints, width))
	if m.notice != "" {
		style := m.styles.warning
		if m.noticeOK {
			style = m.styles.success
		}
		notice := style.Render(m.notice)
		if m.styles.noticeRoom(width, notice, hints) {
			line = notice + m.styles.hint.Render("  ·  "+truncate(hints, maxInt(0, width-ansi.StringWidth(notice)-5)))
		} else {
			line = truncate(ansi.Strip(notice), width)
			line = style.Render(line)
		}
	}
	return sep + "\n" + line
}

func (s styles) noticeRoom(width int, notice, hints string) bool {
	return ansi.StringWidth(notice)+ansi.StringWidth(hints)+5 <= width
}

func (m *Model) footerHints() string {
	switch m.tab {
	case TabRequests:
		if m.drawerID != "" {
			return "↑/↓ move · enter detail · esc close · p window · r refresh · q quit"
		}
		return "↑/↓ select · enter detail · p window · r refresh · q quit"
	case TabKeys:
		return "↑/↓ select · n mint · x revoke · r refresh · q quit"
	case TabHardware:
		return "↑/↓ slots · 1-5 tabs · p window · r refresh · q quit"
	case TabLogs:
		filter := "all sources"
		if m.logFilter != "" {
			filter = m.logFilter
		}
		return "f filter (" + filter + ") · ↑/↓ scroll · r refresh · q quit"
	default:
		return "1-5 tabs · p window · r refresh · q quit"
	}
}

func (m *Model) findRequest(id string) int {
	for i := range m.snap.Requests {
		if m.snap.Requests[i].ID == id {
			return i
		}
	}
	return -1
}

// fitSides left-aligns left and right-aligns right within width, clipping as
// needed without breaking ANSI sequences.
func fitSides(left, right string, width int) string {
	if width <= 0 {
		return ""
	}
	lw, rw := ansi.StringWidth(left), ansi.StringWidth(right)
	if lw+rw+1 <= width {
		return left + strings.Repeat(" ", width-lw-rw) + right
	}
	if lw+1 >= width {
		return ansi.Truncate(left, width, "…")
	}
	avail := width - lw - 1
	return left + " " + ansi.Truncate(right, avail, "…")
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func sanitizeSnapshot(snap Snapshot) Snapshot {
	snap.Requests = sanitizeRequests(snap.Requests)
	snap.Logs = sanitizeLogs(snap.Logs)
	snap.Keys = cloneSlice(snap.Keys)
	snap.Slots = cloneSlice(snap.Slots)
	snap.Hardware.GPUs = cloneSlice(snap.Hardware.GPUs)
	snap.Proxy.Upstreams = cloneSlice(snap.Proxy.Upstreams)
	snap.Throughput = cloneSlice(snap.Throughput)
	if snap.Percentiles != nil {
		copied := make(map[Window]PercentileSet, len(snap.Percentiles))
		for key, value := range snap.Percentiles {
			copied[key] = value
		}
		snap.Percentiles = copied
	}
	snap.SlotsError = redactSecrets(snap.SlotsError)
	snap.Proxy.Addr = redactSecrets(snap.Proxy.Addr)
	snap.Proxy.Version = redactSecrets(snap.Proxy.Version)
	snap.Worker.Addr = redactSecrets(snap.Worker.Addr)
	snap.Worker.Model = redactSecrets(snap.Worker.Model)
	snap.Worker.Version = redactSecrets(snap.Worker.Version)
	snap.Worker.Badge = redactSecrets(snap.Worker.Badge)
	return snap
}

func sanitizeRequests(in []RequestRecord) []RequestRecord {
	out := cloneSlice(in)
	for i := range out {
		out[i].ID = redactSecrets(out[i].ID)
		out[i].Model = redactSecrets(out[i].Model)
		out[i].KeyName = redactSecrets(out[i].KeyName)
		out[i].Upstream = redactSecrets(out[i].Upstream)
		out[i].Path = redactSecrets(out[i].Path)
		out[i].Reason = redactSecrets(out[i].Reason)
	}
	return out
}

func sanitizeLogs(in []LogEntry) []LogEntry {
	out := cloneSlice(in)
	for i := range out {
		out[i].Level = redactSecrets(out[i].Level)
		out[i].Source = redactSecrets(out[i].Source)
		out[i].Message = redactSecrets(out[i].Message)
	}
	return out
}

func cloneSlice[T any](in []T) []T {
	if len(in) == 0 {
		return nil
	}
	return append([]T(nil), in...)
}
