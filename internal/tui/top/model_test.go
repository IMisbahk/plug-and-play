package top

import (
	"context"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/IMisbahk/plug-and-play/internal/tui"
)

func press(name string) tea.KeyPressMsg {
	switch name {
	case "enter":
		return tea.KeyPressMsg{Code: tea.KeyEnter}
	case "esc":
		return tea.KeyPressMsg{Code: tea.KeyEscape}
	case "tab":
		return tea.KeyPressMsg{Code: tea.KeyTab}
	case "shift+tab":
		return tea.KeyPressMsg{Code: tea.KeyTab, Mod: tea.ModShift}
	case "up":
		return tea.KeyPressMsg{Code: tea.KeyUp}
	case "down":
		return tea.KeyPressMsg{Code: tea.KeyDown}
	case "left":
		return tea.KeyPressMsg{Code: tea.KeyLeft}
	case "right":
		return tea.KeyPressMsg{Code: tea.KeyRight}
	case "home":
		return tea.KeyPressMsg{Code: tea.KeyHome}
	case "end":
		return tea.KeyPressMsg{Code: tea.KeyEnd}
	case "ctrl+c":
		return tea.KeyPressMsg{Code: 'c', Mod: tea.ModCtrl}
	default:
		r := []rune(name)
		return tea.KeyPressMsg{Code: r[0], Text: name}
	}
}

func step(t *testing.T, m *Model, msg tea.Msg) tea.Cmd {
	t.Helper()
	next, cmd := m.Update(msg)
	got, ok := next.(*Model)
	if !ok || got != m {
		t.Fatalf("Update returned %T", next)
	}
	return cmd
}

func mustQuit(t *testing.T, cmd tea.Cmd) {
	t.Helper()
	if cmd == nil {
		t.Fatal("expected a quit command")
	}
	if _, ok := cmd().(tea.QuitMsg); !ok {
		t.Fatalf("quit command returned %T", cmd())
	}
}

func viewOf(m *Model) string { return m.View().Content }

func assertFrame(t *testing.T, view string, width, height int) {
	t.Helper()
	if view == "" && height > 0 && width > 0 {
		t.Fatal("empty view")
	}
	lines := strings.Split(view, "\n")
	if len(lines) > height {
		t.Fatalf("got %d lines, height %d", len(lines), height)
	}
	for i, line := range lines {
		if w := ansi.StringWidth(line); w > width {
			t.Fatalf("line %d width %d > %d: %q", i, w, width, line)
		}
	}
}

type fakeSource struct {
	mu    sync.Mutex
	snap  Snapshot
	err   error
	calls int
	block bool
}

func (f *fakeSource) Snapshot(ctx context.Context) (Snapshot, error) {
	f.mu.Lock()
	f.calls++
	snap, err, block := f.snap, f.err, f.block
	f.mu.Unlock()
	if block {
		<-ctx.Done()
		return Snapshot{}, ctx.Err()
	}
	if err != nil {
		return Snapshot{}, err
	}
	return snap, nil
}

func (f *fakeSource) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

type fakeAdmin struct {
	mu        sync.Mutex
	secret    string
	mintErr   error
	revokeErr error
	lastSpec  KeySpec
	revoked   []string
}

func (f *fakeAdmin) MintKey(ctx context.Context, spec KeySpec) (MintedKey, error) {
	if err := ctx.Err(); err != nil {
		return MintedKey{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.lastSpec = spec
	if f.mintErr != nil {
		return MintedKey{}, f.mintErr
	}
	return MintedKey{
		KeyRecord: KeyRecord{ID: "key_lab", Prefix: "sk-pnp-abcd…", Name: spec.Name, RPM: spec.RPM, TPM: spec.TPM},
		Secret:    f.secret,
	}, nil
}

func (f *fakeAdmin) RevokeKey(ctx context.Context, id string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.revokeErr != nil {
		return f.revokeErr
	}
	f.revoked = append(f.revoked, id)
	return nil
}

func fixedAt() time.Time {
	return time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)
}

func richSnapshot() Snapshot {
	at := fixedAt()
	return Snapshot{
		At: at,
		Proxy: ProxyInfo{
			Addr:   "127.0.0.1:8081",
			Uptime: 2 * time.Minute,
			Upstreams: []Upstream{
				{Name: "local", Addr: "127.0.0.1:9931", Healthy: true, Inflight: 1},
				{Name: "remote", Addr: "10.0.0.8:9931", Healthy: false},
			},
		},
		Worker: WorkerInfo{
			Addr: "127.0.0.1:9931", Model: "qwen4", Healthy: true,
			SlotsBusy: 1, SlotsTotal: 4, MTP: true, Badge: tui.BadgeFast,
		},
		Hardware: HardwareInfo{
			CPUPct:  37.5,
			RAMUsed: 8 << 30, RAMTotal: 16 << 30,
			DiskFree: 100 << 30, DiskTotal: 200 << 30,
			GPUs: []GPUInfo{{
				Name: "RTX 3090", VRAMUsed: 18 << 30, VRAMTotal: 24 << 30,
				UtilPct: 41, TempC: 71, PowerW: 220,
			}},
		},
		Percentiles: map[Window]PercentileSet{
			Window5m:  {TTFT: LatencyStats{P50: 10 * time.Millisecond, P95: 40 * time.Millisecond}, E2E: LatencyStats{P95: 800 * time.Millisecond}, Requests: 3, TokPerSec: 20, TokensIn: 100, TokensOut: 50},
			Window1h:  {TTFT: LatencyStats{P50: 20 * time.Millisecond, P95: 80 * time.Millisecond}, E2E: LatencyStats{P95: 2 * time.Second}, Requests: 30, TokPerSec: 18},
			WindowAll: {TTFT: LatencyStats{P50: 30 * time.Millisecond}, Requests: 300, TokPerSec: 12},
		},
		Throughput: []float64{10, 20, math.NaN()},
		Requests: []RequestRecord{
			{ID: "old", At: at.Add(-time.Second), Model: "qwen4", KeyName: "laptop", Status: 200, TTFT: 15 * time.Millisecond, Latency: time.Second, TokIn: 10, TokOut: 20, Path: "/v1/chat/completions"},
			{ID: "new", At: at, Model: "qwen4", KeyName: "laptop", Status: 500, TTFT: 30 * time.Millisecond, Latency: 2 * time.Second, TokOut: 4, Stream: true, Upstream: "local", Path: "/v1/chat/completions", Reason: "boom sk-pnp-testsecret"},
		},
		Keys: []KeyRecord{
			{ID: "key_1", Prefix: "sk-pnp-aaaa…", Name: "laptop", Created: at, RPM: 60, TPM: 200000},
			{ID: "key_2", Prefix: "sk-pnp-bbbb…", Name: "revoked-key", Created: at, RPM: 10, TPM: 1000, Revoked: true},
		},
		Slots: []SlotRecord{
			{ID: 0, Model: "qwen4", State: "idle", CtxUsed: 0, CtxTotal: 4096},
			{ID: 7, Model: "qwen4", State: "processing", CtxUsed: 128, CtxTotal: 4096, TokPerSec: 32},
		},
		Logs: []LogEntry{
			{At: at.Add(-2 * time.Second), Level: "info", Source: "proxy", Message: "listening"},
			{At: at.Add(-time.Second), Level: "warning", Source: "worker", Message: "queue depth 2"},
			{At: at, Level: "error", Source: "hw", Message: "probe failed sk-pnp-testsecret\nsecond line"},
		},
	}
}

func newCockpit(t *testing.T, source TelemetrySource, admin KeyAdmin) *Model {
	t.Helper()
	opts := []Option{WithTheme(tui.NewTheme(true)), WithPollInterval(time.Hour), WithRequestTimeout(time.Second), WithHistory(4)}
	if admin != nil {
		opts = append(opts, WithKeyAdmin(admin))
	}
	m := New(source, opts...)
	step(t, m, tea.WindowSizeMsg{Width: 100, Height: 36})
	return m
}

func TestWaitingNilSourceAndQuit(t *testing.T) {
	m := New(nil, WithTheme(tui.NewTheme(true)))
	if m.Init() != nil {
		t.Fatal("nil source must not poll")
	}
	view := m.View()
	if !view.AltScreen || !strings.Contains(view.WindowTitle, "pnp top") {
		t.Fatalf("view chrome = alt %v title %q", view.AltScreen, view.WindowTitle)
	}
	if !strings.Contains(view.Content, "waiting for telemetry") || !strings.Contains(view.Content, "No telemetry yet") {
		t.Fatalf("waiting state missing:\n%s", view.Content)
	}
	mustQuit(t, step(t, m, press("q")))
	mustQuit(t, step(t, m, press("ctrl+c")))
}

func TestFetchAppliesSnapshotAndRedacts(t *testing.T) {
	original := richSnapshot()
	original.Requests[0].ID = "old"
	src := &fakeSource{snap: original}
	m := newCockpit(t, src, nil)
	msg := m.fetchCmd()()
	got, ok := msg.(snapshotMsg)
	if !ok || got.err != nil {
		t.Fatalf("fetch msg = %#v", msg)
	}
	step(t, m, got)

	if original.Requests[0].ID != "old" {
		t.Fatal("snapshot sort mutated the caller slice")
	}
	if m.snap.Requests[0].ID != "new" || m.snap.Requests[1].ID != "old" {
		t.Fatalf("request order = %s %s", m.snap.Requests[0].ID, m.snap.Requests[1].ID)
	}
	if strings.Contains(m.snap.Requests[0].Reason, "testsecret") || strings.Contains(m.snap.Logs[2].Message, "testsecret") {
		t.Fatal("stored snapshot still contains the secret")
	}
	if !strings.Contains(m.snap.Requests[0].Reason, "••••") {
		t.Fatalf("reason = %q", m.snap.Requests[0].Reason)
	}
	// NaN is dropped to zero and a 3-sample window replaces history.
	if len(m.history) != 3 || m.history[2] != 0 || m.history[0] != 10 || m.history[1] != 20 {
		t.Fatalf("history = %#v", m.history)
	}
	view := viewOf(m)
	if !strings.Contains(view, "Throughput") || !strings.Contains(view, tui.BadgeFast) || !strings.Contains(view, tui.BadgeMTP) {
		t.Fatalf("overview missing chart or badges:\n%s", view)
	}
	if strings.Contains(view, "testsecret") {
		t.Fatal("overview leaked a secret")
	}

	step(t, m, snapshotMsg{snap: Snapshot{At: fixedAt().Add(time.Second), Throughput: []float64{7}}})
	if len(m.history) != 4 || m.history[3] != 7 {
		t.Fatalf("appended history = %#v", m.history)
	}
	step(t, m, snapshotMsg{snap: Snapshot{At: fixedAt().Add(2 * time.Second), Throughput: []float64{1, 2, 3, 4, 5}}})
	if len(m.history) != 4 || m.history[0] != 2 || m.history[3] != 5 {
		t.Fatalf("replaced history = %#v", m.history)
	}
}

func TestPercentileToggleAndTabs(t *testing.T) {
	m := newCockpit(t, nil, nil)
	step(t, m, snapshotMsg{snap: richSnapshot()})
	if !strings.Contains(viewOf(m), "window [5m]") || !strings.Contains(viewOf(m), "10ms") {
		t.Fatalf("5m latency missing:\n%s", viewOf(m))
	}
	step(t, m, press("p"))
	if m.window != Window1h || !strings.Contains(viewOf(m), "window [1h]") || !strings.Contains(viewOf(m), "20ms") {
		t.Fatalf("1h window missing:\n%s", viewOf(m))
	}
	step(t, m, press("p"))
	if m.window != WindowAll || !strings.Contains(viewOf(m), "window [all]") {
		t.Fatalf("all window missing:\n%s", viewOf(m))
	}
	step(t, m, press("p"))
	if m.window != Window5m {
		t.Fatal("window did not wrap to 5m")
	}

	step(t, m, press("2"))
	if m.tab != TabRequests {
		t.Fatalf("tab = %s", m.tab)
	}
	step(t, m, press("tab"))
	if m.tab != TabKeys {
		t.Fatalf("tab = %s", m.tab)
	}
	step(t, m, press("shift+tab"))
	if m.tab != TabRequests {
		t.Fatalf("shift+tab tab = %s, key %q", m.tab, press("shift+tab").String())
	}
	step(t, m, press("5"))
	if m.tab != TabLogs {
		t.Fatalf("tab = %s", m.tab)
	}
	step(t, m, press("right"))
	if m.tab != TabOverview {
		t.Fatal("tab did not wrap")
	}
	step(t, m, press("left"))
	if m.tab != TabLogs {
		t.Fatal("left did not wrap to logs")
	}
}

func TestRequestsDrawer(t *testing.T) {
	m := newCockpit(t, nil, nil)
	step(t, m, snapshotMsg{snap: richSnapshot()})
	step(t, m, press("2"))
	view := viewOf(m)
	newAt := strings.Index(view, "12:00:00")
	oldAt := strings.Index(view, "11:59:59")
	if newAt < 0 || oldAt < 0 || newAt > oldAt {
		t.Fatalf("newest request is not first:\n%s", view)
	}
	if strings.Contains(view, "testsecret") {
		t.Fatal("request table leaked the reason secret")
	}
	step(t, m, press("enter"))
	if m.drawerID != "new" {
		t.Fatalf("drawer = %q", m.drawerID)
	}
	drawer := viewOf(m)
	if !strings.Contains(drawer, "HTTP 500") || !strings.Contains(drawer, "/v1/chat/completions") || !strings.Contains(drawer, "••••") {
		t.Fatalf("drawer missing detail:\n%s", drawer)
	}
	if strings.Contains(drawer, "testsecret") {
		t.Fatal("drawer leaked the secret")
	}
	step(t, m, press("esc"))
	if m.drawerID != "" {
		t.Fatal("esc did not close the drawer")
	}
	step(t, m, press("end"))
	if m.reqCursor != 1 {
		t.Fatalf("end cursor = %d", m.reqCursor)
	}
	step(t, m, press("g"))
	if m.reqCursor != 0 {
		t.Fatal("g did not jump to the newest request")
	}

	step(t, m, snapshotMsg{snap: Snapshot{At: fixedAt(), Requests: []RequestRecord{{ID: "only", At: fixedAt()}}}})
	if m.drawerID != "" {
		t.Fatal("drawer stayed open for a request that disappeared")
	}
}

func TestKeysMintAndRevoke(t *testing.T) {
	admin := &fakeAdmin{secret: "sk-pnp-testsecret"}
	m := newCockpit(t, nil, admin)
	step(t, m, snapshotMsg{snap: richSnapshot()})
	step(t, m, press("3"))
	view := viewOf(m)
	if !strings.Contains(view, "STATE") || !strings.Contains(view, "laptop") || !strings.Contains(view, "revoked") {
		t.Fatalf("keys table missing:\n%s", view)
	}

	step(t, m, press("n"))
	if m.modal != modalMint {
		t.Fatal("n did not open the mint modal")
	}
	step(t, m, press("p"))
	if m.window != Window5m || m.input.Value() != "p" {
		t.Fatal("the mint modal should absorb keys that the cockpit uses globally")
	}
	step(t, m, press("esc"))
	step(t, m, press("n"))
	for _, r := range []string{"l", "a", "b"} {
		step(t, m, press(r))
	}
	if m.input.Value() != "lab" {
		t.Fatalf("name = %q", m.input.Value())
	}
	cmd := step(t, m, press("enter"))
	if cmd == nil {
		t.Fatal("enter did not mint")
	}
	minted, ok := cmd().(mintResultMsg)
	if !ok || minted.err != nil {
		t.Fatalf("mint result %#v", minted)
	}
	step(t, m, minted)
	shown := viewOf(m)
	if !strings.Contains(shown, "KEY MINTED") || !strings.Contains(shown, "sk-pnp-testsecret") {
		t.Fatalf("secret was not shown once:\n%s", shown)
	}
	if admin.lastSpec.Name != "lab" || admin.lastSpec.RPM != defaultRPM || admin.lastSpec.TPM != defaultTPM {
		t.Fatalf("spec = %+v", admin.lastSpec)
	}
	step(t, m, press("esc"))
	if m.modal != modalNone || m.minted.Secret != "" {
		t.Fatal("esc did not clear the secret")
	}
	if strings.Contains(viewOf(m), "testsecret") {
		t.Fatal("secret remained on screen")
	}

	step(t, m, press("n"))
	empty := step(t, m, press("enter"))
	if empty != nil || m.modal != modalMint || !strings.Contains(m.notice, "required") {
		t.Fatal("empty name should stay in the mint modal")
	}
	step(t, m, press("esc"))

	step(t, m, press("x"))
	if m.modal != modalRevoke || !strings.Contains(viewOf(m), "REVOKE API KEY") {
		t.Fatalf("revoke modal missing:\n%s", viewOf(m))
	}
	step(t, m, press("n"))
	if m.modal != modalNone || len(admin.revoked) != 0 {
		t.Fatal("n should cancel revoke")
	}
	step(t, m, press("x"))
	revoke := step(t, m, press("y"))
	revoked, ok := revoke().(revokeResultMsg)
	if !ok || revoked.err != nil || revoked.id != "key_1" {
		t.Fatalf("revoke result %#v", revoked)
	}
	step(t, m, revoked)
	if len(admin.revoked) != 1 || !strings.Contains(m.notice, "key revoked") {
		t.Fatalf("notice %q revoked %#v", m.notice, admin.revoked)
	}

	step(t, m, press("down"))
	step(t, m, press("x"))
	if m.modal != modalNone || !strings.Contains(m.notice, "already revoked") {
		t.Fatalf("revoked key notice = %q modal %d", m.notice, m.modal)
	}
}

func TestKeysReadOnlyAndMintError(t *testing.T) {
	m := newCockpit(t, nil, nil)
	step(t, m, snapshotMsg{snap: richSnapshot()})
	step(t, m, press("3"))
	if !strings.Contains(viewOf(m), "read-only") {
		t.Fatalf("read-only hint missing:\n%s", viewOf(m))
	}
	step(t, m, press("n"))
	if m.modal != modalNone || !strings.Contains(m.notice, "unavailable") {
		t.Fatalf("readonly mint modal %d notice %q", m.modal, m.notice)
	}

	admin := &fakeAdmin{mintErr: errors.New("store rejected sk-pnp-testsecret")}
	m = newCockpit(t, nil, admin)
	step(t, m, press("3"))
	step(t, m, press("n"))
	step(t, m, press("a"))
	cmd := step(t, m, press("enter"))
	step(t, m, cmd())
	if strings.Contains(m.notice, "testsecret") || strings.Contains(viewOf(m), "testsecret") {
		t.Fatalf("mint error leaked the secret: %q\n%s", m.notice, viewOf(m))
	}
	if !strings.Contains(m.notice, "••••") {
		t.Fatalf("notice = %q", m.notice)
	}
}

func TestHardwareSlotsAndLogs(t *testing.T) {
	m := newCockpit(t, nil, nil)
	step(t, m, snapshotMsg{snap: richSnapshot()})
	step(t, m, press("4"))
	hw := viewOf(m)
	for _, needle := range []string{"RTX 3090", "cpu 37.5%", "SLOTS", "processing", "128/4096", "qwen4"} {
		if !strings.Contains(hw, needle) {
			t.Fatalf("hardware missing %q:\n%s", needle, hw)
		}
	}
	step(t, m, press("down"))
	if m.slotCursor != 1 {
		t.Fatalf("slot cursor = %d", m.slotCursor)
	}
	step(t, m, press("g"))
	if m.slotCursor != 0 {
		t.Fatal("g did not return to the first slot")
	}

	step(t, m, snapshotMsg{snap: Snapshot{At: fixedAt(), SlotsError: "scrape sk-pnp-testsecret"}})
	if strings.Contains(m.snap.SlotsError, "testsecret") || strings.Contains(viewOf(m), "testsecret") {
		t.Fatal("slots error leaked a secret")
	}
	if !strings.Contains(viewOf(m), "Slot table unavailable") {
		t.Fatalf("slots error view:\n%s", viewOf(m))
	}

	step(t, m, snapshotMsg{snap: richSnapshot()})
	step(t, m, press("5"))
	if m.logCursor != 2 {
		t.Fatalf("log tail cursor = %d", m.logCursor)
	}
	logs := viewOf(m)
	if !strings.Contains(logs, "probe failed") || strings.Contains(logs, "testsecret") {
		t.Fatalf("log view did not redact:\n%s", logs)
	}
	if !strings.Contains(logs, "sk-pnp-••••") {
		t.Fatal("log row missing the redaction marker")
	}
	step(t, m, press("up"))
	if m.logCursor != 1 {
		t.Fatal("up did not leave the tail")
	}
	step(t, m, snapshotMsg{snap: richSnapshot()})
	if m.logCursor != 1 {
		t.Fatal("a scrolled log view should not jump back to the tail")
	}
	step(t, m, press("end"))
	step(t, m, snapshotMsg{snap: func() Snapshot {
		snap := richSnapshot()
		snap.Logs = append(snap.Logs, LogEntry{At: fixedAt().Add(time.Second), Level: "info", Source: "proxy", Message: "still up"})
		return snap
	}()})
	if m.logCursor != len(m.filteredLogs())-1 {
		t.Fatalf("tail follow cursor = %d of %d", m.logCursor, len(m.filteredLogs()))
	}

	step(t, m, press("f"))
	if m.logFilter != "hw" {
		t.Fatalf("first filter = %q", m.logFilter)
	}
	filtered := viewOf(m)
	if strings.Contains(filtered, "listening") || !strings.Contains(filtered, "probe failed") {
		t.Fatalf("hw filter view:\n%s", filtered)
	}
	step(t, m, press("f"))
	if m.logFilter != "proxy" {
		t.Fatalf("second filter = %q", m.logFilter)
	}
	step(t, m, press("f"))
	if m.logFilter != "worker" {
		t.Fatalf("third filter = %q", m.logFilter)
	}
	step(t, m, press("f"))
	if m.logFilter != "" {
		t.Fatalf("filter did not wrap to all: %q", m.logFilter)
	}
}

func TestResizeKeepsEveryTabInsideTheFrame(t *testing.T) {
	m := newCockpit(t, nil, &fakeAdmin{secret: "sk-pnp-testsecret"})
	step(t, m, snapshotMsg{snap: richSnapshot()})
	sizes := []tea.WindowSizeMsg{
		{Width: 100, Height: 36},
		{Width: 48, Height: 14},
		{Width: 24, Height: 8},
		{Width: 8, Height: 4},
		{Width: 1, Height: 1},
	}
	tabs := []string{"1", "2", "3", "4", "5"}
	for _, size := range sizes {
		step(t, m, size)
		for _, tab := range tabs {
			step(t, m, press(tab))
			assertFrame(t, viewOf(m), size.Width, size.Height)
		}
	}
	step(t, m, tea.WindowSizeMsg{Width: 100, Height: 36})
	step(t, m, press("3"))
	step(t, m, press("n"))
	assertFrame(t, viewOf(m), 100, 36)
	if !strings.Contains(viewOf(m), "MINT API KEY") {
		t.Fatalf("mint modal missing after resize:\n%s", viewOf(m))
	}
}

func TestPollErrorKeepsLastGoodFrame(t *testing.T) {
	root := errors.New("dial refused")
	src := &fakeSource{err: root}
	m := newCockpit(t, src, nil)
	m.loading = false
	step(t, m, tickMsg(fixedAt()))
	if !m.loading {
		t.Fatal("tick should start a fetch when idle")
	}
	failed := m.fetchCmd()().(snapshotMsg)
	if !errors.Is(failed.err, root) {
		t.Fatalf("wrapped err = %v", failed.err)
	}
	step(t, m, failed)
	if m.received || !strings.Contains(viewOf(m), "telemetry offline") {
		t.Fatalf("offline view:\n%s", viewOf(m))
	}

	step(t, m, snapshotMsg{snap: richSnapshot()})
	if !m.received || !strings.Contains(viewOf(m), "127.0.0.1:8081") {
		t.Fatal("good snapshot did not render")
	}
	step(t, m, snapshotMsg{err: errors.New("blip sk-pnp-testsecret")})
	view := viewOf(m)
	if !strings.Contains(view, "127.0.0.1:8081") || strings.Contains(view, "testsecret") || !strings.Contains(view, "••••") {
		t.Fatalf("error frame lost data or leaked a secret:\n%s", view)
	}

	blocking := &fakeSource{block: true}
	m = newCockpit(t, blocking, nil)
	m.opts.RequestTimeout = 20 * time.Millisecond
	timed := m.fetchCmd()().(snapshotMsg)
	if timed.err == nil || !errors.Is(timed.err, context.DeadlineExceeded) {
		t.Fatalf("timeout err = %v", timed.err)
	}
}

func TestPercentileMapIsCopied(t *testing.T) {
	m := newCockpit(t, nil, nil)
	pct := map[Window]PercentileSet{Window5m: {Requests: 4}}
	step(t, m, snapshotMsg{snap: Snapshot{At: fixedAt(), Percentiles: pct}})
	pct[Window5m] = PercentileSet{Requests: 99}
	if got := m.snap.PercentilesFor(Window5m).Requests; got != 4 {
		t.Fatalf("requests = %d, caller mutated the cockpit map", got)
	}
}
