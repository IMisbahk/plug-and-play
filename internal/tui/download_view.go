package tui

import (
	"fmt"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
)

// ShardState mirrors the per-file state of a resumable GGUF download.
type ShardState int

const (
	ShardQueued ShardState = iota
	ShardDownloading
	ShardVerifying
	ShardDone
	ShardFailed
	ShardPaused
)

// Label returns a short human label for the shard state.
func (s ShardState) Label() string {
	switch s {
	case ShardDownloading:
		return "downloading"
	case ShardVerifying:
		return "verifying"
	case ShardDone:
		return "done"
	case ShardFailed:
		return "failed"
	case ShardPaused:
		return "paused"
	default:
		return "queued"
	}
}

// DownloadPhase is the aggregate transfer phase.
type DownloadPhase int

const (
	DownloadQueued DownloadPhase = iota
	DownloadRunning
	DownloadPaused
	DownloadVerifying
	DownloadComplete
	DownloadFailed
)

// Label returns a short human label for the transfer phase.
func (p DownloadPhase) Label() string {
	switch p {
	case DownloadRunning:
		return "downloading"
	case DownloadPaused:
		return "paused"
	case DownloadVerifying:
		return "verifying"
	case DownloadComplete:
		return "complete"
	case DownloadFailed:
		return "failed"
	default:
		return "queued"
	}
}

// ShardProgress describes one GGUF shard. Byte counts are cumulative and safe
// to snapshot from the downloader without blocking the render loop.
type ShardProgress struct {
	Name       string
	Downloaded int64
	Total      int64
	State      ShardState
	Err        string
}

// DownloadSnapshot is an immutable view of the multi-shard downloader.
type DownloadSnapshot struct {
	Repo        string
	Model       string
	Quant       string
	Destination string
	Phase       DownloadPhase
	Shards      []ShardProgress
	SpeedBPS    float64
	ETASeconds  int64
	Err         string
}

// DownloadSnapshotMsg delivers a new immutable snapshot to the view.
type DownloadSnapshotMsg struct{ Snapshot DownloadSnapshot }

// DownloadViewOptions configures the downloader progress UI.
type DownloadViewOptions struct {
	Theme  Theme
	Width  int
	Height int
	Cancel func() tea.Cmd
	Pause  func() tea.Cmd
	Resume func() tea.Cmd
	Retry  func() tea.Cmd
}

// DownloadViewModel renders aggregate and per-shard progress.
type DownloadViewModel struct {
	theme    Theme
	width    int
	height   int
	snapshot DownloadSnapshot

	cancel func() tea.Cmd
	pause  func() tea.Cmd
	resume func() tea.Cmd
	retry  func() tea.Cmd

	cancelled bool
	quitting  bool
}

// NewDownloadViewModel builds the downloader view.
func NewDownloadViewModel(opts DownloadViewOptions) DownloadViewModel {
	theme := coreTheme(opts.Theme)
	width, height := opts.Width, opts.Height
	if width <= 0 {
		width = 88
	}
	if height <= 0 {
		height = 26
	}
	return DownloadViewModel{
		theme:    theme,
		width:    width,
		height:   height,
		snapshot: DownloadSnapshot{Phase: DownloadQueued, Shards: nil},
		cancel:   opts.Cancel,
		pause:    opts.Pause,
		resume:   opts.Resume,
		retry:    opts.Retry,
	}
}

// Init implements tea.Model.
func (m DownloadViewModel) Init() tea.Cmd { return nil }

// Update implements tea.Model.
func (m DownloadViewModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = coreMaxInt(50, msg.Width)
		m.height = coreMaxInt(10, msg.Height)
		return m, nil

	case DownloadSnapshotMsg:
		m.snapshot = redactDownloadSnapshot(msg.Snapshot)
		return m, nil

	case tea.KeyPressMsg:
		switch msg.String() {
		case "ctrl+c", "q", "esc":
			if m.snapshot.Phase == DownloadComplete || m.snapshot.Phase == DownloadFailed {
				m.quitting = true
				return m, tea.Quit
			}
			m.cancelled = true
			m.quitting = true
			if m.cancel != nil {
				return m, tea.Batch(m.cancel(), tea.Quit)
			}
			return m, tea.Quit
		case "p":
			switch m.snapshot.Phase {
			case DownloadRunning, DownloadQueued:
				if m.pause != nil {
					return m, m.pause()
				}
			case DownloadPaused:
				if m.resume != nil {
					return m, m.resume()
				}
			}
			return m, nil
		case "r":
			if m.snapshot.Phase == DownloadFailed && m.retry != nil {
				return m, m.retry()
			}
			return m, nil
		case "enter":
			if m.snapshot.Phase == DownloadComplete || m.snapshot.Phase == DownloadFailed {
				m.quitting = true
				return m, tea.Quit
			}
			return m, nil
		}
	}
	return m, nil
}

// View implements tea.Model.
func (m DownloadViewModel) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "pnp · Download"
	return v
}

// Snapshot returns the latest snapshot.
func (m DownloadViewModel) Snapshot() DownloadSnapshot { return m.snapshot }

// Percent returns aggregate download progress in [0, 1].
func (m DownloadViewModel) Percent() float64 { return downloadSnapshotPercent(m.snapshot) }

// Cancelled reports whether the operator cancelled the transfer.
func (m DownloadViewModel) Cancelled() bool { return m.cancelled }

// Done reports terminal completion or failure.
func (m DownloadViewModel) Done() bool {
	return m.snapshot.Phase == DownloadComplete || m.snapshot.Phase == DownloadFailed
}

// Quitting reports whether the view asked to exit.
func (m DownloadViewModel) Quitting() bool { return m.quitting }

func (m DownloadViewModel) render() string {
	snap := m.snapshot
	title := snap.Model
	if title == "" {
		title = snap.Repo
	}
	if title == "" {
		title = "GGUF download"
	}
	meta := strings.TrimSpace(strings.Join([]string{snap.Repo, snap.Quant}, " · "))

	phase := snap.Phase.Label()
	phaseStyle := m.theme.Accent
	switch snap.Phase {
	case DownloadComplete:
		phaseStyle = m.theme.Success
	case DownloadFailed:
		phaseStyle = m.theme.Error
	case DownloadPaused:
		phaseStyle = m.theme.Warning
	}

	lines := []string{
		m.theme.Title.Render(title),
		m.theme.Muted.Render(meta),
		"",
		phaseStyle.Render(strings.ToUpper(phase)) +
			"  " + m.theme.Muted.Render(fmt.Sprintf("%d shard(s) · %s/s · ETA %s",
			len(snap.Shards), downloadRate(snap.SpeedBPS), downloadETA(snap.ETASeconds))),
	}

	barWidth := coreClampInt(m.width-12, 16, 60)
	pct := downloadSnapshotPercent(snap)
	lines = append(lines,
		downloadBar(pct, barWidth, m.theme.Accent),
		" "+m.theme.Muted.Render(fmt.Sprintf("%s / %s", downloadBytes(downloadDownloaded(snap)), downloadBytes(downloadTotal(snap)))),
	)
	if snap.Err != "" {
		lines = append(lines, "", m.theme.Error.Render(snap.Err))
	}
	lines = append(lines, "")

	if len(snap.Shards) == 0 {
		lines = append(lines, m.theme.Muted.Render("Waiting for the HF tree resolver to enumerate shards…"))
	} else {
		maxShards := coreMaxInt(3, m.height-12)
		shown := snap.Shards
		extra := 0
		if len(shown) > maxShards {
			extra = len(shown) - maxShards
			shown = shown[:maxShards]
		}
		rowWidth := coreClampInt(m.width-16, 14, 52)
		for _, shard := range shown {
			lines = append(lines, m.renderShard(shard, rowWidth))
		}
		if extra > 0 {
			lines = append(lines, m.theme.Muted.Render(fmt.Sprintf("… %d more shard(s)", extra)))
		}
	}

	if snap.Destination != "" {
		lines = append(lines, "", m.theme.Muted.Render("→ "+snap.Destination))
	}

	footer := "p pause/resume · q cancel"
	switch snap.Phase {
	case DownloadComplete:
		footer = "enter close · verify complete"
	case DownloadFailed:
		footer = "r retry · enter close"
	}
	lines = append(lines, "", m.theme.Muted.Render(footer))
	return m.theme.Border.Width(m.width).Padding(1, 2).Render(strings.Join(lines, "\n"))
}

func (m DownloadViewModel) renderShard(shard ShardProgress, barWidth int) string {
	icon := "○"
	style := m.theme.Muted
	switch shard.State {
	case ShardDownloading:
		icon, style = "↓", m.theme.Accent
	case ShardVerifying:
		icon, style = "⋯", m.theme.Warning
	case ShardDone:
		icon, style = "✓", m.theme.Success
	case ShardFailed:
		icon, style = "✗", m.theme.Error
	case ShardPaused:
		icon, style = "‖", m.theme.Warning
	}

	name := downloadTruncate(shard.Name, coreMaxInt(12, m.width/4))
	percent := downloadShardPercent(shard)
	state := shard.State.Label()
	if shard.State == ShardFailed && shard.Err != "" {
		state = shard.Err
	}
	detail := fmt.Sprintf("%s %s · %s", downloadBytes(shard.Downloaded), downloadBytes(shard.Total), state)
	return fmt.Sprintf("%s %-*s %s %s",
		style.Render(icon),
		coreMaxInt(12, m.width/4), name,
		downloadBar(percent, barWidth, style),
		m.theme.Muted.Render(detail),
	)
}

func downloadSnapshotPercent(snap DownloadSnapshot) float64 {
	if snap.Phase == DownloadComplete {
		return 1
	}
	total := downloadTotal(snap)
	if total > 0 {
		return coreClampFloat(float64(downloadDownloaded(snap))/float64(total), 0, 1)
	}
	if len(snap.Shards) == 0 {
		return 0
	}
	var sum float64
	for _, shard := range snap.Shards {
		sum += downloadShardPercent(shard)
	}
	return sum / float64(len(snap.Shards))
}

func downloadShardPercent(shard ShardProgress) float64 {
	if shard.Total <= 0 {
		return 0
	}
	return coreClampFloat(float64(shard.Downloaded)/float64(shard.Total), 0, 1)
}

func downloadDownloaded(snap DownloadSnapshot) int64 {
	var total int64
	for _, shard := range snap.Shards {
		total += shard.Downloaded
	}
	return total
}

func downloadTotal(snap DownloadSnapshot) int64 {
	var total int64
	for _, shard := range snap.Shards {
		total += shard.Total
	}
	return total
}

func downloadBar(percent float64, width int, style lipgloss.Style) string {
	percent = coreClampFloat(percent, 0, 1)
	if width < 4 {
		width = 4
	}
	filled := int(float64(width)*percent + 0.5)
	if filled > width {
		filled = width
	}
	return style.Render(strings.Repeat("█", filled)) + strings.Repeat("░", width-filled)
}

func downloadBytes(n int64) string {
	if n <= 0 {
		return "0 B"
	}
	const (
		kib = 1024
		mib = 1024 * kib
		gib = 1024 * mib
	)
	switch {
	case n >= gib:
		return fmt.Sprintf("%.2f GiB", float64(n)/gib)
	case n >= mib:
		return fmt.Sprintf("%.1f MiB", float64(n)/mib)
	case n >= kib:
		return fmt.Sprintf("%.1f KiB", float64(n)/kib)
	default:
		return fmt.Sprintf("%d B", n)
	}
}

func downloadRate(bytesPerSecond float64) string {
	if bytesPerSecond <= 0 {
		return "—"
	}
	return downloadBytes(int64(bytesPerSecond))
}

func downloadETA(seconds int64) string {
	if seconds <= 0 {
		return "—"
	}
	if seconds >= 3600 {
		return fmt.Sprintf("%dh%02dm", seconds/3600, (seconds%3600)/60)
	}
	if seconds >= 60 {
		return fmt.Sprintf("%dm%02ds", seconds/60, seconds%60)
	}
	return fmt.Sprintf("%ds", seconds)
}

func downloadTruncate(s string, limit int) string {
	if limit <= 0 || len(s) <= limit {
		return s
	}
	if limit <= 1 {
		return s[:limit]
	}
	return s[:limit-1] + "…"
}

func redactDownloadSnapshot(snap DownloadSnapshot) DownloadSnapshot {
	snap.Err = coreRedactSecrets(snap.Err)
	snap.Shards = append([]ShardProgress(nil), snap.Shards...)
	for i := range snap.Shards {
		snap.Shards[i].Err = coreRedactSecrets(snap.Shards[i].Err)
	}
	return snap
}

func coreClampFloat(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
