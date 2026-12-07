package tui

import (
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
)

func TestDownloadViewProgressAndControls(t *testing.T) {
	var paused, resumed, retried, cancelled bool
	m := NewDownloadViewModel(DownloadViewOptions{
		Theme: coreTestTheme(),
		Pause: func() tea.Cmd {
			return func() tea.Msg { paused = true; return nil }
		},
		Resume: func() tea.Cmd {
			return func() tea.Msg { resumed = true; return nil }
		},
		Retry: func() tea.Cmd {
			return func() tea.Msg { retried = true; return nil }
		},
		Cancel: func() tea.Cmd {
			return func() tea.Msg { cancelled = true; return nil }
		},
	})
	if !m.View().AltScreen {
		t.Fatal("download view must use the alternate screen")
	}
	if !strings.Contains(m.View().Content, "Waiting for the HF tree resolver") {
		t.Fatal("empty transfer should explain that shards are not known yet")
	}

	snap := DownloadSnapshot{
		Repo: "owner/Qwen", Model: "Qwen4", Quant: "IQ4_XS", Destination: "/var/lib/pnp/qwen",
		Phase: DownloadRunning, SpeedBPS: 2 * 1024 * 1024, ETASeconds: 75,
		Shards: []ShardProgress{
			{Name: "qwen-00001-of-00002.gguf", Downloaded: 512, Total: 1024, State: ShardDownloading},
			{Name: "qwen-00002-of-00002.gguf", Downloaded: 0, Total: 1024, State: ShardQueued, Err: "ignored sk-pnp-supersecret"},
		},
		Err: "range failed sk-pnp-supersecret",
	}
	m, _ = updateCore[DownloadViewModel](t, m, DownloadSnapshotMsg{Snapshot: snap})
	if m.Percent() != 0.25 {
		t.Fatalf("percent = %v", m.Percent())
	}
	if strings.Contains(m.Snapshot().Err, "sk-pnp-supersecret") || strings.Contains(m.Snapshot().Shards[1].Err, "sk-pnp-supersecret") {
		t.Fatal("snapshot retained a secret")
	}
	content := m.View().Content
	for _, needle := range []string{"Qwen4", "IQ4_XS", "DOWNLOADING", "qwen-00001", "2.0 MiB", "1m15s", "/var/lib/pnp/qwen", "[redacted]"} {
		if !strings.Contains(content, needle) {
			t.Fatalf("view missing %q:\n%s", needle, content)
		}
	}
	if strings.Contains(content, "sk-pnp-supersecret") {
		t.Fatal("download view rendered a secret")
	}

	m, cmd := updateCore[DownloadViewModel](t, m, coreKey("p"))
	if cmd == nil {
		t.Fatal("pause should return a command")
	}
	_ = cmd()
	if !paused {
		t.Fatal("pause command did not run")
	}

	m, _ = updateCore[DownloadViewModel](t, m, DownloadSnapshotMsg{Snapshot: DownloadSnapshot{Phase: DownloadPaused, Shards: snap.Shards}})
	m, cmd = updateCore[DownloadViewModel](t, m, coreKey("p"))
	_ = cmd()
	if !resumed {
		t.Fatal("paused p should resume")
	}

	m, _ = updateCore[DownloadViewModel](t, m, DownloadSnapshotMsg{Snapshot: DownloadSnapshot{Phase: DownloadFailed, Err: "checksum mismatch"}})
	m, cmd = updateCore[DownloadViewModel](t, m, coreKey("r"))
	_ = cmd()
	if !retried {
		t.Fatal("failed r should retry")
	}
	if m.Done() != true {
		t.Fatal("failed phase is terminal")
	}

	m, _ = updateCore[DownloadViewModel](t, m, DownloadSnapshotMsg{Snapshot: DownloadSnapshot{
		Phase: DownloadComplete,
		Shards: []ShardProgress{
			{Name: "weights.gguf", Downloaded: 10, Total: 10, State: ShardVerifying},
		},
	}})
	if m.Percent() != 1 || !m.Done() {
		t.Fatalf("complete percent=%v done=%v", m.Percent(), m.Done())
	}
	m, cmd = updateCore[DownloadViewModel](t, m, coreKey("q"))
	if cmd == nil || !m.Quitting() || m.Cancelled() {
		t.Fatal("closing a finished download must not cancel it")
	}

	running := NewDownloadViewModel(DownloadViewOptions{
		Theme:  coreTestTheme(),
		Cancel: func() tea.Cmd { return func() tea.Msg { cancelled = true; return nil } },
	})
	running, _ = updateCore[DownloadViewModel](t, running, DownloadSnapshotMsg{Snapshot: DownloadSnapshot{Phase: DownloadRunning}})
	running, cmd = updateCore[DownloadViewModel](t, running, coreKey("q"))
	if !running.Cancelled() || cmd == nil {
		t.Fatal("q during transfer should cancel")
	}
	if batch, ok := cmd().(tea.BatchMsg); ok {
		for _, inner := range batch {
			if inner != nil {
				_ = inner()
			}
		}
	}
	if !cancelled {
		t.Fatal("cancel command was not invoked")
	}
}

func TestDownloadFormatting(t *testing.T) {
	if downloadBytes(0) != "0 B" || downloadBytes(1536) != "1.5 KiB" || downloadETA(0) != "—" || downloadETA(3661) != "1h01m" {
		t.Fatalf("bytes/eta = %s %s %s %s", downloadBytes(0), downloadBytes(1536), downloadETA(0), downloadETA(3661))
	}
	if ShardVerifying.Label() != "verifying" || DownloadPaused.Label() != "paused" {
		t.Fatal("unexpected state labels")
	}
}
