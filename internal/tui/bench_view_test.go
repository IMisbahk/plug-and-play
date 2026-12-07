package tui

import (
	"strings"
	"testing"
)

func TestBenchViewSortSelectionAndSecrets(t *testing.T) {
	m := NewBenchViewModel(BenchViewOptions{
		Theme: coreTestTheme(),
		Results: []BenchResult{
			{Label: "cold", Model: "Qwen4", Requests: 8, TTFTms: 140, TokensPerSec: 22, P50ms: 80, P95ms: 160, P99ms: 240, Status: BenchComplete},
			{Label: "warm", Model: "Qwen4", Requests: 8, TTFTms: 40, TokensPerSec: 91, P50ms: 30, P95ms: 55, P99ms: 70, Errors: 1, Status: BenchComplete, Note: "cache hit sk-pnp-supersecret"},
		},
	})
	if !m.View().AltScreen {
		t.Fatal("bench view must use the alternate screen")
	}
	content := m.View().Content
	for _, needle := range []string{"pnp bench", "TTFT", "P99", "cold", "22.0", "WAITING"} {
		if !strings.Contains(content, needle) && needle != "WAITING" {
			t.Fatalf("view missing %q:\n%s", needle, content)
		}
	}
	if strings.Contains(content, "sk-pnp-supersecret") {
		t.Fatal("bench note rendered a secret")
	}
	if strings.Contains(content, "WAITING") {
		t.Fatal("a populated table should not say it is waiting for a sample")
	}

	selected, ok := m.SelectedResult()
	if !ok || selected.Label != "cold" {
		t.Fatalf("selected = %+v", selected)
	}
	m, _ = updateCore[BenchViewModel](t, m, coreKey("j"))
	selected, ok = m.SelectedResult()
	if !ok || selected.Label != "warm" {
		t.Fatalf("after j selected = %+v", selected)
	}
	if !strings.Contains(m.View().Content, "[redacted]") {
		t.Fatal("selected note should show the redacted cache message")
	}

	m, _ = updateCore[BenchViewModel](t, m, coreKey("s"))
	if !m.SortedBySpeed() {
		t.Fatal("s should sort by tokens per second")
	}
	ordered := m.Results()
	if len(ordered) != 2 || ordered[0].TokensPerSec < ordered[1].TokensPerSec {
		t.Fatalf("order = %+v", ordered)
	}
	if !strings.Contains(m.View().Content, "original order") {
		t.Fatal("sort hint did not flip")
	}
	m, _ = updateCore[BenchViewModel](t, m, coreKey("s"))
	if m.SortedBySpeed() || m.Results()[0].Label != "cold" {
		t.Fatal("second s should restore the original order")
	}

	m, _ = updateCore[BenchViewModel](t, m, coreKey("G"))
	if selected, _ = m.SelectedResult(); selected.Label != "warm" {
		t.Fatalf("bottom selected %+v", selected)
	}
	m, _ = updateCore[BenchViewModel](t, m, coreKey("g"))
	if selected, _ = m.SelectedResult(); selected.Label != "cold" {
		t.Fatalf("top selected %+v", selected)
	}
}

func TestBenchViewTuneSnapshot(t *testing.T) {
	m := NewBenchViewModel(BenchViewOptions{Theme: coreTestTheme(), Mode: BenchModeTune, Title: "Nightly"})
	if !strings.Contains(m.View().Content, "Waiting for the first streaming sample") {
		t.Fatalf("empty tune view:\n%s", m.View().Content)
	}
	m.ApplySnapshot(BenchSnapshot{
		Mode: BenchModeTune, Phase: "sweep", Progress: 1.4, Running: true,
		Err: "upstream Bearer sk-pnp-supersecret",
		Results: []BenchResult{
			{Label: "moe-4", MoE: "4", MTP: "off", TokensPerSec: 30, P95ms: 1200, Errors: 0, Status: BenchRunning},
			{Label: "moe-8", MoE: "8", MTP: "3", TokensPerSec: 44, P95ms: 900, Errors: 2, Status: BenchFailed},
		},
	})
	if m.progress != 1 || !m.running || m.title != "Nightly" {
		t.Fatalf("progress=%v running=%v title=%s", m.progress, m.running, m.title)
	}
	content := m.View().Content
	for _, needle := range []string{"Nightly", "MOE", "MTP", "moe-8", "1.2s", "SWEEP", "[redacted]"} {
		if !strings.Contains(content, needle) {
			t.Fatalf("tune view missing %q:\n%s", needle, content)
		}
	}
	if strings.Contains(content, "sk-pnp-supersecret") {
		t.Fatal("tune error rendered a secret")
	}
	m, cmd := updateCore[BenchViewModel](t, m, coreKey("enter"))
	if cmd != nil || m.Quitting() {
		t.Fatal("enter must not close a running sweep")
	}
	m.ApplySnapshot(BenchSnapshot{Mode: BenchModeBench, Phase: "done", Progress: 1, Results: []BenchResult{{Label: "only", Status: BenchComplete, TokensPerSec: 10}}})
	if m.title != "Nightly" || m.mode != BenchModeBench {
		t.Fatalf("mode=%s title=%s", m.mode, m.title)
	}
	m, cmd = updateCore[BenchViewModel](t, m, coreKey("enter"))
	if cmd == nil || !m.Quitting() {
		t.Fatal("enter should close a finished bench")
	}
}

func TestBenchFormatting(t *testing.T) {
	if benchMS(0) != "—" || benchMS(1400) != "1.4s" || benchSpeed(12.34) != "12.3" || benchOrDash("  ") != "—" {
		t.Fatalf("format ms=%s speed=%s dash=%s", benchMS(1400), benchSpeed(12.34), benchOrDash("  "))
	}
}
