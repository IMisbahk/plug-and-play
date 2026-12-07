package tui

import (
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
)

func TestDoctorViewSnapshotAnimationAndSecrets(t *testing.T) {
	reruns := 0
	m := NewDoctorViewModel(DoctorViewOptions{Theme: coreTestTheme()})
	if len(m.Checks()) != len(DefaultDoctorChecks()) {
		t.Fatalf("default checks = %d", len(m.Checks()))
	}
	if cmd := m.Init(); cmd == nil {
		t.Fatal("an in-flight checklist should schedule a tick")
	}
	if !m.View().AltScreen || !strings.Contains(m.View().Content, "GPU") || !strings.Contains(m.View().Content, "RUNNING") {
		t.Fatalf("default view:\n%s", m.View().Content)
	}

	m, cmd := updateCore[DoctorViewModel](t, m, DoctorTickMsg{})
	if m.frame == 0 || cmd == nil {
		t.Fatal("tick should advance the spinner and reschedule")
	}

	secret := "sk-pnp-supersecret"
	m, _ = updateCore[DoctorViewModel](t, m, DoctorSnapshotMsg{Snapshot: DoctorSnapshot{
		Complete: false,
		Err:      "probe failed " + secret,
		Checks: []DoctorCheck{
			{ID: "gpu", Name: "GPU", State: DoctorOK, Duration: 20 * time.Millisecond, Detail: "RTX 3090"},
			{ID: "dns", Name: "DNS", State: DoctorRunning, Detail: "llm.example.com"},
			{ID: "auth", Name: "Auth", State: DoctorFail, Critical: true, Detail: "rejected " + secret, Hint: "rotate the key"},
			{ID: "tls", Name: "TLS", State: DoctorWarn, Detail: "certificate expires soon"},
			{ID: "docker", Name: "Docker", State: DoctorSkipped},
		},
	}})
	ok, warn, fail, pending := m.Counts()
	if ok != 1 || warn != 1 || fail != 1 || pending != 1 {
		t.Fatalf("counts ok=%d warn=%d fail=%d pending=%d", ok, warn, fail, pending)
	}
	content := m.View().Content
	for _, needle := range []string{"ATTENTION", "RTX 3090", "hint: rotate the key", "20ms", "[redacted]", "q quit"} {
		if !strings.Contains(content, needle) {
			t.Fatalf("view missing %q:\n%s", needle, content)
		}
	}
	if strings.Contains(content, secret) {
		t.Fatal("doctor view rendered a secret")
	}

	m, _ = updateCore[DoctorViewModel](t, m, DoctorSnapshotMsg{Snapshot: DoctorSnapshot{
		Complete: true,
		Checks: []DoctorCheck{
			{ID: "gpu", Name: "GPU", State: DoctorOK},
			{ID: "disk", Name: "Disk", State: DoctorWarn, Detail: "low space"},
		},
	}})
	if !m.Complete() {
		t.Fatal("snapshot did not complete")
	}
	m, cmd = updateCore[DoctorViewModel](t, m, DoctorTickMsg{})
	if cmd != nil {
		t.Fatal("a finished run must stop the spinner")
	}
	if !strings.Contains(m.View().Content, "PASS WITH WARNINGS") || !strings.Contains(m.View().Content, "enter close") {
		t.Fatalf("finished view:\n%s", m.View().Content)
	}

	m = NewDoctorViewModel(DoctorViewOptions{
		Theme: coreTestTheme(),
		Rerun: func() tea.Cmd {
			return func() tea.Msg { reruns++; return nil }
		},
		Checks: []DoctorCheck{{ID: "gpu", Name: "GPU", State: DoctorOK}},
	})
	m, _ = updateCore[DoctorViewModel](t, m, DoctorSnapshotMsg{Snapshot: DoctorSnapshot{Complete: true, Checks: m.Checks()}})
	m, cmd = updateCore[DoctorViewModel](t, m, coreKey("r"))
	if m.Complete() || cmd == nil {
		t.Fatal("r should restart the run")
	}
	if batch, ok := cmd().(tea.BatchMsg); ok {
		for _, inner := range batch {
			if inner != nil {
				_ = inner()
			}
		}
	}
	if reruns != 1 {
		t.Fatalf("reruns = %d", reruns)
	}
}

func TestDoctorViewEmptyQuit(t *testing.T) {
	m := NewDoctorViewModel(DoctorViewOptions{Theme: coreTestTheme(), Checks: []DoctorCheck{}})
	if len(m.Checks()) != 0 || !strings.Contains(m.View().Content, "No checks registered") {
		t.Fatal("explicit empty checklist should stay empty")
	}
	m, cmd := updateCore[DoctorViewModel](t, m, coreKey("q"))
	if cmd == nil || !m.Quitting() {
		t.Fatal("q should quit")
	}
}
