package tui

import (
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
)

func updateHome(t *testing.T, m HomeModel, msg tea.Msg) (HomeModel, tea.Cmd) {
	t.Helper()
	next, cmd := m.Update(msg)
	updated, ok := next.(HomeModel)
	if !ok {
		t.Fatalf("home Update returned %T, want HomeModel", next)
	}
	return updated, cmd
}

func TestCoreRedactSecrets(t *testing.T) {
	got := coreRedactSecrets("token sk-pnp-supersecret and Bearer abcdefghijklmnop")
	if strings.Contains(got, "supersecret") || strings.Contains(got, "abcdefghijklmnop") {
		t.Fatalf("redaction failed: %s", got)
	}
	if coreRedactSecrets("llm.example.com") != "llm.example.com" {
		t.Fatal("redaction changed a hostname")
	}
}

func TestHomeModelDefaultsAndRender(t *testing.T) {
	m := NewHomeModel(HomeOptions{Theme: coreTestTheme()})
	if len(m.VisibleCommands()) != len(DefaultPaletteCommands()) {
		t.Fatalf("visible commands = %d, want %d", len(m.VisibleCommands()), len(DefaultPaletteCommands()))
	}
	if m.Cursor() != 0 {
		t.Fatalf("cursor = %d, want 0", m.Cursor())
	}
	view := m.View()
	if !view.AltScreen {
		t.Fatal("palette must use the alternate screen")
	}
	for _, needle := range []string{"Command Palette", "Initialize node", "Open live cockpit", "esc quit"} {
		if !strings.Contains(view.Content, needle) {
			t.Fatalf("view missing %q:\n%s", needle, view.Content)
		}
	}
}

func TestHomeModelFilterAndCommit(t *testing.T) {
	m := NewHomeModel(HomeOptions{Theme: coreTestTheme()})
	for _, r := range "doctor" {
		var cmd tea.Cmd
		m, cmd = updateHome(t, m, tea.KeyPressMsg{Code: r, Text: string(r)})
		if cmd == nil {
			t.Fatal("typing should return a textinput command")
		}
	}
	visible := m.VisibleCommands()
	if len(visible) != 1 || visible[0].ID != "doctor" {
		t.Fatalf("filtered commands = %+v, want only doctor", visible)
	}

	m, cmd := updateHome(t, m, coreKey("enter"))
	if cmd == nil {
		t.Fatal("enter should return a quit command")
	}
	selected, ok := m.Selected()
	if !ok || selected.ID != "doctor" {
		t.Fatalf("selected = %+v, %v; want doctor", selected, ok)
	}
	if !m.Quitting() {
		t.Fatal("palette should quit after committing a command")
	}
}

func TestHomeModelNavigationWraps(t *testing.T) {
	m := NewHomeModel(HomeOptions{Theme: coreTestTheme()})
	total := len(m.VisibleCommands())

	m, _ = updateHome(t, m, coreKey("up"))
	if m.Cursor() != total-1 {
		t.Fatalf("up from first cursor = %d, want %d", m.Cursor(), total-1)
	}
	m, _ = updateHome(t, m, coreKey("down"))
	if m.Cursor() != 0 {
		t.Fatalf("down from last cursor = %d, want 0", m.Cursor())
	}
	m, _ = updateHome(t, m, coreKey("end"))
	if m.Cursor() != total-1 {
		t.Fatalf("end cursor = %d, want %d", m.Cursor(), total-1)
	}
	m, _ = updateHome(t, m, coreKey("home"))
	if m.Cursor() != 0 {
		t.Fatalf("home cursor = %d, want 0", m.Cursor())
	}
}

func TestHomeModelNoMatchesAndQuit(t *testing.T) {
	m := NewHomeModel(HomeOptions{Theme: coreTestTheme()})
	m.SetFilter("zzzz-not-a-command")
	if len(m.VisibleCommands()) != 0 {
		t.Fatalf("expected no matches, got %+v", m.VisibleCommands())
	}
	if !strings.Contains(m.View().Content, "no commands match") {
		t.Fatalf("view missing empty-state: %s", m.View().Content)
	}
	m, cmd := updateHome(t, m, coreKey("enter"))
	if cmd != nil {
		t.Fatal("enter with no matches must not quit")
	}
	if _, ok := m.Selected(); ok {
		t.Fatal("no command should be selected")
	}

	m2 := NewHomeModel(HomeOptions{Theme: coreTestTheme()})
	m2, cmd = updateHome(t, m2, coreKey("esc"))
	if cmd == nil || !m2.Quitting() {
		t.Fatal("esc should request quit")
	}
}

func TestHomeModelFilterResetsCursor(t *testing.T) {
	m := NewHomeModel(HomeOptions{Theme: coreTestTheme()})
	m, _ = updateHome(t, m, coreKey("down"))
	m, _ = updateHome(t, m, coreKey("down"))
	if m.Cursor() == 0 {
		t.Fatal("navigation should leave the first row")
	}
	m, _ = updateHome(t, m, coreKey("d"))
	if m.Cursor() != 0 {
		t.Fatalf("cursor after filter edit = %d, want 0", m.Cursor())
	}
	if !strings.Contains(m.View().Content, "esc quit") {
		t.Fatal("footer must stay visible after filtering")
	}
}

func TestHomeModelResizeAndCustomCommands(t *testing.T) {
	m := NewHomeModel(HomeOptions{
		Theme: coreTestTheme(),
		Commands: []PaletteCommand{
			{ID: "custom", Title: "Custom", Description: "Only entry", Category: "Test"},
		},
		Width:  40,
		Height: 10,
	})
	m, _ = updateHome(t, m, tea.WindowSizeMsg{Width: 20, Height: 4})
	if m.width < 40 || m.height < 8 {
		t.Fatalf("dimensions not clamped: %dx%d", m.width, m.height)
	}
	if got := m.VisibleCommands(); len(got) != 1 || got[0].ID != "custom" {
		t.Fatalf("custom commands = %+v", got)
	}
	if !strings.Contains(m.View().Content, "Custom") {
		t.Fatal("custom command missing from view")
	}
}
