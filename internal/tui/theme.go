// Package tui contains the terminal user interface and shared visual tokens.
package tui

import (
	"os"

	"charm.land/lipgloss/v2"
	"golang.org/x/term"
)

// Theme holds semantic styles shared by terminal views.
type Theme struct {
	Title, Accent, Muted, Success, Warning, Error, Border lipgloss.Style
}

// NewTheme creates the shared adaptive palette.
func NewTheme(dark bool) Theme {
	fg, muted := "#262626", "#666666"
	if dark {
		fg, muted = "#EEEEEE", "#AAAAAA"
	}
	return Theme{
		Title:   lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color(fg)),
		Accent:  lipgloss.NewStyle().Foreground(lipgloss.Color("#875FFF")),
		Muted:   lipgloss.NewStyle().Foreground(lipgloss.Color(muted)),
		Success: lipgloss.NewStyle().Foreground(lipgloss.Color("#00A86B")),
		Warning: lipgloss.NewStyle().Foreground(lipgloss.Color("#D78700")),
		Error:   lipgloss.NewStyle().Foreground(lipgloss.Color("#D75F5F")),
		Border:  lipgloss.NewStyle().Border(lipgloss.RoundedBorder()),
	}
}

const (
	BadgeFast    = "[FAST]"
	BadgeOffload = "[OK · OFFLOAD]"
	BadgeTooBig  = "[TOO BIG]"
	BadgeMTP     = "[MTP ON]"
)

// Interactive reports whether prompts and terminal styling are safe.
func Interactive(jsonOutput bool, in, out *os.File) bool {
	return !jsonOutput && in != nil && out != nil && term.IsTerminal(int(in.Fd())) && term.IsTerminal(int(out.Fd()))
}
