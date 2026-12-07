package top

import (
	"charm.land/bubbles/v2/textinput"
	"charm.land/lipgloss/v2"
	"github.com/IMisbahk/plug-and-play/internal/tui"
)

// styles derives every cockpit style from the shared tui.Theme contract so the
// cockpit cannot drift from the rest of the TUI layer.
type styles struct {
	title     lipgloss.Style
	muted     lipgloss.Style
	accent    lipgloss.Style
	success   lipgloss.Style
	warning   lipgloss.Style
	danger    lipgloss.Style
	tab       lipgloss.Style
	tabActive lipgloss.Style
	column    lipgloss.Style
	selected  lipgloss.Style
	separator lipgloss.Style
	panel     lipgloss.Style
	panelHead lipgloss.Style
	modal     lipgloss.Style
	modalHead lipgloss.Style
	hint      lipgloss.Style
	label     lipgloss.Style
	value     lipgloss.Style
}

func newStyles(theme tui.Theme) styles {
	panel := theme.Border.Padding(0, 1)
	if c := theme.Muted.GetForeground(); c != nil {
		panel = panel.BorderForeground(c)
	}
	modal := theme.Border.Padding(1, 2)
	if c := theme.Accent.GetForeground(); c != nil {
		modal = modal.BorderForeground(c)
	}
	return styles{
		title:     theme.Title,
		muted:     theme.Muted,
		accent:    theme.Accent.Bold(true),
		success:   theme.Success,
		warning:   theme.Warning,
		danger:    theme.Error,
		tab:       theme.Muted,
		tabActive: theme.Accent.Bold(true).Underline(true),
		column:    theme.Muted.Bold(true),
		selected:  theme.Accent.Bold(true),
		separator: theme.Muted,
		panel:     panel,
		panelHead: theme.Accent.Bold(true),
		modal:     modal,
		modalHead: theme.Accent.Bold(true),
		hint:      theme.Muted,
		label:     theme.Muted,
		value:     theme.Title,
	}
}

// inputStyles keeps the mint dialog visually tied to the theme.
func inputStyles(theme tui.Theme) textinput.Styles {
	s := textinput.DefaultDarkStyles()
	if theme.Title.GetForeground() != nil {
		s.Focused.Text = theme.Title
	}
	if theme.Muted.GetForeground() != nil {
		s.Focused.Placeholder = theme.Muted
		s.Blurred.Placeholder = theme.Muted
	}
	if theme.Accent.GetForeground() != nil {
		s.Cursor.Color = theme.Accent.GetForeground()
	}
	return s
}

// badge picks a semantic style for a health or status token.
func (s styles) badge(ok bool) lipgloss.Style {
	if ok {
		return s.success.Bold(true)
	}
	return s.danger.Bold(true)
}

// level picks a semantic style for a log level.
func (s styles) level(level string) lipgloss.Style {
	switch level {
	case "error", "fatal", "panic":
		return s.danger
	case "warn", "warning":
		return s.warning
	case "debug", "trace":
		return s.muted
	default:
		return s.value
	}
}
