package top

import (
	"fmt"
	"math"
	"regexp"
	"strings"
	"time"

	"github.com/charmbracelet/x/ansi"
)

// formatDuration renders a duration compactly and deterministically.
func formatDuration(d time.Duration) string {
	switch {
	case d <= 0:
		return "—"
	case d < time.Millisecond:
		return fmt.Sprintf("%.0fµs", float64(d)/float64(time.Microsecond))
	case d < time.Second:
		return fmt.Sprintf("%dms", d.Milliseconds())
	case d < time.Minute:
		return fmt.Sprintf("%.2fs", d.Seconds())
	case d < time.Hour:
		return fmt.Sprintf("%dm%02ds", int(d.Minutes()), int(d.Seconds())%60)
	default:
		return fmt.Sprintf("%dh%02dm", int(d.Hours()), int(d.Minutes())%60)
	}
}

// formatCount renders an integer with thousands separators.
func formatCount(n int64) string {
	neg := n < 0
	if neg {
		n = -n
	}
	s := fmt.Sprintf("%d", n)
	var b strings.Builder
	for i, r := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(r)
	}
	if neg {
		return "-" + b.String()
	}
	return b.String()
}

// formatBytes renders a byte count using binary units.
func formatBytes(n uint64) string {
	const (
		ki = 1 << 10
		mi = 1 << 20
		gi = 1 << 30
		ti = 1 << 40
	)
	switch {
	case n >= ti:
		return fmt.Sprintf("%.1fTiB", float64(n)/ti)
	case n >= gi:
		return fmt.Sprintf("%.1fGiB", float64(n)/gi)
	case n >= mi:
		return fmt.Sprintf("%.0fMiB", float64(n)/mi)
	case n >= ki:
		return fmt.Sprintf("%.0fKiB", float64(n)/ki)
	default:
		return fmt.Sprintf("%dB", n)
	}
}

// formatPct renders a 0..100 percentage.
func formatPct(v float64) string {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		v = 0
	}
	return fmt.Sprintf("%.1f%%", v)
}

// formatRate renders a tokens/second rate.
func formatRate(v float64) string {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		v = 0
	}
	return fmt.Sprintf("%.1f tok/s", v)
}

// formatFloat renders a fixed one-decimal number.
func formatFloat(v float64) string {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return "—"
	}
	return fmt.Sprintf("%.1f", v)
}

// formatClock renders an instant's wall clock time.
func formatClock(t time.Time) string {
	if t.IsZero() {
		return "—"
	}
	return t.Format("15:04:05")
}

// truncate shortens s to at most width terminal cells, adding an ellipsis.
func truncate(s string, width int) string {
	if width <= 0 {
		return ""
	}
	if ansi.StringWidth(s) <= width {
		return s
	}
	if width == 1 {
		return "…"
	}
	var b strings.Builder
	used := 0
	for _, r := range s {
		rw := ansi.StringWidth(string(r))
		if used+rw > width-1 {
			break
		}
		b.WriteRune(r)
		used += rw
	}
	b.WriteString("…")
	return b.String()
}

// pad truncates or right-pads s to exactly width terminal cells.
func pad(s string, width int) string {
	if width <= 0 {
		return ""
	}
	t := truncate(s, width)
	if n := ansi.StringWidth(t); n < width {
		t += strings.Repeat(" ", width-n)
	}
	return t
}

// padLeft truncates or left-pads s to exactly width terminal cells.
func padLeft(s string, width int) string {
	if width <= 0 {
		return ""
	}
	t := truncate(s, width)
	if n := ansi.StringWidth(t); n < width {
		t = strings.Repeat(" ", width-n) + t
	}
	return t
}

// clipBlock bounds a rendered block to width x height terminal cells. It is
// the final safety net so no view can overflow the alt-screen frame.
func clipBlock(s string, width, height int) string {
	if width < 0 {
		width = 0
	}
	if height < 0 {
		height = 0
	}
	lines := strings.Split(s, "\n")
	if len(lines) > height {
		lines = lines[:height]
	}
	for i, line := range lines {
		lines[i] = ansi.Truncate(line, width, "")
	}
	return strings.Join(lines, "\n")
}

// gauge renders a fixed-width utilisation bar plus a percentage label.
func gauge(frac float64, width int) string {
	if math.IsNaN(frac) || math.IsInf(frac, 0) {
		frac = 0
	}
	frac = math.Max(0, math.Min(1, frac))
	if width < 3 {
		width = 3
	}
	filled := int(math.Round(frac * float64(width)))
	if filled > width {
		filled = width
	}
	return strings.Repeat("█", filled) + strings.Repeat("░", width-filled)
}

// sanitiseRate guards chart input against NaN/Inf/negative samples.
func sanitiseRate(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		return 0
	}
	return v
}

var (
	secretAPIKeyRE = regexp.MustCompile(`sk-pnp-[A-Za-z0-9_-]{4,}`)
	secretHFRE     = regexp.MustCompile(`\bhf_[A-Za-z0-9]{8,}`)
	secretBearerRE = regexp.MustCompile(`(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}`)
)

// redactSecrets masks known credential shapes. Backends are expected to
// sanitize before handing data to the cockpit; this is defence in depth for
// the request drawer and multiplexed log viewer.
func redactSecrets(s string) string {
	if s == "" {
		return s
	}
	s = secretAPIKeyRE.ReplaceAllString(s, "sk-pnp-••••")
	s = secretHFRE.ReplaceAllString(s, "hf_••••")
	s = secretBearerRE.ReplaceAllString(s, "${1}••••")
	return s
}
