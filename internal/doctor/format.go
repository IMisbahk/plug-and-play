package doctor

import (
	"fmt"
	"os"
	"regexp"
	"strings"
	"time"

	"golang.org/x/term"
)

// ansiRE matches CSI and single-character ANSI escapes so diagnostic text
// cannot smuggle terminal control sequences into JSON or plain reports.
var ansiRE = regexp.MustCompile(`\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])`)

func sanitizeText(s string) string {
	if s == "" {
		return s
	}
	s = ansiRE.ReplaceAllString(s, "")
	return strings.Map(func(r rune) rune {
		switch r {
		case '\n', '\r', '\t':
			return ' '
		}
		if r < 0x20 || r == 0x7f {
			return -1
		}
		return r
	}, s)
}

// Interactive reports whether prompts and terminal styling are safe.
// It matches the shared TTY contract: JSON output and non-terminals stay plain.
func Interactive(jsonOutput bool, in, out *os.File) bool {
	return !jsonOutput && in != nil && out != nil && term.IsTerminal(int(in.Fd())) && term.IsTerminal(int(out.Fd()))
}

// Text renders a plain, stable report. style may color a status label; nil
// leaves the label unchanged. Details never contain raw newlines or ANSI.
func (r Report) Text(style func(Status, string) string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "doctor %s  ok=%t passed=%d warnings=%d failures=%d skipped=%d\n",
		r.GeneratedAt.UTC().Format(time.RFC3339), r.OK, r.Passed, r.Warnings, r.Failures, r.Skipped)
	for _, c := range r.Checks {
		label := string(c.Status)
		if style != nil {
			label = style(c.Status, label)
		}
		fmt.Fprintf(&b, "%-10s %-6s %s\n", c.ID, label, c.Detail)
		if c.Error != "" {
			fmt.Fprintf(&b, "           error: %s\n", c.Error)
		}
		if c.Remedy != "" {
			fmt.Fprintf(&b, "           remedy: %s\n", c.Remedy)
		}
	}
	return b.String()
}

// Render returns JSON when jsonOutput is set, and plain text otherwise.
// A style function is applied only when Interactive reports a live terminal.
func (r Report) Render(jsonOutput bool, in, out *os.File, style func(Status, string) string) (string, error) {
	if jsonOutput {
		b, err := r.JSON()
		if err != nil {
			return "", err
		}
		return string(b), nil
	}
	if !Interactive(false, in, out) {
		style = nil
	}
	return r.Text(style), nil
}
