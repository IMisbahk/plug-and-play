package tune

import (
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"

	"golang.org/x/term"
)

var ansiRE = regexp.MustCompile(`\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])`)
var secretRE = regexp.MustCompile(`sk-pnp-[A-Za-z0-9._~-]+|(?i)bearer\s+[A-Za-z0-9._~+/=-]+`)

func scrub(s string) string {
	s = ansiRE.ReplaceAllString(s, "")
	s = strings.Map(func(r rune) rune {
		switch r {
		case '\n', '\r', '\t':
			return ' '
		}
		if r < 0x20 || r == 0x7f {
			return -1
		}
		return r
	}, s)
	return secretRE.ReplaceAllStringFunc(s, func(match string) string {
		if strings.HasPrefix(strings.ToLower(match), "bearer") {
			return "Bearer [REDACTED]"
		}
		return "sk-pnp-[REDACTED]"
	})
}

// Interactive reports whether prompts and terminal styling are safe.
// It matches the shared TTY contract: JSON output and non-terminals stay plain.
func Interactive(jsonOutput bool, in, out *os.File) bool {
	return !jsonOutput && in != nil && out != nil && term.IsTerminal(int(in.Fd())) && term.IsTerminal(int(out.Fd()))
}

// JSON encodes the sweep report as indented JSON.
func (r Report) JSON() ([]byte, error) {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("tune: encode report: %w", err)
	}
	return append(b, '\n'), nil
}

// Text renders a plain sweep summary. It never contains ANSI control codes.
func (r Report) Text() string {
	var b strings.Builder
	fmt.Fprintf(&b, "tune placement=%s best=%d written=%t\n", r.Placement, r.BestIndex, r.PresetWritten)
	for _, note := range r.Notes {
		fmt.Fprintf(&b, "note: %s\n", note)
	}
	for _, res := range r.Results {
		mark := " "
		if res.Best {
			mark = "*"
		}
		fmt.Fprintf(&b, "%s %s tps=%.3f p95=%.3f errors=%d", mark, res.Candidate.Label, res.Observation.TokensPerSec, res.Observation.P95MS, res.Observation.Errors)
		if res.Error != "" {
			fmt.Fprintf(&b, " error=%s", res.Error)
		}
		b.WriteByte('\n')
	}
	return b.String()
}

// Render returns JSON when jsonOutput is set, and plain text otherwise.
func (r Report) Render(jsonOutput bool, in, out *os.File) (string, error) {
	if jsonOutput {
		b, err := r.JSON()
		if err != nil {
			return "", err
		}
		return string(b), nil
	}
	if Interactive(false, in, out) {
		return r.Text(), nil
	}
	return r.Text(), nil
}
