package connect

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"golang.org/x/term"
)

// FileSummary describes a rendered file without its body.
type FileSummary struct {
	Name   string `json:"name"`
	Mode   string `json:"mode"`
	Bytes  int    `json:"bytes"`
	Secret bool   `json:"secret"`
}

// Summary is the log-safe description of a bundle.
type Summary struct {
	Target string        `json:"target"`
	Files  []FileSummary `json:"files"`
	Notes  []string      `json:"notes,omitempty"`
}

// Summary returns filenames, modes, and notes. It never includes file bodies.
func (b Bundle) Summary() Summary {
	files := make([]FileSummary, 0, len(b.Artifacts))
	for _, art := range b.Artifacts {
		mode := art.Mode
		if art.ContainsSecret {
			mode = 0600
		}
		files = append(files, FileSummary{
			Name:   art.Filename,
			Mode:   fmt.Sprintf("%04o", mode),
			Bytes:  len(art.Body),
			Secret: art.ContainsSecret,
		})
	}
	return Summary{Target: b.Target, Files: files, Notes: append([]string(nil), b.Notes...)}
}

// JSON encodes the log-safe summary.
func (b Bundle) JSON() ([]byte, error) {
	raw, err := json.MarshalIndent(b.Summary(), "", "  ")
	if err != nil {
		return nil, fmt.Errorf("connect: encode summary: %w", err)
	}
	return append(raw, '\n'), nil
}

// Text renders the log-safe summary. It never contains ANSI control codes or secrets.
func (b Bundle) Text() string {
	sum := b.Summary()
	var buf strings.Builder
	fmt.Fprintf(&buf, "connect %s\n", sum.Target)
	for _, file := range sum.Files {
		secret := ""
		if file.Secret {
			secret = " secret"
		}
		fmt.Fprintf(&buf, "  %s %s%s\n", file.Name, file.Mode, secret)
	}
	for _, note := range sum.Notes {
		fmt.Fprintf(&buf, "  note: %s\n", note)
	}
	return buf.String()
}

// Interactive reports whether prompts and terminal styling are safe.
// It matches the shared TTY contract: JSON output and non-terminals stay plain.
func Interactive(jsonOutput bool, in, out *os.File) bool {
	return !jsonOutput && in != nil && out != nil && term.IsTerminal(int(in.Fd())) && term.IsTerminal(int(out.Fd()))
}

// Render returns the JSON summary when jsonOutput is set, and plain text otherwise.
func (b Bundle) Render(jsonOutput bool, in, out *os.File) (string, error) {
	if jsonOutput {
		raw, err := b.JSON()
		if err != nil {
			return "", err
		}
		return string(raw), nil
	}
	if Interactive(false, in, out) {
		return b.Text(), nil
	}
	return b.Text(), nil
}
