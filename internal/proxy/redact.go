package proxy

import (
	"regexp"
	"strings"
	"unicode/utf8"
)

var (
	ansiRE   = regexp.MustCompile(`\x1b\[[0-9;]*[A-Za-z]`)
	secretRE = regexp.MustCompile(`(?i)(?:sk-pnp-[A-Za-z0-9_-]*|hf_[A-Za-z0-9]+|bearer\s+\S+|(?:api[_-]?key|token)\s*[=:]\s*\S+)`)
)

// redact strips ANSI escapes and known secret shapes from operator-facing text.
func redact(s string) string {
	if s == "" {
		return ""
	}
	s = ansiRE.ReplaceAllString(s, "")
	s = secretRE.ReplaceAllString(s, "[redacted]")
	return strings.Map(func(r rune) rune {
		if r < 32 && r != '\t' {
			return ' '
		}
		return r
	}, s)
}

// redactAll applies redact and then removes caller-supplied secrets such as the
// internal llama-server key, which does not match the sk-pnp- pattern.
func redactAll(s string, secrets ...string) string {
	s = redact(s)
	for _, secret := range secrets {
		if len(secret) < 4 {
			continue
		}
		s = strings.ReplaceAll(s, secret, "[redacted]")
	}
	return s
}

func clip(s string, n int) string {
	if n <= 0 || len(s) <= n {
		return s
	}
	cut := n
	for cut > 0 && cut < len(s) && !utf8.RuneStart(s[cut]) {
		cut--
	}
	if cut <= 0 {
		return ""
	}
	return s[:cut]
}
