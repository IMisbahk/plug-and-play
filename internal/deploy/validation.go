package deploy

import (
	"errors"
	"fmt"
	"net/url"
	"sort"
	"strings"
	"unicode"
)

// ErrInvalidConfig identifies invalid deployment configuration. Callers can
// use errors.Is to present a clean usage error.
var ErrInvalidConfig = errors.New("deploy: invalid configuration")

func invalid(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalidConfig, fmt.Sprintf(format, args...))
}

// ValidateDomain validates a DNS host name suitable for a certificate.
func ValidateDomain(domain string) error {
	if domain == "" {
		return invalid("domain is empty")
	}
	if len(domain) > 253 {
		return invalid("domain is too long")
	}
	if strings.HasSuffix(domain, ".") {
		return invalid("domain %q must not end with a dot", domain)
	}
	for _, label := range strings.Split(domain, ".") {
		if label == "" || len(label) > 63 {
			return invalid("domain %q contains an empty or oversized label", domain)
		}
		if label[0] == '-' || label[len(label)-1] == '-' {
			return invalid("domain %q has a label starting or ending with a hyphen", domain)
		}
		for _, r := range label {
			if !isASCIIAlnum(r) && r != '-' {
				return invalid("domain %q contains an invalid character", domain)
			}
		}
	}
	return nil
}

// ValidateName validates a short component name used in unit, project, and
// section identifiers.
func ValidateName(name string) error {
	if name == "" || len(name) > 64 {
		return invalid("name must contain 1-64 characters")
	}
	for i, r := range name {
		if !isASCIIAlnum(r) && r != '-' && r != '_' && r != '.' {
			return invalid("name %q contains an invalid character", name)
		}
		if i == 0 && (r == '-' || r == '_' || r == '.') {
			return invalid("name %q must start with a letter or digit", name)
		}
	}
	return nil
}

// ValidateEmail performs the light validation needed before handing an address
// to Caddy's ACME client. The accepted alphabet cannot break a Caddyfile.
func ValidateEmail(email string) error {
	if email == "" {
		return nil
	}
	if len(email) > 254 {
		return invalid("email address is invalid")
	}
	at := strings.LastIndexByte(email, '@')
	if at <= 0 || at != strings.IndexByte(email, '@') || at == len(email)-1 {
		return invalid("email address is invalid")
	}
	local, domain := email[:at], email[at+1:]
	if !strings.Contains(domain, ".") || strings.HasPrefix(domain, ".") || strings.HasSuffix(domain, ".") {
		return invalid("email address is invalid")
	}
	if strings.Contains(local, "..") || strings.Contains(domain, "..") {
		return invalid("email address is invalid")
	}
	for _, r := range email {
		if !isASCIIAlnum(r) && r != '@' && !strings.ContainsRune("._%+-", r) {
			return invalid("email address is invalid")
		}
	}
	return nil
}

// validateHTTPURL validates an absolute http(s) URL without a fragment.
func validateHTTPURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil {
		return invalid("URL %q is invalid", raw)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return invalid("URL %q must use http or https", raw)
	}
	if u.Host == "" || u.Fragment != "" {
		return invalid("URL %q must include a host and no fragment", raw)
	}
	if strings.ContainsAny(raw, " \t\r\n") {
		return invalid("URL %q contains whitespace", raw)
	}
	return nil
}

// validateSingleLine rejects control characters in values that are embedded
// in line-oriented configuration files.
func validateSingleLine(field, value string) error {
	for _, r := range value {
		if r == '\n' || r == '\r' || r == 0 || unicode.IsControl(r) {
			return invalid("%s contains a control character", field)
		}
	}
	return nil
}

func isASCIIAlnum(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
}

// ErrQuantFloor reports a chat or draft GGUF whose name is below IQ4_XS.
// Dedicated embedding models are not subject to this check.
var ErrQuantFloor = errors.New("deploy: quantization below IQ4_XS floor")

// quantAllowed mirrors the catalog quality ranks. IQ4_NL and Q4_K_M meet the
// floor. Q4_K, Q4_K_S, Q4_0, Q4_1, and everything older do not.
var quantAllowed = map[string]bool{
	"IQ4_XS": true, "IQ4_NL": true, "Q4_K_M": true,
	"Q5_0": true, "Q5_1": true, "Q5_K_S": true, "Q5_K_M": true,
	"Q6_K": true, "Q8_0": true, "F16": true, "BF16": true, "F32": true,
	"IQ1_S": false, "IQ1_M": false,
	"IQ2_XXS": false, "IQ2_XS": false, "IQ2_S": false, "IQ2_M": false,
	"Q2_K": false, "Q2_K_S": false,
	"IQ3_XXS": false, "IQ3_XS": false, "IQ3_S": false, "IQ3_M": false,
	"Q3_K_S": false, "Q3_K_M": false, "Q3_K_L": false,
	"Q4_0": false, "Q4_0_4_4": false, "Q4_0_4_8": false, "Q4_0_8_8": false,
	"Q4_1": false, "Q4_K_S": false, "Q4_K": false,
}

// CheckQuantFloor rejects a path whose quantization token is below IQ4_XS.
// Paths with no known token are allowed so callers can use opaque filenames.
func CheckQuantFloor(path string) error {
	name, ok := detectQuant(path)
	if !ok || quantAllowed[name] {
		return nil
	}
	return fmt.Errorf("%w: %s", ErrQuantFloor, name)
}

func detectQuant(path string) (string, bool) {
	upper := strings.ToUpper(path)
	bestLen := 0
	bestPos := -1
	best := ""
	for name := range quantAllowed {
		for from := 0; from <= len(upper)-len(name); {
			i := strings.Index(upper[from:], name)
			if i < 0 {
				break
			}
			i += from
			if quantBoundary(upper, i, i+len(name)) {
				if len(name) > bestLen || (len(name) == bestLen && i > bestPos) {
					bestLen = len(name)
					bestPos = i
					best = name
				}
			}
			from = i + len(name)
		}
	}
	return best, best != ""
}

func quantBoundary(value string, start, end int) bool {
	if start > 0 && isQuantChar(value[start-1]) {
		return false
	}
	if end < len(value) && isQuantChar(value[end]) {
		return false
	}
	return true
}

func isQuantChar(b byte) bool {
	return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9')
}

// validateAPIKey accepts sk-pnp tokens and other URL-safe secrets. The error
// never echoes the supplied value.
func validateAPIKey(key string) error {
	if key == "" {
		return invalid("API key is required")
	}
	if len(key) > 256 {
		return invalid("API key is invalid")
	}
	for _, r := range key {
		if !isASCIIAlnum(r) && r != '-' && r != '_' && r != '.' && r != '+' && r != '/' && r != '=' {
			return invalid("API key contains an unsupported character")
		}
	}
	return nil
}

// validatePresetValue rejects characters that would split or comment an INI line.
func validatePresetValue(field, value string) error {
	if err := validateSingleLine(field, value); err != nil {
		return err
	}
	if strings.ContainsAny(value, " \t#;") {
		return invalid("%s contains whitespace or a comment character", field)
	}
	return nil
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}
