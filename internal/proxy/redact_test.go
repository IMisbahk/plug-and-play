package proxy

import (
	"strings"
	"testing"
)

func TestRedactSecretsAndANSI(t *testing.T) {
	in := "bearer sk-pnp-SUPERSECRET \x1b[31mfail\x1b[0m api_key=hf_abcdef"
	got := redact(in)
	for _, leak := range []string{"sk-pnp-SUPERSECRET", "hf_abcdef", "\x1b"} {
		if strings.Contains(got, leak) {
			t.Fatalf("leaked %q in %q", leak, got)
		}
	}
	if got == "" || !strings.Contains(got, "[redacted]") {
		t.Fatalf("got %q", got)
	}
	if redactAll("token internal-shared-secret", "internal-shared-secret") == "token internal-shared-secret" {
		t.Fatal("extra secret kept")
	}
}
