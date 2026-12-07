package deploy

import "testing"

func TestScrubSecrets(t *testing.T) {
	secret := "sk-pnp-EXAMPLEKEY0123456789"
	got := scrubSecrets("flag on failed "+secret, []string{"on", secret})
	if got != "flag on failed [redacted]" {
		t.Fatalf("scrubbed %q", got)
	}
	if scrubSecrets("unchanged", nil) != "unchanged" {
		t.Fatal("nil secrets changed text")
	}
}
