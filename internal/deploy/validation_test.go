package deploy

import (
	"errors"
	"strings"
	"testing"
)

func TestValidateDomain(t *testing.T) {
	good := []string{"example.com", "chat.example.com", "a-b.example.co.uk", "xn--caf-dma.example"}
	for _, domain := range good {
		if err := ValidateDomain(domain); err != nil {
			t.Errorf("ValidateDomain(%q): %v", domain, err)
		}
	}
	bad := []string{"", "example.com.", ".example.com", "-bad.com", "bad-.com", "has space.com", "ex_ample.com", "a..b.com", strings.Repeat("a", 64) + ".com"}
	for _, domain := range bad {
		err := ValidateDomain(domain)
		if !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("ValidateDomain(%q) = %v, want ErrInvalidConfig", domain, err)
		}
	}
}

func TestValidateNameAndEmail(t *testing.T) {
	if err := ValidateName("pnp"); err != nil {
		t.Fatal(err)
	}
	if err := ValidateName("com.pnp.node"); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"", "-pnp", ".pnp", "has space", strings.Repeat("a", 65)} {
		if err := ValidateName(name); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("ValidateName(%q) = %v", name, err)
		}
	}
	if err := ValidateEmail(""); err != nil {
		t.Fatal(err)
	}
	if err := ValidateEmail("ops@example.com"); err != nil {
		t.Fatal(err)
	}
	for _, email := range []string{"ops", "ops@localhost", "a@b", "a b@c.com", "ops@example.com\n", "a@b.com}", "ops@@example.com"} {
		if err := ValidateEmail(email); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("ValidateEmail(%q) = %v", email, err)
		}
	}
}

func TestCheckQuantFloor(t *testing.T) {
	allowed := []string{
		"/models/qwen-IQ4_XS.gguf",
		"/models/qwen-IQ4_NL.gguf",
		"/models/qwen-Q4_K_M.gguf",
		"/models/qwen-Q5_K_M.gguf",
		"/models/qwen-Q6_K.gguf",
		"/models/qwen-Q8_0.gguf",
		"/models/qwen-BF16.gguf",
		"/models/qwen-F16.gguf",
		"/models/opaque.gguf",
	}
	for _, path := range allowed {
		if err := CheckQuantFloor(path); err != nil {
			t.Errorf("CheckQuantFloor(%q): %v", path, err)
		}
	}
	denied := []string{
		"/models/qwen-Q4_0.gguf",
		"/models/qwen-Q4_1.gguf",
		"/models/qwen-Q4_K.gguf",
		"/models/qwen-Q4_K_S.gguf",
		"/models/qwen-Q4_0_4_8.gguf",
		"/models/qwen-IQ3_M.gguf",
		"/models/qwen-Q3_K_M.gguf",
		"/models/qwen-Q2_K.gguf",
		"/models/qwen-IQ2_XXS.gguf",
	}
	for _, path := range denied {
		err := CheckQuantFloor(path)
		if !errors.Is(err, ErrQuantFloor) {
			t.Errorf("CheckQuantFloor(%q) = %v, want ErrQuantFloor", path, err)
		}
	}
}

func TestValidateAPIKey(t *testing.T) {
	if err := validateAPIKey("sk-pnp-abcDEF_123"); err != nil {
		t.Fatal(err)
	}
	secret := "sk-pnp-EXAMPLEKEY0123456789"
	for _, bad := range []string{"", "has space", "quote'", "dollar$", "line\nb", secret + "`"} {
		err := validateAPIKey(bad)
		if !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("validateAPIKey accepted a bad key, err=%v", err)
		}
		if strings.Contains(err.Error(), secret) || strings.Contains(err.Error(), "dollar") || strings.Contains(err.Error(), "$") {
			t.Fatalf("error leaked key material: %v", err)
		}
	}
}

func TestSortedKeysStable(t *testing.T) {
	got := sortedKeys(map[string]string{"b": "1", "a": "2", "c": "3"})
	want := []string{"a", "b", "c"}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %v", got)
		}
	}
}
