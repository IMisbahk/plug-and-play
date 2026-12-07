package download

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestVerifyFileMatchMismatchAndInvalid(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model-Q8_0.gguf")
	body := bytesRepeat(byte('g'), (1<<20)+32)
	if err := os.WriteFile(path, body, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(body)
	want := hex.EncodeToString(sum[:])

	if err := VerifyFile(path, "sha256:"+strings.ToUpper(want)); err != nil {
		t.Fatalf("prefixed digest: %v", err)
	}
	if err := VerifyFile(path, ""); err != nil {
		t.Fatalf("empty digest should skip: %v", err)
	}

	err := VerifyFile(path, strings.Repeat("ab", 32))
	var mismatch *ChecksumError
	if !errors.As(err, &mismatch) || !errors.Is(err, ErrChecksumMismatch) {
		t.Fatalf("mismatch = %v", err)
	}
	if mismatch.Expected != strings.Repeat("ab", 32) || mismatch.Actual != want {
		t.Fatalf("mismatch details = %+v", mismatch)
	}
	if strings.Contains(err.Error(), "hf_test_token_do_not_leak") {
		t.Fatal("checksum error leaked a token")
	}

	if err := VerifyFile(path, "abcd"); !errors.Is(err, ErrInvalidChecksum) {
		t.Fatalf("invalid digest = %v", err)
	}
	if _, err := HashFile(filepath.Join(dir, "missing.gguf")); err == nil {
		t.Fatal("missing file hashed")
	}
}

func bytesRepeat(b byte, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = b
	}
	return out
}
