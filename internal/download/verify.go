package download

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

// ErrChecksumMismatch indicates that downloaded bytes did not match the
// expected Hugging Face LFS object ID (a SHA-256 digest).
var ErrChecksumMismatch = errors.New("download: checksum mismatch")

// ErrInvalidChecksum indicates an expected digest that is not a SHA-256 hex
// string. It is reported before any network or disk work is attempted.
var ErrInvalidChecksum = errors.New("download: invalid SHA-256 digest")

// ChecksumError describes a digest mismatch without exposing credentials.
type ChecksumError struct {
	Path     string
	Expected string
	Actual   string
}

func (e *ChecksumError) Error() string {
	return fmt.Sprintf("download: checksum mismatch for %s: expected %s, got %s", e.Path, e.Expected, e.Actual)
}

// Unwrap allows errors.Is(err, ErrChecksumMismatch).
func (e *ChecksumError) Unwrap() error { return ErrChecksumMismatch }

// HashFile streams a file through SHA-256 and returns its lowercase hex digest.
func HashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("download: open for hashing: %w", err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	buf := make([]byte, 1<<20)
	if _, err := io.CopyBuffer(h, f, buf); err != nil {
		return "", fmt.Errorf("download: hash %s: %w", path, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// VerifyFile streams path through SHA-256 and compares it with the expected
// Hugging Face LFS oid. An empty expected digest skips verification. The
// returned error unwraps to ErrChecksumMismatch or ErrInvalidChecksum.
func VerifyFile(path, expected string) error {
	want := normalizeSHA256(expected)
	if want == "" {
		return nil
	}
	if !isSHA256Hex(want) {
		return fmt.Errorf("download: expected digest for %s is not SHA-256 hex: %w", path, ErrInvalidChecksum)
	}
	got, err := HashFile(path)
	if err != nil {
		return err
	}
	if got != want {
		return &ChecksumError{Path: path, Expected: want, Actual: got}
	}
	return nil
}

func normalizeSHA256(s string) string {
	s = strings.TrimSpace(strings.ToLower(s))
	s = strings.TrimPrefix(s, "sha256:")
	s = strings.TrimPrefix(s, "sha256=")
	return s
}

func isSHA256Hex(s string) bool {
	if len(s) != sha256.Size*2 {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}
