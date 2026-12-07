package keys

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync/atomic"
	"time"
)

const (
	// SecretPrefix identifies pnp-issued API keys.
	SecretPrefix = "sk-pnp-"
	secretBytes  = 32
	prefixChars  = 6
)

// ErrInvalidSecret is returned by manager-level authorization when a token is
// unknown, expired, or revoked. It never includes the supplied token.
var ErrInvalidSecret = errors.New("keys: invalid secret")

// GenerateSecret creates a 256-bit sk-pnp- token from r.
func GenerateSecret(r io.Reader) (string, error) {
	if r == nil {
		return "", fmt.Errorf("keys: generate secret: nil entropy reader")
	}
	buf := make([]byte, secretBytes)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", fmt.Errorf("keys: generate secret: %w", err)
	}
	return SecretPrefix + base64.RawURLEncoding.EncodeToString(buf), nil
}

// HashSecret returns the lookup hash for a plaintext secret.
func HashSecret(secret string) [hashSize]byte {
	return sha256.Sum256([]byte(secret))
}

// MaskSecret returns a display-only prefix that is safe for TUI and logs.
func MaskSecret(secret string) string {
	if !strings.HasPrefix(secret, SecretPrefix) {
		return "****"
	}
	rest := secret[len(SecretPrefix):]
	if rest == "" {
		return SecretPrefix + "****"
	}
	n := prefixChars
	if len(rest) < n {
		n = len(rest)
	}
	return SecretPrefix + rest[:n] + "…"
}

// KeySource supplies a full key snapshot to an Authenticator. *Store implements
// it. Sources that also implement Version() get stale-cache protection.
type KeySource interface {
	ListKeys(ctx context.Context) ([]Key, error)
}

type versionedSource interface {
	Version() uint64
}

type authSnapshot struct {
	keys      map[[hashSize]byte]Key
	loadedAt  time.Time
	version   uint64
	versioned bool
}

// AuthOption configures an Authenticator.
type AuthOption func(*Authenticator)

// WithAuthClock injects the clock used for expiry checks.
func WithAuthClock(now func() time.Time) AuthOption {
	return func(a *Authenticator) {
		if now != nil {
			a.now = now
		}
	}
}

// Authenticator holds an immutable, atomically swapped cache of key metadata.
// Authenticate performs only a SHA-256 hash, an atomic pointer load, and a map
// lookup, so it never blocks on SQLite.
type Authenticator struct {
	source KeySource
	now    func() time.Time
	cache  atomic.Pointer[authSnapshot]
}

// NewAuthenticator builds and primes the authentication cache.
func NewAuthenticator(ctx context.Context, source KeySource, opts ...AuthOption) (*Authenticator, error) {
	if source == nil {
		return nil, fmt.Errorf("keys: authenticate: nil key source")
	}
	a := &Authenticator{source: source, now: time.Now}
	for _, opt := range opts {
		opt(a)
	}
	if a.now == nil {
		a.now = time.Now
	}
	if err := a.Refresh(ctx); err != nil {
		return nil, err
	}
	return a, nil
}

// Refresh reloads the cache from the source and atomically swaps it in. It
// retries briefly if the source's version changes during the read, ensuring a
// snapshot never records a newer version than the keys it contains.
func (a *Authenticator) Refresh(ctx context.Context) error {
	const attempts = 4
	versioned, _ := a.source.(versionedSource)
	for attempt := 0; attempt < attempts; attempt++ {
		var before uint64
		if versioned != nil {
			before = versioned.Version()
		}
		keys, err := a.source.ListKeys(ctx)
		if err != nil {
			return fmt.Errorf("keys: refresh auth cache: %w", err)
		}
		var after uint64
		if versioned != nil {
			after = versioned.Version()
			if before != after {
				continue
			}
		}
		snapshot := &authSnapshot{
			keys:      make(map[[hashSize]byte]Key, len(keys)),
			loadedAt:  a.now().UTC(),
			version:   before,
			versioned: versioned != nil,
		}
		for _, key := range keys {
			if key.hash == ([hashSize]byte{}) {
				continue
			}
			snapshot.keys[key.hash] = key
		}
		a.cache.Store(snapshot)
		return nil
	}
	return fmt.Errorf("keys: refresh auth cache: concurrent key mutations")
}

// Invalidate clears the cache, making all authentication fail closed until the
// next successful Refresh.
func (a *Authenticator) Invalidate() { a.cache.Store(nil) }

// CachedKeys returns the number of cached keys.
func (a *Authenticator) CachedKeys() int {
	snapshot := a.cache.Load()
	if snapshot == nil {
		return 0
	}
	return len(snapshot.keys)
}

// CachedAt returns the time of the current snapshot, or the zero time.
func (a *Authenticator) CachedAt() time.Time {
	snapshot := a.cache.Load()
	if snapshot == nil {
		return time.Time{}
	}
	return snapshot.loadedAt
}

// Authenticate verifies a plaintext token and returns its metadata. It
// deliberately does not distinguish unknown, expired, and revoked keys.
func (a *Authenticator) Authenticate(token string) (Key, bool) {
	token = strings.TrimSpace(token)
	if len(token) >= 7 && strings.EqualFold(token[:7], "bearer ") {
		token = strings.TrimSpace(token[7:])
	}
	if token == "" {
		return Key{}, false
	}
	snapshot := a.cache.Load()
	if snapshot == nil || len(snapshot.keys) == 0 {
		return Key{}, false
	}
	if snapshot.versioned {
		versioned, ok := a.source.(versionedSource)
		if !ok || snapshot.version != versioned.Version() {
			// The cache is stale (for example after a direct Store revoke).
			// Fail closed rather than accept a stale credential.
			return Key{}, false
		}
	}
	key, ok := snapshot.keys[HashSecret(token)]
	if !ok {
		return Key{}, false
	}
	if !key.Active(a.now().UTC()) {
		return Key{}, false
	}
	return key, true
}
