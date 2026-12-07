package keys

import (
	"context"
	"fmt"
	"time"
)

// Manager composes the store, authentication cache, and rate limiter. It is the
// recommended integration surface for the proxy and control plane: every
// mutation refreshes the cache, and every authorization is lock-free on the hot
// path.
type Manager struct {
	store   *Store
	auth    *Authenticator
	limiter *RateLimiter
}

// NewManager opens the authentication cache and rate limiter for store.
func NewManager(ctx context.Context, store *Store) (*Manager, error) {
	if store == nil {
		return nil, fmt.Errorf("keys: new manager: nil store")
	}
	auth, err := NewAuthenticator(ctx, store, WithAuthClock(store.now))
	if err != nil {
		return nil, err
	}
	limiter := NewRateLimiter(store, WithLimiterClock(store.now))
	return &Manager{store: store, auth: auth, limiter: limiter}, nil
}

// Store returns the underlying SQLite store.
func (m *Manager) Store() *Store { return m.store }

// Auth returns the authentication cache.
func (m *Manager) Auth() *Authenticator { return m.auth }

// Limiter returns the rate limiter.
func (m *Manager) Limiter() *RateLimiter { return m.limiter }

// Authenticate verifies a plaintext token without touching SQLite.
func (m *Manager) Authenticate(token string) (Key, bool) { return m.auth.Authenticate(token) }

// Authorize authenticates a token and applies the key's RPM/TPM/budget limits.
// Unknown, expired, and revoked tokens all return ErrInvalidSecret.
func (m *Manager) Authorize(ctx context.Context, token string, estimatedTokens int64) (Key, Decision, error) {
	key, ok := m.auth.Authenticate(token)
	if !ok {
		return Key{}, decision(false, LimitUnauthenticated, 0, unlimited, unlimited, unlimited), ErrInvalidSecret
	}
	d, err := m.limiter.Allow(ctx, key, estimatedTokens, m.store.Now())
	if err != nil {
		return key, d, err
	}
	return key, d, nil
}

// Allow applies limits to an already-authenticated key.
func (m *Manager) Allow(ctx context.Context, key Key, estimatedTokens int64) (Decision, error) {
	return m.limiter.Allow(ctx, key, estimatedTokens, m.store.Now())
}

// RecordUsage persists a completed request's usage and reconciles the oldest
// monthly reservation for that key. Pass the same Key previously returned by
// Authenticate so its budget is visible. Call Release if the request is
// abandoned before any usage exists.
func (m *Manager) RecordUsage(ctx context.Context, key Key, usage Usage) error {
	return m.limiter.RecordUsage(ctx, key, m.store.Now(), usage)
}

// Release drops the oldest in-flight monthly reservation for keyID.
func (m *Manager) Release(keyID string) { m.limiter.Release(keyID) }

// CreateKey mints a key and refreshes the authentication cache. If the refresh
// fails the cache is invalidated (fail closed).
func (m *Manager) CreateKey(ctx context.Context, req CreateRequest) (Credential, error) {
	cred, err := m.store.CreateKey(ctx, req)
	if err != nil {
		return Credential{}, err
	}
	if err := m.refresh(ctx); err != nil {
		return cred, err
	}
	return cred, nil
}

// RotateKey replaces a secret and refreshes the cache.
func (m *Manager) RotateKey(ctx context.Context, id string) (Credential, error) {
	cred, err := m.store.RotateKey(ctx, id)
	if err != nil {
		return Credential{}, err
	}
	if err := m.refresh(ctx); err != nil {
		return cred, err
	}
	return cred, nil
}

// RevokeKey revokes a key and refreshes the cache.
func (m *Manager) RevokeKey(ctx context.Context, id string) error {
	if err := m.store.RevokeKey(ctx, id); err != nil {
		return err
	}
	return m.refresh(ctx)
}

// ListKeys returns all key metadata.
func (m *Manager) ListKeys(ctx context.Context) ([]Key, error) { return m.store.ListKeys(ctx) }

// GetKey returns one key's metadata.
func (m *Manager) GetKey(ctx context.Context, id string) (Key, error) {
	return m.store.GetKey(ctx, id)
}

// Refresh reloads the authentication cache.
func (m *Manager) Refresh(ctx context.Context) error { return m.refresh(ctx) }

func (m *Manager) refresh(ctx context.Context) error {
	if err := m.auth.Refresh(ctx); err != nil {
		m.auth.Invalidate()
		return fmt.Errorf("keys: refresh after mutation: %w", err)
	}
	return nil
}

// Now returns the manager's clock in UTC.
func (m *Manager) Now() time.Time { return m.store.Now() }
