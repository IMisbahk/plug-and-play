package keys

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestGenerateSecretDeterministic(t *testing.T) {
	secret, err := GenerateSecret(bytes.NewReader(make([]byte, secretBytes)))
	if err != nil {
		t.Fatalf("GenerateSecret: %v", err)
	}
	want := SecretPrefix + strings.Repeat("A", 43)
	if secret != want {
		t.Fatalf("secret = %q, want %q", secret, want)
	}
	if len(secret) != len(SecretPrefix)+43 {
		t.Errorf("secret length = %d", len(secret))
	}
	if _, err := GenerateSecret(nil); err == nil {
		t.Errorf("nil reader should fail")
	}
	if _, err := GenerateSecret(bytes.NewReader([]byte{1, 2})); err == nil {
		t.Errorf("short entropy should fail")
	}
}

func TestMaskSecret(t *testing.T) {
	secret := SecretPrefix + "abcdefghij"
	if got, want := MaskSecret(secret), SecretPrefix+"abcdef…"; got != want {
		t.Errorf("MaskSecret = %q, want %q", got, want)
	}
	if got := MaskSecret("not-a-pnp-secret"); got != "****" {
		t.Errorf("unrecognized secret mask = %q", got)
	}
	if got := MaskSecret(SecretPrefix); !strings.Contains(got, "****") {
		t.Errorf("empty secret mask = %q", got)
	}
}

func TestAuthenticatorLifecycle(t *testing.T) {
	store, clock := openTestStore(t)
	ctx := context.Background()
	active := mustCreate(t, store, CreateRequest{Name: "active", ExpiresAt: clock.Now().Add(time.Hour)})
	expired := mustCreate(t, store, CreateRequest{Name: "expired", ExpiresAt: clock.Now().Add(-time.Minute)})

	auth, err := NewAuthenticator(ctx, store, WithAuthClock(clock.Now))
	if err != nil {
		t.Fatalf("NewAuthenticator: %v", err)
	}
	if got := auth.CachedKeys(); got != 2 {
		t.Errorf("CachedKeys = %d, want 2", got)
	}
	if !auth.CachedAt().Equal(clock.Now()) {
		t.Errorf("CachedAt = %v, want %v", auth.CachedAt(), clock.Now())
	}

	if key, ok := auth.Authenticate(active.Secret); !ok {
		t.Fatalf("active key rejected")
	} else if key.ID != active.Key.ID {
		t.Errorf("authenticated key = %q, want %q", key.ID, active.Key.ID)
	}
	if _, ok := auth.Authenticate(expired.Secret); ok {
		t.Errorf("expired key accepted")
	}
	if _, ok := auth.Authenticate("sk-pnp-wrong"); ok {
		t.Errorf("unknown key accepted")
	}
	if _, ok := auth.Authenticate(""); ok {
		t.Errorf("empty token accepted")
	}

	clock.Advance(2 * time.Hour)
	if _, ok := auth.Authenticate(active.Secret); ok {
		t.Errorf("expired active key still accepted")
	}
	clock.Set(time.Date(2026, 1, 15, 12, 0, 0, 0, time.UTC))

	rotated, err := store.RotateKey(ctx, active.Key.ID)
	if err != nil {
		t.Fatalf("RotateKey: %v", err)
	}
	// The store version changed, so the cache must fail closed until refresh.
	if _, ok := auth.Authenticate(active.Secret); ok {
		t.Errorf("stale cache accepted old secret after rotate")
	}
	if err := auth.Refresh(ctx); err != nil {
		t.Fatalf("Refresh: %v", err)
	}
	if _, ok := auth.Authenticate(active.Secret); ok {
		t.Errorf("old secret accepted after rotate and refresh")
	}
	if _, ok := auth.Authenticate(rotated.Secret); !ok {
		t.Errorf("rotated secret rejected after refresh")
	}

	if err := store.RevokeKey(ctx, active.Key.ID); err != nil {
		t.Fatalf("RevokeKey: %v", err)
	}
	if err := auth.Refresh(ctx); err != nil {
		t.Fatalf("Refresh after revoke: %v", err)
	}
	if _, ok := auth.Authenticate(rotated.Secret); ok {
		t.Errorf("revoked secret accepted")
	}

	auth.Invalidate()
	if got := auth.CachedKeys(); got != 0 {
		t.Errorf("CachedKeys after invalidate = %d, want 0", got)
	}
	if !auth.CachedAt().IsZero() {
		t.Errorf("CachedAt after invalidate should be zero")
	}
	if _, ok := auth.Authenticate(rotated.Secret); ok {
		t.Errorf("invalidated cache accepted a token")
	}
}

func TestAuthenticatorFailsClosedOnDirectMutation(t *testing.T) {
	store, _ := openTestStore(t)
	ctx := context.Background()
	first := mustCreate(t, store, CreateRequest{Name: "first"})
	second := mustCreate(t, store, CreateRequest{Name: "second"})
	auth, err := NewAuthenticator(ctx, store)
	if err != nil {
		t.Fatalf("NewAuthenticator: %v", err)
	}
	if _, ok := auth.Authenticate(second.Secret); !ok {
		t.Fatalf("second key rejected before mutation")
	}

	if err := store.RevokeKey(ctx, first.Key.ID); err != nil {
		t.Fatalf("RevokeKey: %v", err)
	}
	if _, ok := auth.Authenticate(second.Secret); ok {
		t.Errorf("stale snapshot accepted a token after direct revoke")
	}
	if err := auth.Refresh(ctx); err != nil {
		t.Fatalf("Refresh: %v", err)
	}
	if _, ok := auth.Authenticate(second.Secret); !ok {
		t.Errorf("unaffected key rejected after refresh")
	}
	if _, ok := auth.Authenticate(first.Secret); ok {
		t.Errorf("revoked key accepted after refresh")
	}
}

func TestUsageRecordingDoesNotInvalidateAuth(t *testing.T) {
	store, _ := openTestStore(t)
	ctx := context.Background()
	cred := mustCreate(t, store, CreateRequest{Name: "usage auth"})
	auth, err := NewAuthenticator(ctx, store)
	if err != nil {
		t.Fatalf("NewAuthenticator: %v", err)
	}
	if err := store.RecordUsage(ctx, cred.Key.ID, store.Now(), Usage{Requests: 1, TotalTokens: 10}); err != nil {
		t.Fatalf("RecordUsage: %v", err)
	}
	if _, ok := auth.Authenticate(cred.Secret); !ok {
		t.Errorf("usage writes must not invalidate authentication")
	}
}

func TestAuthenticatorConcurrentRefresh(t *testing.T) {
	store, _ := openTestStore(t)
	ctx := context.Background()
	cred := mustCreate(t, store, CreateRequest{Name: "concurrent"})
	auth, err := NewAuthenticator(ctx, store)
	if err != nil {
		t.Fatalf("NewAuthenticator: %v", err)
	}

	const readers = 8
	const reads = 100
	start := make(chan struct{})
	errs := make(chan error, readers)
	var wg sync.WaitGroup
	for i := 0; i < readers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for j := 0; j < reads; j++ {
				if _, ok := auth.Authenticate(cred.Secret); !ok {
					errs <- fmt.Errorf("valid token rejected during refresh")
					return
				}
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		<-start
		for i := 0; i < 25; i++ {
			if err := auth.Refresh(ctx); err != nil {
				errs <- fmt.Errorf("Refresh: %w", err)
				return
			}
		}
	}()
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

func TestNewAuthenticatorRejectsNilSource(t *testing.T) {
	if _, err := NewAuthenticator(context.Background(), nil); err == nil {
		t.Errorf("nil source should fail")
	}
}

func TestAuthenticateAcceptsBearerPrefix(t *testing.T) {
	store, _ := openTestStore(t)
	cred := mustCreate(t, store, CreateRequest{Name: "bearer"})
	auth, err := NewAuthenticator(context.Background(), store)
	if err != nil {
		t.Fatalf("NewAuthenticator: %v", err)
	}
	for _, token := range []string{
		"Bearer " + cred.Secret,
		"bearer " + cred.Secret,
		"  " + cred.Secret + "  ",
	} {
		if _, ok := auth.Authenticate(token); !ok {
			t.Errorf("token %q rejected", token)
		}
	}
	if _, ok := auth.Authenticate("Bearer "); ok {
		t.Fatal("empty bearer token accepted")
	}
}

type errSource struct{}

func (errSource) ListKeys(context.Context) ([]Key, error) {
	return nil, errors.New("db down")
}

func TestRefreshErrorOmitsSecrets(t *testing.T) {
	_, err := NewAuthenticator(context.Background(), errSource{})
	if err == nil || !strings.Contains(err.Error(), "db down") {
		t.Fatalf("error = %v", err)
	}
	if strings.Contains(err.Error(), SecretPrefix) {
		t.Fatalf("refresh error leaked secret prefix: %v", err)
	}
}

type flakySource struct {
	version uint64
	keys    []Key
	stable  bool
	calls   int
}

func (f *flakySource) Version() uint64 { return f.version }

func (f *flakySource) ListKeys(context.Context) ([]Key, error) {
	f.calls++
	if !f.stable {
		f.version++
		return f.keys, nil
	}
	if f.calls == 1 {
		f.version++
		return f.keys, nil
	}
	return f.keys, nil
}

func TestRefreshFailsWhenSourceKeepsMutating(t *testing.T) {
	secret := SecretPrefix + "stable-token"
	source := &flakySource{keys: []Key{{ID: "key_a", hash: HashSecret(secret)}}}
	_, err := NewAuthenticator(context.Background(), source)
	if err == nil || !strings.Contains(err.Error(), "concurrent key mutations") {
		t.Fatalf("error = %v", err)
	}
}

func TestRefreshRetriesUntilSnapshotIsStable(t *testing.T) {
	secret := SecretPrefix + "retry-token"
	source := &flakySource{
		stable: true,
		keys:   []Key{{ID: "key_b", Name: "retry", hash: HashSecret(secret)}},
	}
	auth, err := NewAuthenticator(context.Background(), source)
	if err != nil {
		t.Fatalf("NewAuthenticator: %v", err)
	}
	key, ok := auth.Authenticate(secret)
	if !ok || key.ID != "key_b" {
		t.Fatalf("authenticate after retry = (%+v, %v)", key, ok)
	}
	if source.calls < 2 {
		t.Fatalf("calls = %d, want a retry", source.calls)
	}
}
