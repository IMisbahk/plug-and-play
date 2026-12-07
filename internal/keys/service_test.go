package keys

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

func TestManagerLifecycle(t *testing.T) {
	store, clock := openTestStore(t)
	ctx := context.Background()
	if _, err := NewManager(ctx, nil); err == nil {
		t.Fatal("nil store should fail")
	}
	mgr, err := NewManager(ctx, store)
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}

	cred, err := mgr.CreateKey(ctx, CreateRequest{
		Name:               "primary",
		RPM:                2,
		TPM:                100,
		MonthlyTokenBudget: 100,
		ExpiresAt:          clock.Now().Add(time.Hour),
	})
	if err != nil {
		t.Fatalf("CreateKey: %v", err)
	}
	if _, ok := mgr.Authenticate(cred.Secret); !ok {
		t.Fatal("fresh key rejected")
	}
	other, err := mgr.CreateKey(ctx, CreateRequest{Name: "other"})
	if err != nil {
		t.Fatalf("CreateKey other: %v", err)
	}

	if err := store.RevokeKey(ctx, other.Key.ID); err != nil {
		t.Fatalf("direct revoke: %v", err)
	}
	if _, ok := mgr.Authenticate(cred.Secret); ok {
		t.Fatal("stale cache accepted a token after a direct revoke")
	}
	if err := mgr.Refresh(ctx); err != nil {
		t.Fatalf("Refresh: %v", err)
	}
	if _, ok := mgr.Authenticate(cred.Secret); !ok {
		t.Fatal("primary rejected after refresh")
	}
	if _, ok := mgr.Authenticate(other.Secret); ok {
		t.Fatal("revoked key accepted after refresh")
	}

	rotated, err := mgr.RotateKey(ctx, cred.Key.ID)
	if err != nil {
		t.Fatalf("RotateKey: %v", err)
	}
	if _, ok := mgr.Authenticate(cred.Secret); ok {
		t.Fatal("old secret accepted after rotate")
	}
	if _, ok := mgr.Authenticate(rotated.Secret); !ok {
		t.Fatal("rotated secret rejected")
	}

	for i := 0; i < 2; i++ {
		_, d, err := mgr.Authorize(ctx, rotated.Secret, 30)
		if err != nil || !d.Allowed {
			t.Fatalf("authorize %d: %+v %v", i, d, err)
		}
	}
	_, denied, err := mgr.Authorize(ctx, rotated.Secret, 30)
	if err != nil || denied.Allowed || denied.Reason != LimitRPM {
		t.Fatalf("rpm deny = %+v %v", denied, err)
	}

	if err := mgr.RevokeKey(ctx, cred.Key.ID); err != nil {
		t.Fatalf("RevokeKey: %v", err)
	}
	_, d, err := mgr.Authorize(ctx, rotated.Secret, 1)
	if !errors.Is(err, ErrInvalidSecret) || d.Reason != LimitUnauthenticated {
		t.Fatalf("revoked authorize = %+v %v", d, err)
	}
	if strings.Contains(err.Error(), rotated.Secret) {
		t.Fatalf("error leaked secret: %v", err)
	}
	_, d, err = mgr.Authorize(ctx, "nope", 1)
	if !errors.Is(err, ErrInvalidSecret) || d.Reason != LimitUnauthenticated || strings.Contains(err.Error(), "nope") {
		t.Fatalf("unknown authorize = %+v %v", d, err)
	}

	listed, err := mgr.ListKeys(ctx)
	if err != nil {
		t.Fatalf("ListKeys: %v", err)
	}
	if len(listed) != 2 {
		t.Fatalf("listed %d keys, want 2", len(listed))
	}
	got, err := mgr.GetKey(ctx, cred.Key.ID)
	if err != nil || !got.Revoked() {
		t.Fatalf("get revoked = %+v %v", got, err)
	}
}

func TestManagerBudgetReconcileAndExpiry(t *testing.T) {
	store, clock := openTestStore(t)
	ctx := context.Background()
	mgr, err := NewManager(ctx, store)
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	cred, err := mgr.CreateKey(ctx, CreateRequest{
		Name:               "budget",
		TPM:                1000,
		MonthlyTokenBudget: 100,
		ExpiresAt:          clock.Now().Add(time.Minute),
	})
	if err != nil {
		t.Fatalf("CreateKey: %v", err)
	}
	key, ok := mgr.Authenticate(cred.Secret)
	if !ok {
		t.Fatal("authenticate")
	}
	_, first, err := mgr.Authorize(ctx, cred.Secret, 80)
	if err != nil || !first.Allowed || first.MonthlyRemaining != 20 {
		t.Fatalf("first = %+v %v", first, err)
	}
	_, second, err := mgr.Authorize(ctx, cred.Secret, 30)
	if err != nil || second.Allowed || second.Reason != LimitBudget || second.MonthlyRemaining != 20 {
		t.Fatalf("second = %+v %v", second, err)
	}
	if err := mgr.RecordUsage(ctx, key, Usage{Requests: 1, TotalTokens: 50}); err != nil {
		t.Fatalf("RecordUsage: %v", err)
	}
	_, third, err := mgr.Authorize(ctx, cred.Secret, 50)
	if err != nil || !third.Allowed || third.MonthlyRemaining != 0 {
		t.Fatalf("third = %+v %v", third, err)
	}
	usage, err := store.UsageForMonth(ctx, key.ID, clock.Now())
	if err != nil {
		t.Fatal(err)
	}
	if usage.TotalTokens != 50 || usage.Requests != 1 {
		t.Fatalf("ledger = %+v", usage)
	}
	mgr.Release(key.ID)
	_, released, err := mgr.Authorize(ctx, cred.Secret, 50)
	if err != nil || !released.Allowed {
		t.Fatalf("released = %+v %v", released, err)
	}

	clock.Advance(time.Minute)
	if _, ok := mgr.Authenticate(cred.Secret); ok {
		t.Fatal("expired key accepted")
	}
	_, d, err := mgr.Authorize(ctx, cred.Secret, 1)
	if !errors.Is(err, ErrInvalidSecret) || d.Allowed {
		t.Fatalf("expired authorize = %+v %v", d, err)
	}
}
