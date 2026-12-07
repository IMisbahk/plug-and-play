package keys

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func fixedNow() time.Time {
	return time.Date(2026, 1, 15, 12, 0, 0, 0, time.UTC)
}

func TestRPMBurstRefillAndCap(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "rpm", RPM: 2}
	now := fixedNow()
	ctx := context.Background()

	for i := 0; i < 2; i++ {
		d, err := lim.Allow(ctx, key, 0, now)
		if err != nil || !d.Allowed {
			t.Fatalf("burst %d: allowed=%v err=%v", i, d.Allowed, err)
		}
	}
	denied, err := lim.Allow(ctx, key, 0, now)
	if err != nil {
		t.Fatal(err)
	}
	if denied.Allowed || denied.Reason != LimitRPM || denied.RetryAfter != 30*time.Second {
		t.Fatalf("denied = %+v", denied)
	}
	if denied.RetryAfterMS != 30000 {
		t.Fatalf("retry ms = %d", denied.RetryAfterMS)
	}

	refilledAt := now.Add(30 * time.Second)
	refilled, err := lim.Allow(ctx, key, 0, refilledAt)
	if err != nil || !refilled.Allowed {
		t.Fatalf("refill: %+v %v", refilled, err)
	}
	again, err := lim.Allow(ctx, key, 0, refilledAt)
	if err != nil || again.Allowed || again.Reason != LimitRPM {
		t.Fatalf("second refill slot = %+v %v", again, err)
	}

	burst := NewRateLimiter(nil)
	capKey := Key{ID: "cap", RPM: 60}
	start := fixedNow()
	for i := 0; i < 60; i++ {
		d, err := burst.Allow(ctx, capKey, 0, start)
		if err != nil || !d.Allowed {
			t.Fatalf("cap burst %d: %+v %v", i, d, err)
		}
	}
	later, err := burst.Allow(ctx, capKey, 0, start.Add(2*time.Hour))
	if err != nil || !later.Allowed || later.RPMRemaining != 59 {
		t.Fatalf("capped refill = %+v %v", later, err)
	}
}

func TestTPMAndOversizedEstimate(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "tpm", TPM: 100}
	now := fixedNow()
	ctx := context.Background()

	oversized, err := lim.Allow(ctx, key, 101, now)
	if err != nil {
		t.Fatal(err)
	}
	if oversized.Allowed || oversized.Reason != LimitTPM || oversized.RetryAfter != 0 {
		t.Fatalf("oversized = %+v", oversized)
	}
	first, err := lim.Allow(ctx, key, 60, now)
	if err != nil || !first.Allowed || first.TPMRemaining != 40 {
		t.Fatalf("first = %+v %v", first, err)
	}
	second, err := lim.Allow(ctx, key, 50, now)
	if err != nil || second.Allowed || second.Reason != LimitTPM || second.TPMRemaining != 40 {
		t.Fatalf("second = %+v %v", second, err)
	}
	third, err := lim.Allow(ctx, key, 40, now)
	if err != nil || !third.Allowed || third.TPMRemaining != 0 {
		t.Fatalf("third = %+v %v", third, err)
	}
}

func TestUnlimitedLimits(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "open"}
	now := fixedNow()
	for i := 0; i < 20; i++ {
		d, err := lim.Allow(context.Background(), key, 1_000_000, now)
		if err != nil || !d.Allowed {
			t.Fatalf("unlimited %d: %+v %v", i, d, err)
		}
		if d.RPMRemaining != unlimited || d.TPMRemaining != unlimited || d.MonthlyRemaining != unlimited {
			t.Fatalf("sentinels = %+v", d)
		}
	}
}

func TestMonthlyBudgetReservationsAndReconcile(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "budget", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()

	first, err := lim.Allow(ctx, key, 80, now)
	if err != nil || !first.Allowed || first.MonthlyRemaining != 20 {
		t.Fatalf("first = %+v %v", first, err)
	}
	second, err := lim.Allow(ctx, key, 30, now)
	if err != nil || second.Allowed || second.Reason != LimitBudget || second.MonthlyRemaining != 20 {
		t.Fatalf("second = %+v %v", second, err)
	}
	if err := lim.RecordUsage(ctx, key, now, Usage{Requests: 1, TotalTokens: 50}); err != nil {
		t.Fatal(err)
	}
	third, err := lim.Allow(ctx, key, 50, now)
	if err != nil || !third.Allowed || third.MonthlyRemaining != 0 {
		t.Fatalf("third = %+v %v", third, err)
	}
	fourth, err := lim.Allow(ctx, key, 1, now)
	if err != nil || fourth.Allowed || fourth.Reason != LimitBudget {
		t.Fatalf("fourth = %+v %v", fourth, err)
	}
	zero, err := lim.Allow(ctx, key, 0, now)
	if err != nil || zero.Allowed {
		t.Fatalf("exhausted zero-token request = %+v %v", zero, err)
	}
}

func TestMonthlyBudgetReadsLedgerAndRollsMonth(t *testing.T) {
	store, clock := openTestStore(t)
	ctx := context.Background()
	cred := mustCreate(t, store, CreateRequest{Name: "ledger", MonthlyTokenBudget: 100})
	if err := store.RecordUsage(ctx, cred.Key.ID, clock.Now(), Usage{Requests: 1, TotalTokens: 70}); err != nil {
		t.Fatal(err)
	}
	lim := NewRateLimiter(store, WithLimiterClock(clock.Now))
	denied, err := lim.Allow(ctx, cred.Key, 40, clock.Now())
	if err != nil || denied.Allowed || denied.Reason != LimitBudget || denied.MonthlyRemaining != 30 {
		t.Fatalf("january = %+v %v", denied, err)
	}
	allowed, err := lim.Allow(ctx, cred.Key, 30, clock.Now())
	if err != nil || !allowed.Allowed || allowed.MonthlyRemaining != 0 {
		t.Fatalf("fit = %+v %v", allowed, err)
	}
	feb := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	next, err := lim.Allow(ctx, cred.Key, 40, feb)
	if err != nil || !next.Allowed || next.MonthlyRemaining != 60 {
		t.Fatalf("february = %+v %v", next, err)
	}
}

func TestReservationTTLAndRelease(t *testing.T) {
	lim := NewRateLimiter(nil, WithReservationTTL(time.Minute))
	key := Key{ID: "hold", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	if _, err := lim.Allow(ctx, key, 80, now); err != nil {
		t.Fatal(err)
	}
	held, err := lim.Allow(ctx, key, 80, now)
	if err != nil || held.Allowed {
		t.Fatalf("held = %+v %v", held, err)
	}
	lim.Release(key.ID)
	released, err := lim.Allow(ctx, key, 80, now)
	if err != nil || !released.Allowed {
		t.Fatalf("released = %+v %v", released, err)
	}
	expiredLim := NewRateLimiter(nil, WithReservationTTL(time.Minute))
	if _, err := expiredLim.Allow(ctx, key, 80, now); err != nil {
		t.Fatal(err)
	}
	after, err := expiredLim.Allow(ctx, key, 80, now.Add(time.Minute))
	if err != nil || !after.Allowed || after.MonthlyRemaining != 20 {
		t.Fatalf("expired reservation = %+v %v", after, err)
	}
}

func TestExpiryRevocationAndClockRewind(t *testing.T) {
	lim := NewRateLimiter(nil)
	now := fixedNow()
	ctx := context.Background()
	expired := Key{ID: "exp", ExpiresAt: now}
	d, err := lim.Allow(ctx, expired, 1, now)
	if err != nil || d.Allowed || d.Reason != LimitExpired {
		t.Fatalf("expired = %+v %v", d, err)
	}
	revoked := Key{ID: "rev", RevokedAt: now.Add(-time.Second)}
	d, err = lim.Allow(ctx, revoked, 1, now)
	if err != nil || d.Allowed || d.Reason != LimitRevoked {
		t.Fatalf("revoked = %+v %v", d, err)
	}

	lim = NewRateLimiter(nil)
	key := Key{ID: "clock", RPM: 1}
	if d, err = lim.Allow(ctx, key, 0, now); err != nil || !d.Allowed {
		t.Fatalf("first = %+v %v", d, err)
	}
	d, err = lim.Allow(ctx, key, 0, now.Add(-time.Hour))
	if err != nil || d.Allowed || d.Reason != LimitRPM {
		t.Fatalf("rewind = %+v %v", d, err)
	}
}

func TestLimiterRejectsBadInput(t *testing.T) {
	lim := NewRateLimiter(nil)
	ctx := context.Background()
	if _, err := lim.Allow(ctx, Key{ID: "k"}, -1, fixedNow()); !errors.Is(err, ErrInvalidEstimate) {
		t.Fatalf("estimate error = %v", err)
	}
	if _, err := lim.Allow(ctx, Key{}, 1, fixedNow()); !errors.Is(err, ErrInvalidKeyID) {
		t.Fatalf("id error = %v", err)
	}
	if err := lim.RecordUsage(ctx, Key{}, fixedNow(), Usage{Requests: 1}); !errors.Is(err, ErrInvalidKeyID) {
		t.Fatalf("record id error = %v", err)
	}
	if err := lim.RecordUsage(ctx, Key{ID: "k"}, fixedNow(), Usage{PromptTokens: -1}); !errors.Is(err, ErrInvalidUsage) {
		t.Fatalf("usage error = %v", err)
	}
}

func TestKeysDoNotShareBucketsAndReset(t *testing.T) {
	lim := NewRateLimiter(nil)
	now := fixedNow()
	ctx := context.Background()
	a := Key{ID: "a", RPM: 1}
	b := Key{ID: "b", RPM: 1}
	if d, err := lim.Allow(ctx, a, 0, now); err != nil || !d.Allowed {
		t.Fatalf("a = %+v %v", d, err)
	}
	if d, err := lim.Allow(ctx, b, 0, now); err != nil || !d.Allowed {
		t.Fatalf("b = %+v %v", d, err)
	}
	if d, err := lim.Allow(ctx, a, 0, now); err != nil || d.Allowed {
		t.Fatalf("a second = %+v %v", d, err)
	}
	lim.Reset(a.ID)
	if d, err := lim.Allow(ctx, a, 0, now); err != nil || !d.Allowed {
		t.Fatalf("a reset = %+v %v", d, err)
	}
	lim.ResetAll()
	if d, err := lim.Allow(ctx, b, 0, now); err != nil || !d.Allowed {
		t.Fatalf("b reset = %+v %v", d, err)
	}
}

func TestRPMDenialReportsMonthlyRemaining(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "both", RPM: 1, MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	first, err := lim.Allow(ctx, key, 10, now)
	if err != nil || !first.Allowed || first.MonthlyRemaining != 90 {
		t.Fatalf("first = %+v %v", first, err)
	}
	second, err := lim.Allow(ctx, key, 10, now)
	if err != nil || second.Allowed || second.Reason != LimitRPM || second.MonthlyRemaining != 90 {
		t.Fatalf("second = %+v %v", second, err)
	}
	if second.RetryAfter != time.Minute {
		t.Fatalf("retry = %s", second.RetryAfter)
	}
}

func TestLimiterConcurrency(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "race", RPM: 10}
	now := fixedNow()
	const n = 32
	var allowed atomic.Int32
	var wg sync.WaitGroup
	errs := make(chan error, n)
	start := make(chan struct{})
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			d, err := lim.Allow(context.Background(), key, 1, now)
			if err != nil {
				errs <- err
				return
			}
			if d.Allowed {
				allowed.Add(1)
			} else if d.Reason != LimitRPM {
				errs <- errors.New("unexpected deny reason " + string(d.Reason))
			}
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if got := allowed.Load(); got != 10 {
		t.Fatalf("allowed %d, want 10", got)
	}
}

func TestDecisionJSONOmitsSecrets(t *testing.T) {
	d := decision(false, LimitRPM, 2*time.Second, 1, unlimited, 20)
	encoded, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(encoded, []byte(`"retry_after_ms":2000`)) {
		t.Fatalf("json = %s", encoded)
	}
	if bytes.Contains(encoded, []byte(SecretPrefix)) {
		t.Fatalf("decision json leaked a secret prefix: %s", encoded)
	}
}

func TestShortRetryIsAtLeastOneMillisecond(t *testing.T) {
	bucket := tokenBucket{capacity: 10, rate: 1_000_000, tokens: 0, last: fixedNow()}
	if got := bucket.retry(1); got != time.Millisecond {
		t.Fatalf("retry = %s, want 1ms", got)
	}
}

func TestRecordUsageUnknownKey(t *testing.T) {
	store, _ := openTestStore(t)
	lim := NewRateLimiter(store)
	err := lim.RecordUsage(context.Background(), Key{ID: "key_missing", MonthlyTokenBudget: 10}, fixedNow(), Usage{Requests: 1, TotalTokens: 1})
	if err == nil {
		t.Fatal("missing key should fail the foreign key")
	}
	if errors.Is(err, ErrInvalidUsage) {
		t.Fatalf("unexpected usage error: %v", err)
	}
}
