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
	if err != nil || !first.Allowed || first.MonthlyRemaining != 20 || !first.Reservation.Held() || first.Reservation.Estimate != 80 || first.Reservation.KeyID != key.ID {
		t.Fatalf("first = %+v %v", first, err)
	}
	second, err := lim.Allow(ctx, key, 30, now)
	if err != nil || second.Allowed || second.Reason != LimitBudget || second.MonthlyRemaining != 20 || second.Reservation.Held() {
		t.Fatalf("second = %+v %v", second, err)
	}
	if err := lim.Reconcile(ctx, first.Reservation.ID, now, Usage{Requests: 1, TotalTokens: 50}); err != nil {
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
	first, err := lim.Allow(ctx, key, 80, now)
	if err != nil || !first.Allowed || !first.Reservation.Held() {
		t.Fatalf("first = %+v %v", first, err)
	}
	held, err := lim.Allow(ctx, key, 80, now)
	if err != nil || held.Allowed {
		t.Fatalf("held = %+v %v", held, err)
	}
	if err := lim.Release(ReservationID(key.ID)); err != nil {
		t.Fatal(err)
	}
	stillHeld, err := lim.Allow(ctx, key, 80, now)
	if err != nil || stillHeld.Allowed {
		t.Fatalf("key id must not release a hold: %+v %v", stillHeld, err)
	}
	if err := lim.Release(first.Reservation.ID); err != nil {
		t.Fatal(err)
	}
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
	d.Reservation = Reservation{ID: "rsv_hidden", KeyID: "key_hidden", Estimate: 5}
	encoded, err = json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(encoded, []byte("rsv_")) || bytes.Contains(encoded, []byte("reservation")) {
		t.Fatalf("decision json included a reservation: %s", encoded)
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

func TestReverseCompletionDoesNotAttachTokensToAnotherRequest(t *testing.T) {
	store, clock := openTestStore(t)
	ctx := context.Background()
	cred := mustCreate(t, store, CreateRequest{Name: "reverse", MonthlyTokenBudget: 100})
	lim := NewRateLimiter(store, WithLimiterClock(clock.Now))
	key := cred.Key
	now := clock.Now()

	older, err := lim.Allow(ctx, key, 60, now)
	if err != nil || !older.Allowed || !older.Reservation.Held() || older.MonthlyRemaining != 40 {
		t.Fatalf("older = %+v %v", older, err)
	}
	newer, err := lim.Allow(ctx, key, 30, now)
	if err != nil || !newer.Allowed || !newer.Reservation.Held() || newer.MonthlyRemaining != 10 {
		t.Fatalf("newer = %+v %v", newer, err)
	}
	if older.Reservation.ID == newer.Reservation.ID {
		t.Fatal("reservations share an id")
	}
	if err := lim.Reconcile(ctx, "rsv_missing", now, Usage{Requests: 1, TotalTokens: 40}); err != nil {
		t.Fatal(err)
	}
	if err := lim.Release(""); err != nil {
		t.Fatal(err)
	}
	untouched, err := store.UsageForMonth(ctx, key.ID, now)
	if err != nil {
		t.Fatal(err)
	}
	if untouched.TotalTokens != 0 || untouched.Requests != 0 {
		t.Fatalf("unknown id wrote usage: %+v", untouched)
	}

	// The newer request finishes first and under its estimate.
	if err := lim.Reconcile(ctx, newer.Reservation.ID, now, Usage{Requests: 1, TotalTokens: 5}); err != nil {
		t.Fatal(err)
	}
	if err := lim.Reconcile(ctx, newer.Reservation.ID, now, Usage{Requests: 1, TotalTokens: 5}); err != nil {
		t.Fatal(err)
	}
	usage, err := store.UsageForMonth(ctx, key.ID, now)
	if err != nil {
		t.Fatal(err)
	}
	if usage.TotalTokens != 5 || usage.Requests != 1 {
		t.Fatalf("ledger = %+v", usage)
	}
	// Oldest-hold reconciliation would drop the 60 estimate and leave the
	// newer 30 in place: remaining would be at least 65, so 36 would be allowed.
	bypass, err := lim.Allow(ctx, key, 36, now)
	if err != nil || bypass.Allowed || bypass.Reason != LimitBudget {
		t.Fatalf("reverse completion freed the older hold: %+v %v", bypass, err)
	}
	fit, err := lim.Allow(ctx, key, 35, now)
	if err != nil || !fit.Allowed || fit.MonthlyRemaining != 0 {
		t.Fatalf("fit = %+v %v", fit, err)
	}
	if err := lim.Release(older.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	// persisted 5 + the 35 hold. Releasing the older id must not drop the 35.
	still, err := lim.Allow(ctx, key, 61, now)
	if err != nil || still.Allowed {
		t.Fatalf("release of the completed id dropped another hold: %+v %v", still, err)
	}
}

func TestActualTokensStayOnTheCompletedReservation(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "actual", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	older, err := lim.Allow(ctx, key, 40, now)
	if err != nil || !older.Allowed {
		t.Fatalf("older = %+v %v", older, err)
	}
	newer, err := lim.Allow(ctx, key, 20, now)
	if err != nil || !newer.Allowed {
		t.Fatalf("newer = %+v %v", newer, err)
	}
	if err := lim.Reconcile(ctx, newer.Reservation.ID, now, Usage{Requests: 1, TotalTokens: 50}); err != nil {
		t.Fatal(err)
	}
	// 50 actual + the older 40 still held = 90. Dropping the older hold
	// instead would leave the newer estimate of 20 and 30 tokens free.
	over, err := lim.Allow(ctx, key, 11, now)
	if err != nil || over.Allowed || over.Reason != LimitBudget {
		t.Fatalf("actual charged the wrong hold: %+v %v", over, err)
	}
	fit, err := lim.Allow(ctx, key, 10, now)
	if err != nil || !fit.Allowed || fit.MonthlyRemaining != 0 {
		t.Fatalf("fit = %+v %v", fit, err)
	}
}

func TestReconcileStaleMonthStillChargesActiveHold(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "stale-month", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	older, err := lim.Allow(ctx, key, 60, now)
	if err != nil || !older.Allowed {
		t.Fatalf("older = %+v %v", older, err)
	}
	newer, err := lim.Allow(ctx, key, 30, now)
	if err != nil || !newer.Allowed {
		t.Fatalf("newer = %+v %v", newer, err)
	}
	stale := now.AddDate(0, -1, 0)
	if err := lim.Reconcile(ctx, newer.Reservation.ID, stale, Usage{Requests: 1, TotalTokens: 5}); err != nil {
		t.Fatal(err)
	}
	bypass, err := lim.Allow(ctx, key, 36, now)
	if err != nil || bypass.Allowed || bypass.Reason != LimitBudget {
		t.Fatalf("stale timestamp bypassed the active hold: %+v %v", bypass, err)
	}
	fit, err := lim.Allow(ctx, key, 35, now)
	if err != nil || !fit.Allowed {
		t.Fatalf("fit = %+v %v", fit, err)
	}
}

func TestRecordUsageDoesNotSettleHolds(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "ledger-only", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	hold, err := lim.Allow(ctx, key, 80, now)
	if err != nil || !hold.Allowed || hold.MonthlyRemaining != 20 {
		t.Fatalf("hold = %+v %v", hold, err)
	}
	if err := lim.RecordUsage(ctx, key, now, Usage{Requests: 1, TotalTokens: 10}); err != nil {
		t.Fatal(err)
	}
	// 10 persisted + 80 still reserved. Settling the hold here would leave 90 free.
	taken, err := lim.Allow(ctx, key, 10, now)
	if err != nil || !taken.Allowed || taken.MonthlyRemaining != 0 {
		t.Fatalf("taken = %+v %v", taken, err)
	}
	extra, err := lim.Allow(ctx, key, 1, now)
	if err != nil || extra.Allowed || extra.Reason != LimitBudget {
		t.Fatalf("record usage released the hold: %+v %v", extra, err)
	}
}

func TestCancellationReleasesOnlyNamedReservation(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "cancel", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	older, err := lim.Allow(ctx, key, 60, now)
	if err != nil || !older.Allowed {
		t.Fatalf("older = %+v %v", older, err)
	}
	newer, err := lim.Allow(ctx, key, 30, now)
	if err != nil || !newer.Allowed || newer.MonthlyRemaining != 10 {
		t.Fatalf("newer = %+v %v", newer, err)
	}
	if err := lim.Release(newer.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	if err := lim.Release(newer.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	freed, err := lim.Allow(ctx, key, 40, now)
	if err != nil || !freed.Allowed || freed.MonthlyRemaining != 0 {
		t.Fatalf("freed = %+v %v", freed, err)
	}
	extra, err := lim.Allow(ctx, key, 1, now)
	if err != nil || extra.Allowed {
		t.Fatalf("cancelling the newer request released the older hold: %+v %v", extra, err)
	}
	if err := lim.Release(older.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	// The 40-token hold from the follow-up request must remain.
	after, err := lim.Allow(ctx, key, 60, now)
	if err != nil || !after.Allowed || after.MonthlyRemaining != 0 {
		t.Fatalf("after older cancel = %+v %v", after, err)
	}
	one, err := lim.Allow(ctx, key, 1, now)
	if err != nil || one.Allowed {
		t.Fatalf("second release dropped the follow-up hold: %+v %v", one, err)
	}

	other := NewRateLimiter(nil)
	first, err := other.Allow(ctx, key, 60, now)
	if err != nil || !first.Allowed {
		t.Fatalf("first = %+v %v", first, err)
	}
	second, err := other.Allow(ctx, key, 30, now)
	if err != nil || !second.Allowed {
		t.Fatalf("second = %+v %v", second, err)
	}
	if err := other.Release(first.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	kept, err := other.Allow(ctx, key, 70, now)
	if err != nil || !kept.Allowed || kept.MonthlyRemaining != 0 {
		t.Fatalf("cancelling the older request released the newer hold: %+v %v", kept, err)
	}
	overflow, err := other.Allow(ctx, key, 1, now)
	if err != nil || overflow.Allowed {
		t.Fatalf("older cancel dropped both holds: %+v %v", overflow, err)
	}
}

func TestReleaseDoesNotRefundRPMOrTPM(t *testing.T) {
	now := fixedNow()
	ctx := context.Background()
	rpmLim := NewRateLimiter(nil)
	rpmKey := Key{ID: "rpm-hold", RPM: 1, MonthlyTokenBudget: 100}
	rpmAllow, err := rpmLim.Allow(ctx, rpmKey, 10, now)
	if err != nil || !rpmAllow.Allowed {
		t.Fatalf("rpm allow = %+v %v", rpmAllow, err)
	}
	if err := rpmLim.Release(rpmAllow.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	rpmDenied, err := rpmLim.Allow(ctx, rpmKey, 0, now)
	if err != nil || rpmDenied.Allowed || rpmDenied.Reason != LimitRPM {
		t.Fatalf("rpm refunded = %+v %v", rpmDenied, err)
	}

	tpmLim := NewRateLimiter(nil)
	tpmKey := Key{ID: "tpm-hold", TPM: 100, MonthlyTokenBudget: 1000}
	tpmAllow, err := tpmLim.Allow(ctx, tpmKey, 50, now)
	if err != nil || !tpmAllow.Allowed || tpmAllow.TPMRemaining != 50 {
		t.Fatalf("tpm allow = %+v %v", tpmAllow, err)
	}
	if err := tpmLim.Release(tpmAllow.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	tpmDenied, err := tpmLim.Allow(ctx, tpmKey, 60, now)
	if err != nil || tpmDenied.Allowed || tpmDenied.Reason != LimitTPM || tpmDenied.TPMRemaining != 50 {
		t.Fatalf("tpm refunded = %+v %v", tpmDenied, err)
	}
}

func TestExpiredReservationReconcileDoesNotBypassBudget(t *testing.T) {
	lim := NewRateLimiter(nil, WithReservationTTL(time.Minute))
	key := Key{ID: "ttl-id", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	older, err := lim.Allow(ctx, key, 50, now)
	if err != nil || !older.Allowed {
		t.Fatalf("older = %+v %v", older, err)
	}
	newer, err := lim.Allow(ctx, key, 40, now.Add(30*time.Second))
	if err != nil || !newer.Allowed || newer.MonthlyRemaining != 10 {
		t.Fatalf("newer = %+v %v", newer, err)
	}
	probeAt := now.Add(time.Minute)
	probe, err := lim.Allow(ctx, key, 0, probeAt)
	if err != nil || !probe.Allowed || probe.MonthlyRemaining != 60 || probe.Reservation.Held() {
		t.Fatalf("probe = %+v %v", probe, err)
	}
	if err := lim.Reconcile(ctx, older.Reservation.ID, probeAt, Usage{Requests: 1, TotalTokens: 50}); err != nil {
		t.Fatal(err)
	}
	// 50 actual for the expired request + 40 still held by the newer request.
	over, err := lim.Allow(ctx, key, 11, probeAt)
	if err != nil || over.Allowed || over.Reason != LimitBudget {
		t.Fatalf("expired reconcile bypassed budget: %+v %v", over, err)
	}
	fit, err := lim.Allow(ctx, key, 10, probeAt)
	if err != nil || !fit.Allowed || fit.MonthlyRemaining != 0 {
		t.Fatalf("fit = %+v %v", fit, err)
	}
	// The newer reservation is still the one that was held.
	if err := lim.Release(newer.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	restored, err := lim.Allow(ctx, key, 40, probeAt)
	if err != nil || !restored.Allowed {
		t.Fatalf("newer hold was already gone: %+v %v", restored, err)
	}
}

func TestReconcileErrorLeavesHold(t *testing.T) {
	store, _ := openTestStore(t)
	lim := NewRateLimiter(store)
	key := Key{ID: "key_missing", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	first, err := lim.Allow(ctx, key, 40, now)
	if err != nil || !first.Allowed || !first.Reservation.Held() || first.MonthlyRemaining != 60 {
		t.Fatalf("allow = %+v %v", first, err)
	}
	err = lim.Reconcile(ctx, first.Reservation.ID, now, Usage{Requests: 1, TotalTokens: 40})
	if err == nil {
		t.Fatal("missing key should fail the foreign key")
	}
	if err := lim.Reconcile(ctx, first.Reservation.ID, now, Usage{PromptTokens: -1}); !errors.Is(err, ErrInvalidUsage) {
		t.Fatalf("usage error = %v", err)
	}
	denied, err := lim.Allow(ctx, key, 70, now)
	if err != nil || denied.Allowed || denied.Reason != LimitBudget || denied.MonthlyRemaining != 60 {
		t.Fatalf("hold released on error = %+v %v", denied, err)
	}
	sibling, err := lim.Allow(ctx, key, 60, now)
	if err != nil || !sibling.Allowed || sibling.MonthlyRemaining != 0 {
		t.Fatalf("sibling = %+v %v", sibling, err)
	}
}

func TestReservationIdentityDoesNotCrossKeys(t *testing.T) {
	lim := NewRateLimiter(nil)
	now := fixedNow()
	ctx := context.Background()
	a := Key{ID: "key-a", MonthlyTokenBudget: 100}
	b := Key{ID: "key-b", MonthlyTokenBudget: 100}
	holdA, err := lim.Allow(ctx, a, 80, now)
	if err != nil || !holdA.Allowed {
		t.Fatalf("a = %+v %v", holdA, err)
	}
	holdB, err := lim.Allow(ctx, b, 80, now)
	if err != nil || !holdB.Allowed || holdB.MonthlyRemaining != 20 {
		t.Fatalf("b = %+v %v", holdB, err)
	}
	if err := lim.Reconcile(ctx, holdA.Reservation.ID, now, Usage{Requests: 1, TotalTokens: 10}); err != nil {
		t.Fatal(err)
	}
	if err := lim.Release(holdA.Reservation.ID); err != nil {
		t.Fatal(err)
	}
	denied, err := lim.Allow(ctx, b, 30, now)
	if err != nil || denied.Allowed || denied.Reason != LimitBudget || denied.MonthlyRemaining != 20 {
		t.Fatalf("settlement of a changed b: %+v %v", denied, err)
	}
}

func TestConcurrentBudgetReservationsDoNotBypass(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "budget-race", MonthlyTokenBudget: 100}
	now := fixedNow()
	const n = 32
	var mu sync.Mutex
	ids := make([]ReservationID, 0, 10)
	var wg sync.WaitGroup
	errs := make(chan error, n)
	start := make(chan struct{})
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			d, err := lim.Allow(context.Background(), key, 10, now)
			if err != nil {
				errs <- err
				return
			}
			if !d.Allowed {
				if d.Reason != LimitBudget || d.Reservation.Held() {
					errs <- errors.New("denied reservation was held or had the wrong reason")
				}
				return
			}
			if !d.Reservation.Held() || d.Reservation.Estimate != 10 || d.Reservation.KeyID != key.ID {
				errs <- errors.New("allowed request missing its reservation")
				return
			}
			mu.Lock()
			ids = append(ids, d.Reservation.ID)
			mu.Unlock()
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if len(ids) != 10 {
		t.Fatalf("allowed %d, want 10", len(ids))
	}
	var settle sync.WaitGroup
	settleErrs := make(chan error, len(ids))
	for i := len(ids) - 1; i >= 0; i-- {
		settle.Add(1)
		id := ids[i]
		go func() {
			defer settle.Done()
			if err := lim.Reconcile(context.Background(), id, now, Usage{Requests: 1, TotalTokens: 10}); err != nil {
				settleErrs <- err
			}
		}()
	}
	settle.Wait()
	close(settleErrs)
	for err := range settleErrs {
		t.Error(err)
	}
	for _, id := range ids {
		if err := lim.Reconcile(context.Background(), id, now, Usage{Requests: 1, TotalTokens: 10}); err != nil {
			t.Fatal(err)
		}
	}
	denied, err := lim.Allow(context.Background(), key, 1, now)
	if err != nil || denied.Allowed || denied.Reason != LimitBudget {
		t.Fatalf("after reverse reconcile = %+v %v", denied, err)
	}
}

func TestConcurrentReleaseAndReconcile(t *testing.T) {
	lim := NewRateLimiter(nil)
	key := Key{ID: "settle-race", MonthlyTokenBudget: 100}
	now := fixedNow()
	ctx := context.Background()
	older, err := lim.Allow(ctx, key, 40, now)
	if err != nil || !older.Allowed {
		t.Fatalf("older = %+v %v", older, err)
	}
	newer, err := lim.Allow(ctx, key, 40, now)
	if err != nil || !newer.Allowed {
		t.Fatalf("newer = %+v %v", newer, err)
	}
	start := make(chan struct{})
	errs := make(chan error, 2)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		<-start
		if err := lim.Reconcile(ctx, older.Reservation.ID, now, Usage{Requests: 1, TotalTokens: 10}); err != nil {
			errs <- err
		}
	}()
	go func() {
		defer wg.Done()
		<-start
		if err := lim.Release(newer.Reservation.ID); err != nil {
			errs <- err
		}
	}()
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	fit, err := lim.Allow(ctx, key, 90, now)
	if err != nil || !fit.Allowed || fit.MonthlyRemaining != 0 {
		t.Fatalf("fit = %+v %v", fit, err)
	}
	extra, err := lim.Allow(ctx, key, 1, now)
	if err != nil || extra.Allowed {
		t.Fatalf("crossed settlement = %+v %v", extra, err)
	}
}
