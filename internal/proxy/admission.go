package proxy

import (
	"context"
	"sync"
	"time"
)

// Settler closes one reservation by identity. Reconcile replaces that hold
// with actual usage. Release returns the hold and records nothing. Keys must
// apply either call only to Reservation.ID. Popping the oldest hold for a key
// mis-charges a different in-flight request when completions arrive out of order.
//
// Both methods should be idempotent for an unknown or already settled ID and
// must not affect any other ID. On a Reconcile error the hold is unchanged;
// the proxy still will not Release it, because a second settlement is forbidden.
type Settler interface {
	Reconcile(ctx context.Context, reservation Reservation, record UsageRecord) error
	Release(ctx context.Context, reservation Reservation) error
}

// SettlerFuncs adapts functions to Settler. A nil function reports success so
// tests can observe only one side.
type SettlerFuncs struct {
	ReconcileFn func(ctx context.Context, reservation Reservation, record UsageRecord) error
	ReleaseFn   func(ctx context.Context, reservation Reservation) error
}

// Reconcile implements Settler.
func (s SettlerFuncs) Reconcile(ctx context.Context, reservation Reservation, record UsageRecord) error {
	if s.ReconcileFn == nil {
		return nil
	}
	return s.ReconcileFn(ctx, reservation, record)
}

// Release implements Settler.
func (s SettlerFuncs) Release(ctx context.Context, reservation Reservation) error {
	if s.ReleaseFn == nil {
		return nil
	}
	return s.ReleaseFn(ctx, reservation)
}

// admissionHold guarantees one request settles its own reservation once.
type admissionHold struct {
	once        sync.Once
	reservation Reservation
	err         error
	reconciled  bool
}

func newAdmissionHold(reservation Reservation) *admissionHold {
	if !reservation.Held() {
		return nil
	}
	return &admissionHold{reservation: reservation}
}

// Reconcile settles the hold with actual usage. A later Release or Reconcile
// is a no-op and returns the first call's error.
func (h *admissionHold) Reconcile(ctx context.Context, settler Settler, record UsageRecord) error {
	if h == nil || settler == nil {
		return nil
	}
	h.once.Do(func() {
		record.Reservation = h.reservation
		h.reconciled = true
		h.err = settler.Reconcile(ctx, h.reservation, record)
	})
	return h.err
}

// Release returns the hold without usage. It loses to Reconcile when both race.
func (h *admissionHold) Release(ctx context.Context, settler Settler) error {
	if h == nil || settler == nil {
		return nil
	}
	h.once.Do(func() {
		h.err = settler.Release(ctx, h.reservation)
	})
	return h.err
}

func usageRecordFrom(rec RequestRecord, elapsed time.Duration) UsageRecord {
	return UsageRecord{
		KeyID:         rec.KeyID,
		RequestID:     rec.ID,
		At:            rec.At,
		Path:          rec.Path,
		Upstream:      rec.Upstream,
		Status:        rec.Status,
		InputTokens:   rec.InputTokens,
		OutputTokens:  rec.OutputTokens,
		UsageReported: rec.UsageReported,
		Reasoning:     rec.Reasoning,
		Duration:      elapsed,
		TTFT:          time.Duration(rec.ttftUS) * time.Microsecond,
	}
}
