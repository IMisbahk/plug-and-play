package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"sync"
	"sync/atomic"
	"testing"
)

func TestAdmissionSettlesOnceUnderRace(t *testing.T) {
	var reconciles atomic.Int32
	var releases atomic.Int32
	settler := SettlerFuncs{
		ReconcileFn: func(context.Context, Reservation, UsageRecord) error {
			reconciles.Add(1)
			return nil
		},
		ReleaseFn: func(context.Context, Reservation) error {
			releases.Add(1)
			return nil
		},
	}
	hold := newAdmissionHold(Reservation{ID: "rsv-a", KeyID: "k", Estimate: 10})
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			_ = hold.Reconcile(context.Background(), settler, UsageRecord{OutputTokens: 4})
		}()
		go func() {
			defer wg.Done()
			_ = hold.Release(context.Background(), settler)
		}()
	}
	wg.Wait()
	if reconciles.Load()+releases.Load() != 1 {
		t.Fatalf("settled %d reconciles and %d releases", reconciles.Load(), releases.Load())
	}
}

func TestAdmissionReconcilesByIdentityOutOfOrder(t *testing.T) {
	ledger := newIDLedger()
	first := ledger.admit("k", 11)
	second := ledger.admit("k", 22)
	secondHold := newAdmissionHold(second)
	firstHold := newAdmissionHold(first)
	if err := secondHold.Reconcile(context.Background(), ledger, UsageRecord{OutputTokens: 22, InputTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if err := firstHold.Reconcile(context.Background(), ledger, UsageRecord{OutputTokens: 11, InputTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if err := firstHold.Release(context.Background(), ledger); err != nil {
		t.Fatal(err)
	}
	ledger.mu.Lock()
	defer ledger.mu.Unlock()
	if len(ledger.holds) != 0 {
		t.Fatalf("holds left: %+v", ledger.holds)
	}
	if ledger.reconciled["k-1"].OutputTokens != 11 || ledger.reconciled["k-2"].OutputTokens != 22 {
		t.Fatalf("reconciled = %+v", ledger.reconciled)
	}
	if ledger.reconcileCalls.Load() != 2 || ledger.releaseCalls.Load() != 0 {
		t.Fatalf("calls reconcile=%d release=%d", ledger.reconcileCalls.Load(), ledger.releaseCalls.Load())
	}
}

func TestEmptyReservationIsNotSettled(t *testing.T) {
	if newAdmissionHold(Reservation{}) != nil {
		t.Fatal("empty reservation created a hold")
	}
	var calls atomic.Int32
	settler := SettlerFuncs{
		ReleaseFn: func(context.Context, Reservation) error {
			calls.Add(1)
			return nil
		},
	}
	if err := (*admissionHold)(nil).Release(context.Background(), settler); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 0 {
		t.Fatalf("nil hold called release %d", calls.Load())
	}
}

type idLedger struct {
	mu             sync.Mutex
	next           atomic.Int64
	holds          map[string]int64
	reconciled     map[string]UsageRecord
	reconcileCalls atomic.Int32
	releaseCalls   atomic.Int32
}

func newIDLedger() *idLedger {
	return &idLedger{holds: map[string]int64{}, reconciled: map[string]UsageRecord{}}
}

func (l *idLedger) admit(keyID string, estimate int64) Reservation {
	id := keyID + "-" + itoa(l.next.Add(1))
	l.mu.Lock()
	l.holds[id] = estimate
	l.mu.Unlock()
	return Reservation{ID: id, KeyID: keyID, Estimate: estimate}
}

func (l *idLedger) Allow(_ context.Context, principal Principal, estimate int64) (Decision, error) {
	return Decision{Allowed: true, Reservation: l.admit(principal.KeyID, estimate)}, nil
}

func (l *idLedger) Reconcile(_ context.Context, reservation Reservation, record UsageRecord) error {
	l.reconcileCalls.Add(1)
	l.mu.Lock()
	defer l.mu.Unlock()
	if record.Reservation.ID != reservation.ID {
		return errSettlementMismatch
	}
	estimate, ok := l.holds[reservation.ID]
	if !ok {
		return errUnknownReservation
	}
	if record.OutputTokens != estimate {
		return errSettlementMismatch
	}
	delete(l.holds, reservation.ID)
	l.reconciled[reservation.ID] = record
	return nil
}

func (l *idLedger) Release(_ context.Context, reservation Reservation) error {
	l.releaseCalls.Add(1)
	l.mu.Lock()
	defer l.mu.Unlock()
	if _, ok := l.holds[reservation.ID]; !ok {
		return errUnknownReservation
	}
	delete(l.holds, reservation.ID)
	return nil
}

func itoa(n int64) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

var (
	errUnknownReservation = errString("unknown reservation")
	errSettlementMismatch = errString("reservation mismatch")
)

type errString string

func (e errString) Error() string { return string(e) }

func TestUsageRecordHidesReservation(t *testing.T) {
	raw, err := json.Marshal(UsageRecord{KeyID: "k", Reservation: Reservation{ID: "rsv-secret-id"}})
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte("rsv-secret-id")) {
		t.Fatalf("reservation leaked into JSON: %s", raw)
	}
}
