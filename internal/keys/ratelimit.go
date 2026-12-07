package keys

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"sync"
	"time"
)

// LimitReason explains why a decision denied a request.
type LimitReason string

const (
	LimitOK              LimitReason = ""
	LimitUnauthenticated LimitReason = "unauthenticated"
	LimitRevoked         LimitReason = "revoked"
	LimitExpired         LimitReason = "expired"
	LimitRPM             LimitReason = "rpm_exceeded"
	LimitTPM             LimitReason = "tpm_exceeded"
	LimitBudget          LimitReason = "monthly_budget_exceeded"
)

// Decision is a rate-limit result suitable for JSON control-plane responses.
type Decision struct {
	Allowed          bool          `json:"allowed"`
	Reason           LimitReason   `json:"reason,omitempty"`
	RetryAfter       time.Duration `json:"-"`
	RetryAfterMS     int64         `json:"retry_after_ms,omitempty"`
	RPMRemaining     float64       `json:"rpm_remaining"`
	TPMRemaining     float64       `json:"tpm_remaining"`
	MonthlyRemaining int64         `json:"monthly_remaining"`
	// Reservation is the monthly hold created by this decision. It is set only
	// when Allowed is true and a positive estimate was reserved against a
	// monthly budget. Control-plane JSON omits it; adapters copy ID into the
	// proxy reservation. An empty ID means no hold was taken.
	Reservation Reservation `json:"-"`
}

// ReservationID is the identity of one Allow's monthly budget hold. It is not
// a key ID. Pass it to Reconcile or Release. Completions and cancellations
// match this value only, so an out-of-order completion cannot settle a
// different in-flight request.
type ReservationID string

// Held reports whether id names a hold.
func (id ReservationID) Held() bool { return id != "" }

// Reservation is one allowed request's monthly budget hold. Estimate is the
// token count reserved at Allow. Reconcile replaces that estimate with actual
// usage; Release drops it. KeyID is the key the hold was charged to.
type Reservation struct {
	ID       ReservationID
	KeyID    string
	Estimate int64
}

// Held reports whether this value names a hold.
func (r Reservation) Held() bool { return r.ID.Held() }

const unlimited = -1

// ErrInvalidEstimate is returned when a caller charges a negative token count.
var ErrInvalidEstimate = errors.New("keys: token estimate must not be negative")

// defaultReservationTTL bounds how long an Allow reservation holds monthly
// budget before RecordUsage or Release. Dropped proxy usage records therefore
// cannot pin a key at its budget forever.
const defaultReservationTTL = 15 * time.Minute

func decision(allowed bool, reason LimitReason, retry time.Duration, rpm, tpm float64, budget int64) Decision {
	d := Decision{
		Allowed:          allowed,
		Reason:           reason,
		RetryAfter:       retry,
		RPMRemaining:     rpm,
		TPMRemaining:     tpm,
		MonthlyRemaining: budget,
	}
	if retry > 0 {
		d.RetryAfterMS = retry.Milliseconds()
		if d.RetryAfterMS == 0 {
			d.RetryAfterMS = 1
		}
	}
	return d
}

// UsageStore persists and reads the usage ledger. *Store implements it.
type UsageStore interface {
	UsageForMonth(ctx context.Context, keyID string, month time.Time) (Usage, error)
	RecordUsage(ctx context.Context, keyID string, at time.Time, usage Usage) error
}

type tokenBucket struct {
	capacity float64
	rate     float64
	tokens   float64
	last     time.Time
}

func (b *tokenBucket) configure(now time.Time, limit int) {
	capacity := float64(limit)
	if capacity < 0 {
		capacity = 0
	}
	if b.capacity == capacity && !b.last.IsZero() {
		return
	}
	b.capacity = capacity
	b.rate = capacity / 60 // tokens per second
	b.last = now
	if capacity > 0 {
		b.tokens = capacity
	} else {
		b.tokens = 0
	}
}

func (b *tokenBucket) refill(now time.Time) {
	if b.capacity <= 0 {
		b.last = now
		return
	}
	if b.last.IsZero() {
		b.last = now
		b.tokens = b.capacity
		return
	}
	if now.Before(b.last) {
		// A backward clock step must not mint tokens.
		b.last = now
		return
	}
	elapsed := now.Sub(b.last).Seconds()
	if elapsed <= 0 {
		return
	}
	b.tokens += elapsed * b.rate
	if b.tokens > b.capacity {
		b.tokens = b.capacity
	}
	b.last = now
}

func (b *tokenBucket) retry(needed float64) time.Duration {
	if b.rate <= 0 || b.tokens >= needed || needed > b.capacity {
		return 0
	}
	seconds := (needed - b.tokens) / b.rate
	d := time.Duration(seconds * float64(time.Second))
	if d < time.Millisecond {
		d = time.Millisecond
	}
	return d
}

func (b *tokenBucket) remaining() float64 {
	if b.capacity <= 0 {
		return unlimited
	}
	if b.tokens < 0 {
		return 0
	}
	if b.tokens > b.capacity {
		return b.capacity
	}
	return b.tokens
}

// reservation is one request's monthly estimate. active holds count against
// the budget. expired holds no longer count, but they keep their ID so a late
// Reconcile still charges that request and cannot settle a different one.
type reservation struct {
	id     ReservationID
	tokens int64
	at     time.Time
}

type limitState struct {
	mu        sync.Mutex
	loaded    bool
	month     time.Time
	persisted int64
	reserved  []reservation
	expired   []reservation
	rpm       tokenBucket
	tpm       tokenBucket
}

func (s *limitState) outstanding() int64 {
	var n int64
	for _, item := range s.reserved {
		n += item.tokens
	}
	return n
}

func (s *limitState) contains(id ReservationID) bool {
	if id == "" {
		return false
	}
	for _, item := range s.reserved {
		if item.id == id {
			return true
		}
	}
	for _, item := range s.expired {
		if item.id == id {
			return true
		}
	}
	return false
}

func dropReservation(list []reservation, id ReservationID) ([]reservation, bool) {
	for i, item := range list {
		if item.id == id {
			return append(list[:i], list[i+1:]...), true
		}
	}
	return list, false
}

func (s *limitState) remove(id ReservationID) bool {
	if id == "" {
		return false
	}
	if next, ok := dropReservation(s.reserved, id); ok {
		s.reserved = next
		return true
	}
	if next, ok := dropReservation(s.expired, id); ok {
		s.expired = next
		return true
	}
	return false
}

func (s *limitState) parkExpired(now time.Time, ttl time.Duration) {
	if ttl <= 0 || len(s.reserved) == 0 {
		return
	}
	cutoff := now.Add(-ttl)
	kept := make([]reservation, 0, len(s.reserved))
	for _, item := range s.reserved {
		if item.at.After(cutoff) {
			kept = append(kept, item)
		} else {
			s.expired = append(s.expired, item)
		}
	}
	if len(kept) == 0 {
		s.reserved = nil
		return
	}
	s.reserved = kept
}

func (s *limitState) parkAll() {
	if len(s.reserved) == 0 {
		return
	}
	s.expired = append(s.expired, s.reserved...)
	s.reserved = nil
}

func remainingBudget(limit, persisted, outstanding int64) int64 {
	if limit <= 0 {
		return unlimited
	}
	used := persisted + outstanding
	if used >= limit {
		return 0
	}
	return limit - used
}

// LimiterOption configures a RateLimiter.
type LimiterOption func(*RateLimiter)

// WithLimiterClock injects the fallback clock.
func WithLimiterClock(now func() time.Time) LimiterOption {
	return func(l *RateLimiter) {
		if now != nil {
			l.now = now
		}
	}
}

// WithReservationTTL sets how long an estimated monthly charge is held before
// it expires. Zero disables expiry. Negative values are treated as zero.
func WithReservationTTL(ttl time.Duration) LimiterOption {
	return func(l *RateLimiter) {
		if ttl < 0 {
			ttl = 0
		}
		l.reservationTTL = ttl
		l.ttlSet = true
	}
}

// RateLimiter enforces per-key RPM, TPM, expiry, and monthly token budgets.
// Buckets are in-process and refill continuously. Monthly budgets count
// persisted usage plus in-flight estimates so two Allows cannot both pass on
// the same remaining budget. A zero RPM, TPM, or budget means unlimited.
// RPMRemaining, TPMRemaining, and MonthlyRemaining use -1 for unlimited.
//
// Each monthly hold has a ReservationID. Reconcile and Release settle only
// that ID. Lock order is limitState.mu, then indexMu. indexMu is never held
// while acquiring limitState.mu.
type RateLimiter struct {
	backend        UsageStore
	now            func() time.Time
	reservationTTL time.Duration
	ttlSet         bool

	statesMu sync.Mutex
	states   map[string]*limitState

	indexMu sync.Mutex
	index   map[ReservationID]string
}

// NewRateLimiter creates a limiter. backend may be nil for isolated tests, in
// which case monthly totals are tracked in memory only.
func NewRateLimiter(backend UsageStore, opts ...LimiterOption) *RateLimiter {
	l := &RateLimiter{
		backend:        backend,
		now:            time.Now,
		reservationTTL: defaultReservationTTL,
		states:         make(map[string]*limitState),
		index:          make(map[ReservationID]string),
	}
	for _, opt := range opts {
		opt(l)
	}
	if l.now == nil {
		l.now = time.Now
	}
	if !l.ttlSet {
		l.reservationTTL = defaultReservationTTL
	}
	return l
}

func (l *RateLimiter) stateFor(keyID string) *limitState {
	l.statesMu.Lock()
	defer l.statesMu.Unlock()
	state := l.states[keyID]
	if state == nil {
		state = &limitState{}
		l.states[keyID] = state
	}
	return state
}

// Reset discards in-memory bucket and budget state for one key.
func (l *RateLimiter) Reset(keyID string) {
	l.statesMu.Lock()
	delete(l.states, keyID)
	l.statesMu.Unlock()
	l.dropIndexForKey(keyID)
}

// ResetAll discards all in-memory limiter state.
func (l *RateLimiter) ResetAll() {
	l.statesMu.Lock()
	l.states = make(map[string]*limitState)
	l.statesMu.Unlock()
	l.indexMu.Lock()
	l.index = make(map[ReservationID]string)
	l.indexMu.Unlock()
}

func (l *RateLimiter) remember(id ReservationID, keyID string) {
	if id == "" || keyID == "" {
		return
	}
	l.indexMu.Lock()
	l.index[id] = keyID
	l.indexMu.Unlock()
}

func (l *RateLimiter) lookup(id ReservationID) (string, bool) {
	if id == "" {
		return "", false
	}
	l.indexMu.Lock()
	keyID, ok := l.index[id]
	l.indexMu.Unlock()
	return keyID, ok
}

func (l *RateLimiter) forget(id ReservationID) {
	if id == "" {
		return
	}
	l.indexMu.Lock()
	delete(l.index, id)
	l.indexMu.Unlock()
}

func (l *RateLimiter) dropIndexForKey(keyID string) {
	l.indexMu.Lock()
	for id, owner := range l.index {
		if owner == keyID {
			delete(l.index, id)
		}
	}
	l.indexMu.Unlock()
}

func newReservationID() (ReservationID, error) {
	var buf [16]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", fmt.Errorf("keys: reservation id: %w", err)
	}
	return ReservationID("rsv_" + hex.EncodeToString(buf[:])), nil
}

func (l *RateLimiter) loadMonth(ctx context.Context, state *limitState, key Key, month time.Time) error {
	if state.loaded && state.month.Equal(month) {
		return nil
	}
	var persisted int64
	if l.backend != nil {
		usage, err := l.backend.UsageForMonth(ctx, key.ID, month)
		if err != nil {
			return fmt.Errorf("keys: load monthly usage: %w", err)
		}
		persisted = usage.Tokens()
	}
	if state.loaded && !state.month.Equal(month) {
		// The previous month's estimates must not block the new month, but
		// their IDs stay reconcilable so a late completion cannot be dropped
		// or applied to a different request.
		state.parkAll()
	}
	state.month = month
	state.persisted = persisted
	state.loaded = true
	return nil
}

// Allow checks and consumes one request. tokens is the estimated total token
// cost (for example prompt tokens plus max output tokens) charged against TPM
// and, when a monthly budget is set, reserved until Reconcile or Release.
// The returned Decision.Reservation.ID identifies that hold. RPM and TPM are
// spent immediately and are not refunded by Release.
func (l *RateLimiter) Allow(ctx context.Context, key Key, tokens int64, now time.Time) (Decision, error) {
	if tokens < 0 {
		return Decision{}, ErrInvalidEstimate
	}
	if key.ID == "" {
		return Decision{}, ErrInvalidKeyID
	}
	if now.IsZero() {
		now = l.now()
	}
	now = now.UTC()

	if key.Revoked() {
		return decision(false, LimitRevoked, 0, unlimited, unlimited, unlimited), nil
	}
	if key.Expired(now) {
		return decision(false, LimitExpired, 0, unlimited, unlimited, unlimited), nil
	}

	state := l.stateFor(key.ID)
	state.mu.Lock()
	defer state.mu.Unlock()

	month := monthStart(now)
	if key.MonthlyTokenBudget > 0 {
		if err := l.loadMonth(ctx, state, key, month); err != nil {
			return Decision{}, err
		}
		state.parkExpired(now, l.reservationTTL)
	}

	state.rpm.configure(now, key.RPM)
	state.rpm.refill(now)
	state.tpm.configure(now, key.TPM)
	state.tpm.refill(now)

	rpmRemaining := state.rpm.remaining()
	tpmRemaining := state.tpm.remaining()
	budget := remainingBudget(key.MonthlyTokenBudget, state.persisted, state.outstanding())

	if key.RPM > 0 && state.rpm.tokens < 1 {
		return decision(false, LimitRPM, state.rpm.retry(1), rpmRemaining, tpmRemaining, budget), nil
	}
	if key.TPM > 0 && tokens > 0 && (float64(tokens) > state.tpm.capacity || state.tpm.tokens < float64(tokens)) {
		return decision(false, LimitTPM, state.tpm.retry(float64(tokens)), rpmRemaining, tpmRemaining, budget), nil
	}
	if key.MonthlyTokenBudget > 0 && (budget == 0 || tokens > budget) {
		retry := month.AddDate(0, 1, 0).Sub(now)
		if retry < 0 {
			retry = 0
		}
		return decision(false, LimitBudget, retry, rpmRemaining, tpmRemaining, budget), nil
	}

	var hold Reservation
	if key.MonthlyTokenBudget > 0 && tokens > 0 {
		id, err := newReservationID()
		if err != nil {
			return Decision{}, err
		}
		hold = Reservation{ID: id, KeyID: key.ID, Estimate: tokens}
	}

	if key.RPM > 0 {
		state.rpm.tokens--
	}
	if key.TPM > 0 && tokens > 0 {
		state.tpm.tokens -= float64(tokens)
	}
	if hold.Held() {
		state.reserved = append(state.reserved, reservation{id: hold.ID, tokens: tokens, at: now})
		l.remember(hold.ID, key.ID)
	}
	budget = remainingBudget(key.MonthlyTokenBudget, state.persisted, state.outstanding())
	granted := decision(true, LimitOK, 0, state.rpm.remaining(), state.tpm.remaining(), budget)
	granted.Reservation = hold
	return granted, nil
}

// Release drops the monthly hold named by id and records nothing. id is the
// reservation ID from Decision.Reservation, not a key ID. An unknown, empty,
// or already settled ID is a no-op and does not release any other hold. RPM
// and TPM spent at Allow are not refunded. A hold that has passed its TTL is
// removed as well; it was already excluded from the budget.
func (l *RateLimiter) Release(id ReservationID) error {
	if id == "" {
		return nil
	}
	keyID, ok := l.lookup(id)
	if !ok {
		return nil
	}
	state := l.stateFor(keyID)
	state.mu.Lock()
	defer state.mu.Unlock()
	if !state.remove(id) {
		l.forget(id)
		return nil
	}
	l.forget(id)
	return nil
}

// Reconcile persists usage and replaces the monthly hold named by id with the
// actual token count. at is the ledger timestamp; a zero time uses the limiter
// clock. An unknown, empty, or already settled ID is a successful no-op: it
// does not write usage and does not change any other hold. A persistence or
// load error leaves the hold in place. Actual usage may be smaller or larger
// than the estimate. After the reservation TTL the hold no longer counts
// against the budget, but reconciling it still records the actual tokens.
func (l *RateLimiter) Reconcile(ctx context.Context, id ReservationID, at time.Time, usage Usage) error {
	usage = usage.Normalized()
	if err := usage.Validate(); err != nil {
		return err
	}
	if id == "" {
		return nil
	}
	keyID, ok := l.lookup(id)
	if !ok {
		return nil
	}
	if at.IsZero() {
		at = l.now()
	}
	at = at.UTC()
	month := monthStart(at)

	state := l.stateFor(keyID)
	state.mu.Lock()
	defer state.mu.Unlock()
	if !state.contains(id) {
		l.forget(id)
		return nil
	}
	// An active hold is still inside the budget gate. Its actual tokens have
	// to land in that same in-memory total. Charging a different month, or
	// skipping the charge, would free the estimate and bypass the budget.
	inActive := false
	for _, item := range state.reserved {
		if item.id == id {
			inActive = true
			break
		}
	}
	if inActive {
		if !state.loaded {
			if err := l.loadMonth(ctx, state, Key{ID: keyID}, month); err != nil {
				return err
			}
		}
	} else if !state.loaded || state.month.Equal(month) {
		if err := l.loadMonth(ctx, state, Key{ID: keyID}, month); err != nil {
			return err
		}
	}
	if !state.contains(id) {
		l.forget(id)
		return nil
	}
	if l.backend != nil {
		if err := l.backend.RecordUsage(ctx, keyID, at, usage); err != nil {
			return fmt.Errorf("keys: persist usage: %w", err)
		}
	}
	if inActive || (state.loaded && state.month.Equal(month)) {
		state.persisted += usage.Tokens()
	}
	state.remove(id)
	l.forget(id)
	return nil
}

// RecordUsage persists usage into the ledger and, when the key has a monthly
// budget, into the in-memory month total. It does not settle a hold. Attach
// actual tokens to the request that reserved them with Reconcile.
func (l *RateLimiter) RecordUsage(ctx context.Context, key Key, at time.Time, usage Usage) error {
	usage = usage.Normalized()
	if err := usage.Validate(); err != nil {
		return err
	}
	if key.ID == "" {
		return ErrInvalidKeyID
	}
	if at.IsZero() {
		at = l.now()
	}
	at = at.UTC()

	state := l.stateFor(key.ID)
	state.mu.Lock()
	defer state.mu.Unlock()

	if key.MonthlyTokenBudget > 0 {
		if err := l.loadMonth(ctx, state, key, monthStart(at)); err != nil {
			return err
		}
	}
	if l.backend != nil {
		if err := l.backend.RecordUsage(ctx, key.ID, at, usage); err != nil {
			return fmt.Errorf("keys: persist usage: %w", err)
		}
	}
	if key.MonthlyTokenBudget <= 0 {
		return nil
	}
	state.persisted += usage.Tokens()
	return nil
}
