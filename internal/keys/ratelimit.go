package keys

import (
	"context"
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
}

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

// reservation is an in-flight monthly estimate created by Allow and released
// by RecordUsage, Release, expiry, or a month rollover.
type reservation struct {
	tokens int64
	at     time.Time
}

type limitState struct {
	mu        sync.Mutex
	loaded    bool
	month     time.Time
	persisted int64
	reserved  []reservation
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

func (s *limitState) expire(now time.Time, ttl time.Duration) {
	if ttl <= 0 || len(s.reserved) == 0 {
		return
	}
	cutoff := now.Add(-ttl)
	i := 0
	for i < len(s.reserved) && !s.reserved[i].at.After(cutoff) {
		i++
	}
	if i == 0 {
		return
	}
	if i >= len(s.reserved) {
		s.reserved = nil
		return
	}
	s.reserved = append([]reservation(nil), s.reserved[i:]...)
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
type RateLimiter struct {
	backend        UsageStore
	now            func() time.Time
	reservationTTL time.Duration
	ttlSet         bool

	statesMu sync.Mutex
	states   map[string]*limitState
}

// NewRateLimiter creates a limiter. backend may be nil for isolated tests, in
// which case monthly totals are tracked in memory only.
func NewRateLimiter(backend UsageStore, opts ...LimiterOption) *RateLimiter {
	l := &RateLimiter{
		backend:        backend,
		now:            time.Now,
		reservationTTL: defaultReservationTTL,
		states:         make(map[string]*limitState),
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
}

// ResetAll discards all in-memory limiter state.
func (l *RateLimiter) ResetAll() {
	l.statesMu.Lock()
	l.states = make(map[string]*limitState)
	l.statesMu.Unlock()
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
	if !state.month.Equal(month) {
		state.reserved = nil
	}
	state.month = month
	state.persisted = persisted
	state.loaded = true
	return nil
}

// Allow checks and consumes one request. tokens is the estimated total token
// cost (for example prompt tokens plus max output tokens) charged against TPM
// and, when a monthly budget is set, reserved until RecordUsage or Release.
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
		state.expire(now, l.reservationTTL)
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

	if key.RPM > 0 {
		state.rpm.tokens--
	}
	if key.TPM > 0 && tokens > 0 {
		state.tpm.tokens -= float64(tokens)
	}
	if key.MonthlyTokenBudget > 0 && tokens > 0 {
		state.reserved = append(state.reserved, reservation{tokens: tokens, at: now})
	}
	budget = remainingBudget(key.MonthlyTokenBudget, state.persisted, state.outstanding())
	return decision(true, LimitOK, 0, state.rpm.remaining(), state.tpm.remaining(), budget), nil
}

// Release drops the oldest in-flight monthly reservation for keyID. Call it
// when a request ends before RecordUsage so the estimate does not hold budget
// until the reservation TTL.
func (l *RateLimiter) Release(keyID string) {
	if keyID == "" {
		return
	}
	state := l.stateFor(keyID)
	state.mu.Lock()
	defer state.mu.Unlock()
	if len(state.reserved) == 0 {
		return
	}
	state.reserved = append([]reservation(nil), state.reserved[1:]...)
}

// RecordUsage persists usage and reconciles the oldest in-flight reservation
// with the actual token count. Call it once per successful Allow. Actual usage
// replaces that estimate, so a short completion returns unused budget.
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
	if len(state.reserved) > 0 && (usage.Requests > 0 || usage.Tokens() > 0) {
		state.reserved = append([]reservation(nil), state.reserved[1:]...)
	}
	return nil
}
