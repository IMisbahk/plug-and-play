package proxy

import (
	"context"
	"errors"
	"time"
)

const (
	// DefaultAddr is the loopback listening address mandated by the architecture.
	DefaultAddr = "127.0.0.1:8081"
	// DefaultMaxRequestBody bounds request bodies buffered for upstream retries.
	DefaultMaxRequestBody = 32 << 20
	// RecentCapacity is the number of request records retained for the live TUI.
	RecentCapacity = 100
	// EventCapacity is the number of control-plane log events retained.
	EventCapacity = 500
)

// Principal is the authenticated identity attached to a request. KeyID must be
// a non-secret identifier (for example a truncated SHA-256), never the bearer
// token itself.
type Principal struct {
	KeyID string `json:"key_id"`
	Name  string `json:"name,omitempty"`
}

// Authenticator validates a bearer token. Implementations must compare tokens
// in constant time, enforce expiry/revocation, and avoid returning the token in
// error strings.
type Authenticator interface {
	Authenticate(ctx context.Context, token string) (Principal, error)
}

// AuthFunc adapts a function to Authenticator.
type AuthFunc func(ctx context.Context, token string) (Principal, error)

// Authenticate implements Authenticator.
func (f AuthFunc) Authenticate(ctx context.Context, token string) (Principal, error) {
	return f(ctx, token)
}

// ErrUnauthorized is the only authentication failure the proxy treats as a bad
// credential. Implementations must not wrap a bearer token into this error.
var ErrUnauthorized = errors.New("proxy: unauthorized")

// Reservation is one request's budget hold. ID is assigned by the limiter and
// is the only handle the proxy will reconcile or release. An empty ID means
// the limiter did not keep a hold. ID is not a secret, but it must not be
// logged or copied into telemetry.
type Reservation struct {
	ID       string
	KeyID    string
	Estimate int64
}

// Held reports whether this value names an outstanding limiter hold.
func (r Reservation) Held() bool { return r.ID != "" }

// Decision is the rate limiter verdict for one request. Zero limit values mean
// the corresponding budget is unknown and are omitted from response headers.
// Reason is a stable machine code such as "rpm_exceeded"; it must not contain
// secrets. Reservation is set only when Allow created a hold for this call.
type Decision struct {
	Allowed           bool
	RetryAfter        time.Duration
	LimitRequests     int64
	RemainingRequests int64
	LimitTokens       int64
	RemainingTokens   int64
	Reason            string
	Reservation       Reservation
}

// Limiter applies the dual RPM/TPM token buckets owned by internal/keys. The
// estimatedTokens argument covers the prompt estimate plus any client-requested
// completion budget.
type Limiter interface {
	Allow(ctx context.Context, principal Principal, estimatedTokens int64) (Decision, error)
}

// LimiterFunc adapts a function to Limiter.
type LimiterFunc func(ctx context.Context, principal Principal, estimatedTokens int64) (Decision, error)

// Allow implements Limiter.
func (f LimiterFunc) Allow(ctx context.Context, principal Principal, estimatedTokens int64) (Decision, error) {
	return f(ctx, principal, estimatedTokens)
}

// AllowAll returns a limiter that always admits requests. It is useful for
// local-only deployments and tests.
func AllowAll() Limiter {
	return LimiterFunc(func(context.Context, Principal, int64) (Decision, error) {
		return Decision{Allowed: true}, nil
	})
}

// UsageRecord is the sanitized accounting row handed to the asynchronous usage
// sink. It never contains prompts, completions, headers, or API keys.
type UsageRecord struct {
	KeyID         string        `json:"key_id"`
	RequestID     uint64        `json:"request_id"`
	At            time.Time     `json:"at"`
	Path          string        `json:"path"`
	Upstream      string        `json:"upstream,omitempty"`
	Status        int           `json:"status"`
	InputTokens   int64         `json:"input_tokens"`
	OutputTokens  int64         `json:"output_tokens"`
	UsageReported bool          `json:"usage_reported"`
	Reasoning     bool          `json:"reasoning"`
	Duration      time.Duration `json:"-"`
	TTFT          time.Duration `json:"-"`
	// Reservation is the admission hold this record settles. It is never
	// encoded into control-plane JSON.
	Reservation Reservation `json:"-"`
}

// UsageSink persists one usage record. Implementations should be fast and
// concurrency-safe because records are delivered by a single background worker.
type UsageSink interface {
	RecordUsage(ctx context.Context, record UsageRecord) error
}

// UsageSinkFunc adapts a function to UsageSink.
type UsageSinkFunc func(ctx context.Context, record UsageRecord) error

// RecordUsage implements UsageSink.
func (f UsageSinkFunc) RecordUsage(ctx context.Context, record UsageRecord) error {
	return f(ctx, record)
}

// ErrInvalidWindow reports an unsupported percentile window selector.
var ErrInvalidWindow = errors.New("proxy: invalid metrics window")

// Window selectors accepted by Metrics.Snapshot and the control socket.
const (
	Window5m  = "5m"
	Window1h  = "1h"
	WindowAll = "all"
)
