package proxy

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultHealthPath     = "/health"
	defaultHealthInterval = 5 * time.Second
)

// UpstreamSpec identifies one llama-server router or worker.
type UpstreamSpec struct {
	ID  string
	URL string
}

// UpstreamStatus is the sanitized pool member view exposed to the TUI.
type UpstreamStatus struct {
	ID        string    `json:"id"`
	Healthy   bool      `json:"healthy"`
	InFlight  int64     `json:"in_flight"`
	Requests  int64     `json:"requests"`
	Errors    int64     `json:"errors"`
	LastCheck time.Time `json:"last_check,omitempty"`
	LastError string    `json:"last_error,omitempty"`
	Draining  bool      `json:"draining,omitempty"`
}

type upstreamState struct {
	id       string
	base     *url.URL
	inflight atomic.Int64
	healthy  atomic.Bool
	draining atomic.Bool
	requests atomic.Int64
	errors   atomic.Int64
	lastErr  atomic.Pointer[string]
	lastSeen atomic.Int64 // unix nanoseconds
}

func (u *upstreamState) setLastError(msg string) {
	u.lastErr.Store(&msg)
}

func (u *upstreamState) lastError() string {
	if p := u.lastErr.Load(); p != nil {
		return *p
	}
	return ""
}

// PoolOptions configures health checking and upstream authentication.
type PoolOptions struct {
	Client         *http.Client
	HealthPath     string
	HealthInterval time.Duration
	// APIKey is the internal llama-server shared secret. It is sent upstream
	// instead of any client credential and never exposed in status output.
	APIKey string
	Now    func() time.Time
	Logf   func(level, message string)
}

// Pool is a least-inflight, health-checked upstream set.
type Pool struct {
	mu       sync.RWMutex
	ups      []*upstreamState
	client   *http.Client
	health   string
	interval time.Duration
	apiKey   string
	now      func() time.Time
	logf     func(level, message string)
	cancel   context.CancelFunc
	done     chan struct{}
	started  bool
}

// NewPool validates specs and creates an optimistically-healthy pool. The
// first health pass runs when Start is called.
func NewPool(specs []UpstreamSpec, opts PoolOptions) (*Pool, error) {
	if len(specs) == 0 {
		return nil, errors.New("proxy: upstream pool requires at least one upstream")
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	if opts.Client == nil {
		opts.Client = NewHTTPClient()
	}
	if opts.HealthPath == "" {
		opts.HealthPath = defaultHealthPath
	}
	if opts.HealthInterval <= 0 {
		opts.HealthInterval = defaultHealthInterval
	}
	if opts.HealthInterval < 100*time.Millisecond {
		opts.HealthInterval = 100 * time.Millisecond
	}
	if !strings.HasPrefix(opts.HealthPath, "/") {
		opts.HealthPath = "/" + opts.HealthPath
	}

	pool := &Pool{
		client:   opts.Client,
		health:   opts.HealthPath,
		interval: opts.HealthInterval,
		apiKey:   opts.APIKey,
		now:      opts.Now,
		logf:     opts.Logf,
	}
	seen := make(map[string]struct{}, len(specs))
	for i, spec := range specs {
		base, err := url.Parse(spec.URL)
		if err != nil {
			return nil, fmt.Errorf("proxy: parse upstream %q: %w", spec.ID, err)
		}
		if base.User != nil {
			return nil, fmt.Errorf("proxy: upstream %q must not embed credentials", spec.ID)
		}
		if base.Scheme != "http" && base.Scheme != "https" {
			return nil, fmt.Errorf("proxy: upstream %q must use http or https", spec.ID)
		}
		if base.Host == "" {
			return nil, fmt.Errorf("proxy: upstream %q has no host", spec.ID)
		}
		id := spec.ID
		if id == "" {
			id = base.Host
			if id == "" {
				id = fmt.Sprintf("upstream-%d", i)
			}
		}
		if _, ok := seen[id]; ok {
			return nil, fmt.Errorf("proxy: duplicate upstream id %q", id)
		}
		seen[id] = struct{}{}
		state := &upstreamState{id: id, base: base}
		state.healthy.Store(true)
		pool.ups = append(pool.ups, state)
	}
	return pool, nil
}

// NewHTTPClient returns a streaming-friendly client with connection reuse and
// no whole-response timeout. Request contexts govern cancellation.
func NewHTTPClient() *http.Client {
	tr, ok := http.DefaultTransport.(*http.Transport)
	if !ok {
		return &http.Client{}
	}
	clone := tr.Clone()
	clone.MaxIdleConns = 100
	clone.MaxIdleConnsPerHost = 32
	clone.IdleConnTimeout = 90 * time.Second
	clone.DisableCompression = true
	clone.Proxy = nil
	return &http.Client{
		Transport: clone,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

// Start launches the health checker. It is safe to call more than once.
func (p *Pool) Start(ctx context.Context) {
	p.mu.Lock()
	if p.started {
		p.mu.Unlock()
		return
	}
	p.started = true
	runCtx, cancel := context.WithCancel(ctx)
	p.cancel = cancel
	p.done = make(chan struct{})
	done := p.done
	p.mu.Unlock()

	go func() {
		defer close(done)
		p.checkAll(runCtx)
		ticker := time.NewTicker(p.interval)
		defer ticker.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
				p.checkAll(runCtx)
			}
		}
	}()
}

// Close stops health checking and waits for the loop to exit.
func (p *Pool) Close() {
	p.mu.Lock()
	cancel := p.cancel
	done := p.done
	p.started = false
	p.cancel = nil
	p.done = nil
	p.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if done != nil {
		<-done
	}
}

// Len reports the number of configured upstreams.
func (p *Pool) Len() int {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return len(p.ups)
}

// CheckNow runs one health pass. Cancellation leaves the previous state in place
// so shutdown does not flap every upstream to unhealthy.
func (p *Pool) CheckNow(ctx context.Context) { p.checkAll(ctx) }

// Drain removes one upstream from rotation and waits for its in-flight requests
// only when WaitIdle is used. Already acquired handles still complete.
func (p *Pool) Drain(id string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, state := range p.ups {
		if state.id == id {
			state.draining.Store(true)
			state.healthy.Store(false)
			return true
		}
	}
	return false
}

// InFlight reports the total acquired slots that have not been released.
func (p *Pool) InFlight() int64 {
	p.mu.RLock()
	defer p.mu.RUnlock()
	var n int64
	for _, state := range p.ups {
		n += state.inflight.Load()
	}
	return n
}

// WaitIdle blocks until every acquired slot is released or ctx ends.
func (p *Pool) WaitIdle(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	ticker := time.NewTicker(2 * time.Millisecond)
	defer ticker.Stop()
	for {
		if p.InFlight() == 0 {
			return nil
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("proxy: drain upstreams: %w", ctx.Err())
		case <-ticker.C:
		}
	}
}

func (p *Pool) checkAll(ctx context.Context) {
	p.mu.RLock()
	states := append([]*upstreamState(nil), p.ups...)
	p.mu.RUnlock()
	var wg sync.WaitGroup
	for _, state := range states {
		wg.Add(1)
		go func(st *upstreamState) {
			defer wg.Done()
			p.checkOne(ctx, st)
		}(state)
	}
	wg.Wait()
}

func (p *Pool) checkOne(ctx context.Context, state *upstreamState) {
	timeout := p.interval
	if timeout > 3*time.Second {
		timeout = 3 * time.Second
	}
	if timeout < 500*time.Millisecond {
		timeout = 500 * time.Millisecond
	}
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	target := *state.base
	target.Path = joinURLPath(state.base.Path, p.health)
	target.RawQuery = ""
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, target.String(), nil)
	if err != nil {
		p.mark(state, false, "invalid health request")
		return
	}
	if p.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.apiKey)
	}
	resp, err := p.client.Do(req)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return
		}
		p.mark(state, false, classifyUpstreamError(err))
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
	_ = resp.Body.Close()
	if resp.StatusCode >= 200 && resp.StatusCode < 400 {
		p.mark(state, true, "")
		return
	}
	p.mark(state, false, fmt.Sprintf("health status %d", resp.StatusCode))
}

func (p *Pool) mark(state *upstreamState, healthy bool, reason string) {
	was := state.healthy.Swap(healthy)
	state.lastSeen.Store(p.now().UnixNano())
	if healthy {
		state.setLastError("")
	} else {
		state.setLastError(reason)
	}
	if was != healthy && p.logf != nil {
		if healthy {
			p.logf("info", "upstream "+state.id+" healthy")
		} else {
			p.logf("warn", "upstream "+state.id+" unhealthy: "+reason)
		}
	}
}

// Handle represents one acquired upstream slot. It must be released exactly
// once; Done does that after the response stream finishes.
type Handle struct {
	pool  *Pool
	state *upstreamState
	once  sync.Once
}

// ID returns the upstream identifier.
func (h *Handle) ID() string { return h.state.id }

// URL resolves an inbound path and query onto the upstream base URL.
func (h *Handle) URL(path, rawQuery string) string {
	u := *h.state.base
	u.Path = joinURLPath(h.state.base.Path, path)
	u.RawQuery = rawQuery
	return u.String()
}

// Base returns a copy of the upstream base URL.
func (h *Handle) Base() *url.URL {
	u := *h.state.base
	return &u
}

// Authorize installs the internal llama-server credential and removes any
// client bearer token. The key is never written to logs or status output.
func (h *Handle) Authorize(req *http.Request) {
	if h == nil || req == nil {
		return
	}
	if h.pool.apiKey == "" {
		req.Header.Del("Authorization")
		return
	}
	req.Header.Set("Authorization", "Bearer "+h.pool.apiKey)
}

// Done records the outcome and releases the inflight slot. Transport failures
// and 502/503/504 mark the upstream unhealthy until the next health pass.
// Context cancellation and deadlines are client-side and do not fail the pool.
func (h *Handle) Done(status int, err error) {
	h.once.Do(func() {
		h.state.requests.Add(1)
		if err != nil || status >= 500 {
			h.state.errors.Add(1)
		}
		if isTransportFailure(err) || status == http.StatusBadGateway || status == http.StatusServiceUnavailable || status == http.StatusGatewayTimeout {
			h.state.healthy.Store(false)
			if err != nil {
				h.state.setLastError(classifyUpstreamError(err))
			} else {
				h.state.setLastError(fmt.Sprintf("status %d", status))
			}
		}
		h.state.inflight.Add(-1)
	})
}

// Release releases the slot without recording an outcome.
func (h *Handle) Release() {
	h.once.Do(func() { h.state.inflight.Add(-1) })
}

// Acquire selects the healthy upstream with the fewest inflight requests,
// excluding already-tried IDs. When every upstream is unhealthy it falls back
// to the least-inflight member so a recovering server can still be probed.
func (p *Pool) Acquire(exclude map[string]bool) *Handle {
	p.mu.Lock()
	defer p.mu.Unlock()
	best := pickUpstream(p.ups, exclude, true)
	if best == nil {
		best = pickUpstream(p.ups, exclude, false)
	}
	if best == nil {
		return nil
	}
	best.inflight.Add(1)
	return &Handle{pool: p, state: best}
}

func pickUpstream(states []*upstreamState, exclude map[string]bool, healthyOnly bool) *upstreamState {
	var best *upstreamState
	for _, state := range states {
		if exclude[state.id] || state.draining.Load() {
			continue
		}
		if healthyOnly && !state.healthy.Load() {
			continue
		}
		if best == nil || betterUpstream(state, best) {
			best = state
		}
	}
	return best
}

func betterUpstream(a, b *upstreamState) bool {
	ai, bi := a.inflight.Load(), b.inflight.Load()
	if ai != bi {
		return ai < bi
	}
	ar, br := a.requests.Load(), b.requests.Load()
	if ar != br {
		return ar < br
	}
	return a.id < b.id
}

// Status returns a stable, sanitized snapshot ordered by acquisition priority.
func (p *Pool) Status() []UpstreamStatus {
	p.mu.RLock()
	states := append([]*upstreamState(nil), p.ups...)
	p.mu.RUnlock()
	out := make([]UpstreamStatus, 0, len(states))
	for _, state := range states {
		var lastCheck time.Time
		if ns := state.lastSeen.Load(); ns > 0 {
			lastCheck = time.Unix(0, ns)
		}
		out = append(out, UpstreamStatus{
			ID:        state.id,
			Healthy:   state.healthy.Load(),
			InFlight:  state.inflight.Load(),
			Requests:  state.requests.Load(),
			Errors:    state.errors.Load(),
			LastCheck: lastCheck,
			LastError: clip(redactAll(state.lastError(), p.apiKey), 200),
			Draining:  state.draining.Load(),
		})
	}
	return out
}

// Primary returns the base URL of the preferred healthy upstream, or the first
// upstream when none are healthy. It is used by the metrics scraper.
func (p *Pool) Primary() *url.URL {
	p.mu.RLock()
	defer p.mu.RUnlock()
	best := pickUpstream(p.ups, nil, true)
	if best == nil {
		best = pickUpstream(p.ups, nil, false)
	}
	if best == nil {
		return nil
	}
	u := *best.base
	return &u
}

func joinURLPath(base, next string) string {
	switch {
	case base == "" || base == "/":
		if next == "" {
			return "/"
		}
		return next
	case next == "":
		return base
	case strings.HasSuffix(base, "/") && strings.HasPrefix(next, "/"):
		return base + next[1:]
	case !strings.HasSuffix(base, "/") && !strings.HasPrefix(next, "/"):
		return base + "/" + next
	default:
		return base + next
	}
}

func classifyUpstreamError(err error) string {
	if err == nil {
		return ""
	}
	if errors.Is(err, context.Canceled) {
		return "canceled"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "timeout"
	}
	var ne net.Error
	if errors.As(err, &ne) && ne.Timeout() {
		return "timeout"
	}
	return "unreachable"
}

func isTransportFailure(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	return true
}
