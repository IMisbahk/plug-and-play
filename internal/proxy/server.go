package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"path"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Config is the loopback proxy configuration. Authentication and accounting
// are supplied through local interfaces so this package does not import
// internal/keys. See the package doc for the CLI adapter.
type Config struct {
	Addr           string
	Upstreams      []UpstreamSpec
	Pool           *Pool
	Authenticator  Authenticator
	Anonymous      bool
	Limiter        Limiter
	Settler        Settler
	UsageSink      UsageSink
	UsageQueue     int
	UpstreamAPIKey string
	SocketPath     string
	MaxBody        int64
	Now            func() time.Time
	ReloadKeys     func(ctx context.Context) error
	HealthPath     string
	HealthInterval time.Duration
	ScrapeInterval time.Duration
	Client         *http.Client
	Logger         func(level, message string)
}

// Server is the loopback multi-tenant inference proxy.
type Server struct {
	addr        string
	auth        Authenticator
	anonymous   bool
	limit       Limiter
	settler     Settler
	pool        *Pool
	metrics     *Metrics
	scraper     *Scraper
	control     *Control
	events      *eventLog
	usage       *usageDispatcher
	client      *http.Client
	now         func() time.Time
	maxBody     int64
	upstreamKey string
	logger      func(level, message string)
	handler     http.Handler
	seq         atomic.Uint64

	mu      sync.Mutex
	httpSrv *http.Server
	cancel  context.CancelFunc
	bound   string
	started bool
}

type requestMeta struct {
	Model           string
	Stream          bool
	EstimatedTokens int64
}

// New builds a proxy. It does not listen until Start is called. Handler tests
// can use Handler without binding a port.
func New(cfg Config) (*Server, error) {
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.Authenticator == nil && !cfg.Anonymous {
		return nil, errors.New("proxy: authenticator is required")
	}
	if cfg.MaxBody <= 0 {
		cfg.MaxBody = DefaultMaxRequestBody
	}
	if cfg.Addr == "" {
		cfg.Addr = DefaultAddr
	}
	client := cfg.Client
	if client == nil {
		client = NewHTTPClient()
	}
	s := &Server{
		addr:        cfg.Addr,
		auth:        cfg.Authenticator,
		anonymous:   cfg.Anonymous,
		limit:       cfg.Limiter,
		settler:     cfg.Settler,
		now:         cfg.Now,
		maxBody:     cfg.MaxBody,
		upstreamKey: cfg.UpstreamAPIKey,
		logger:      cfg.Logger,
		events:      newEventLog(EventCapacity),
		metrics:     newMetrics(cfg.Now),
		client:      client,
	}
	if cfg.Pool != nil {
		s.pool = cfg.Pool
		if cfg.Pool.client != nil {
			s.client = cfg.Pool.client
		}
	} else {
		pool, err := NewPool(cfg.Upstreams, PoolOptions{
			Client:         client,
			HealthPath:     cfg.HealthPath,
			HealthInterval: cfg.HealthInterval,
			APIKey:         cfg.UpstreamAPIKey,
			Now:            cfg.Now,
			Logf:           func(level, msg string) { s.log(level, msg) },
		})
		if err != nil {
			return nil, err
		}
		s.pool = pool
	}
	if cfg.UsageSink != nil {
		s.usage = newUsageDispatcher(cfg.UsageSink, cfg.UsageQueue)
	}
	scraper, err := NewScraper(ScraperOptions{
		Target:   s.pool.Primary,
		Client:   s.client,
		Interval: cfg.ScrapeInterval,
		Now:      cfg.Now,
		APIKey:   s.secret(),
	})
	if err != nil {
		s.closeUsage()
		return nil, err
	}
	s.scraper = scraper
	if cfg.SocketPath != "" {
		ctl, err := NewControl(ControlOptions{
			SocketPath: cfg.SocketPath,
			Telemetry:  s.Telemetry,
			Reload:     cfg.ReloadKeys,
			Logs:       s.logs,
			Now:        cfg.Now,
		})
		if err != nil {
			s.closeUsage()
			return nil, err
		}
		s.control = ctl
	}
	s.handler = s.routes()
	return s, nil
}

// Handler returns the proxy HTTP handler.
func (s *Server) Handler() http.Handler { return s.handler }

// Addr returns the bound address after Start, or the configured address before.
func (s *Server) Addr() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.bound != "" {
		return s.bound
	}
	return s.addr
}

// Start listens on the loopback address, starts health checks and the control
// socket, and serves until Shutdown.
func (s *Server) Start(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	addr, err := validateLoopback(s.addr)
	if err != nil {
		return err
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return fmt.Errorf("proxy: listen: %w", err)
	}
	s.mu.Lock()
	if s.started {
		s.mu.Unlock()
		_ = ln.Close()
		return errors.New("proxy: already started")
	}
	runCtx, cancel := context.WithCancel(ctx)
	srv := &http.Server{
		Handler:           s.handler,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
	s.cancel = cancel
	s.httpSrv = srv
	s.bound = ln.Addr().String()
	s.started = true
	s.mu.Unlock()

	if s.pool != nil {
		s.pool.Start(runCtx)
	}
	if s.scraper != nil {
		s.scraper.Start(runCtx)
	}
	go func() {
		serveErr := srv.Serve(ln)
		if serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			s.log("error", "proxy listener stopped")
		}
	}()
	if s.control != nil {
		if err := s.control.Start(); err != nil {
			_ = s.Shutdown(context.Background())
			return err
		}
	}
	s.log("info", "proxy listening on "+s.Addr())
	return nil
}

// Shutdown stops admission, waits for active streams, flushes usage, and
// removes the control socket.
func (s *Server) Shutdown(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	s.mu.Lock()
	cancel := s.cancel
	srv := s.httpSrv
	s.cancel = nil
	s.httpSrv = nil
	s.started = false
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	var err error
	if srv != nil {
		err = srv.Shutdown(ctx)
	}
	if s.pool != nil {
		if werr := s.pool.WaitIdle(ctx); err == nil && werr != nil {
			err = werr
		}
		s.pool.Close()
	}
	if s.scraper != nil {
		s.scraper.Stop()
	}
	s.closeUsage()
	if s.control != nil {
		if cerr := s.control.Close(); err == nil && cerr != nil {
			err = cerr
		}
	}
	return err
}

// Telemetry builds the control-plane snapshot for one percentile window and
// includes the 5m, 1h, and all-time views alongside it.
func (s *Server) Telemetry(_ context.Context, window string) (Telemetry, error) {
	if window == "" {
		window = Window5m
	}
	snap, err := s.metrics.Snapshot(window)
	if err != nil {
		return Telemetry{}, err
	}
	windows := make(map[string]WindowStats, 3)
	for _, name := range []string{Window5m, Window1h, WindowAll} {
		ttft, tpot, e2e, lerr := s.metrics.Latency(name)
		if lerr != nil {
			return Telemetry{}, lerr
		}
		windows[name] = WindowStats{TTFT: ttft, TPOT: tpot, E2E: e2e}
	}
	out := Telemetry{
		Addr:      s.Addr(),
		Window:    window,
		Metrics:   snap,
		Windows:   windows,
		Upstreams: s.pool.Status(),
	}
	if s.scraper != nil {
		out.Scrape = s.scraper.Snapshot()
	}
	return out, nil
}

func (s *Server) logs(limit int) (LogsResponse, error) {
	if limit <= 0 {
		limit = 100
	}
	requests := s.metrics.Recent(limit)
	if requests == nil {
		requests = []RequestRecord{}
	}
	return LogsResponse{Events: s.events.tail(limit), Requests: requests}, nil
}

func (s *Server) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealth)
	mux.HandleFunc("/readyz", s.handleReady)
	mux.HandleFunc("/", s.handleProxy)
	return mux
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		methodNotAllowed(w, http.MethodGet)
		return
	}
	writeControlJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		methodNotAllowed(w, http.MethodGet)
		return
	}
	ready := false
	if s.pool != nil {
		for _, up := range s.pool.Status() {
			if up.Healthy && !up.Draining {
				ready = true
				break
			}
		}
	}
	status := http.StatusOK
	body := "ok"
	if !ready {
		status = http.StatusServiceUnavailable
		body = "unavailable"
	}
	writeControlJSON(w, status, map[string]string{"status": body})
}

func (s *Server) handleProxy(w http.ResponseWriter, r *http.Request) {
	started := s.now()
	rec := RequestRecord{
		ID:     s.seq.Add(1),
		At:     started,
		Method: clip(r.Method, 32),
		Path:   safePath(r.URL.Path),
	}
	var principal Principal
	var hold *admissionHold
	admitted := false
	contacted := false
	defer func() { s.finish(&rec, principal, admitted, started, hold, contacted) }()

	w.Header().Set("X-Request-Id", strconv.FormatUint(rec.ID, 10))
	if r.URL.IsAbs() || r.URL.Host != "" {
		rec.Status = http.StatusBadRequest
		rec.Error = "invalid request target"
		writeAPIError(w, rec.Status, rec.Error, "invalid_request_error")
		return
	}

	var authStatus int
	var authMsg string
	principal, authStatus, authMsg = s.authenticate(r)
	if authStatus != 0 {
		rec.Status = authStatus
		rec.Error = authMsg
		rec.KeyID = principal.KeyID
		if authStatus == 499 {
			return
		}
		errType := "authentication_error"
		if authStatus == http.StatusServiceUnavailable {
			errType = "api_error"
		}
		writeAPIError(w, authStatus, authMsg, errType)
		return
	}
	rec.KeyID = principal.KeyID

	body, err := readLimited(r.Body, s.maxBody)
	if err != nil {
		if errors.Is(err, errBodyTooLarge) {
			rec.Status = http.StatusRequestEntityTooLarge
			rec.Error = "request body too large"
		} else {
			rec.Status = http.StatusBadRequest
			rec.Error = "invalid request body"
		}
		writeAPIError(w, rec.Status, rec.Error, "invalid_request_error")
		return
	}
	meta := inspectRequest(body)
	rec.Model = meta.Model
	rec.Stream = meta.Stream

	limiter := s.limit
	if limiter == nil {
		limiter = AllowAll()
	}
	decision, err := limiter.Allow(r.Context(), principal, meta.EstimatedTokens)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			rec.Status = 499
			rec.Error = "canceled"
			return
		}
		s.log("error", "rate limiter failed")
		rec.Status = http.StatusServiceUnavailable
		rec.Error = "rate limiter unavailable"
		writeAPIError(w, rec.Status, rec.Error, "api_error")
		return
	}
	writeRateHeaders(w, decision)
	hold = newAdmissionHold(decision.Reservation)
	if !decision.Allowed {
		rec.Status = http.StatusTooManyRequests
		rec.Error = "rate limit exceeded"
		writeAPIError(w, rec.Status, rec.Error, "rate_limit_error")
		return
	}
	admitted = true
	s.forward(w, r, body, &rec, &contacted)
}

func (s *Server) forward(w http.ResponseWriter, r *http.Request, body []byte, rec *RequestRecord, contacted *bool) {
	attempts := 1
	if s.pool != nil {
		attempts = s.pool.Len()
	}
	if attempts < 1 {
		rec.Status = http.StatusServiceUnavailable
		rec.Error = "no upstream"
		writeAPIError(w, rec.Status, rec.Error, "upstream_error")
		return
	}
	exclude := make(map[string]bool, attempts)
	for attempt := 0; attempt < attempts; attempt++ {
		h := s.pool.Acquire(exclude)
		if h == nil {
			break
		}
		if contacted != nil {
			*contacted = true
		}
		status, err, wrote := s.attempt(w, r, body, h, rec)
		if wrote {
			return
		}
		exclude[h.ID()] = true
		if !shouldRetry(status, err) {
			break
		}
	}
	rec.Status = http.StatusBadGateway
	rec.Error = "upstream unavailable"
	writeAPIError(w, rec.Status, rec.Error, "upstream_error")
}

func (s *Server) attempt(w http.ResponseWriter, r *http.Request, body []byte, h *Handle, rec *RequestRecord) (status int, err error, wrote bool) {
	var upStatus int
	var upErr error
	defer func() { h.Done(upStatus, upErr) }()

	var reader io.Reader
	if len(body) > 0 {
		reader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(r.Context(), r.Method, h.URL(forwardPath(r.URL.Path), r.URL.RawQuery), reader)
	if err != nil {
		upErr = err
		return 0, err, false
	}
	copyRequestHeaders(req.Header, r.Header)
	h.Authorize(req)
	if base := h.Base(); base != nil {
		req.Host = base.Host
	}

	resp, err := s.client.Do(req)
	if err != nil {
		if r.Context().Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			rec.Upstream = h.ID()
			rec.Status = 499
			rec.Error = "canceled"
			upStatus = 499
			return 499, err, true
		}
		upErr = err
		return 0, err, false
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusBadGateway || resp.StatusCode == http.StatusServiceUnavailable || resp.StatusCode == http.StatusGatewayTimeout {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 32<<10))
		upStatus = resp.StatusCode
		return resp.StatusCode, nil, false
	}

	rec.Upstream = h.ID()
	rec.Status = resp.StatusCode
	upStatus = resp.StatusCode
	copyResponseHeaders(w.Header(), resp.Header, s.secret())
	w.Header().Set("X-Request-Id", strconv.FormatUint(rec.ID, 10))
	w.WriteHeader(resp.StatusCode)

	sse := isEventStream(resp.Header.Get("Content-Type"))
	if sse {
		rec.Stream = true
	}
	tap := NewTap(rec.At, s.now)
	var tail []byte
	flusher, _ := w.(http.Flusher)
	buf := make([]byte, 16<<10)
	var copyErr error
	clientWrite := false
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			if _, werr := w.Write(chunk); werr != nil {
				copyErr = werr
				clientWrite = true
				break
			}
			rec.BytesOut += int64(n)
			if sse {
				tap.Observe(chunk)
			} else {
				tail = appendTail(tail, chunk, maxUsagePrefix)
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if rerr != nil {
			if !errors.Is(rerr, io.EOF) {
				copyErr = rerr
			}
			break
		}
	}
	if copyErr != nil && !clientWrite && upstreamBroken(r, copyErr) {
		upErr = copyErr
		if rec.Error == "" {
			rec.Error = "upstream read failed"
		}
	} else if copyErr != nil && rec.Error == "" {
		rec.Error = "canceled"
	}
	if sse {
		applyTap(rec, tap.Finish(s.now()))
	} else if len(tail) > 0 {
		in, out, ok := usageFromTail(tail)
		rec.InputTokens = in
		rec.OutputTokens = out
		rec.UsageReported = ok
		lower := bytes.ToLower(tail)
		if bytes.Contains(lower, []byte("<think>")) || bytes.Contains(lower, []byte("reasoning_content")) || bytes.Contains(lower, []byte(`"reasoning"`)) {
			rec.Reasoning = true
		}
	}
	return resp.StatusCode, nil, true
}

func (s *Server) authenticate(r *http.Request) (Principal, int, string) {
	token, err := bearerToken(r)
	if err != nil {
		return Principal{}, http.StatusUnauthorized, "invalid api key"
	}
	if token == "" {
		if s.anonymous {
			return Principal{KeyID: "anonymous", Name: "anonymous"}, 0, ""
		}
		return Principal{}, http.StatusUnauthorized, "invalid api key"
	}
	if s.auth == nil {
		return Principal{}, http.StatusUnauthorized, "invalid api key"
	}
	principal, err := s.auth.Authenticate(r.Context(), token)
	if errors.Is(err, context.Canceled) {
		return Principal{}, 499, "canceled"
	}
	if err != nil && !errors.Is(err, ErrUnauthorized) {
		s.log("error", "authentication backend failed")
		return Principal{}, http.StatusServiceUnavailable, "authentication unavailable"
	}
	if err != nil || principal.KeyID == "" {
		return Principal{}, http.StatusUnauthorized, "invalid api key"
	}
	principal.KeyID = clip(redact(principal.KeyID), 128)
	principal.Name = clip(redact(principal.Name), 128)
	return principal, 0, ""
}

func (s *Server) finish(rec *RequestRecord, principal Principal, admitted bool, started time.Time, hold *admissionHold, contacted bool) {
	end := s.now()
	if rec.durationUS == 0 {
		us := end.Sub(started).Microseconds()
		if us < 0 {
			us = 0
		}
		rec.durationUS = us
		rec.DurationMs = float64(us) / 1000
	}
	if rec.Status == 0 {
		rec.Status = http.StatusInternalServerError
		if rec.Error == "" {
			rec.Error = "internal error"
		}
	}
	if rec.KeyID == "" {
		rec.KeyID = principal.KeyID
	}
	rec.Error = clip(redactAll(rec.Error, s.secret(), s.upstreamKey), 200)
	s.metrics.Observe(*rec)
	s.settle(rec, end.Sub(started), admitted, contacted, hold)
	upstream := rec.Upstream
	if upstream == "" {
		upstream = "-"
	}
	s.log("info", fmt.Sprintf("%s %s %d upstream=%s", rec.Method, rec.Path, rec.Status, upstream))
}

// settle closes the request's own reservation exactly once. A contacted
// request is reconciled with observed usage. A denied or abandoned request
// releases its hold. The call uses a detached context so a canceled client
// cannot skip settlement, and it does not go through the droppable usage queue.
// When a hold is reconciled, UsageSink is not also invoked: Reconcile owns the
// ledger write. Requests with no hold still use UsageSink.
func (s *Server) settle(rec *RequestRecord, elapsed time.Duration, admitted, contacted bool, hold *admissionHold) {
	record := usageRecordFrom(*rec, elapsed)
	ctx, cancel := context.WithTimeout(context.Background(), usageWriteTimeout)
	defer cancel()
	switch {
	case !admitted:
		_ = hold.Release(ctx, s.settler)
	case contacted && hold != nil && s.settler != nil:
		if err := hold.Reconcile(ctx, s.settler, record); err != nil {
			s.log("error", "reservation reconcile failed")
		}
	case !contacted && hold != nil && s.settler != nil:
		if err := hold.Release(ctx, s.settler); err != nil {
			s.log("error", "reservation release failed")
		}
	case hold != nil:
		s.log("error", "reservation unsettled")
		if contacted && s.usage != nil && rec.KeyID != "" {
			record.Reservation = hold.reservation
			s.usage.enqueue(record)
		}
	case contacted && s.usage != nil && rec.KeyID != "":
		s.usage.enqueue(record)
	}
}

func (s *Server) log(level, message string) {
	message = clip(redactAll(message, s.secret(), s.upstreamKey), 500)
	level = clip(redact(level), 16)
	if message == "" {
		return
	}
	if level == "" {
		level = "info"
	}
	s.events.add(LogEntry{At: s.now(), Level: level, Message: message})
	if s.logger != nil {
		s.logger(level, message)
	}
}

func (s *Server) secret() string {
	if s.pool != nil && s.pool.apiKey != "" {
		return s.pool.apiKey
	}
	return s.upstreamKey
}

func (s *Server) closeUsage() {
	if s.usage != nil {
		s.usage.close()
	}
}

func validateLoopback(addr string) (string, error) {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return "", fmt.Errorf("proxy: listen address: %w", err)
	}
	if port == "" {
		return "", errors.New("proxy: listen address missing port")
	}
	ip := net.ParseIP(host)
	if ip == nil || !ip.IsLoopback() {
		return "", fmt.Errorf("proxy: listen address %s is not loopback", host)
	}
	return net.JoinHostPort(ip.String(), port), nil
}

func shouldRetry(status int, err error) bool {
	if err != nil && isTransportFailure(err) {
		return true
	}
	switch status {
	case http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
		return true
	default:
		return false
	}
}

func applyTap(rec *RequestRecord, result TapResult) {
	rec.ttftUS = nonNegMicros(result.TTFT)
	rec.tpotUS = nonNegMicros(result.TPOT)
	rec.durationUS = nonNegMicros(result.Duration)
	rec.TTFTMs = float64(rec.ttftUS) / 1000
	rec.TPOTMs = float64(rec.tpotUS) / 1000
	rec.DurationMs = float64(rec.durationUS) / 1000
	rec.InputTokens = result.InputTokens
	rec.OutputTokens = result.OutputTokens
	rec.UsageReported = result.UsageReported
	if result.Reasoning {
		rec.Reasoning = true
	}
}

func nonNegMicros(d time.Duration) int64 {
	if d <= 0 {
		return 0
	}
	us := d.Microseconds()
	if us < 0 {
		return 0
	}
	return us
}

func upstreamBroken(r *http.Request, err error) bool {
	if err == nil || errors.Is(err, io.EOF) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	if r != nil && r.Context().Err() != nil {
		return false
	}
	return true
}

var errBodyTooLarge = errors.New("proxy: request body too large")

func readLimited(r io.Reader, max int64) ([]byte, error) {
	if r == nil {
		return nil, nil
	}
	if max <= 0 {
		max = DefaultMaxRequestBody
	}
	b, err := io.ReadAll(io.LimitReader(r, max+1))
	if err != nil {
		return nil, fmt.Errorf("proxy: read body: %w", err)
	}
	if int64(len(b)) > max {
		return nil, errBodyTooLarge
	}
	return b, nil
}

func inspectRequest(body []byte) requestMeta {
	meta := requestMeta{EstimatedTokens: 1}
	if len(body) == 0 {
		return meta
	}
	var probe struct {
		Model               string  `json:"model"`
		Stream              bool    `json:"stream"`
		MaxTokens           float64 `json:"max_tokens"`
		MaxCompletionTokens float64 `json:"max_completion_tokens"`
		Messages            []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
		Prompt json.RawMessage `json:"prompt"`
		Input  json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal(body, &probe); err != nil {
		est := int64(len(body)) / 4
		if est < 1 {
			est = 1
		}
		meta.EstimatedTokens = est
		return meta
	}
	meta.Model = clip(redact(probe.Model), 128)
	meta.Stream = probe.Stream
	chars := rawLen(probe.Prompt) + rawLen(probe.Input)
	for _, msg := range probe.Messages {
		chars += rawLen(msg.Content)
	}
	maxOut := probe.MaxTokens
	if probe.MaxCompletionTokens > maxOut {
		maxOut = probe.MaxCompletionTokens
	}
	if maxOut < 0 {
		maxOut = 0
	}
	if maxOut > 1_000_000 {
		maxOut = 1_000_000
	}
	est := int64(chars)/4 + int64(math.Round(maxOut))
	if est < 1 {
		est = 1
	}
	meta.EstimatedTokens = est
	return meta
}

func rawLen(raw json.RawMessage) int {
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return 0
	}
	if text := rawContentText(raw); text != "" {
		return len(text)
	}
	var many []string
	if json.Unmarshal(raw, &many) == nil {
		n := 0
		for _, item := range many {
			n += len(item)
		}
		return n
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return len(one)
	}
	return 0
}

func bearerToken(r *http.Request) (string, error) {
	header := r.Header.Get("Authorization")
	if header == "" {
		return "", nil
	}
	const prefix = "bearer "
	if len(header) < len(prefix) || !strings.EqualFold(header[:len(prefix)], prefix) {
		return "", ErrUnauthorized
	}
	token := strings.TrimSpace(header[len(prefix):])
	if token == "" || strings.ContainsAny(token, " \r\n") {
		return "", ErrUnauthorized
	}
	return token, nil
}

func writeAPIError(w http.ResponseWriter, status int, message, typ string) {
	message = clip(redact(message), 200)
	if message == "" {
		message = "request failed"
	}
	if typ == "" {
		typ = "api_error"
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(true)
	_ = enc.Encode(map[string]map[string]string{
		"error": {"message": message, "type": typ},
	})
}

func writeRateHeaders(w http.ResponseWriter, d Decision) {
	if d.LimitRequests > 0 {
		if d.RemainingRequests < 0 {
			d.RemainingRequests = 0
		}
		w.Header().Set("X-RateLimit-Limit-Requests", strconv.FormatInt(d.LimitRequests, 10))
		w.Header().Set("X-RateLimit-Remaining-Requests", strconv.FormatInt(d.RemainingRequests, 10))
	}
	if d.LimitTokens > 0 {
		if d.RemainingTokens < 0 {
			d.RemainingTokens = 0
		}
		w.Header().Set("X-RateLimit-Limit-Tokens", strconv.FormatInt(d.LimitTokens, 10))
		w.Header().Set("X-RateLimit-Remaining-Tokens", strconv.FormatInt(d.RemainingTokens, 10))
	}
	if !d.Allowed {
		sec := int(d.RetryAfter / time.Second)
		if d.RetryAfter%time.Second != 0 {
			sec++
		}
		if sec < 1 {
			sec = 1
		}
		w.Header().Set("Retry-After", strconv.Itoa(sec))
	}
}

func copyRequestHeaders(dst, src http.Header) {
	extra := connectionHops(src)
	for key, vals := range src {
		ck := http.CanonicalHeaderKey(key)
		if skipRequestHeader(ck, extra) {
			continue
		}
		for _, v := range vals {
			dst.Add(key, v)
		}
	}
}

func copyResponseHeaders(dst, src http.Header, secret string) {
	extra := connectionHops(src)
	for key, vals := range src {
		ck := http.CanonicalHeaderKey(key)
		if isHop(ck) {
			continue
		}
		if _, ok := extra[ck]; ok {
			continue
		}
		for _, v := range vals {
			if secret != "" && strings.Contains(v, secret) {
				continue
			}
			dst.Add(key, v)
		}
	}
	dst.Set("Cache-Control", "no-store")
	dst.Set("X-Accel-Buffering", "no")
}

func connectionHops(h http.Header) map[string]struct{} {
	out := map[string]struct{}{}
	for _, name := range strings.Split(h.Get("Connection"), ",") {
		name = http.CanonicalHeaderKey(strings.TrimSpace(name))
		if name != "" {
			out[name] = struct{}{}
		}
	}
	return out
}

func skipRequestHeader(key string, extra map[string]struct{}) bool {
	if isHop(key) || key == "Content-Length" || key == "Host" || key == "Accept-Encoding" {
		return true
	}
	_, ok := extra[key]
	return ok
}

func isHop(key string) bool {
	switch key {
	case "Connection", "Proxy-Connection", "Keep-Alive", "Proxy-Authenticate", "Proxy-Authorization", "Te", "Trailer", "Transfer-Encoding", "Upgrade", "Authorization":
		return true
	default:
		return false
	}
}

func forwardPath(p string) string {
	if p == "" {
		return "/"
	}
	if !strings.HasPrefix(p, "/") {
		p = "/" + p
	}
	cleaned := path.Clean(p)
	if !strings.HasPrefix(cleaned, "/") {
		return "/"
	}
	return cleaned
}

func safePath(p string) string { return clip(forwardPath(p), 512) }

func isEventStream(contentType string) bool {
	return strings.Contains(strings.ToLower(contentType), "text/event-stream")
}

func appendTail(tail, chunk []byte, limit int) []byte {
	if limit <= 0 || len(chunk) == 0 {
		return tail
	}
	if len(chunk) >= limit {
		return append([]byte(nil), chunk[len(chunk)-limit:]...)
	}
	tail = append(tail, chunk...)
	if len(tail) > limit {
		tail = append([]byte(nil), tail[len(tail)-limit:]...)
	}
	return tail
}
