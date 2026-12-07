package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"
)

const (
	controlTelemetryPath = "/v1/telemetry"
	controlReloadPath    = "/v1/keys/reload"
	controlLogsPath      = "/v1/logs"
	controlMaxLogs       = 500
)

// WindowStats is one percentile window without the request ring.
type WindowStats struct {
	TTFT Percentiles `json:"ttft"`
	TPOT Percentiles `json:"tpot"`
	E2E  Percentiles `json:"e2e"`
}

// Telemetry is the JSON document served by the control socket. It carries no
// prompts, completions, bearer tokens, or upstream shared secrets.
type Telemetry struct {
	Addr      string                 `json:"addr"`
	Window    string                 `json:"window"`
	Metrics   MetricsSnapshot        `json:"metrics"`
	Windows   map[string]WindowStats `json:"windows"`
	Upstreams []UpstreamStatus       `json:"upstreams"`
	Scrape    *Scrape                `json:"scrape,omitempty"`
}

// LogEntry is a sanitized control-plane event. Messages must never contain
// bearer tokens, prompts, completions, or authorization headers.
type LogEntry struct {
	At      time.Time `json:"at"`
	Level   string    `json:"level"`
	Message string    `json:"message"`
}

// LogsResponse multiplexes recent lifecycle events and sanitized request rows.
type LogsResponse struct {
	Events   []LogEntry      `json:"events"`
	Requests []RequestRecord `json:"requests"`
}

// eventLog is a bounded, order-preserving log ring.
type eventLog struct {
	mu   sync.Mutex
	buf  []LogEntry
	next int
	size int
}

func newEventLog(capacity int) *eventLog {
	if capacity < 1 {
		capacity = EventCapacity
	}
	return &eventLog{buf: make([]LogEntry, capacity)}
}

func (l *eventLog) add(entry LogEntry) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.buf[l.next] = entry
	l.next = (l.next + 1) % len(l.buf)
	if l.size < len(l.buf) {
		l.size++
	}
}

func (l *eventLog) tail(limit int) []LogEntry {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := l.size
	if limit > 0 && n > limit {
		n = limit
	}
	if n == 0 {
		return []LogEntry{}
	}
	out := make([]LogEntry, 0, n)
	start := (l.next - n + len(l.buf)) % len(l.buf)
	for i := 0; i < n; i++ {
		out = append(out, l.buf[(start+i)%len(l.buf)])
	}
	return out
}

// ControlOptions wires the Unix-socket control plane to the proxy.
type ControlOptions struct {
	SocketPath string
	Telemetry  func(ctx context.Context, window string) (Telemetry, error)
	Reload     func(ctx context.Context) error
	Logs       func(limit int) (LogsResponse, error)
	Now        func() time.Time
}

// Control serves the operator Unix socket with 0600 permissions.
type Control struct {
	opts ControlOptions

	mu      sync.Mutex
	srv     *http.Server
	ln      net.Listener
	started bool
	handler http.Handler
}

// NewControl validates options and builds the control handler. The socket is
// not created until Start is called.
func NewControl(opts ControlOptions) (*Control, error) {
	if opts.SocketPath == "" {
		return nil, errors.New("proxy: control socket path is required")
	}
	if opts.Telemetry == nil {
		return nil, errors.New("proxy: control telemetry provider is required")
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	c := &Control{opts: opts}
	c.handler = c.routes()
	return c, nil
}

// Handler exposes the control routes for in-process tests.
func (c *Control) Handler() http.Handler { return c.handler }

// Start creates the Unix socket and serves it in the background.
func (c *Control) Start() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.started {
		return errors.New("proxy: control socket already started")
	}
	ln, err := listenUnix(c.opts.SocketPath)
	if err != nil {
		return err
	}
	c.ln = ln
	srv := &http.Server{
		Handler:           c.handler,
		ReadHeaderTimeout: 5 * time.Second,
	}
	c.srv = srv
	c.started = true
	go func() {
		_ = srv.Serve(ln)
	}()
	return nil
}

// Close shuts the listener down and removes the socket file.
func (c *Control) Close() error {
	c.mu.Lock()
	srv := c.srv
	ln := c.ln
	path := c.opts.SocketPath
	c.srv = nil
	c.ln = nil
	c.started = false
	c.mu.Unlock()

	var err error
	if srv != nil {
		err = srv.Close()
	}
	if ln != nil {
		_ = ln.Close()
	}
	if path != "" {
		if rmErr := os.Remove(path); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) && err == nil {
			err = rmErr
		}
	}
	if errors.Is(err, http.ErrServerClosed) {
		err = nil
	}
	return err
}

func (c *Control) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc(controlTelemetryPath, c.handleTelemetry)
	mux.HandleFunc(controlReloadPath, c.handleReload)
	mux.HandleFunc(controlLogsPath, c.handleLogs)
	return mux
}

func (c *Control) handleTelemetry(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w, http.MethodGet)
		return
	}
	window := r.URL.Query().Get("window")
	if window == "" {
		window = Window5m
	}
	payload, err := c.opts.Telemetry(r.Context(), window)
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, ErrInvalidWindow) {
			status = http.StatusBadRequest
		}
		writeControlError(w, status, err.Error())
		return
	}
	writeControlJSON(w, http.StatusOK, payload)
}

func (c *Control) handleReload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w, http.MethodPost)
		return
	}
	if c.opts.Reload == nil {
		writeControlError(w, http.StatusNotImplemented, "key reload is not configured")
		return
	}
	if err := c.opts.Reload(r.Context()); err != nil {
		writeControlError(w, http.StatusInternalServerError, "key reload failed")
		return
	}
	writeControlJSON(w, http.StatusOK, map[string]bool{"reloaded": true})
}

func (c *Control) handleLogs(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w, http.MethodGet)
		return
	}
	limit := 100
	if raw := r.URL.Query().Get("limit"); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			if n > controlMaxLogs {
				n = controlMaxLogs
			}
			limit = n
		}
	}
	if c.opts.Logs == nil {
		writeControlJSON(w, http.StatusOK, LogsResponse{Events: []LogEntry{}, Requests: []RequestRecord{}})
		return
	}
	payload, err := c.opts.Logs(limit)
	if err != nil {
		writeControlError(w, http.StatusInternalServerError, "logs unavailable")
		return
	}
	for i := range payload.Events {
		payload.Events[i].Level = clip(redact(payload.Events[i].Level), 16)
		payload.Events[i].Message = clip(redact(payload.Events[i].Message), 500)
	}
	for i := range payload.Requests {
		payload.Requests[i].Error = clip(redact(payload.Requests[i].Error), 200)
		payload.Requests[i].Path = clip(redact(payload.Requests[i].Path), 512)
		payload.Requests[i].KeyID = clip(redact(payload.Requests[i].KeyID), 128)
		payload.Requests[i].Model = clip(redact(payload.Requests[i].Model), 128)
	}
	writeControlJSON(w, http.StatusOK, payload)
}

func writeControlJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(true)
	_ = enc.Encode(payload)
}

func writeControlError(w http.ResponseWriter, status int, message string) {
	message = clip(redact(message), 300)
	if message == "" {
		message = "error"
	}
	writeControlJSON(w, status, map[string]string{"error": message})
}

func methodNotAllowed(w http.ResponseWriter, allow string) {
	w.Header().Set("Allow", allow)
	writeControlError(w, http.StatusMethodNotAllowed, "method not allowed")
}

func listenUnix(path string) (net.Listener, error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, fmt.Errorf("proxy: create control directory: %w", err)
	}
	if fi, err := os.Stat(path); err == nil {
		if fi.Mode()&os.ModeSocket == 0 {
			return nil, fmt.Errorf("proxy: control path %s exists and is not a socket", path)
		}
		conn, dialErr := net.DialTimeout("unix", path, 200*time.Millisecond)
		if dialErr == nil {
			_ = conn.Close()
			return nil, fmt.Errorf("proxy: control socket %s is already in use", path)
		}
		if rmErr := os.Remove(path); rmErr != nil {
			return nil, fmt.Errorf("proxy: remove stale control socket: %w", rmErr)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("proxy: inspect control socket: %w", err)
	}
	ln, err := net.Listen("unix", path)
	if err != nil {
		return nil, fmt.Errorf("proxy: listen control socket: %w", err)
	}
	if err := os.Chmod(path, 0600); err != nil {
		_ = ln.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("proxy: secure control socket: %w", err)
	}
	return ln, nil
}
