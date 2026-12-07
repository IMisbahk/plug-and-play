// Package top implements the five-tab live telemetry cockpit rendered by
// `pnp top`.
//
// The cockpit depends on TelemetrySource and KeyAdmin instead of the concrete
// proxy, keys, or hw packages, which are owned by other agents. The CLI
// adapter is expected to map those packages onto Snapshot:
//
//   - proxy metrics windows "5m" / "1h" / "all" -> Percentiles[Window5m/1h/All]
//   - proxy request rows (millisecond timings, numeric id) -> RequestRecord
//   - proxy /slots (n_past, n_ctx, is_processing) -> SlotRecord
//   - proxy upstream status (id, healthy, in_flight) -> Upstream
//   - proxy event log -> LogEntry with Source "proxy", "worker", or "hw"
//   - keys.Key (RevokedAt set => Revoked; last-used may be zero) -> KeyRecord
//   - hw.Metrics plus the hardware profile (names, disk) -> HardwareInfo
//
// Throughput is oldest-first. One sample is appended; two or more replace the
// chart history so an adapter can send either a tick or a full 60s window.
// Snapshot may run on the Bubble Tea command goroutine, so implementations
// must be safe for concurrent use. The cockpit copies and redacts what it keeps.
package top

import (
	"context"
	"time"
)

// Tab identifies one of the five cockpit tabs.
type Tab int

const (
	TabOverview Tab = iota
	TabRequests
	TabKeys
	TabHardware
	TabLogs
	tabCount
)

var tabLabels = [tabCount]string{
	"OVERVIEW",
	"REQUESTS",
	"KEYS",
	"HARDWARE",
	"LOGS",
}

// String returns the stable lowercase identifier for the tab.
func (t Tab) String() string {
	switch t {
	case TabOverview:
		return "overview"
	case TabRequests:
		return "requests"
	case TabKeys:
		return "keys"
	case TabHardware:
		return "hardware"
	case TabLogs:
		return "logs"
	default:
		return "unknown"
	}
}

// Label returns the uppercase tab-bar label.
func (t Tab) Label() string {
	if t < 0 || t >= tabCount {
		return "UNKNOWN"
	}
	return tabLabels[t]
}

// Window selects the percentile aggregation window.
type Window int

const (
	Window5m Window = iota
	Window1h
	WindowAll
	windowCount
)

var windowLabels = [windowCount]string{"5m", "1h", "all"}

// String returns the window selector label.
func (w Window) String() string {
	if w < 0 || w >= windowCount {
		return "all"
	}
	return windowLabels[w]
}

// Next cycles through the percentile windows in display order.
func (w Window) Next() Window {
	if w < 0 || w >= windowCount {
		return Window5m
	}
	return (w + 1) % windowCount
}

// LatencyStats holds a p50/p95/p99 triplet for one timing dimension.
type LatencyStats struct {
	P50   time.Duration
	P95   time.Duration
	P99   time.Duration
	Count int64
}

// PercentileSet is one aggregation window's telemetry summary.
type PercentileSet struct {
	TTFT      LatencyStats
	E2E       LatencyStats
	TokPerSec float64
	Requests  int64
	TokensIn  int64
	TokensOut int64
}

// Upstream is one member of the proxy's health-checked upstream pool.
type Upstream struct {
	Name     string
	Addr     string
	Healthy  bool
	Inflight int
}

// ProxyInfo describes the telemetry proxy itself.
type ProxyInfo struct {
	Addr      string
	Version   string
	Uptime    time.Duration
	Upstreams []Upstream
}

// HealthyUpstreams counts upstream pool members reporting healthy.
func (p ProxyInfo) HealthyUpstreams() int {
	n := 0
	for _, u := range p.Upstreams {
		if u.Healthy {
			n++
		}
	}
	return n
}

// WorkerInfo describes the llama.cpp router the proxy forwards to.
type WorkerInfo struct {
	Addr       string
	Model      string
	Version    string
	Healthy    bool
	SlotsBusy  int
	SlotsTotal int
	// MTP reports speculative MTP decoding on the worker.
	MTP bool
	// Badge is an optional semantic token such as tui.BadgeFast or tui.BadgeMTP.
	Badge string
}

// GPUInfo is a single accelerator's live state.
type GPUInfo struct {
	Name      string
	VRAMUsed  uint64
	VRAMTotal uint64
	UtilPct   float64
	TempC     int
	PowerW    float64
}

// HardwareInfo is the host hardware snapshot rendered by the Hardware tab.
type HardwareInfo struct {
	GPUs      []GPUInfo
	RAMUsed   uint64
	RAMTotal  uint64
	DiskFree  uint64
	DiskTotal uint64
	CPUPct    float64
}

// RequestRecord is one proxied inference request, already sanitized by the
// caller. Reason must never contain API keys or upstream shared secrets.
type RequestRecord struct {
	ID       string
	At       time.Time
	Model    string
	KeyName  string
	Status   int
	TTFT     time.Duration
	Latency  time.Duration
	TokIn    int
	TokOut   int
	Stream   bool
	Upstream string
	Path     string
	Reason   string
}

// TokPerSec derives the request's output token throughput.
func (r RequestRecord) TokPerSec() float64 {
	if r.Latency <= 0 || r.TokOut <= 0 {
		return 0
	}
	return float64(r.TokOut) / r.Latency.Seconds()
}

// KeyRecord is the non-secret view of an API key.
type KeyRecord struct {
	ID       string
	Prefix   string
	Name     string
	Created  time.Time
	LastUsed time.Time
	RPM      int
	TPM      int
	Revoked  bool
}

// KeySpec is the operator-supplied input for minting a key.
type KeySpec struct {
	Name string
	RPM  int
	TPM  int
}

// MintedKey carries a freshly generated secret. Secret is shown once in the
// mint modal and must never be persisted, logged, or copied into snapshots.
type MintedKey struct {
	KeyRecord
	Secret string `json:"-"`
}

// SlotRecord is one llama-server router slot.
type SlotRecord struct {
	ID        int
	Model     string
	State     string
	CtxUsed   int
	CtxTotal  int
	TokPerSec float64
}

// LogEntry is one multiplexed log line. Message must be pre-sanitized by the
// caller; the cockpit redacts known secret shapes again before rendering.
type LogEntry struct {
	At      time.Time
	Level   string
	Source  string
	Message string
}

// Snapshot is an immutable telemetry frame consumed by the cockpit.
type Snapshot struct {
	At          time.Time
	Proxy       ProxyInfo
	Worker      WorkerInfo
	Hardware    HardwareInfo
	Percentiles map[Window]PercentileSet
	// Throughput is tokens/second, oldest first. One value is appended to the
	// 60s chart; a longer slice replaces the chart history.
	Throughput []float64
	Requests   []RequestRecord
	Keys       []KeyRecord
	Slots      []SlotRecord
	// SlotsError is a sanitized /slots scraper error. Empty when the table is valid.
	SlotsError string
	Logs       []LogEntry
}

// PercentilesFor returns the requested window, or a zero set when absent.
func (s Snapshot) PercentilesFor(w Window) PercentileSet {
	if s.Percentiles == nil {
		return PercentileSet{}
	}
	return s.Percentiles[w]
}

// TelemetrySource supplies snapshots to the cockpit poller. Snapshot may run
// on the Bubble Tea command goroutine, so implementations must be concurrency-safe.
type TelemetrySource interface {
	Snapshot(ctx context.Context) (Snapshot, error)
}

// KeyAdmin exposes key minting and revocation to the cockpit. It is optional:
// read-only deployments pass only a TelemetrySource. Methods may run on the
// Bubble Tea command goroutine and must be concurrency-safe. MintKey returns
// the secret once; the cockpit never writes it to a snapshot or log.
type KeyAdmin interface {
	MintKey(ctx context.Context, spec KeySpec) (MintedKey, error)
	RevokeKey(ctx context.Context, id string) error
}
