package proxy

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"

	hdrhistogram "github.com/HdrHistogram/hdrhistogram-go"
)

const (
	// Histogram values are recorded in microseconds. 3 significant figures and
	// a 60s ceiling keep percentile error well below one percent while keeping
	// only the six currently active histograms allocated.
	histMinValue = int64(1)
	histMaxValue = int64(60 * time.Second / time.Microsecond)
	histSigFigs  = 3

	// Each window is split into slots so expired observations age out without
	// holding per-request timestamps. 60 slots of 5s covers five minutes; 60
	// slots of one minute covers an hour; the all-time window never rotates.
	shortWindowSlots = 60
	longWindowSlots  = 60
)

// Percentiles is a JSON-safe millisecond percentile summary. Zero values are
// reported as 0 rather than NaN so consumers can render them directly.
type Percentiles struct {
	Count  int64   `json:"count"`
	P50Ms  float64 `json:"p50_ms"`
	P95Ms  float64 `json:"p95_ms"`
	P99Ms  float64 `json:"p99_ms"`
	MeanMs float64 `json:"mean_ms"`
	MaxMs  float64 `json:"max_ms"`
}

func microsToMillis(us int64) float64 { return float64(us) / 1000.0 }

// hdrWindow is a mutex-protected ring of HDR histograms. Histograms are
// allocated lazily on first use so an idle proxy costs almost nothing and only
// the 5m/1h/all versions of the two live metrics stay resident.
type hdrWindow struct {
	mu        sync.Mutex
	slots     []*hdrhistogram.Histogram
	head      int
	slot      time.Duration
	slotStart time.Time
	now       func() time.Time
}

func newHDRWindow(now func() time.Time, span time.Duration, slots int) *hdrWindow {
	if slots < 1 {
		slots = 1
	}
	if span <= 0 {
		slots = 1
	}
	slot := time.Duration(0)
	if slots > 1 {
		slot = span / time.Duration(slots)
	}
	return &hdrWindow{
		slots:     make([]*hdrhistogram.Histogram, slots),
		slot:      slot,
		slotStart: now(),
		now:       now,
	}
}

func (w *hdrWindow) advanceLocked(now time.Time) {
	if w.slot <= 0 || len(w.slots) < 2 {
		return
	}
	elapsed := now.Sub(w.slotStart)
	if elapsed < w.slot {
		return
	}
	steps := int(elapsed / w.slot)
	if steps >= len(w.slots) {
		for i := range w.slots {
			w.slots[i] = nil
		}
		w.head = 0
		w.slotStart = now
		return
	}
	for i := 0; i < steps; i++ {
		w.head = (w.head + 1) % len(w.slots)
		if w.slots[w.head] != nil {
			w.slots[w.head].Reset()
		}
	}
	w.slotStart = w.slotStart.Add(time.Duration(steps) * w.slot)
}

func (w *hdrWindow) record(valueUS int64) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.advanceLocked(w.now())
	h := w.slots[w.head]
	if h == nil {
		h = hdrhistogram.New(histMinValue, histMaxValue, histSigFigs)
		w.slots[w.head] = h
	}
	if valueUS < histMinValue {
		valueUS = histMinValue
	}
	if valueUS > histMaxValue {
		valueUS = histMaxValue
	}
	_ = h.RecordValue(valueUS)
}

func (w *hdrWindow) snapshot() Percentiles {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.advanceLocked(w.now())

	merged := hdrhistogram.New(histMinValue, histMaxValue, histSigFigs)
	for _, h := range w.slots {
		if h != nil && h.TotalCount() > 0 {
			merged.Merge(h)
		}
	}
	count := merged.TotalCount()
	if count == 0 {
		return Percentiles{}
	}
	return Percentiles{
		Count:  count,
		P50Ms:  microsToMillis(merged.ValueAtQuantile(50)),
		P95Ms:  microsToMillis(merged.ValueAtQuantile(95)),
		P99Ms:  microsToMillis(merged.ValueAtQuantile(99)),
		MeanMs: microsToMillis(int64(merged.Mean())),
		MaxMs:  microsToMillis(merged.Max()),
	}
}

// metricWindows groups the three rolling views of one metric.
type metricWindows struct {
	five *hdrWindow
	hour *hdrWindow
	all  *hdrWindow
}

func newMetricWindows(now func() time.Time) *metricWindows {
	return &metricWindows{
		five: newHDRWindow(now, 5*time.Minute, shortWindowSlots),
		hour: newHDRWindow(now, time.Hour, longWindowSlots),
		all:  newHDRWindow(now, 0, 1),
	}
}

func (m *metricWindows) record(valueUS int64) {
	m.five.record(valueUS)
	m.hour.record(valueUS)
	m.all.record(valueUS)
}

func (m *metricWindows) snapshot(window string) (Percentiles, error) {
	switch window {
	case Window5m:
		return m.five.snapshot(), nil
	case Window1h:
		return m.hour.snapshot(), nil
	case WindowAll:
		return m.all.snapshot(), nil
	default:
		return Percentiles{}, fmt.Errorf("%w: %q", ErrInvalidWindow, window)
	}
}

// RequestRecord is the sanitized per-request row exposed to the TUI. It carries
// no prompts, completions, headers, or tokens.
type RequestRecord struct {
	ID            uint64    `json:"id"`
	At            time.Time `json:"at"`
	Method        string    `json:"method"`
	Path          string    `json:"path"`
	Model         string    `json:"model,omitempty"`
	Upstream      string    `json:"upstream,omitempty"`
	KeyID         string    `json:"key_id,omitempty"`
	Status        int       `json:"status"`
	Stream        bool      `json:"stream,omitempty"`
	DurationMs    float64   `json:"duration_ms"`
	TTFTMs        float64   `json:"ttft_ms,omitempty"`
	TPOTMs        float64   `json:"tpot_ms,omitempty"`
	InputTokens   int64     `json:"input_tokens,omitempty"`
	OutputTokens  int64     `json:"output_tokens,omitempty"`
	UsageReported bool      `json:"usage_reported"`
	Reasoning     bool      `json:"reasoning,omitempty"`
	BytesOut      int64     `json:"bytes_out,omitempty"`
	Error         string    `json:"error,omitempty"`

	// Microsecond precision is kept for HDR recording while JSON exposes
	// milliseconds. These fields are unexported so wire payloads stay stable.
	durationUS int64
	ttftUS     int64
	tpotUS     int64
}

// MetricsSnapshot is the wire-safe statistics payload.
type MetricsSnapshot struct {
	Window            string          `json:"window"`
	StartedAt         time.Time       `json:"started_at"`
	UptimeSeconds     float64         `json:"uptime_seconds"`
	Requests          int64           `json:"requests"`
	Errors            int64           `json:"errors"`
	InputTokens       int64           `json:"input_tokens"`
	OutputTokens      int64           `json:"output_tokens"`
	ReasoningRequests int64           `json:"reasoning_requests"`
	UsageMissing      int64           `json:"usage_missing"`
	BytesOut          int64           `json:"bytes_out"`
	TTFT              Percentiles     `json:"ttft"`
	TPOT              Percentiles     `json:"tpot"`
	E2E               Percentiles     `json:"e2e"`
	Recent            []RequestRecord `json:"recent"`
}

// ring is a fixed-size, order-preserving request buffer.
type ring struct {
	mu   sync.Mutex
	buf  [RecentCapacity]RequestRecord
	next int
	size int
}

func (r *ring) add(rec RequestRecord) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.buf[r.next] = rec
	r.next = (r.next + 1) % RecentCapacity
	if r.size < RecentCapacity {
		r.size++
	}
}

func (r *ring) snapshot(limit int) []RequestRecord {
	r.mu.Lock()
	defer r.mu.Unlock()
	n := r.size
	if limit > 0 && n > limit {
		n = limit
	}
	if n == 0 {
		return []RequestRecord{}
	}
	out := make([]RequestRecord, 0, n)
	start := (r.next - n + RecentCapacity) % RecentCapacity
	for i := 0; i < n; i++ {
		out = append(out, r.buf[(start+i)%RecentCapacity])
	}
	return out
}

// Metrics aggregates live request telemetry. All methods are safe for
// concurrent use.
type Metrics struct {
	now     func() time.Time
	started time.Time

	ttft *metricWindows
	tpot *metricWindows
	e2e  *metricWindows
	ring *ring

	requests     atomic.Int64
	errors       atomic.Int64
	inputTokens  atomic.Int64
	outputTokens atomic.Int64
	reasoning    atomic.Int64
	usageMissing atomic.Int64
	bytesOut     atomic.Int64
}

// NewMetrics creates metrics backed by the wall clock.
func NewMetrics() *Metrics { return newMetrics(time.Now) }

func newMetrics(now func() time.Time) *Metrics {
	return &Metrics{
		now:     now,
		started: now(),
		ttft:    newMetricWindows(now),
		tpot:    newMetricWindows(now),
		e2e:     newMetricWindows(now),
		ring:    &ring{},
	}
}

// Observe records one completed request. Failed requests count in totals but
// only responses with real token timings contribute to TTFT/TPOT histograms.
func (m *Metrics) Observe(rec RequestRecord) {
	if rec.At.IsZero() {
		rec.At = m.now()
	}
	normalizeTiming(&rec)
	rec.Error = clip(redact(rec.Error), 200)
	rec.Path = clip(redact(rec.Path), 512)
	rec.Model = clip(redact(rec.Model), 128)
	rec.KeyID = clip(redact(rec.KeyID), 128)
	rec.Upstream = clip(redact(rec.Upstream), 128)
	rec.Method = clip(redact(rec.Method), 32)
	m.requests.Add(1)
	if rec.Status >= 400 || rec.Error != "" {
		m.errors.Add(1)
	}
	if rec.InputTokens > 0 {
		m.inputTokens.Add(rec.InputTokens)
	}
	if rec.OutputTokens > 0 {
		m.outputTokens.Add(rec.OutputTokens)
	}
	if rec.OutputTokens > 0 && !rec.UsageReported {
		m.usageMissing.Add(1)
	}
	if rec.Reasoning {
		m.reasoning.Add(1)
	}
	if rec.BytesOut > 0 {
		m.bytesOut.Add(rec.BytesOut)
	}
	if rec.ttftUS > 0 {
		m.ttft.record(rec.ttftUS)
	}
	if rec.tpotUS > 0 {
		m.tpot.record(rec.tpotUS)
	}
	if rec.durationUS > 0 {
		m.e2e.record(rec.durationUS)
	}
	m.ring.add(rec)
}

// Snapshot returns the selected window plus the most recent request ring.
func (m *Metrics) Snapshot(window string) (MetricsSnapshot, error) {
	if window == "" {
		window = Window5m
	}
	ttft, err := m.ttft.snapshot(window)
	if err != nil {
		return MetricsSnapshot{}, err
	}
	tpot, err := m.tpot.snapshot(window)
	if err != nil {
		return MetricsSnapshot{}, err
	}
	e2e, err := m.e2e.snapshot(window)
	if err != nil {
		return MetricsSnapshot{}, err
	}
	now := m.now()
	return MetricsSnapshot{
		Window:            window,
		StartedAt:         m.started,
		UptimeSeconds:     now.Sub(m.started).Seconds(),
		Requests:          m.requests.Load(),
		Errors:            m.errors.Load(),
		InputTokens:       m.inputTokens.Load(),
		OutputTokens:      m.outputTokens.Load(),
		ReasoningRequests: m.reasoning.Load(),
		UsageMissing:      m.usageMissing.Load(),
		BytesOut:          m.bytesOut.Load(),
		TTFT:              ttft,
		TPOT:              tpot,
		E2E:               e2e,
		Recent:            m.ring.snapshot(RecentCapacity),
	}, nil
}

// Recent returns the most recent records in chronological order, capped by limit.
func (m *Metrics) Recent(limit int) []RequestRecord { return m.ring.snapshot(limit) }

// Latency returns TTFT, TPOT, and end-to-end percentiles for one window.
func (m *Metrics) Latency(window string) (ttft, tpot, e2e Percentiles, err error) {
	if window == "" {
		window = Window5m
	}
	ttft, err = m.ttft.snapshot(window)
	if err != nil {
		return Percentiles{}, Percentiles{}, Percentiles{}, err
	}
	tpot, err = m.tpot.snapshot(window)
	if err != nil {
		return Percentiles{}, Percentiles{}, Percentiles{}, err
	}
	e2e, err = m.e2e.snapshot(window)
	if err != nil {
		return Percentiles{}, Percentiles{}, Percentiles{}, err
	}
	return ttft, tpot, e2e, nil
}

func normalizeTiming(rec *RequestRecord) {
	if rec.durationUS <= 0 && rec.DurationMs > 0 {
		rec.durationUS = int64(math.Round(rec.DurationMs * 1000))
	}
	if rec.DurationMs == 0 && rec.durationUS > 0 {
		rec.DurationMs = float64(rec.durationUS) / 1000
	}
	if rec.DurationMs < 0 {
		rec.DurationMs = 0
	}
	if rec.ttftUS <= 0 && rec.TTFTMs > 0 {
		rec.ttftUS = int64(math.Round(rec.TTFTMs * 1000))
	}
	if rec.TTFTMs == 0 && rec.ttftUS > 0 {
		rec.TTFTMs = float64(rec.ttftUS) / 1000
	}
	if rec.tpotUS <= 0 && rec.TPOTMs > 0 {
		rec.tpotUS = int64(math.Round(rec.TPOTMs * 1000))
	}
	if rec.TPOTMs == 0 && rec.tpotUS > 0 {
		rec.TPOTMs = float64(rec.tpotUS) / 1000
	}
}
