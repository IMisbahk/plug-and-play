package hw

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

// DefaultInterval is the live telemetry cadence required by the control plane.
const DefaultInterval = time.Second

// Sampler produces one live utilization sample. A non-nil error indicates a
// partial failure; the returned Metrics may still contain usable host data.
type Sampler interface {
	Sample(ctx context.Context, profile *Profile) (Metrics, error)
}

// SamplerFunc adapts a function to Sampler.
type SamplerFunc func(ctx context.Context, profile *Profile) (Metrics, error)

// Sample implements Sampler.
func (f SamplerFunc) Sample(ctx context.Context, profile *Profile) (Metrics, error) {
	return f(ctx, profile)
}

// NewSampler builds the platform-appropriate sampler for a profile.
func NewSampler(profile *Profile, opts Options) Sampler {
	opts = opts.withDefaults()
	cores := opts.NumCPU
	if profile != nil && profile.CPU.LogicalCores > 0 {
		cores = profile.CPU.LogicalCores
	}
	host := &hostSampler{opts: opts, cores: cores}
	s := &compositeSampler{profile: profile, host: host, now: opts.Now}
	if profileHas(profile, VendorNVIDIA, BackendCUDA) {
		s.vendors = append(s.vendors, vendorSampler{
			vendor: VendorNVIDIA, backend: BackendCUDA, sampler: &nvidiaSampler{runner: opts.Runner},
		})
	}
	if profileHas(profile, VendorAMD, BackendROCm) {
		s.vendors = append(s.vendors, vendorSampler{
			vendor: VendorAMD, backend: BackendROCm, sampler: &rocmSampler{runner: opts.Runner},
		})
	}
	return s
}

func profileHas(profile *Profile, vendor Vendor, backend Backend) bool {
	if profile == nil {
		return false
	}
	for _, g := range profile.GPUs {
		if g.Vendor == vendor && g.Backend == backend {
			return true
		}
	}
	return false
}

type vendorSampler struct {
	vendor  Vendor
	backend Backend
	sampler Sampler
}

type vendorSample struct {
	vendor  Vendor
	backend Backend
	gpus    []GPUMetrics
}

type compositeSampler struct {
	profile *Profile
	host    Sampler
	vendors []vendorSampler
	now     func() time.Time
}

func (s *compositeSampler) Sample(ctx context.Context, profile *Profile) (Metrics, error) {
	if profile == nil {
		profile = s.profile
	}
	m, hostErr := s.host.Sample(ctx, profile)
	if m.At.IsZero() {
		if s.now != nil {
			m.At = s.now()
		} else {
			m.At = time.Now()
		}
	}

	var gpuErr error
	samples := make([]vendorSample, 0, len(s.vendors))
	for _, vs := range s.vendors {
		gm, err := vs.sampler.Sample(ctx, profile)
		gpuErr = errors.Join(gpuErr, err)
		if len(gm.GPUs) == 0 {
			continue
		}
		samples = append(samples, vendorSample{vendor: vs.vendor, backend: vs.backend, gpus: gm.GPUs})
	}
	if profile != nil {
		m.GPUs = mergeVendorMetrics(m, profile, samples)
	}
	return m, errors.Join(hostErr, gpuErr)
}

// mergeVendorMetrics joins each vendor sample to the device with that native
// index. Inventory indexes are unique, so a CUDA sample of index 0 cannot be
// attached to an AMD device that was renumbered to index 0.
func mergeVendorMetrics(m Metrics, profile *Profile, samples []vendorSample) []GPUMetrics {
	seen := make(map[int]bool)
	var out []GPUMetrics
	for _, sample := range samples {
		for _, metric := range sample.gpus {
			g, ok := matchSampledGPU(profile.GPUs, sample.vendor, sample.backend, metric.Index)
			if !ok || seen[g.Index] {
				continue
			}
			seen[g.Index] = true
			metric.Index = g.Index
			fillGPUMetric(&metric, g, m)
			out = append(out, metric)
		}
	}
	for _, g := range profile.GPUs {
		if seen[g.Index] {
			continue
		}
		entry := GPUMetrics{Index: g.Index, MemoryTotal: g.MemoryTotal, MemoryUsed: g.MemoryUsed}
		fillGPUMetric(&entry, g, m)
		out = append(out, entry)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Index < out[j].Index })
	return out
}

func matchSampledGPU(gpus []GPU, vendor Vendor, backend Backend, sampleIndex int) (GPU, bool) {
	var found GPU
	matches := 0
	for _, g := range gpus {
		if g.Vendor != vendor || g.Backend != backend || g.deviceNativeIndex() != sampleIndex {
			continue
		}
		found = g
		matches++
	}
	if matches != 1 {
		return GPU{}, false
	}
	return found, true
}

func fillGPUMetric(entry *GPUMetrics, g GPU, m Metrics) {
	if entry.MemoryTotal == 0 {
		entry.MemoryTotal = g.MemoryTotal
	}
	if g.UnifiedMemory && m.MemTotal > 0 {
		entry.MemoryTotal = m.MemTotal
		entry.MemoryUsed = m.MemUsed
		entry.MemoryUtilizationPercent = m.MemPercent()
	}
}

type hostSampler struct {
	opts  Options
	cores int

	mu        sync.Mutex
	prevTotal uint64
	prevIdle  uint64
	memTotal  uint64
}

func (h *hostSampler) Sample(ctx context.Context, _ *Profile) (Metrics, error) {
	m := Metrics{At: h.opts.Now()}
	if err := ctx.Err(); err != nil {
		return m, fmt.Errorf("hw: sample: %w", err)
	}
	var err error
	switch h.opts.GOOS {
	case "linux":
		err = h.sampleLinux(&m)
	case "darwin":
		err = h.sampleDarwin(ctx, &m)
	}
	return m, err
}

func (h *hostSampler) sampleLinux(m *Metrics) error {
	var err error
	b, readErr := h.opts.FS.ReadFile("/proc/meminfo")
	if readErr == nil {
		mem := parseMeminfo(b)
		m.MemTotal = mem.Total
		m.MemUsed = mem.Used
	} else if !errors.Is(readErr, fs.ErrNotExist) {
		err = fmt.Errorf("hw: read /proc/meminfo: %w", readErr)
	}
	b, readErr = h.opts.FS.ReadFile("/proc/stat")
	if readErr != nil {
		if !errors.Is(readErr, fs.ErrNotExist) {
			err = errors.Join(err, fmt.Errorf("hw: read /proc/stat: %w", readErr))
		}
		return err
	}
	total, idle, ok := parseProcStat(b)
	if !ok {
		return errors.Join(err, errors.New("hw: parse /proc/stat"))
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.prevTotal > 0 && total > h.prevTotal && idle >= h.prevIdle {
		dt := total - h.prevTotal
		di := idle - h.prevIdle
		if di > dt {
			di = dt
		}
		if dt > 0 {
			m.CPUPercent = clampPercent(float64(dt-di) / float64(dt) * 100)
		}
	}
	h.prevTotal, h.prevIdle = total, idle
	return err
}

func (h *hostSampler) sampleDarwin(ctx context.Context, m *Metrics) error {
	var errs []error
	h.mu.Lock()
	total := h.memTotal
	h.mu.Unlock()
	if total == 0 {
		v, err := readSysctl(ctx, h.opts, "hw.memsize")
		if err != nil {
			errs = append(errs, err)
		} else {
			total, _ = parseUint(v)
			h.mu.Lock()
			h.memTotal = total
			h.mu.Unlock()
		}
	}
	out, err := h.opts.Runner.Run(ctx, "vm_stat")
	if err != nil {
		errs = append(errs, err)
	} else {
		pageSize, freePages := parseVMStat(out)
		if pageSize == 0 {
			if v, pageErr := readSysctl(ctx, h.opts, "hw.pagesize"); pageErr == nil {
				pageSize, _ = parseUint(v)
			}
		}
		if pageSize == 0 {
			pageSize = 4096
		}
		free := freePages * pageSize
		if total > 0 && free > total {
			free = total
		}
		m.MemTotal = total
		if total >= free {
			m.MemUsed = total - free
		}
	}
	out, err = h.opts.Runner.Run(ctx, "sysctl", "-n", "vm.loadavg")
	if err != nil {
		errs = append(errs, err)
	} else if load, ok := parseLoadAvg(out); ok && h.cores > 0 {
		m.CPUPercent = clampPercent(load / float64(h.cores) * 100)
	}
	return errors.Join(errs...)
}

// Poller periodically samples live hardware telemetry.
type Poller struct {
	profile  *Profile
	sampler  Sampler
	interval time.Duration
	updates  chan Metrics
	latest   atomic.Pointer[Metrics]

	mu      sync.Mutex
	lastErr error
	running bool
}

type pollerConfig struct {
	interval time.Duration
	sampler  Sampler
	opts     Options
}

// PollerOption customises a Poller.
type PollerOption func(*pollerConfig)

// WithInterval overrides the sampling cadence.
func WithInterval(d time.Duration) PollerOption {
	return func(c *pollerConfig) {
		if d > 0 {
			c.interval = d
		}
	}
}

// WithSampler injects a deterministic sampler, primarily for tests and custom
// backends.
func WithSampler(s Sampler) PollerOption {
	return func(c *pollerConfig) { c.sampler = s }
}

// WithProbeOptions supplies host facilities used by the default sampler.
func WithProbeOptions(o Options) PollerOption {
	return func(c *pollerConfig) { c.opts = o }
}

// NewPoller creates a poller for profile. The first sample is taken as soon as
// Run or Start begins.
func NewPoller(profile *Profile, opts ...PollerOption) *Poller {
	cfg := pollerConfig{interval: DefaultInterval}
	for _, opt := range opts {
		opt(&cfg)
	}
	if cfg.sampler == nil {
		cfg.sampler = NewSampler(profile, cfg.opts)
	}
	return &Poller{
		profile:  profile,
		sampler:  cfg.sampler,
		interval: cfg.interval,
		updates:  make(chan Metrics, 1),
	}
}

// Start runs the poller in a new goroutine.
func (p *Poller) Start(ctx context.Context) { go p.Run(ctx) }

// Run samples until ctx is cancelled. Calling Run while already running is a
// no-op, so it is safe to use both Start and a supervising goroutine.
func (p *Poller) Run(ctx context.Context) {
	p.mu.Lock()
	if p.running {
		p.mu.Unlock()
		return
	}
	p.running = true
	p.mu.Unlock()
	defer func() {
		p.mu.Lock()
		p.running = false
		p.mu.Unlock()
	}()

	p.sample(ctx)
	ticker := time.NewTicker(p.interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.sample(ctx)
		}
	}
}

func (p *Poller) sample(ctx context.Context) {
	m, err := p.sampler.Sample(ctx, p.profile)
	if ctx.Err() != nil {
		return
	}
	p.mu.Lock()
	p.lastErr = err
	p.mu.Unlock()
	if m.At.IsZero() {
		return
	}
	stored := cloneMetrics(m)
	p.latest.Store(&stored)
	published := cloneMetrics(m)

	// Keep one pending update. When the consumer is slower than the poller,
	// replace the stale sample instead of blocking the telemetry loop.
	select {
	case p.updates <- published:
	default:
		select {
		case <-p.updates:
		default:
		}
		select {
		case p.updates <- published:
		default:
		}
	}
}

func cloneMetrics(m Metrics) Metrics {
	if len(m.GPUs) == 0 {
		m.GPUs = nil
		return m
	}
	m.GPUs = append([]GPUMetrics(nil), m.GPUs...)
	return m
}

// Updates returns a channel of at most one pending sample.
func (p *Poller) Updates() <-chan Metrics { return p.updates }

// Latest returns the most recent sample.
func (p *Poller) Latest() (Metrics, bool) {
	ptr := p.latest.Load()
	if ptr == nil {
		return Metrics{}, false
	}
	return *ptr, true
}

// Err returns the most recent sampling error, if any.
func (p *Poller) Err() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.lastErr
}

// Interval returns the configured sampling cadence.
func (p *Poller) Interval() time.Duration { return p.interval }
