// Package hw probes host hardware and streams live utilization samples.
//
// The package is pure Go and never requires CGO. Vendor tools are used only for
// optional GPU discovery and telemetry; every external dependency is injectable
// through Options so probes and tests remain deterministic.
package hw

import (
	"sort"
	"time"
)

// Byte multiples used to normalise vendor tool output.
const (
	KiB uint64 = 1 << 10
	MiB uint64 = 1 << 20
	GiB uint64 = 1 << 30
)

// Vendor identifies a compute device vendor.
type Vendor string

const (
	VendorNVIDIA  Vendor = "nvidia"
	VendorAMD     Vendor = "amd"
	VendorApple   Vendor = "apple"
	VendorIntel   Vendor = "intel"
	VendorUnknown Vendor = "unknown"
)

// Backend identifies the llama.cpp compute backend selected for a device.
type Backend string

const (
	BackendCUDA   Backend = "cuda"
	BackendROCm   Backend = "rocm"
	BackendVulkan Backend = "vulkan"
	BackendMetal  Backend = "metal"
	BackendCPU    Backend = "cpu"
)

// GPU describes one compute device.
type GPU struct {
	Index             int     `json:"index"`
	Vendor            Vendor  `json:"vendor"`
	Backend           Backend `json:"backend"`
	Name              string  `json:"name"`
	Architecture      string  `json:"architecture,omitempty"`
	DriverVersion     string  `json:"driver_version,omitempty"`
	ComputeCapability string  `json:"compute_capability,omitempty"`
	MemoryTotal       uint64  `json:"memory_total_bytes"`
	MemoryFree        uint64  `json:"memory_free_bytes"`
	MemoryUsed        uint64  `json:"memory_used_bytes"`
	UnifiedMemory     bool    `json:"unified_memory,omitempty"`
	Integrated        bool    `json:"integrated,omitempty"`
}

// VRAMGiB reports the device memory in gibibytes.
func (g GPU) VRAMGiB() float64 { return float64(g.MemoryTotal) / float64(GiB) }

// FreeGiB reports currently free device memory in gibibytes.
func (g GPU) FreeGiB() float64 { return float64(g.MemoryFree) / float64(GiB) }

// CPU describes the host processor(s).
type CPU struct {
	Model         string  `json:"model,omitempty"`
	PhysicalCores int     `json:"physical_cores"`
	LogicalCores  int     `json:"logical_cores"`
	MHz           float64 `json:"mhz,omitempty"`
}

// Memory describes host RAM and swap usage at probe time.
type Memory struct {
	Total     uint64 `json:"total_bytes"`
	Free      uint64 `json:"free_bytes"`
	Available uint64 `json:"available_bytes"`
	Used      uint64 `json:"used_bytes"`
	SwapTotal uint64 `json:"swap_total_bytes"`
	SwapFree  uint64 `json:"swap_free_bytes"`
}

// TotalGiB reports total RAM in gibibytes.
func (m Memory) TotalGiB() float64 { return float64(m.Total) / float64(GiB) }

// AvailableGiB reports available RAM in gibibytes.
func (m Memory) AvailableGiB() float64 { return float64(m.Available) / float64(GiB) }

// UsedPercent reports RAM utilisation as a percentage in [0,100].
func (m Memory) UsedPercent() float64 {
	if m.Total == 0 {
		return 0
	}
	return clampPercent(float64(m.Used) / float64(m.Total) * 100)
}

// Disk describes capacity for one filesystem.
type Disk struct {
	Path      string `json:"path"`
	Total     uint64 `json:"total_bytes"`
	Free      uint64 `json:"free_bytes"`
	Available uint64 `json:"available_bytes"`
}

// Used reports allocated bytes on the filesystem.
func (d Disk) Used() uint64 {
	if d.Total <= d.Free {
		return 0
	}
	return d.Total - d.Free
}

// UsedPercent reports filesystem utilisation as a percentage in [0,100].
func (d Disk) UsedPercent() float64 {
	if d.Total == 0 {
		return 0
	}
	return clampPercent(float64(d.Used()) / float64(d.Total) * 100)
}

// OSInfo describes the runtime platform.
type OSInfo struct {
	Platform string `json:"platform"`
	Arch     string `json:"arch"`
	Kernel   string `json:"kernel,omitempty"`
	Distro   string `json:"distro,omitempty"`
}

// Profile is the complete hardware snapshot consumed by the flag solver,
// diagnostics, deployment, and telemetry views.
type Profile struct {
	OS           OSInfo    `json:"os"`
	CPU          CPU       `json:"cpu"`
	Memory       Memory    `json:"memory"`
	Disks        []Disk    `json:"disks,omitempty"`
	GPUs         []GPU     `json:"gpus,omitempty"`
	Backend      Backend   `json:"backend"`
	AppleSilicon bool      `json:"apple_silicon,omitempty"`
	ProbedAt     time.Time `json:"probed_at"`
	Warnings     []string  `json:"warnings,omitempty"`
}

// PrimaryGPU returns the lowest-index GPU, if any.
func (p *Profile) PrimaryGPU() (GPU, bool) {
	if p == nil || len(p.GPUs) == 0 {
		return GPU{}, false
	}
	best := p.GPUs[0]
	for _, g := range p.GPUs[1:] {
		if g.Index < best.Index {
			best = g
		}
	}
	return best, true
}

// LargestGPU returns the GPU with the most memory, if any.
func (p *Profile) LargestGPU() (GPU, bool) {
	if p == nil || len(p.GPUs) == 0 {
		return GPU{}, false
	}
	best := p.GPUs[0]
	for _, g := range p.GPUs[1:] {
		if g.MemoryTotal > best.MemoryTotal {
			best = g
		}
	}
	return best, true
}

// HasGPU reports whether at least one compute device was detected.
func (p *Profile) HasGPU() bool { return p != nil && len(p.GPUs) > 0 }

// GPUCount reports the number of detected compute devices.
func (p *Profile) GPUCount() int {
	if p == nil {
		return 0
	}
	return len(p.GPUs)
}

// TotalVRAM sums device memory across all GPUs. On Apple Silicon the unified
// system memory is reported as device memory, so the value is the unified pool.
func (p *Profile) TotalVRAM() uint64 {
	var total uint64
	if p == nil {
		return 0
	}
	for _, g := range p.GPUs {
		total += g.MemoryTotal
	}
	return total
}

// DiskFor returns the probed filesystem containing path, preferring the longest
// matching probed prefix.
func (p *Profile) DiskFor(path string) (Disk, bool) {
	if p == nil {
		return Disk{}, false
	}
	var best Disk
	found := false
	for _, d := range p.Disks {
		if path == d.Path || hasPathPrefix(path, d.Path) {
			if !found || len(d.Path) > len(best.Path) {
				best, found = d, true
			}
		}
	}
	return best, found
}

// SortGPUs orders devices by index for stable output.
func (p *Profile) SortGPUs() {
	if p == nil {
		return
	}
	sort.Slice(p.GPUs, func(i, j int) bool { return p.GPUs[i].Index < p.GPUs[j].Index })
}

// GPUMetrics is one live sample for a single device.
type GPUMetrics struct {
	Index                    int     `json:"index"`
	UtilizationPercent       float64 `json:"utilization_percent"`
	MemoryUtilizationPercent float64 `json:"memory_utilization_percent"`
	MemoryUsed               uint64  `json:"memory_used_bytes"`
	MemoryTotal              uint64  `json:"memory_total_bytes"`
	TemperatureC             float64 `json:"temperature_c"`
	PowerWatts               float64 `json:"power_watts"`
	FanPercent               float64 `json:"fan_percent"`
}

// Metrics is a point-in-time sample of live host and device utilization.
type Metrics struct {
	At         time.Time    `json:"at"`
	CPUPercent float64      `json:"cpu_percent"`
	MemUsed    uint64       `json:"mem_used_bytes"`
	MemTotal   uint64       `json:"mem_total_bytes"`
	GPUs       []GPUMetrics `json:"gpus,omitempty"`
}

// GPU returns the live sample for a device index.
func (m Metrics) GPU(index int) (GPUMetrics, bool) {
	for _, g := range m.GPUs {
		if g.Index == index {
			return g, true
		}
	}
	return GPUMetrics{}, false
}

// MemPercent reports live RAM utilisation as a percentage in [0,100].
func (m Metrics) MemPercent() float64 {
	if m.MemTotal == 0 {
		return 0
	}
	return clampPercent(float64(m.MemUsed) / float64(m.MemTotal) * 100)
}

func clampPercent(v float64) float64 {
	switch {
	case v < 0:
		return 0
	case v > 100:
		return 100
	default:
		return v
	}
}

func hasPathPrefix(path, prefix string) bool {
	if prefix == "" {
		return false
	}
	if prefix == "/" {
		return len(path) > 0 && path[0] == '/'
	}
	if len(path) <= len(prefix) || path[:len(prefix)] != prefix {
		return false
	}
	return path[len(prefix)] == '/'
}
