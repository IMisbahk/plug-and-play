package hw

// Local snapshots mirror contracts owned by other packages. hw does not import
// those packages. Callers convert by matching JSON tags or by copying fields.
// Fit badges such as [FAST] stay in the TUI theme; this package only reports
// hardware facts.

// SolverDevice matches the solver Device JSON contract.
type SolverDevice struct {
	Index     int     `json:"index"`
	Name      string  `json:"name,omitempty"`
	Backend   Backend `json:"backend"`
	VRAMBytes uint64  `json:"vram_bytes"`
	Unified   bool    `json:"unified,omitempty"`
}

// SolverHardware matches the solver Hardware JSON contract.
//
// CPUCores is the logical processor count. DiskFreeBytes is unprivileged
// available space for diskPath, or the first probed disk when that path is
// not mounted in the profile. On unified-memory machines VRAMBytes is the
// shared pool and HostRAMBytes is the same physical RAM.
type SolverHardware struct {
	Devices       []SolverDevice `json:"devices,omitempty"`
	HostRAMBytes  uint64         `json:"host_ram_bytes"`
	DiskFreeBytes uint64         `json:"disk_free_bytes,omitempty"`
	CPUCores      int            `json:"cpu_cores,omitempty"`
	UnifiedMemory bool           `json:"unified_memory,omitempty"`
}

// SolverHardware projects a profile into the solver resource view.
//
// Devices are one backend only. CUDA, ROCm, Vulkan, and Metal do not share
// memory, so a mixed host is not presented as a single tensor-split pool.
// Profile.Backend selects that pool when it names a present backend; otherwise
// the largest pool is used. UnifiedMemory is set for the selected devices, and
// for Apple Silicon when the selected backend is Metal or no GPU was found.
func (p *Profile) SolverHardware(diskPath string) SolverHardware {
	if p == nil {
		return SolverHardware{}
	}
	selected := p.capacityGPUs()
	backend := p.capacityBackend()
	out := SolverHardware{
		HostRAMBytes: p.Memory.Total,
		CPUCores:     p.CPU.LogicalCores,
	}
	if p.AppleSilicon && (backend == BackendMetal || len(p.GPUs) == 0) {
		out.UnifiedMemory = true
	}
	for _, g := range selected {
		if g.UnifiedMemory {
			out.UnifiedMemory = true
		}
		out.Devices = append(out.Devices, SolverDevice{
			Index:     g.Index,
			Name:      g.Name,
			Backend:   g.Backend,
			VRAMBytes: g.MemoryTotal,
			Unified:   g.UnifiedMemory,
		})
	}
	if disk, ok := usableDisk(p, diskPath); ok {
		out.DiskFreeBytes = disk.Available
		if out.DiskFreeBytes == 0 {
			out.DiskFreeBytes = disk.Free
		}
	}
	return out
}

func usableDisk(p *Profile, diskPath string) (Disk, bool) {
	if disk, ok := p.DiskFor(diskPath); ok {
		return disk, true
	}
	if len(p.Disks) == 0 {
		return Disk{}, false
	}
	return p.Disks[0], true
}

// DiagnosticDevice matches the doctor GPUDevice JSON contract.
type DiagnosticDevice struct {
	Name         string `json:"name"`
	VRAMTotalMiB uint64 `json:"vram_total_mib"`
	VRAMFreeMiB  uint64 `json:"vram_free_mib"`
	Driver       string `json:"driver,omitempty"`
}

// DiagnosticGPU matches the doctor GPUInfo JSON contract.
type DiagnosticGPU struct {
	Vendor  string             `json:"vendor,omitempty"`
	Devices []DiagnosticDevice `json:"devices,omitempty"`
}

// DiagnosticGPU returns every detected device. Vendor is "mixed" when the
// inventory contains more than one vendor. The list is not a memory pool;
// VRAMPools and SolverHardware report capacity for one backend.
func (p *Profile) DiagnosticGPU() DiagnosticGPU {
	if p == nil || len(p.GPUs) == 0 {
		return DiagnosticGPU{}
	}
	primary, _ := p.PrimaryGPU()
	out := DiagnosticGPU{Vendor: string(primary.Vendor)}
	for _, g := range p.GPUs[1:] {
		if g.Vendor != primary.Vendor {
			out.Vendor = "mixed"
			break
		}
	}
	for _, g := range p.GPUs {
		out.Devices = append(out.Devices, DiagnosticDevice{
			Name:         g.Name,
			VRAMTotalMiB: g.MemoryTotal / MiB,
			VRAMFreeMiB:  g.MemoryFree / MiB,
			Driver:       g.DriverVersion,
		})
	}
	return out
}

// DiagnosticMemory matches the doctor MemoryInfo JSON contract.
type DiagnosticMemory struct {
	TotalMiB     uint64 `json:"total_mib"`
	AvailableMiB uint64 `json:"available_mib"`
}

// Diagnostic projects host memory into mebibytes.
func (m Memory) Diagnostic() DiagnosticMemory {
	return DiagnosticMemory{TotalMiB: m.Total / MiB, AvailableMiB: m.Available / MiB}
}

// DiagnosticDisk matches the doctor DiskInfo JSON contract.
// FreeMiB is unprivileged available space when the filesystem reports it.
type DiagnosticDisk struct {
	TotalMiB uint64 `json:"total_mib"`
	FreeMiB  uint64 `json:"free_mib"`
}

// Diagnostic projects filesystem capacity into mebibytes.
func (d Disk) Diagnostic() DiagnosticDisk {
	free := d.Available
	if free == 0 {
		free = d.Free
	}
	return DiagnosticDisk{TotalMiB: d.Total / MiB, FreeMiB: free / MiB}
}

// CockpitGPU matches the live cockpit GPU row.
type CockpitGPU struct {
	Name      string
	VRAMUsed  uint64
	VRAMTotal uint64
	UtilPct   float64
	TempC     int
	PowerW    float64
}

// CockpitHardware matches the live cockpit hardware snapshot.
type CockpitHardware struct {
	GPUs      []CockpitGPU
	RAMUsed   uint64
	RAMTotal  uint64
	DiskFree  uint64
	DiskTotal uint64
	CPUPct    float64
}

// CockpitHardware joins a live sample with profile names and one disk.
func (m Metrics) CockpitHardware(p *Profile, disk Disk) CockpitHardware {
	free := disk.Available
	if free == 0 {
		free = disk.Free
	}
	out := CockpitHardware{
		RAMUsed:   m.MemUsed,
		RAMTotal:  m.MemTotal,
		DiskFree:  free,
		DiskTotal: disk.Total,
		CPUPct:    clampPercent(m.CPUPercent),
	}
	names := map[int]string{}
	if p != nil {
		for _, g := range p.GPUs {
			names[g.Index] = g.Name
		}
	}
	seen := map[int]bool{}
	for _, g := range m.GPUs {
		seen[g.Index] = true
		out.GPUs = append(out.GPUs, CockpitGPU{
			Name:      names[g.Index],
			VRAMUsed:  g.MemoryUsed,
			VRAMTotal: g.MemoryTotal,
			UtilPct:   clampPercent(g.UtilizationPercent),
			TempC:     celsius(g.TemperatureC),
			PowerW:    nonNegative(g.PowerWatts),
		})
	}
	if p != nil {
		for _, g := range p.GPUs {
			if seen[g.Index] {
				continue
			}
			out.GPUs = append(out.GPUs, CockpitGPU{
				Name:      g.Name,
				VRAMUsed:  g.MemoryUsed,
				VRAMTotal: g.MemoryTotal,
			})
		}
	}
	return out
}

func celsius(v float64) int {
	if v != v || v <= 0 {
		return 0
	}
	if v > 1000 {
		v = 1000
	}
	return int(v + 0.5)
}

func nonNegative(v float64) float64 {
	if v != v || v < 0 {
		return 0
	}
	return v
}
