package hw

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// probeAppleGPU reports Metal devices. Apple Silicon uses a single integrated
// GPU that shares the unified system memory pool.
func probeAppleGPU(ctx context.Context, opts Options, mem Memory) ([]GPU, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	brand, brandErr := readSysctl(ctx, opts, "machdep.cpu.brand_string")
	if cerr := contextError(ctx, brandErr); cerr != nil {
		return nil, false, cerr
	}
	arm64Flag, armErr := readSysctl(ctx, opts, "hw.optional.arm64")
	if cerr := contextError(ctx, armErr); cerr != nil {
		return nil, false, cerr
	}

	if isAppleSilicon(brand, opts.GOARCH, arm64Flag) {
		name := strings.TrimSpace(brand)
		arch := appleArchitecture(brand)
		if name == "" {
			name = "Apple Silicon GPU"
		}
		gpu := GPU{
			Index:         0,
			Vendor:        VendorApple,
			Backend:       BackendMetal,
			Name:          name,
			Architecture:  arch,
			MemoryTotal:   mem.Total,
			MemoryFree:    mem.Free,
			MemoryUsed:    mem.Used,
			UnifiedMemory: true,
			Integrated:    true,
		}
		return []GPU{gpu}, true, nil
	}

	gpus, err := probeMacDisplays(ctx, opts)
	return gpus, false, err
}

// isAppleSilicon detects Apple's integrated GPU from the CPU brand, the
// process architecture, or the hw.optional.arm64 sysctl.
func isAppleSilicon(brand, arch, arm64Flag string) bool {
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(brand)), "apple ") {
		return true
	}
	if strings.EqualFold(strings.TrimSpace(arm64Flag), "1") {
		return true
	}
	return arch == "arm64"
}

// appleArchitecture normalises a CPU brand into a stable token such as
// "apple-m3-max".
func appleArchitecture(brand string) string {
	s := strings.ToLower(strings.TrimSpace(brand))
	s = strings.TrimPrefix(s, "apple ")
	if s == "" {
		return "apple-silicon"
	}
	fields := strings.Fields(s)
	for i, f := range fields {
		fields[i] = strings.Trim(f, "()[],")
	}
	s = strings.Join(fields, "-")
	if s == "" {
		return "apple-silicon"
	}
	return "apple-" + s
}

type systemProfilerJSON struct {
	Displays []systemProfilerDisplay `json:"SPDisplaysDataType"`
}

type systemProfilerDisplay struct {
	Name       string `json:"_name"`
	Model      string `json:"sppci_model"`
	VRAM       string `json:"spdisplays_vram"`
	SharedVRAM string `json:"spdisplays_vram_shared"`
	Vendor     string `json:"spdisplays_vendor"`
	Metal      string `json:"spdisplays_metal"`
}

func probeMacDisplays(ctx context.Context, opts Options) ([]GPU, error) {
	out, err := opts.Runner.Run(ctx, "system_profiler", "SPDisplaysDataType", "-json")
	if err != nil {
		return nil, fmt.Errorf("hw: system_profiler: %w", err)
	}
	gpus, err := parseSystemProfilerDisplays(out)
	if err != nil {
		return nil, err
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("hw: system_profiler reported no displays")
	}
	return gpus, nil
}

func parseSystemProfilerDisplays(data []byte) ([]GPU, error) {
	var doc systemProfilerJSON
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("hw: parse system_profiler: %w", err)
	}
	gpus := make([]GPU, 0, len(doc.Displays))
	for i, d := range doc.Displays {
		name := strings.TrimSpace(d.Model)
		if name == "" {
			name = strings.TrimSpace(d.Name)
		}
		if name == "" {
			continue
		}
		vendor := vendorFromName(name)
		if vendor == VendorUnknown {
			vendor = vendorFromName(d.Vendor)
		}
		g := GPU{
			Index:         i,
			Vendor:        vendor,
			Backend:       BackendMetal,
			Name:          name,
			Architecture:  archFromName(name),
			MemoryTotal:   parseMemorySize(d.VRAM),
			UnifiedMemory: d.SharedVRAM != "",
			Integrated:    d.SharedVRAM != "",
		}
		if g.MemoryTotal == 0 {
			g.MemoryTotal = parseMemorySize(d.SharedVRAM)
		}
		gpus = append(gpus, g)
	}
	return gpus, nil
}

// parseMemorySize parses strings such as "8 GB", "1536 MB", and "24 GiB".
func parseMemorySize(s string) uint64 {
	fields := strings.Fields(strings.TrimSpace(s))
	if len(fields) == 0 {
		return 0
	}
	v, ok := parseFloat(fields[0])
	if !ok || v <= 0 {
		return 0
	}
	mult := float64(GiB)
	if len(fields) > 1 {
		switch strings.ToUpper(fields[1]) {
		case "KB", "KIB":
			mult = float64(KiB)
		case "MB", "MIB":
			mult = float64(MiB)
		case "GB", "GIB":
			mult = float64(GiB)
		case "TB", "TIB":
			mult = float64(GiB) * 1024
		}
	}
	return uint64(v * mult)
}

func vendorFromName(name string) Vendor {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "nvidia"), strings.Contains(lower, "geforce"),
		strings.Contains(lower, "quadro"), strings.Contains(lower, "tesla"):
		return VendorNVIDIA
	case strings.Contains(lower, "amd"), strings.Contains(lower, "radeon"),
		strings.Contains(lower, "advanced micro devices"):
		return VendorAMD
	case strings.Contains(lower, "intel"), strings.Contains(lower, "arc "):
		return VendorIntel
	case strings.Contains(lower, "apple"):
		return VendorApple
	default:
		return VendorUnknown
	}
}

func archFromName(name string) string {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "apple m4"):
		return "apple-m4"
	case strings.Contains(lower, "apple m3"):
		return "apple-m3"
	case strings.Contains(lower, "apple m2"):
		return "apple-m2"
	case strings.Contains(lower, "apple m1"):
		return "apple-m1"
	default:
		return ""
	}
}
