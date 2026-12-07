package hw

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"sort"
	"strconv"
	"strings"
)

const rocmSMIBin = "rocm-smi"

// probeAMD discovers ROCm devices via rocm-smi, then falls back to sysfs for
// cards that expose the amdgpu memory interface.
func probeAMD(ctx context.Context, opts Options) ([]GPU, error) {
	var firstErr error
	if _, err := opts.LookPath(rocmSMIBin); err == nil {
		out, runErr := opts.Runner.Run(ctx, rocmSMIBin,
			"--json",
			"--showproductname",
			"--showmeminfo", "vram",
			"--showdriverversion",
		)
		if runErr != nil {
			firstErr = fmt.Errorf("hw: rocm-smi query: %w", runErr)
		} else if gpus, err := parseRocmSMI(out); err != nil {
			firstErr = err
		} else if len(gpus) > 0 {
			return gpus, nil
		}
	}

	gpus, err := probeAMDSysfs(opts)
	if len(gpus) > 0 {
		return gpus, nil
	}
	if err != nil && firstErr == nil {
		firstErr = err
	}
	return nil, firstErr
}

// parseRocmSMI parses the JSON emitted by rocm-smi. Key names vary between ROCm
// releases, so lookups accept the common spellings.
func parseRocmSMI(data []byte) ([]GPU, error) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(data, &root); err != nil {
		return nil, fmt.Errorf("hw: parse rocm-smi: %w", err)
	}
	keys := make([]string, 0, len(root))
	for key := range root {
		if strings.HasPrefix(strings.ToLower(key), "card") {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)

	gpus := make([]GPU, 0, len(keys))
	for fallbackIndex, key := range keys {
		var card map[string]any
		if err := json.Unmarshal(root[key], &card); err != nil {
			continue
		}
		name := firstString(card, "Card series", "Card model", "Card SKU", "Device Name", "GPU Name")
		if name == "" {
			name = "AMD GPU"
		}
		total, used := rocmVRAM(card)
		idx, ok := cardIndex(key)
		if !ok {
			idx = fallbackIndex
		}
		driver := firstString(card, "Driver version", "Driver Version")
		g := GPU{
			Index:         idx,
			Vendor:        VendorAMD,
			Backend:       BackendROCm,
			Name:          name,
			Architecture:  amdArchitecture(name),
			DriverVersion: driver,
			MemoryTotal:   total,
			MemoryUsed:    used,
		}
		if g.MemoryTotal == 0 {
			continue
		}
		if g.MemoryTotal >= g.MemoryUsed {
			g.MemoryFree = g.MemoryTotal - g.MemoryUsed
		}
		gpus = append(gpus, g)
	}
	sort.Slice(gpus, func(i, j int) bool { return gpus[i].Index < gpus[j].Index })
	return gpus, nil
}

func rocmVRAM(card map[string]any) (total, used uint64) {
	total = vramField(card,
		"VRAM Total Memory (B)",
		"VRAM Total Memory",
		"vram_total",
		"Total Memory (B)",
	)
	used = vramField(card,
		"VRAM Total Used Memory (B)",
		"VRAM Total Used Memory",
		"vram_used",
		"Used Memory (B)",
	)
	for _, nestedKey := range []string{"VRAM", "vram"} {
		nested, ok := card[nestedKey].(map[string]any)
		if !ok {
			continue
		}
		if total == 0 {
			total = vramField(nested, "Total Memory (B)", "Total Memory", "total")
		}
		if used == 0 {
			used = vramField(nested, "Used Memory (B)", "Used Memory", "used")
		}
	}
	return total, used
}

func vramField(m map[string]any, keys ...string) uint64 {
	for _, key := range keys {
		v, ok := m[key]
		if !ok {
			continue
		}
		n, ok := anyUint64(v)
		if !ok || n == 0 {
			continue
		}
		return scaleVRAM(n, key)
	}
	return 0
}

// scaleVRAM treats explicit byte fields as bytes. Legacy rocm-smi unitless
// values below 1 MiB are whole-mebibyte counts; real byte totals are larger.
func scaleVRAM(n uint64, key string) uint64 {
	lower := strings.ToLower(key)
	if strings.Contains(lower, "(b)") || strings.Contains(lower, "byte") {
		return n
	}
	if n < (1 << 20) {
		return n * MiB
	}
	return n
}

// probeAMDSysfs reads amdgpu memory information directly from sysfs.
func probeAMDSysfs(opts Options) ([]GPU, error) {
	const maxCards = 8
	var gpus []GPU
	var firstErr error
	for i := 0; i < maxCards; i++ {
		base := fmt.Sprintf("/sys/class/drm/card%d/device", i)
		vendorBytes, err := opts.FS.ReadFile(base + "/vendor")
		if err != nil {
			if !errors.Is(err, fs.ErrNotExist) && firstErr == nil {
				firstErr = fmt.Errorf("hw: read %s/vendor: %w", base, err)
			}
			continue
		}
		vendor := strings.ToLower(strings.TrimSpace(string(vendorBytes)))
		if !strings.Contains(vendor, "0x1002") && !strings.Contains(vendor, "amd") {
			continue
		}
		name := "AMD GPU"
		if b, err := opts.FS.ReadFile(base + "/product_name"); err == nil {
			if s := strings.TrimSpace(string(b)); s != "" {
				name = s
			}
		}
		total := readUintFile(opts.FS, base+"/mem_info_vram_total")
		used := readUintFile(opts.FS, base+"/mem_info_vram_used")
		unified := false
		if total == 0 {
			total = readUintFile(opts.FS, base+"/mem_info_gtt_total")
			used = readUintFile(opts.FS, base+"/mem_info_gtt_used")
			unified = total > 0
		}
		if total == 0 {
			continue
		}
		g := GPU{
			Index:         i,
			Vendor:        VendorAMD,
			Backend:       BackendROCm,
			Name:          name,
			Architecture:  amdArchitecture(name),
			MemoryTotal:   total,
			MemoryUsed:    used,
			UnifiedMemory: unified,
			Integrated:    unified,
		}
		if g.MemoryTotal >= g.MemoryUsed {
			g.MemoryFree = g.MemoryTotal - g.MemoryUsed
		}
		gpus = append(gpus, g)
	}
	if len(gpus) == 0 {
		return nil, firstErr
	}
	return gpus, nil
}

// parseRocmMetrics parses live utilization output from rocm-smi --json.
func parseRocmMetrics(data []byte) ([]GPUMetrics, error) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(data, &root); err != nil {
		return nil, fmt.Errorf("hw: parse rocm-smi metrics: %w", err)
	}
	keys := make([]string, 0, len(root))
	for key := range root {
		if strings.HasPrefix(strings.ToLower(key), "card") {
			keys = append(keys, key)
		}
	}
	sort.Strings(keys)

	metrics := make([]GPUMetrics, 0, len(keys))
	for fallbackIndex, key := range keys {
		var card map[string]any
		if err := json.Unmarshal(root[key], &card); err != nil {
			continue
		}
		idx, ok := cardIndex(key)
		if !ok {
			idx = fallbackIndex
		}
		total, used := rocmVRAM(card)
		m := GPUMetrics{
			Index:                    idx,
			UtilizationPercent:       clampPercent(firstFloat(card, "GPU use (%)", "GPU use", "GPU Utilization (%)", "GPU utilization (%)")),
			MemoryUtilizationPercent: clampPercent(firstFloat(card, "GPU memory use (%)", "GPU Memory Allocated (VRAM%)", "GPU memory allocated (%)")),
			MemoryUsed:               used,
			MemoryTotal:              total,
			TemperatureC: firstFloat(card,
				"Temperature (Sensor edge) (C)",
				"Temperature (Sensor junction) (C)",
				"Temperature (Sensor mem) (C)",
				"Temperature (Sensor edge)",
			),
			PowerWatts: firstFloat(card,
				"Average Graphics Package Power (W)",
				"Average Graphics Package Power",
				"Current Socket Graphics Package Power (W)",
			),
			FanPercent: clampPercent(firstFloat(card, "Fan speed (%)", "Fan Speed (%)", "Fan speed")),
		}
		metrics = append(metrics, m)
	}
	sort.Slice(metrics, func(i, j int) bool { return metrics[i].Index < metrics[j].Index })
	return metrics, nil
}

type rocmSampler struct {
	runner Runner
}

func (s *rocmSampler) Sample(ctx context.Context, _ *Profile) (Metrics, error) {
	out, err := s.runner.Run(ctx, rocmSMIBin,
		"--json",
		"--showuse",
		"--showmemuse",
		"--showtemp",
		"--showpower",
	)
	if err != nil {
		return Metrics{}, fmt.Errorf("hw: rocm-smi metrics: %w", err)
	}
	gpus, err := parseRocmMetrics(out)
	if err != nil {
		return Metrics{}, err
	}
	return Metrics{GPUs: gpus}, nil
}

// amdArchitecture maps marketing names to a stable architecture token.
func amdArchitecture(name string) string {
	upper := strings.ToUpper(name)
	switch {
	case strings.Contains(upper, "MI300"):
		return "cdna3"
	case strings.Contains(upper, "MI250"), strings.Contains(upper, "MI210"):
		return "cdna2"
	case strings.Contains(upper, "MI100"):
		return "cdna1"
	case strings.Contains(upper, "7900"), strings.Contains(upper, "7800"),
		strings.Contains(upper, "7700"), strings.Contains(upper, "7600"):
		return "rdna3"
	case strings.Contains(upper, "6950"), strings.Contains(upper, "6900"),
		strings.Contains(upper, "6800"), strings.Contains(upper, "6700"),
		strings.Contains(upper, "6600"), strings.Contains(upper, "6500"):
		return "rdna2"
	case strings.Contains(upper, "5700"), strings.Contains(upper, "5600"),
		strings.Contains(upper, "5500"):
		return "rdna1"
	case strings.Contains(upper, "VEGA"):
		return "gfx900"
	default:
		return ""
	}
}

func cardIndex(key string) (int, bool) {
	digits := strings.TrimLeftFunc(key, func(r rune) bool {
		return r < '0' || r > '9'
	})
	if digits == "" {
		return 0, false
	}
	n, err := strconv.Atoi(digits)
	if err != nil {
		return 0, false
	}
	return n, true
}

func readUintFile(fsys FileSystem, name string) uint64 {
	b, err := fsys.ReadFile(name)
	if err != nil {
		return 0
	}
	n, _ := parseUint(string(b))
	return n
}

func firstString(m map[string]any, keys ...string) string {
	for _, key := range keys {
		if v, ok := m[key]; ok {
			if s, ok := v.(string); ok {
				if s = strings.TrimSpace(s); s != "" {
					return s
				}
			}
		}
	}
	return ""
}

func firstFloat(m map[string]any, keys ...string) float64 {
	for _, key := range keys {
		if v, ok := m[key]; ok {
			if f, ok := anyFloat64(v); ok {
				return f
			}
		}
	}
	return 0
}

func anyUint64(v any) (uint64, bool) {
	switch t := v.(type) {
	case float64:
		if t >= 0 {
			return uint64(t), true
		}
	case json.Number:
		if n, err := strconv.ParseUint(string(t), 10, 64); err == nil {
			return n, true
		}
	case string:
		s := strings.TrimSpace(t)
		if n, ok := parseUint(s); ok {
			return n, true
		}
		if n := parseMemorySize(s); n > 0 {
			return n, true
		}
		if f, ok := parseFloat(s); ok && f >= 0 {
			return uint64(f), true
		}
	}
	return 0, false
}

func anyFloat64(v any) (float64, bool) {
	switch t := v.(type) {
	case float64:
		return t, true
	case json.Number:
		if f, err := strconv.ParseFloat(string(t), 64); err == nil {
			return f, true
		}
	case string:
		return parseFloat(stripUnits(t))
	}
	return 0, false
}
