package hw

import (
	"bytes"
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
)

const (
	nvidiaSMIBin = "nvidia-smi"

	nvidiaProbeFields   = "index,name,memory.total,memory.used,memory.free,driver_version,compute_cap"
	nvidiaMetricsFields = "index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,fan.speed"
)

// probeNVIDIA discovers CUDA devices through nvidia-smi. A missing binary is not
// an error; an installed binary that fails is reported so callers can warn.
func probeNVIDIA(ctx context.Context, opts Options) ([]GPU, error) {
	if _, err := opts.LookPath(nvidiaSMIBin); err != nil {
		return nil, nil
	}
	out, err := opts.Runner.Run(ctx, nvidiaSMIBin,
		"--query-gpu="+nvidiaProbeFields,
		"--format=csv,noheader,nounits",
	)
	if err != nil {
		return nil, fmt.Errorf("hw: nvidia-smi query: %w", err)
	}
	gpus, err := parseNvidiaSMI(out)
	if err != nil {
		return nil, err
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("hw: nvidia-smi returned no devices")
	}
	return gpus, nil
}

// parseNvidiaSMI parses one CSV line per device. Values are emitted in MiB.
func parseNvidiaSMI(data []byte) ([]GPU, error) {
	records, err := readCSV(data)
	if err != nil {
		return nil, fmt.Errorf("hw: parse nvidia-smi: %w", err)
	}
	gpus := make([]GPU, 0, len(records))
	for _, rec := range records {
		if len(rec) < 4 {
			return nil, fmt.Errorf("hw: nvidia-smi: expected at least 4 columns, got %d", len(rec))
		}
		idx, ok := parseInt(stripUnits(rec[0]))
		if !ok || idx < 0 {
			continue
		}
		name := strings.TrimSpace(rec[1])
		if name == "" {
			name = "NVIDIA GPU"
		}
		g := GPU{
			Index:         int(idx),
			Vendor:        VendorNVIDIA,
			Backend:       BackendCUDA,
			Name:          name,
			MemoryTotal:   mibValue(rec[2]),
			MemoryUsed:    mibValue(rec[3]),
			MemoryFree:    mibValue(at(rec, 4)),
			DriverVersion: strings.TrimSpace(at(rec, 5)),
		}
		if len(rec) > 6 {
			g.ComputeCapability = strings.TrimSpace(rec[6])
		}
		if g.MemoryFree == 0 && g.MemoryTotal >= g.MemoryUsed {
			g.MemoryFree = g.MemoryTotal - g.MemoryUsed
		}
		g.Architecture = nvidiaArchitecture(g.ComputeCapability, g.Name)
		gpus = append(gpus, g)
	}
	sort.Slice(gpus, func(i, j int) bool { return gpus[i].Index < gpus[j].Index })
	return gpus, nil
}

// parseNvidiaMetrics parses the live utilization query.
func parseNvidiaMetrics(data []byte) ([]GPUMetrics, error) {
	records, err := readCSV(data)
	if err != nil {
		return nil, fmt.Errorf("hw: parse nvidia-smi metrics: %w", err)
	}
	metrics := make([]GPUMetrics, 0, len(records))
	for _, rec := range records {
		if len(rec) < 6 {
			return nil, fmt.Errorf("hw: nvidia-smi metrics: expected at least 6 columns, got %d", len(rec))
		}
		idx, ok := parseInt(stripUnits(rec[0]))
		if !ok || idx < 0 {
			continue
		}
		m := GPUMetrics{
			Index:                    int(idx),
			UtilizationPercent:       clampPercent(floatValue(rec[1])),
			MemoryUtilizationPercent: clampPercent(floatValue(rec[2])),
			MemoryUsed:               mibValue(rec[3]),
			MemoryTotal:              mibValue(rec[4]),
			TemperatureC:             floatValue(rec[5]),
			PowerWatts:               floatValue(at(rec, 6)),
			FanPercent:               clampPercent(floatValue(at(rec, 7))),
		}
		metrics = append(metrics, m)
	}
	sort.Slice(metrics, func(i, j int) bool { return metrics[i].Index < metrics[j].Index })
	return metrics, nil
}

type nvidiaSampler struct {
	runner Runner
}

func (s *nvidiaSampler) Sample(ctx context.Context, _ *Profile) (Metrics, error) {
	out, err := s.runner.Run(ctx, nvidiaSMIBin,
		"--query-gpu="+nvidiaMetricsFields,
		"--format=csv,noheader,nounits",
	)
	if err != nil {
		return Metrics{}, fmt.Errorf("hw: nvidia-smi metrics: %w", err)
	}
	gpus, err := parseNvidiaMetrics(out)
	if err != nil {
		return Metrics{}, err
	}
	return Metrics{GPUs: gpus}, nil
}

// nvidiaArchitecture maps compute capability (and, as a fallback, marketing
// names) to a stable architecture token used by the solver and diagnostics.
// Compute capability wins. Name matching avoids treating RTX 5000 Ada as a
// 50-series Blackwell part and treats Quadro RTX as Turing.
func nvidiaArchitecture(computeCapability, name string) string {
	if arch := architectureFromCompute(computeCapability); arch != "" {
		return arch
	}
	return architectureFromNVIDIAName(strings.ToLower(name))
}

func architectureFromCompute(computeCapability string) string {
	major, minor := computeMajorMinor(computeCapability)
	switch {
	case major <= 0:
		return ""
	case major >= 10:
		return "blackwell"
	case major == 9:
		return "hopper"
	case major == 8 && minor == 9:
		return "ada"
	case major == 8:
		return "ampere"
	case major == 7 && minor == 5:
		return "turing"
	case major == 7:
		return "volta"
	case major == 6:
		return "pascal"
	default:
		return ""
	}
}

func architectureFromNVIDIAName(lower string) string {
	switch {
	case strings.Contains(lower, "blackwell") || strings.Contains(lower, "b100") ||
		strings.Contains(lower, "b200") || rtx50Series(lower):
		return "blackwell"
	case strings.Contains(lower, "hopper") || boundedToken(lower, "h100") || boundedToken(lower, "h200"):
		return "hopper"
	case strings.Contains(lower, "ada") || strings.Contains(lower, "rtx 40") ||
		strings.Contains(lower, "l40") || boundedToken(lower, "l4"):
		return "ada"
	case strings.Contains(lower, "ampere") || rtx30Series(lower) ||
		boundedToken(lower, "a100") || boundedToken(lower, "a10g") || boundedToken(lower, "a10") ||
		boundedToken(lower, "a6000") || boundedToken(lower, "a5000") || boundedToken(lower, "a4000") ||
		boundedToken(lower, "a40"):
		return "ampere"
	case strings.Contains(lower, "turing") || strings.Contains(lower, "quadro rtx") ||
		rtx20Series(lower) || boundedToken(lower, "t4"):
		return "turing"
	default:
		return ""
	}
}

func rtx50Series(name string) bool {
	return containsAny(name, "rtx 5050", "rtx 5060", "rtx 5070", "rtx 5080", "rtx 5090")
}

func rtx30Series(name string) bool {
	return containsAny(name, "rtx 3050", "rtx 3060", "rtx 3070", "rtx 3080", "rtx 3090")
}

func rtx20Series(name string) bool {
	return containsAny(name, "rtx 2060", "rtx 2070", "rtx 2080")
}

func containsAny(s string, tokens ...string) bool {
	for _, token := range tokens {
		if strings.Contains(s, token) {
			return true
		}
	}
	return false
}

func boundedToken(s, token string) bool {
	start := 0
	for start < len(s) {
		i := strings.Index(s[start:], token)
		if i < 0 {
			return false
		}
		i += start
		beforeOK := i == 0 || !isAlphaNum(s[i-1])
		end := i + len(token)
		afterOK := end >= len(s) || !isAlphaNum(s[end])
		if beforeOK && afterOK {
			return true
		}
		start = end
	}
	return false
}

func isAlphaNum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func computeMajorMinor(computeCapability string) (major, minor int) {
	parts := strings.SplitN(strings.TrimSpace(computeCapability), ".", 2)
	if len(parts) == 0 {
		return 0, 0
	}
	if n, err := strconv.Atoi(parts[0]); err == nil {
		major = n
	}
	if len(parts) == 2 {
		if n, err := strconv.Atoi(parts[1]); err == nil {
			minor = n
		}
	}
	return major, minor
}

func readCSV(data []byte) ([][]string, error) {
	r := csv.NewReader(bytes.NewReader(data))
	r.TrimLeadingSpace = true
	r.FieldsPerRecord = -1
	var out [][]string
	for {
		rec, err := r.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		if len(rec) == 0 || strings.TrimSpace(strings.Join(rec, "")) == "" {
			continue
		}
		out = append(out, rec)
	}
	return out, nil
}

func at(rec []string, i int) string {
	if i < 0 || i >= len(rec) {
		return ""
	}
	return rec[i]
}

func mibValue(s string) uint64 {
	s = stripUnits(s)
	if s == "" {
		return 0
	}
	if n, ok := parseUint(s); ok {
		return n * MiB
	}
	v, ok := parseFloat(s)
	if !ok || v <= 0 {
		return 0
	}
	return uint64(v * float64(MiB))
}

func floatValue(s string) float64 {
	f, ok := parseFloat(stripUnits(s))
	if !ok {
		return 0
	}
	return f
}

// stripUnits removes common nvidia-smi suffixes and unavailable markers.
func stripUnits(s string) string {
	s = strings.TrimSpace(s)
	switch strings.ToLower(s) {
	case "", "n/a", "[n/a]", "[not supported]", "not supported":
		return ""
	}
	for _, unit := range []string{"MiB", "MHz", "W", "%", "GiB", "KiB"} {
		s = strings.TrimSpace(strings.TrimSuffix(s, unit))
	}
	return s
}
