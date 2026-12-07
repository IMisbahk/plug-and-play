package hw

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// probeVulkan is the final GPU fallback for systems without vendor tooling.
// vulkaninfo's summary does not expose VRAM, so callers should treat a zero
// memory total as unknown rather than free.
func probeVulkan(ctx context.Context, opts Options) ([]GPU, error) {
	if _, err := opts.LookPath("vulkaninfo"); err != nil {
		return nil, nil
	}
	out, err := opts.Runner.Run(ctx, "vulkaninfo", "--summary")
	if err != nil {
		return nil, fmt.Errorf("hw: vulkaninfo: %w", err)
	}
	gpus, err := parseVulkanSummary(out)
	if err != nil {
		return nil, err
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("hw: vulkaninfo reported no physical devices")
	}
	return gpus, nil
}

// parseVulkanSummary extracts device names and driver versions from a
// vulkaninfo --summary report.
func parseVulkanSummary(data []byte) ([]GPU, error) {
	var gpus []GPU
	current := -1
	for _, line := range strings.Split(string(data), "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "GPU") {
			rest := strings.TrimSuffix(strings.TrimPrefix(trimmed, "GPU"), ":")
			if n, err := strconv.Atoi(strings.TrimSpace(rest)); err == nil {
				gpus = append(gpus, GPU{
					Index:   n,
					Vendor:  VendorUnknown,
					Backend: BackendVulkan,
				})
				current = len(gpus) - 1
				continue
			}
		}
		if current < 0 {
			continue
		}
		key, val, ok := strings.Cut(trimmed, "=")
		if !ok {
			continue
		}
		key = strings.ToLower(strings.TrimSpace(key))
		val = strings.TrimSpace(val)
		switch key {
		case "devicename":
			gpus[current].Name = val
		case "driverversion":
			gpus[current].DriverVersion = val
		}
	}

	out := gpus[:0]
	for _, g := range gpus {
		if strings.TrimSpace(g.Name) == "" {
			continue
		}
		g.Vendor = vendorFromName(g.Name)
		switch g.Vendor {
		case VendorNVIDIA:
			g.Architecture = nvidiaArchitecture("", g.Name)
		case VendorAMD:
			g.Architecture = amdArchitecture(g.Name)
		case VendorApple:
			g.Architecture = archFromName(g.Name)
		}
		out = append(out, g)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Index < out[j].Index })
	return out, nil
}
