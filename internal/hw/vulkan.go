package hw

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// probeVulkan records devices visible to Vulkan. It is the GPU source when
// vendor tools are missing, and it is also compared with vendor inventories so
// a mixed host does not drop a card that only Vulkan can see. vulkaninfo's
// summary does not expose VRAM, so a zero memory total is unknown rather than
// free. Devices that safely duplicate a vendor probe are removed later.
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
	var vendorIDKnown []bool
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
				vendorIDKnown = append(vendorIDKnown, false)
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
		case "vendorid":
			if vendor, ok := vendorFromVulkanID(val); ok {
				gpus[current].Vendor = vendor
				vendorIDKnown[current] = true
			}
		}
	}

	out := gpus[:0]
	for i, g := range gpus {
		if strings.TrimSpace(g.Name) == "" {
			continue
		}
		if !vendorIDKnown[i] || g.Vendor == VendorUnknown {
			g.Vendor = vendorFromName(g.Name)
		}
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

// vendorFromVulkanID maps a Vulkan vendorID. The summary value is a hex PCI
// vendor id such as 0x10de.
func vendorFromVulkanID(val string) (Vendor, bool) {
	text := strings.TrimSpace(strings.ToLower(val))
	text = strings.TrimPrefix(text, "0x")
	n, err := strconv.ParseUint(text, 16, 32)
	if err != nil {
		return "", false
	}
	switch n {
	case 0x10de:
		return VendorNVIDIA, true
	case 0x1002:
		return VendorAMD, true
	case 0x8086:
		return VendorIntel, true
	case 0x106b:
		return VendorApple, true
	default:
		return "", false
	}
}
