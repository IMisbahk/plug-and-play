package hw

import (
	"fmt"
	"sort"
	"strings"
)

// mergeGPUInventory combines vendor-tool devices with a Vulkan census.
//
// Vendor records are kept. A Vulkan device is removed when it is a safe
// duplicate of one of those records. Safe means the same vendor and either:
//
//   - the normalized name already appears at least as many times in the vendor
//     inventory, or
//   - the Vulkan devices that did not match a name are no more numerous than
//     the vendor devices still unmatched (the two tools listed the same set
//     under different names).
//
// There is no shared PCI address or UUID between nvidia-smi, rocm-smi, and
// vulkaninfo. When Vulkan still lists more devices than those rules can pair,
// the extras stay in the inventory, a warning is returned, and they are not
// pooled with the vendor backend. Callers must not add their memory to a CUDA
// or ROCm pool.
func mergeGPUInventory(vendorGPUs, vulkanGPUs []GPU) ([]GPU, []string) {
	base := append([]GPU(nil), vendorGPUs...)
	vendorCount := map[Vendor]int{}
	nameCount := map[deviceKey]int{}
	for _, g := range base {
		vendorCount[g.Vendor]++
		nameCount[deviceKey{g.Vendor, normalizeDeviceName(g.Name)}]++
	}

	vulkanByVendor := map[Vendor][]GPU{}
	var vendorOrder []Vendor
	for _, g := range vulkanGPUs {
		if _, ok := vulkanByVendor[g.Vendor]; !ok {
			vendorOrder = append(vendorOrder, g.Vendor)
		}
		vulkanByVendor[g.Vendor] = append(vulkanByVendor[g.Vendor], g)
	}

	var keptVulkan []GPU
	var warnings []string
	for _, vendor := range vendorOrder {
		devices := vulkanByVendor[vendor]
		if vendorCount[vendor] == 0 {
			keptVulkan = append(keptVulkan, devices...)
			continue
		}
		remainingNames := map[string]int{}
		for key, n := range nameCount {
			if key.vendor == vendor {
				remainingNames[key.name] = n
			}
		}
		var leftovers []GPU
		for _, g := range devices {
			name := normalizeDeviceName(g.Name)
			if remainingNames[name] > 0 {
				remainingNames[name]--
				continue
			}
			leftovers = append(leftovers, g)
		}
		remainingVendor := 0
		for _, n := range remainingNames {
			remainingVendor += n
		}
		if len(leftovers) == 0 || len(leftovers) <= remainingVendor {
			continue
		}
		keptVulkan = append(keptVulkan, leftovers...)
		warnings = append(warnings, fmt.Sprintf(
			"vulkan dedup: %d %s device(s) could not be matched safely against the vendor probe; left in the inventory and excluded from pooled capacity",
			len(leftovers), vendor,
		))
	}

	out := finalizeInventory(append(base, keptVulkan...))
	if warning := mixedBackendWarning(out); warning != "" {
		warnings = append(warnings, warning)
	}
	return out, warnings
}

type deviceKey struct {
	vendor Vendor
	name   string
}

func normalizeDeviceName(name string) string {
	return strings.Join(strings.Fields(strings.ToLower(name)), " ")
}

// finalizeInventory gives every device a unique Index. NativeIndex keeps the
// vendor-tool index so live samples still join after a collision is renumbered.
func finalizeInventory(gpus []GPU) []GPU {
	if len(gpus) == 0 {
		return nil
	}
	for i := range gpus {
		if !gpus[i].nativeIndexSet {
			gpus[i].NativeIndex = gpus[i].Index
			gpus[i].nativeIndexSet = true
		}
	}
	counts := map[int]int{}
	collision := false
	for _, g := range gpus {
		counts[g.Index]++
		if counts[g.Index] > 1 {
			collision = true
		}
	}
	if !collision {
		sort.Slice(gpus, func(i, j int) bool {
			if gpus[i].Index != gpus[j].Index {
				return gpus[i].Index < gpus[j].Index
			}
			if gpus[i].Vendor != gpus[j].Vendor {
				return gpus[i].Vendor < gpus[j].Vendor
			}
			return gpus[i].Name < gpus[j].Name
		})
		return gpus
	}
	sort.Slice(gpus, func(i, j int) bool {
		pi := backendPriority(gpus[i].Backend)
		pj := backendPriority(gpus[j].Backend)
		if pi != pj {
			return pi > pj
		}
		if gpus[i].NativeIndex != gpus[j].NativeIndex {
			return gpus[i].NativeIndex < gpus[j].NativeIndex
		}
		if gpus[i].Vendor != gpus[j].Vendor {
			return gpus[i].Vendor < gpus[j].Vendor
		}
		return gpus[i].Name < gpus[j].Name
	})
	for i := range gpus {
		gpus[i].Index = i
	}
	return gpus
}

func mixedBackendWarning(gpus []GPU) string {
	pools := vramPools(gpus)
	if len(pools) < 2 {
		return ""
	}
	selected := selectBackend(gpus)
	var selectedBytes uint64
	excluded := make([]string, 0, len(pools)-1)
	for _, pool := range pools {
		if pool.Backend == selected {
			selectedBytes = pool.Bytes
			continue
		}
		excluded = append(excluded, fmt.Sprintf("%s (%d MiB)", pool.Backend, pool.Bytes/MiB))
	}
	sort.Strings(excluded)
	return fmt.Sprintf(
		"mixed GPU backends do not pool memory; using %s (%d MiB); excluded %s",
		selected, selectedBytes/MiB, strings.Join(excluded, ", "),
	)
}

func selectBackend(gpus []GPU) Backend {
	pools := vramPools(gpus)
	if len(pools) == 0 {
		return BackendCPU
	}
	best := pools[0]
	for _, pool := range pools[1:] {
		if pool.Bytes > best.Bytes || (pool.Bytes == best.Bytes && backendPriority(pool.Backend) > backendPriority(best.Backend)) {
			best = pool
		}
	}
	if best.Backend == "" {
		return BackendCPU
	}
	return best.Backend
}

func vramPools(gpus []GPU) []VRAMPool {
	index := map[Backend]int{}
	var pools []VRAMPool
	for _, g := range gpus {
		backend := g.Backend
		if backend == "" {
			backend = BackendCPU
		}
		i, ok := index[backend]
		if !ok {
			index[backend] = len(pools)
			pools = append(pools, VRAMPool{Backend: backend})
			i = len(pools) - 1
		}
		pools[i].Bytes += g.MemoryTotal
		pools[i].Devices++
	}
	return pools
}

func backendPriority(backend Backend) int {
	switch backend {
	case BackendCUDA:
		return 5
	case BackendMetal:
		return 4
	case BackendROCm:
		return 3
	case BackendVulkan:
		return 2
	case BackendCPU:
		return 1
	default:
		return 0
	}
}
