package solver

import (
	"fmt"
	"math"
)

// KVBytes returns the exact q8_0 bytes for K and V caches across all layers.
//
// llama.cpp stores each 32-element q8_0 block as one fp16 scale plus 32 int8
// values (34 bytes). K and V are allocated independently, so rounding is done
// per tensor per layer rather than over a combined element count. The result
// is for one unified cache of contextTokens; parallel slots do not multiply it
// because the solver always emits --kv-unified. Overflow returns MaxUint64 so
// a placement fails closed.
func KVBytes(contextTokens, layers, kvHeads, headDim int) uint64 {
	if contextTokens <= 0 || layers <= 0 || kvHeads <= 0 || headDim <= 0 {
		return 0
	}
	elements, ok := mulUint(uint64(contextTokens), uint64(kvHeads))
	if !ok {
		return math.MaxUint64
	}
	elements, ok = mulUint(elements, uint64(headDim))
	if !ok {
		return math.MaxUint64
	}
	blocks := (elements + Q8_0BlockElements - 1) / Q8_0BlockElements
	perTensor, ok := mulUint(blocks, Q8_0BlockBytes)
	if !ok {
		return math.MaxUint64
	}
	both, ok := mulUint(perTensor, 2)
	if !ok {
		return math.MaxUint64
	}
	total, ok := mulUint(both, uint64(layers))
	if !ok {
		return math.MaxUint64
	}
	return total
}

func mulUint(a, b uint64) (uint64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxUint64/b {
		return 0, false
	}
	return a * b, true
}

// KVBytesForLayers is KVBytes for an explicit layer subset.
func KVBytesForLayers(contextTokens, layers, kvHeads, headDim int) uint64 {
	return KVBytes(contextTokens, layers, kvHeads, headDim)
}

// NgramBytes estimates host memory for the n-gram lookup table. Each context
// token contributes one key/draft entry: int32 token ids plus map overhead,
// inflated by a 10/7 load factor.
func NgramBytes(contextTokens int, cfg NgramConfig) uint64 {
	if !cfg.Enabled || contextTokens <= 0 {
		return 0
	}
	lookup, draft := cfg.LookupN, cfg.DraftM
	if lookup <= 0 {
		lookup = 12
	}
	if draft <= 0 {
		draft = 48
	}
	entry := uint64(32 + 4*(lookup+draft))
	total := uint64(contextTokens) * entry * 10 / 7
	return roundUp(total, 64)
}

// RuntimeOverheadBytes is the device-side graph and compute buffer reserve.
func RuntimeOverheadBytes(contextTokens, parallelSlots int) uint64 {
	if contextTokens < 0 {
		contextTokens = 0
	}
	if parallelSlots < 1 {
		parallelSlots = 1
	}
	return 512*MiB + uint64(contextTokens)*64 + uint64(parallelSlots)*16*MiB
}

// EmbedderOverheadBytes is the device-side overhead for a co-resident
// embedding model.
func EmbedderOverheadBytes(contextTokens int) uint64 {
	if contextTokens < 0 {
		contextTokens = 0
	}
	return 128*MiB + uint64(contextTokens)*64
}

// CPUOverheadBytes covers host-side graph and allocator state when at least one
// layer or KV shard lives on the CPU.
func CPUOverheadBytes() uint64 { return 256 * MiB }

// BackendReserveBytes is memory kept for driver/context allocations per device.
func BackendReserveBytes(b Backend) uint64 {
	switch b {
	case BackendCUDA:
		return 512 * MiB
	case BackendROCm:
		return 768 * MiB
	case BackendMetal:
		return 256 * MiB
	case BackendVulkan:
		return 512 * MiB
	case BackendCPU:
		return 0
	default:
		return 512 * MiB
	}
}

type budget struct {
	gpu         uint64
	perDevice   []uint64
	tensorSplit []float64
	host        uint64
	unified     bool
	system      uint64
}

func (b budget) hostBudget(gpuUsed uint64) uint64 {
	if b.unified {
		if gpuUsed >= b.system {
			return 0
		}
		return b.system - gpuUsed
	}
	return b.host
}

// fits reports whether gpuUsed and hostUsed can be reserved together.
// On unified memory the two pools are one system budget.
func (b budget) fits(gpuUsed, hostUsed uint64) bool {
	if gpuUsed > b.gpu {
		return false
	}
	if b.unified {
		if gpuUsed > math.MaxUint64-hostUsed {
			return false
		}
		return gpuUsed+hostUsed <= b.system
	}
	return hostUsed <= b.host
}

// hostRoom is the host bytes still available after gpuUsed and hostBase.
func (b budget) hostRoom(gpuUsed, hostBase uint64) uint64 {
	if b.unified {
		if gpuUsed > b.gpu || gpuUsed > math.MaxUint64-hostBase {
			return 0
		}
		used := gpuUsed + hostBase
		if used >= b.system {
			return 0
		}
		return b.system - used
	}
	if gpuUsed > b.gpu || hostBase >= b.host {
		return 0
	}
	return b.host - hostBase
}

func computeBudget(hw Hardware, opts Options) (budget, error) {
	if err := hw.Validate(); err != nil {
		return budget{}, err
	}
	if hw.HostRAMBytes <= opts.HostReserveBytes {
		return budget{}, fmt.Errorf("%w: host reserve exceeds physical RAM", ErrInvalidOptions)
	}
	b := budget{unified: hw.UnifiedMemory}
	if b.unified {
		b.system = hw.HostRAMBytes - opts.HostReserveBytes
	} else {
		b.host = hw.HostRAMBytes - opts.HostReserveBytes
	}

	devices := hw.Devices
	if len(devices) == 0 {
		return b, nil
	}
	caps := make([]uint64, len(devices))
	var sum uint64
	for i, d := range devices {
		if d.VRAMBytes == 0 {
			continue
		}
		reserve := BackendReserveBytes(d.Backend)
		if d.VRAMBytes <= reserve {
			continue
		}
		usable := uint64(float64(d.VRAMBytes-reserve) * opts.SafetyFactor)
		caps[i] = usable
		sum += usable
	}
	if sum == 0 && b.unified {
		share := uint64(float64(b.system)*opts.SafetyFactor) / uint64(len(devices))
		for i := range caps {
			caps[i] = share
		}
		sum = share * uint64(len(devices))
	}
	if b.unified {
		limit := uint64(float64(b.system) * opts.SafetyFactor)
		if sum > limit && sum > 0 {
			scale := float64(limit) / float64(sum)
			sum = 0
			for i := range caps {
				caps[i] = uint64(float64(caps[i]) * scale)
				sum += caps[i]
			}
		}
	}
	b.perDevice = caps
	b.gpu = sum
	b.tensorSplit = tensorSplit(caps)
	return b, nil
}

func tensorSplit(caps []uint64) []float64 {
	if len(caps) <= 1 {
		return nil
	}
	var total uint64
	for _, c := range caps {
		total += c
	}
	if total == 0 {
		return nil
	}
	out := make([]float64, len(caps))
	var used float64
	for i := 0; i < len(caps)-1; i++ {
		v := math.Round(float64(caps[i])/float64(total)*1000) / 1000
		out[i] = v
		used += v
	}
	last := math.Round((1-used)*1000) / 1000
	if last < 0 {
		last = 0
	}
	out[len(caps)-1] = last
	return out
}

func distribute(total uint64, caps []uint64) []uint64 {
	if total == 0 || len(caps) == 0 {
		return nil
	}
	var capSum uint64
	for _, c := range caps {
		capSum += c
	}
	if capSum == 0 {
		return nil
	}
	out := make([]uint64, len(caps))
	var used uint64
	for i := 0; i < len(caps)-1; i++ {
		share := total * caps[i] / capSum
		out[i] = share
		used += share
	}
	out[len(caps)-1] = total - used
	return out
}

func cacheRAMBytes(opts Options, hostRAM uint64) uint64 {
	if opts.CacheRAMMiB < 0 {
		return 0
	}
	if opts.CacheRAMMiB > 0 {
		return uint64(opts.CacheRAMMiB) * MiB
	}
	mib := hostRAM / MiB / 8
	if mib > DefaultCacheRAMMiB {
		mib = DefaultCacheRAMMiB
	}
	return mib * MiB
}

func alignDown(n, align uint64) uint64 {
	if align == 0 {
		return n
	}
	return n / align * align
}

func roundUp(n, align uint64) uint64 {
	if align == 0 || n%align == 0 {
		return n
	}
	return n + align - n%align
}

func threadCount(hw Hardware) int {
	n := hw.CPUCores
	if n <= 0 {
		return 0
	}
	if n > 1 {
		n--
	}
	if n > 32 {
		n = 32
	}
	return n
}
