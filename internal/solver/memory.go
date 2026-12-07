package solver

import (
	"fmt"
	"math"
	"math/bits"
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
	// Rounding up to a q8_0 block is (elements + 31) / 32. The padding add
	// wraps when the element count is within 31 of MaxUint64, which would
	// report an empty cache instead of an impossible one.
	padded, ok := addUint(elements, Q8_0BlockElements-1)
	if !ok {
		return math.MaxUint64
	}
	blocks := padded / Q8_0BlockElements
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

func addUint(a, b uint64) (uint64, bool) {
	if a > math.MaxUint64-b {
		return 0, false
	}
	return a + b, true
}

func sumUint(values []uint64) (uint64, bool) {
	var sum uint64
	for _, value := range values {
		next, ok := addUint(sum, value)
		if !ok {
			return 0, false
		}
		sum = next
	}
	return sum, true
}

// mulDivFloor returns floor(a * b / denom) without wrapping the product.
func mulDivFloor(a, b, denom uint64) (uint64, bool) {
	if denom == 0 {
		return 0, false
	}
	if a == 0 || b == 0 {
		return 0, true
	}
	hi, lo := bits.Mul64(a, b)
	if hi >= denom {
		return 0, false
	}
	quotient, _ := bits.Div64(hi, lo, denom)
	return quotient, true
}

// KVBytesForLayers is KVBytes for an explicit layer subset.
func KVBytesForLayers(contextTokens, layers, kvHeads, headDim int) uint64 {
	return KVBytes(contextTokens, layers, kvHeads, headDim)
}

// NgramBytes estimates host memory for the n-gram lookup table. Each context
// token contributes one key/draft entry: int32 token ids plus map overhead,
// inflated by a 10/7 load factor. Overflow returns MaxUint64 so placement
// fails closed instead of reserving a wrapped table.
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
	tokenWidth, ok := addUint(uint64(lookup), uint64(draft))
	if !ok {
		return math.MaxUint64
	}
	scaled, ok := mulUint(tokenWidth, 4)
	if !ok {
		return math.MaxUint64
	}
	entry, ok := addUint(32, scaled)
	if !ok {
		return math.MaxUint64
	}
	total, ok := mulUint(uint64(contextTokens), entry)
	if !ok {
		return math.MaxUint64
	}
	total, ok = mulUint(total, 10)
	if !ok {
		return math.MaxUint64
	}
	total /= 7
	aligned, ok := roundUp(total, 64)
	if !ok {
		return math.MaxUint64
	}
	return aligned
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
	hw = normalizeHardware(hw)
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
		usable, usableOK := usableVRAM(d.VRAMBytes-reserve, opts.SafetyFactor)
		if !usableOK {
			return budget{}, capacityOverflow()
		}
		caps[i] = usable
		next, addOK := addUint(sum, usable)
		if !addOK {
			return budget{}, capacityOverflow()
		}
		sum = next
	}
	if sum == 0 && b.unified {
		systemCap, systemOK := usableVRAM(b.system, opts.SafetyFactor)
		if !systemOK {
			return budget{}, capacityOverflow()
		}
		share := systemCap / uint64(len(devices))
		for i := range caps {
			caps[i] = share
		}
		next, mulOK := mulUint(share, uint64(len(devices)))
		if !mulOK {
			return budget{}, capacityOverflow()
		}
		sum = next
	}
	if b.unified {
		limit, limitOK := usableVRAM(b.system, opts.SafetyFactor)
		if !limitOK {
			return budget{}, capacityOverflow()
		}
		if sum > limit && sum > 0 {
			scale := float64(limit) / float64(sum)
			sum = 0
			for i := range caps {
				scaled, scaledOK := scaleVRAM(caps[i], scale)
				if !scaledOK {
					return budget{}, capacityOverflow()
				}
				caps[i] = scaled
				next, addOK := addUint(sum, scaled)
				if !addOK {
					return budget{}, capacityOverflow()
				}
				sum = next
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
	total, ok := sumUint(caps)
	if !ok || total == 0 {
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
	capSum, ok := sumUint(caps)
	if !ok || capSum == 0 {
		return nil
	}
	out := make([]uint64, len(caps))
	var used uint64
	for i := 0; i < len(caps)-1; i++ {
		share, shareOK := mulDivFloor(total, caps[i], capSum)
		if !shareOK {
			return nil
		}
		next, addOK := addUint(used, share)
		if !addOK || next > total {
			return nil
		}
		out[i] = share
		used = next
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

func roundUp(n, align uint64) (uint64, bool) {
	if align == 0 || n%align == 0 {
		return n, true
	}
	return addUint(n, align-n%align)
}

func usableVRAM(bytes uint64, safety float64) (uint64, bool) {
	if bytes == 0 || safety == 0 {
		return 0, true
	}
	return scaleVRAM(bytes, safety)
}

func scaleVRAM(bytes uint64, factor float64) (uint64, bool) {
	if bytes == 0 || factor == 0 {
		return 0, true
	}
	scaled := float64(bytes) * factor
	if math.IsNaN(scaled) || math.IsInf(scaled, 0) || scaled < 0 || scaled >= float64(math.MaxUint64) {
		return 0, false
	}
	return uint64(scaled), true
}

func capacityOverflow() error {
	return &FitError{Detail: "GPU capacity overflowed"}
}

// selectGPUDevices keeps a single llama.cpp backend pool. CUDA, ROCm, Metal,
// and Vulkan do not share address space, so their VRAM must not be added.
// The largest pool wins. Equal sizes prefer CUDA, then Metal, ROCm, then
// Vulkan, matching the hardware inventory. CPU devices are not a GPU pool.
func selectGPUDevices(devices []Device) (selected []Device, mixed bool) {
	pools := make([]gpuPool, 0, len(devices))
	index := make(map[Backend]int, len(devices))
	for _, device := range devices {
		backend := device.Backend
		if backend == "" {
			backend = BackendCPU
		}
		if backend == BackendCPU {
			continue
		}
		slot, ok := index[backend]
		if !ok {
			index[backend] = len(pools)
			pools = append(pools, gpuPool{backend: backend})
			slot = len(pools) - 1
		}
		pools[slot].devices = append(pools[slot].devices, device)
		if pools[slot].overflowed {
			continue
		}
		next, addOK := addUint(pools[slot].bytes, device.VRAMBytes)
		if !addOK {
			pools[slot].overflowed = true
			pools[slot].bytes = math.MaxUint64
			continue
		}
		pools[slot].bytes = next
	}
	if len(pools) == 0 {
		return nil, false
	}
	best := 0
	for i := 1; i < len(pools); i++ {
		if poolLarger(pools[i], pools[best]) {
			best = i
		}
	}
	return pools[best].devices, len(pools) > 1
}

type gpuPool struct {
	backend    Backend
	devices    []Device
	bytes      uint64
	overflowed bool
}

func poolLarger(candidate, best gpuPool) bool {
	if candidate.overflowed != best.overflowed {
		return candidate.overflowed
	}
	if candidate.bytes != best.bytes {
		return candidate.bytes > best.bytes
	}
	return backendRank(candidate.backend) > backendRank(best.backend)
}

func backendRank(backend Backend) int {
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
