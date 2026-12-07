package solver

import (
	"errors"
	"fmt"
	"math"
)

// Placement is deterministic and has no process, network, or secret state.
//
// Hardware is a local view, not internal/hw.Profile. Callers map a profile with
// HostRAMBytes = Memory.Total, DiskFreeBytes = the install disk's free bytes,
// CPUCores = CPU.LogicalCores, UnifiedMemory = AppleSilicon or any unified GPU,
// and one Device per GPU (VRAMBytes = MemoryTotal, Backend copied by name).
// Model facts are local too: quantization strings are catalog names, and
// AtLeastFloor calls catalog.Quant.MeetsFloor.
//
// Solve chooses FitFast when the chat weights, experts, and KV cache fit in
// device memory. Otherwise it chooses FitOffload. Native MTP stays on for a
// unified-memory offload and is turned off when weights or KV cross PCIe.
// --kv-unified means the KV budget is one cache of ContextTokens.

type placementKind int

const (
	placementAny placementKind = iota
	placementFast
	placementOffload
)

// Solve picks FitFast when the model fits in device memory and FitOffload
// otherwise. Hardware failure returns *FitError, which unwraps to
// ErrInsufficientHardware and carries a fallback recommendation.
func Solve(model ModelSpec, hw Hardware, opts Options) (Plan, error) {
	plan, err := solveOnce(model, hw, opts, placementAny)
	if err == nil || !errors.Is(err, ErrInsufficientHardware) {
		return plan, err
	}
	var fit *FitError
	if errors.As(err, &fit) {
		fit.Recommendation = recommend(model, hw, opts)
		return Plan{}, fit
	}
	return Plan{}, err
}

// FitFast returns a plan that keeps the chat model's weights, experts, and KV
// cache in device memory.
func FitFast(model ModelSpec, hw Hardware, opts Options) (Plan, error) {
	return solveOnce(model, hw, opts, placementFast)
}

// FitOffload returns a plan that keeps some chat weights, experts, or KV cache
// in host memory. A model that already fits entirely in device memory is not
// an offload plan.
func FitOffload(model ModelSpec, hw Hardware, opts Options) (Plan, error) {
	return solveOnce(model, hw, opts, placementOffload)
}

func solveOnce(model ModelSpec, hw Hardware, opts Options, kind placementKind) (Plan, error) {
	model = model.Normalized()
	opts = opts.Normalized()
	hw = normalizeHardware(hw)
	if err := model.Validate(); err != nil {
		return Plan{}, err
	}
	if err := validateOptions(opts); err != nil {
		return Plan{}, err
	}
	if model.Layers > 1024 {
		return Plan{}, fmt.Errorf("%w: model %q has an implausible layer count", ErrInvalidModel, model.ID)
	}
	if model.ContextMax > 0 && opts.ContextTokens > model.ContextMax {
		return Plan{}, &FitError{
			ModelID: model.ID,
			Detail:  fmt.Sprintf("context %d exceeds model limit %d", opts.ContextTokens, model.ContextMax),
		}
	}

	b, err := computeBudget(hw, opts)
	if err != nil {
		return Plan{}, annotateModel(model.ID, err)
	}
	weights, err := model.WeightBytes()
	if err != nil {
		return Plan{}, err
	}
	experts := uint64(0)
	moeLayers := 0
	if model.MoE.Enabled {
		moeLayers = model.MoE.LayerCount
		if moeLayers <= 0 {
			moeLayers = model.Layers
		}
		if moeLayers > model.Layers {
			moeLayers = model.Layers
		}
		experts = model.ExpertBytes()
	}
	if experts > weights {
		experts = weights
	}
	nonExpert := weights - experts

	diskNeed := weights
	var embedder *ModelSpec
	if opts.Embedder != nil {
		copied := opts.Embedder.Normalized()
		embedder = &copied
		embedderWeights, embedderErr := embedder.WeightBytes()
		if embedderErr != nil {
			return Plan{}, fmt.Errorf("solver: embedder: %w", embedderErr)
		}
		diskNeed += embedderWeights
	}
	if hw.DiskFreeBytes > 0 && diskNeed > hw.DiskFreeBytes {
		return Plan{}, &FitError{
			ModelID:            model.ID,
			RequiredHostBytes:  diskNeed,
			AvailableHostBytes: hw.DiskFreeBytes,
			Detail:             "model files exceed free disk",
		}
	}

	fullKV := KVBytes(opts.ContextTokens, model.Layers, model.KVHeads, model.HeadDim)
	if fullKV == math.MaxUint64 {
		return Plan{}, &FitError{
			ModelID:           model.ID,
			RequiredGPUBytes:  math.MaxUint64,
			AvailableGPUBytes: b.gpu,
			Detail:            "KV cache size overflowed",
		}
	}
	runtime := RuntimeOverheadBytes(opts.ContextTokens, opts.ParallelSlots)
	ngram := uint64(0)
	if opts.Ngram.Enabled {
		ngram = NgramBytes(opts.ContextTokens, opts.Ngram)
		if ngram == math.MaxUint64 {
			return Plan{}, &FitError{
				ModelID: model.ID,
				Detail:  "n-gram table size overflowed",
			}
		}
	}
	requestedCache := uint64(0)
	if opts.CacheRAMMiB >= 0 {
		requestedCache = cacheRAMBytes(opts, hw.HostRAMBytes)
	}
	explicitCache := opts.CacheRAMMiB > 0

	choices := []embedChoice{{}}
	if embedder != nil {
		choices = embedChoices(embedder, opts)
		for _, choice := range choices {
			if choice.kv == math.MaxUint64 {
				return Plan{}, &FitError{
					ModelID: model.ID,
					Detail:  "embedder KV cache size overflowed",
				}
			}
		}
	}

	var best Plan
	var bestScore int64
	found := false
	fastFits := false
	for _, choice := range choices {
		for ngl := model.Layers; ngl >= 0; ngl-- {
			gpuKV := KVBytes(opts.ContextTokens, ngl, model.KVHeads, model.HeadDim)
			if gpuKV > fullKV {
				continue
			}
			hostKV := fullKV - gpuKV
			gpuNon := portion(nonExpert, ngl, model.Layers)
			cpuNon := nonExpert - gpuNon
			gpuMoePossible := moeLayers
			if ngl < gpuMoePossible {
				gpuMoePossible = ngl
			}
			for ncmoe := 0; ncmoe <= gpuMoePossible; ncmoe++ {
				gpuExpertLayers := gpuMoePossible - ncmoe
				gpuExp := portion(experts, gpuExpertLayers, moeLayers)
				cpuExp := experts - gpuExp

				runtimeGPU := runtime
				runtimeHost := uint64(0)
				if b.gpu == 0 || (ngl == 0 && gpuExp == 0) {
					runtimeHost = runtime
					runtimeGPU = 0
				}
				gpuFixed := runtimeGPU
				hostFixed := runtimeHost + ngram
				if choice.onGPU {
					gpuFixed += choice.weights + choice.kv + choice.overhead
				} else if embedder != nil {
					hostFixed += choice.weights + choice.kv + choice.overhead
				}
				if gpuFixed > math.MaxUint64-(gpuNon+gpuKV+gpuExp) {
					continue
				}
				gpuUsed := gpuFixed + gpuNon + gpuKV + gpuExp
				if gpuUsed > b.gpu {
					continue
				}
				moeCache := uint64(0)
				if cpuExp > 0 && b.gpu > gpuUsed {
					moeCache = b.gpu - gpuUsed
					if moeCache > cpuExp {
						moeCache = cpuExp
					}
					if moeCache > MaxMoECacheBytes {
						moeCache = MaxMoECacheBytes
					}
					moeCache = alignDown(moeCache, MiB)
				}
				gpuUsed += moeCache

				hostBase := hostFixed + cpuNon + hostKV + cpuExp
				cpuOverhead := uint64(0)
				if cpuNon > 0 || hostKV > 0 || cpuExp > 0 || runtimeHost > 0 || (embedder != nil && !choice.onGPU) {
					cpuOverhead = CPUOverheadBytes()
				}
				if hostBase > math.MaxUint64-cpuOverhead {
					continue
				}
				hostBase += cpuOverhead

				cache := requestedCache
				if !b.fits(gpuUsed, hostBase+cache) {
					if explicitCache {
						continue
					}
					room := b.hostRoom(gpuUsed, hostBase)
					cache = alignDown(room, MiB)
					if cache > requestedCache {
						cache = requestedCache
					}
					if !b.fits(gpuUsed, hostBase+cache) {
						continue
					}
				}
				hostUsed := hostBase + cache
				fullGPU := ngl == model.Layers && cpuNon == 0 && cpuExp == 0 && hostKV == 0
				if fullGPU {
					fastFits = true
				}
				if kind == placementFast && !fullGPU {
					continue
				}
				if kind == placementOffload && fullGPU {
					continue
				}

				score := int64(ngl)*1_000_000 + int64(gpuExpertLayers)*1_000
				if fullGPU {
					score += 1_000_000_000
				}
				if choice.onGPU {
					score += 100
				}
				if moeCache > 0 {
					score += 1
				}
				if found && score <= bestScore {
					continue
				}

				pcie := !hw.UnifiedMemory && (cpuNon > 0 || cpuExp > 0 || hostKV > 0)
				mtp, reason, draft := mtpDecision(model, opts, pcie)
				mode := ModeFitFast
				if !fullGPU {
					mode = ModeFitOffload
				}
				hostBudget := b.host
				if hw.UnifiedMemory {
					hostBudget = b.system
				}
				perDevice := distribute(gpuUsed, b.perDevice)
				if gpuUsed > 0 && perDevice == nil {
					continue
				}
				plan := Plan{
					ModelID:       model.ID,
					ModelPath:     model.ModelPath,
					PresetSection: model.PresetSection,
					Quant:         model.Quant,
					Mode:          mode,
					ContextTokens: opts.ContextTokens,
					ParallelSlots: opts.ParallelSlots,
					GPULayers:     ngl,
					CPUMoELayers:  ncmoe,
					TensorSplit:   append([]float64(nil), b.tensorSplit...),
					MTP:           mtp,
					MTPReason:     reason,
					MTPDraftMax:   draft,
					Threads:       threadCount(hw),
					Ngram:         opts.Ngram,
					CacheRAMMiB:   int(cache / MiB),
					MoECacheMiB:   int(moeCache / MiB),
					MoECPUShare:   expertShare(cpuExp, experts),
					Memory: Memory{
						ModelWeightsBytes:    weights,
						GPUModelWeightsBytes: gpuNon + gpuExp,
						CPUModelWeightsBytes: cpuNon + cpuExp,
						GPUMoEExpertBytes:    gpuExp,
						CPUMoEExpertBytes:    cpuExp,
						GPUKVBytes:           gpuKV,
						HostKVBytes:          hostKV,
						RuntimeOverheadBytes: runtimeGPU,
						HostOverheadBytes:    cpuOverhead + runtimeHost,
						HostCacheBytes:       cache,
						HostNgramBytes:       ngram,
						MoECacheBytes:        moeCache,
						GPUBytes:             gpuUsed,
						HostBytes:            hostUsed,
						GPUBudgetBytes:       b.gpu,
						HostBudgetBytes:      hostBudget,
						PerDeviceGPUBytes:    perDevice,
					},
					Embedder: cloneEmbedder(choice.plan),
				}
				if choice.onGPU && plan.Embedder != nil {
					plan.Memory.EmbedderWeightsBytes = choice.weights
					plan.Memory.EmbedderKVBytes = choice.kv
					plan.Memory.RuntimeOverheadBytes += choice.overhead
				} else if plan.Embedder != nil {
					plan.Memory.EmbedderWeightsBytes = choice.weights
					plan.Memory.EmbedderKVBytes = choice.kv
					plan.Memory.HostOverheadBytes += choice.overhead
				}
				best = plan
				bestScore = score
				found = true
			}
		}
	}
	if kind == placementOffload && fastFits {
		return Plan{}, &FitError{
			ModelID:           model.ID,
			AvailableGPUBytes: b.gpu,
			Detail:            "model fits entirely in device memory",
		}
	}
	if !found {
		reqGPU := weights + fullKV + runtime
		reqHost := ngram + requestedCache
		if embedder != nil {
			ew, _ := embedder.WeightBytes()
			ekv := KVBytes(opts.EmbedderContextTokens, embedder.Layers, embedder.KVHeads, embedder.HeadDim)
			reqGPU += ew + ekv + EmbedderOverheadBytes(opts.EmbedderContextTokens)
		}
		availHost := b.host
		if hw.UnifiedMemory {
			availHost = b.system
		}
		if b.gpu == 0 {
			reqHost += reqGPU
			reqGPU = 0
		}
		return Plan{}, &FitError{
			ModelID:            model.ID,
			RequiredGPUBytes:   reqGPU,
			AvailableGPUBytes:  b.gpu,
			RequiredHostBytes:  reqHost,
			AvailableHostBytes: availHost,
		}
	}
	return best, nil
}

func mtpDecision(model ModelSpec, opts Options, pcie bool) (bool, string, int) {
	switch {
	case !opts.EnableMTP:
		return false, "MTP disabled by options", 0
	case !model.MTP.Available:
		return false, "model has no MTP head", 0
	case pcie:
		return false, "MTP disabled on PCIe offload", 0
	default:
		draft := opts.MTPDraftMax
		if model.MTP.DraftMax > 0 && model.MTP.DraftMax < draft {
			draft = model.MTP.DraftMax
		}
		return true, "native MTP on device", draft
	}
}

func expertShare(cpuExperts, experts uint64) float64 {
	if experts == 0 || cpuExperts == 0 {
		return 0
	}
	if cpuExperts >= experts {
		return 1
	}
	return math.Round(float64(cpuExperts)/float64(experts)*1000) / 1000
}

func portion(total uint64, numer, denom int) uint64 {
	if total == 0 || numer <= 0 || denom <= 0 {
		return 0
	}
	if numer >= denom {
		return total
	}
	scaled, ok := mulUint(total, uint64(numer))
	if !ok {
		return math.MaxUint64
	}
	return scaled / uint64(denom)
}

type embedChoice struct {
	onGPU    bool
	weights  uint64
	kv       uint64
	overhead uint64
	plan     *EmbedderPlan
}

func embedChoices(model *ModelSpec, opts Options) []embedChoice {
	weights, _ := model.WeightBytes()
	kv := KVBytes(opts.EmbedderContextTokens, model.Layers, model.KVHeads, model.HeadDim)
	overhead := EmbedderOverheadBytes(opts.EmbedderContextTokens)
	path := model.ModelPath
	if path == "" {
		path = model.ID
	}
	base := EmbedderPlan{
		ModelID:       model.ID,
		ModelPath:     path,
		PresetSection: model.PresetSection,
		Quant:         model.Quant,
		ContextTokens: opts.EmbedderContextTokens,
		WeightBytes:   weights,
		KVBytes:       kv,
	}
	onGPU := base
	onGPU.OnGPU = true
	onGPU.GPULayers = model.Layers
	onHost := base
	onHost.OnGPU = false
	onHost.GPULayers = 0
	return []embedChoice{
		{onGPU: true, weights: weights, kv: kv, overhead: overhead, plan: &onGPU},
		{onGPU: false, weights: weights, kv: kv, overhead: overhead, plan: &onHost},
	}
}

func cloneEmbedder(plan *EmbedderPlan) *EmbedderPlan {
	if plan == nil {
		return nil
	}
	copied := *plan
	return &copied
}

func normalizeHardware(hw Hardware) Hardware {
	selected, mixed := selectGPUDevices(hw.Devices)
	hw.Devices = selected
	// A dropped backend must not leave the machine looking unified, or a
	// discrete pool would be charged against another device's shared RAM.
	if mixed {
		hw.UnifiedMemory = false
	}
	for _, device := range selected {
		if device.Unified {
			hw.UnifiedMemory = true
			break
		}
	}
	return hw
}

func annotateModel(modelID string, err error) error {
	var fit *FitError
	if errors.As(err, &fit) && fit.ModelID == "" {
		fit.ModelID = modelID
	}
	return err
}

func validateOptions(opts Options) error {
	if opts.ContextTokens <= 0 {
		return fmt.Errorf("%w: context must be positive", ErrInvalidOptions)
	}
	if opts.ParallelSlots <= 0 {
		return fmt.Errorf("%w: parallel slots must be positive", ErrInvalidOptions)
	}
	if math.IsNaN(opts.SafetyFactor) || math.IsInf(opts.SafetyFactor, 0) || opts.SafetyFactor <= 0 {
		return fmt.Errorf("%w: safety factor must be finite and positive", ErrInvalidOptions)
	}
	if opts.Embedder != nil {
		if err := opts.Embedder.Validate(); err != nil {
			return fmt.Errorf("solver: embedder: %w", err)
		}
	}
	return nil
}

func recommend(model ModelSpec, hw Hardware, opts Options) Recommendation {
	opts = opts.Normalized()
	base := opts
	base.FallbackModels = nil
	tryPlan := func(candidate ModelSpec, attempt Options) (Plan, bool) {
		plan, err := solveOnce(candidate, hw, attempt, placementAny)
		return plan, err == nil
	}
	accept := func(plan Plan, reason string) Recommendation {
		return Recommendation{
			Fits:                   true,
			Reason:                 reason,
			SuggestedModel:         plan.ModelID,
			SuggestedQuant:         plan.Quant,
			SuggestedContextTokens: plan.ContextTokens,
			SuggestedMode:          plan.Mode,
		}
	}
	for _, ctx := range contextCandidates(opts.ContextTokens, model.ContextMax) {
		attempt := base
		attempt.ContextTokens = ctx
		if plan, ok := tryPlan(model, attempt); ok {
			return accept(plan, "requested context does not fit; a shorter context does")
		}
		if attempt.Embedder != nil {
			without := attempt
			without.Embedder = nil
			if plan, ok := tryPlan(model, without); ok {
				return accept(plan, "dedicated embedder does not fit; the chat model fits alone at a shorter context")
			}
		}
		if base.Ngram.Enabled {
			without := attempt
			without.Ngram.Enabled = false
			if plan, ok := tryPlan(model, without); ok {
				return accept(plan, "n-gram table does not fit; the model fits without it")
			}
		}
	}
	if opts.Embedder != nil && (model.ContextMax == 0 || opts.ContextTokens <= model.ContextMax) {
		without := base
		without.Embedder = nil
		if plan, ok := tryPlan(model, without); ok {
			return accept(plan, "dedicated embedder does not fit; the chat model fits alone")
		}
	}
	if base.Ngram.Enabled && (model.ContextMax == 0 || opts.ContextTokens <= model.ContextMax) {
		without := base
		without.Ngram.Enabled = false
		if plan, ok := tryPlan(model, without); ok {
			return accept(plan, "n-gram table does not fit; the model fits without it")
		}
	}
	for _, fallback := range opts.FallbackModels {
		if err := fallback.Validate(); err != nil {
			continue
		}
		attempt := base
		attempt.Embedder = nil
		attempt.Ngram.Enabled = false
		if plan, ok := tryPlan(fallback, attempt); ok {
			return accept(plan, "fallback model fits this host")
		}
	}
	return Recommendation{Fits: false, Reason: "no shorter context or fallback model fits this host"}
}

func contextCandidates(requested, maxContext int) []int {
	steps := []int{131072, 65536, 32768, 16384, 8192, 4096}
	seen := map[int]bool{}
	out := make([]int, 0, len(steps)+2)
	add := func(n int) {
		if n <= 0 || n >= requested || seen[n] {
			return
		}
		if maxContext > 0 && n > maxContext {
			return
		}
		seen[n] = true
		out = append(out, n)
	}
	if maxContext > 0 {
		add(maxContext)
	}
	for _, step := range steps {
		add(step)
	}
	add(requested / 2)
	return out
}
