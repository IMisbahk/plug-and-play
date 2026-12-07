package solver

import (
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func gib(n uint64) uint64 { return n * GiB }

func cudaBox(vram, ram uint64, cores int) Hardware {
	return Hardware{
		Devices:       []Device{{Index: 0, Name: "cuda", Backend: BackendCUDA, VRAMBytes: vram}},
		HostRAMBytes:  ram,
		DiskFreeBytes: 512 * GiB,
		CPUCores:      cores,
	}
}

func appleBox(ram uint64) Hardware {
	return Hardware{
		Devices:       []Device{{Index: 0, Name: "apple", Backend: BackendMetal, VRAMBytes: ram, Unified: true}},
		HostRAMBytes:  ram,
		DiskFreeBytes: 512 * GiB,
		CPUCores:      8,
		UnifiedMemory: true,
	}
}

func denseModel(id string, bytes uint64, quant Quant, mtp bool) ModelSpec {
	return ModelSpec{
		ID:         id,
		Quant:      quant,
		FileBytes:  bytes,
		Layers:     8,
		KVHeads:    4,
		HeadDim:    64,
		ContextMax: 131072,
		ModelPath:  "/models/" + id + ".gguf",
		MTP:        MTPConfig{Available: mtp, DraftMax: 3},
	}
}

func tightOptions() Options {
	opts := DefaultOptions()
	opts.ContextTokens = 4096
	opts.ParallelSlots = 1
	opts.EnableMTP = true
	opts.CacheRAMMiB = -1
	return opts
}

func TestHardwareProfiles(t *testing.T) {
	small := denseModel("small", gib(1), QuantIQ4XS, true)
	medium := denseModel("medium", gib(20), QuantQ4KM, true)
	offload := denseModel("offload", gib(40), QuantIQ4NL, true)
	unifiedOffload := denseModel("unified-offload", gib(28), QuantIQ4XS, true)
	huge := denseModel("huge", gib(400), QuantQ6K, true)
	fallback := denseModel("fallback-9b", gib(1), QuantIQ4XS, false)

	multi := Hardware{
		Devices: []Device{
			{Index: 0, Name: "cuda-0", Backend: BackendCUDA, VRAMBytes: gib(24)},
			{Index: 1, Name: "cuda-1", Backend: BackendCUDA, VRAMBytes: gib(24)},
		},
		HostRAMBytes:  gib(128),
		DiskFreeBytes: 512 * GiB,
		CPUCores:      32,
	}
	tests := []struct {
		name     string
		hw       Hardware
		model    ModelSpec
		wantMode Mode
		wantMTP  bool
		wantErr  bool
	}{
		{"8GB", cudaBox(gib(8), gib(32), 8), small, ModeFitFast, true, false},
		{"16GB", cudaBox(gib(16), gib(32), 8), small, ModeFitFast, true, false},
		{"24GB-3090", cudaBox(gib(24), gib(64), 16), medium, ModeFitFast, true, false},
		{"24GB-3090-offload", cudaBox(gib(24), gib(64), 16), offload, ModeFitOffload, false, false},
		{"48GB", cudaBox(gib(48), gib(128), 24), offload, ModeFitFast, true, false},
		{"96GB-blackwell", cudaBox(gib(96), gib(256), 32), offload, ModeFitFast, true, false},
		{"multi-gpu-2x24", multi, medium, ModeFitFast, true, false},
		{"apple-32GB", appleBox(gib(32)), small, ModeFitFast, true, false},
		{"apple-32GB-offload", appleBox(gib(32)), unifiedOffload, ModeFitOffload, true, false},
		{"apple-64GB", appleBox(gib(64)), unifiedOffload, ModeFitFast, true, false},
		{"8GB-too-big", cudaBox(gib(8), gib(32), 8), huge, "", false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := tightOptions()
			if tt.wantErr {
				opts.FallbackModels = []ModelSpec{fallback}
			}
			plan, err := Solve(tt.model, tt.hw, opts)
			if tt.wantErr {
				if !errors.Is(err, ErrInsufficientHardware) {
					t.Fatalf("error = %v, want insufficient hardware", err)
				}
				var fit *FitError
				if !errors.As(err, &fit) {
					t.Fatalf("error type %T", err)
				}
				if !fit.Recommendation.Fits || fit.Recommendation.SuggestedModel != fallback.ID {
					t.Fatalf("recommendation = %+v", fit.Recommendation)
				}
				if !strings.Contains(err.Error(), tt.model.ID) || strings.Contains(err.Error(), "sk-pnp-") {
					t.Fatalf("error string = %q", err.Error())
				}
				return
			}
			if err != nil {
				t.Fatalf("Solve: %v", err)
			}
			if plan.Mode != tt.wantMode || plan.MTP != tt.wantMTP {
				t.Fatalf("mode=%s mtp=%v reason=%q gpuLayers=%d, want mode=%s mtp=%v", plan.Mode, plan.MTP, plan.MTPReason, plan.GPULayers, tt.wantMode, tt.wantMTP)
			}
			if tt.wantMTP && !strings.Contains(strings.Join(plan.Badges(), " "), BadgeMTP) {
				t.Fatalf("badges = %v", plan.Badges())
			}
			if plan.Mode == ModeFitFast && !strings.Contains(strings.Join(plan.Badges(), " "), BadgeFast) {
				t.Fatalf("badges = %v", plan.Badges())
			}
			if plan.Mode == ModeFitOffload && !strings.Contains(strings.Join(plan.Badges(), " "), BadgeOffload) {
				t.Fatalf("badges = %v", plan.Badges())
			}
			assertBudget(t, tt.hw, plan)
			if tt.name == "multi-gpu-2x24" {
				if len(plan.TensorSplit) != 2 {
					t.Fatalf("tensor split = %v", plan.TensorSplit)
				}
				sum := plan.TensorSplit[0] + plan.TensorSplit[1]
				if math.Abs(sum-1) > 0.01 {
					t.Fatalf("tensor split sum = %f", sum)
				}
			}
			if tt.wantMode == ModeFitOffload && !tt.hw.UnifiedMemory && !strings.Contains(plan.MTPReason, "PCIe") {
				t.Fatalf("MTP reason = %q", plan.MTPReason)
			}
		})
	}
}

func TestQuantFloorRejectsBeforePlacement(t *testing.T) {
	model := denseModel("low", gib(1), QuantQ4KS, false)
	_, err := Solve(model, cudaBox(gib(96), gib(256), 8), tightOptions())
	if !errors.Is(err, ErrQuantizationFloor) {
		t.Fatalf("error = %v", err)
	}
	model.Quant = QuantQ4_0
	if _, err := Solve(model, cudaBox(gib(24), gib(64), 8), tightOptions()); !errors.Is(err, ErrQuantizationFloor) {
		t.Fatalf("Q4_0 error = %v", err)
	}
	model.Quant = QuantIQ4NL
	if _, err := Solve(model, cudaBox(gib(24), gib(64), 8), tightOptions()); err != nil {
		t.Fatalf("IQ4_NL should solve: %v", err)
	}
	model.Quant = QuantQ4KM
	if _, err := Solve(model, cudaBox(gib(24), gib(64), 8), tightOptions()); err != nil {
		t.Fatalf("Q4_K_M should solve: %v", err)
	}
}

func TestFitFastAndFitOffload(t *testing.T) {
	hw := cudaBox(gib(24), gib(64), 16)
	fastModel := denseModel("fast", gib(8), QuantIQ4XS, true)
	offModel := denseModel("pcie", gib(40), QuantIQ4XS, true)
	opts := tightOptions()

	fast, err := FitFast(fastModel, hw, opts)
	if err != nil || fast.Mode != ModeFitFast || fast.GPULayers != fastModel.Layers || !fast.MTP {
		t.Fatalf("FitFast = %+v, %v", fast, err)
	}
	if _, err := FitOffload(fastModel, hw, opts); !errors.Is(err, ErrInsufficientHardware) {
		t.Fatalf("FitOffload on a full GPU fit = %v", err)
	}
	off, err := FitOffload(offModel, hw, opts)
	if err != nil || off.Mode != ModeFitOffload || off.MTP || off.GPULayers >= offModel.Layers {
		t.Fatalf("FitOffload = mode %s layers %d/%d mtp %v err %v", off.Mode, off.GPULayers, offModel.Layers, off.MTP, err)
	}
	if _, err := FitFast(offModel, hw, opts); !errors.Is(err, ErrInsufficientHardware) {
		t.Fatalf("FitFast on an oversized model = %v", err)
	}
}

func TestMoEOffloadFlagsBudget(t *testing.T) {
	model := denseModel("moe", gib(10), QuantIQ4XS, true)
	model.Layers = 32
	model.MoE = MoESpec{Enabled: true, LayerCount: 32, ExpertCount: 128, ExpertsPerToken: 8, ExpertBytesPerLayer: 256 * MiB}
	hw := cudaBox(gib(8), gib(32), 8)
	plan, err := Solve(model, hw, tightOptions())
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	if plan.Mode != ModeFitOffload || plan.MTP {
		t.Fatalf("mode=%s mtp=%v reason=%q", plan.Mode, plan.MTP, plan.MTPReason)
	}
	if plan.GPULayers != model.Layers || plan.CPUMoELayers == 0 || plan.MoECacheMiB == 0 || plan.MoECPUShare <= 0 {
		t.Fatalf("moe placement gpu=%d ncmoe=%d cacheMiB=%d share=%f mem=%+v", plan.GPULayers, plan.CPUMoELayers, plan.MoECacheMiB, plan.MoECPUShare, plan.Memory)
	}
	if plan.Memory.CPUMoEExpertBytes == 0 || plan.Memory.GPUMoEExpertBytes == 0 {
		t.Fatalf("expert split = gpu %d cpu %d", plan.Memory.GPUMoEExpertBytes, plan.Memory.CPUMoEExpertBytes)
	}
}

func TestCoResidentEmbedder(t *testing.T) {
	primary := denseModel("chat", gib(4), QuantIQ4XS, true)
	embedder := denseModel("embed", gib(1), QuantQ8_0, false)
	embedder.Role = RoleEmbedding
	embedder.Layers = 4
	opts := tightOptions()
	opts.Embedder = &embedder
	opts.EmbedderContextTokens = 2048
	plan, err := Solve(primary, cudaBox(gib(24), gib(64), 8), opts)
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	if plan.Embedder == nil || !plan.Embedder.OnGPU || plan.Memory.EmbedderWeightsBytes != gib(1) {
		t.Fatalf("embedder = %+v", plan.Embedder)
	}
	if plan.Mode != ModeFitFast {
		t.Fatalf("mode = %s", plan.Mode)
	}
}

func TestContextRecommendation(t *testing.T) {
	model := denseModel("ctx", gib(6), QuantIQ4XS, false)
	model.Layers = 32
	model.KVHeads = 8
	model.HeadDim = 128
	opts := tightOptions()
	opts.ContextTokens = 128 * 1024
	_, err := Solve(model, cudaBox(gib(8), gib(8), 4), opts)
	var fit *FitError
	if !errors.As(err, &fit) {
		t.Fatalf("error = %v", err)
	}
	if !fit.Recommendation.Fits || fit.Recommendation.SuggestedContextTokens >= opts.ContextTokens {
		t.Fatalf("recommendation = %+v", fit.Recommendation)
	}
	opts.ContextTokens = fit.Recommendation.SuggestedContextTokens
	if _, err := Solve(model, cudaBox(gib(8), gib(8), 4), opts); err != nil {
		t.Fatalf("suggested context %d did not fit: %v", opts.ContextTokens, err)
	}
}

func TestSolveDeterministicAndRace(t *testing.T) {
	model := denseModel("stable", gib(4), QuantQ4KM, true)
	hw := cudaBox(gib(24), gib(64), 8)
	opts := tightOptions()
	first, err := Solve(model, hw, opts)
	if err != nil {
		t.Fatal(err)
	}
	second, err := Solve(model, hw, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatal("Solve is not deterministic")
	}
	blob, err := json.Marshal(first)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(blob), "sk-pnp-") || strings.Contains(strings.ToLower(string(blob)), "hf_token") {
		t.Fatalf("plan JSON leaked a secret: %s", blob)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, solveErr := Solve(model, hw, opts)
			if solveErr != nil || !reflect.DeepEqual(got, first) {
				t.Errorf("concurrent Solve = %v, %v", got.Mode, solveErr)
			}
		}()
	}
	wg.Wait()
}

func TestDiskAndContextLimits(t *testing.T) {
	model := denseModel("disk", gib(8), QuantIQ4XS, false)
	hw := cudaBox(gib(24), gib(64), 8)
	hw.DiskFreeBytes = gib(1)
	if _, err := Solve(model, hw, tightOptions()); !errors.Is(err, ErrInsufficientHardware) {
		t.Fatalf("disk error = %v", err)
	}
	hw.DiskFreeBytes = 512 * GiB
	model.ContextMax = 4096
	opts := tightOptions()
	opts.ContextTokens = 8192
	_, err := Solve(model, hw, opts)
	var fit *FitError
	if !errors.As(err, &fit) || !strings.Contains(err.Error(), "context") {
		t.Fatalf("context error = %v", err)
	}
	if !fit.Recommendation.Fits || fit.Recommendation.SuggestedContextTokens != 4096 {
		t.Fatalf("recommendation = %+v", fit.Recommendation)
	}
}

func TestMixedBackendsUseOnePool(t *testing.T) {
	opts := tightOptions()
	model := denseModel("one-pool", gib(6), QuantIQ4XS, true)
	cudaOnly := cudaBox(gib(4), gib(64), 8)
	vulkanOnly := Hardware{
		Devices:       []Device{{Backend: BackendVulkan, VRAMBytes: gib(24)}},
		HostRAMBytes:  gib(64),
		DiskFreeBytes: 512 * GiB,
		CPUCores:      8,
	}
	mixed := vulkanOnly
	mixed.Devices = []Device{
		{Index: 0, Backend: BackendCUDA, VRAMBytes: gib(4)},
		{Index: 1, Backend: BackendVulkan, VRAMBytes: gib(24)},
	}
	cudaPlan, cudaErr := Solve(model, cudaOnly, opts)
	vulkanPlan, vulkanErr := Solve(model, vulkanOnly, opts)
	mixedPlan, mixedErr := Solve(model, mixed, opts)
	if vulkanErr != nil || mixedErr != nil {
		t.Fatalf("vulkan %v mixed %v", vulkanErr, mixedErr)
	}
	if cudaErr == nil && cudaPlan.Mode == ModeFitFast {
		t.Fatal("4GB CUDA unexpectedly held the model")
	}
	if mixedPlan.Mode != vulkanPlan.Mode || mixedPlan.Memory.GPUBudgetBytes != vulkanPlan.Memory.GPUBudgetBytes {
		t.Fatalf("mixed mode %s budget %d, vulkan mode %s budget %d", mixedPlan.Mode, mixedPlan.Memory.GPUBudgetBytes, vulkanPlan.Mode, vulkanPlan.Memory.GPUBudgetBytes)
	}
	if mixedPlan.Mode != ModeFitFast {
		t.Fatalf("selected pool mode = %s", mixedPlan.Mode)
	}
	if len(mixedPlan.TensorSplit) != 0 || len(mixedPlan.Memory.PerDeviceGPUBytes) != 1 {
		t.Fatalf("split %v per-device %v", mixedPlan.TensorSplit, mixedPlan.Memory.PerDeviceGPUBytes)
	}
	flags, err := BuildFlags(mixedPlan)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(strings.Join(flags.Primary, " "), "--tensor-split") {
		t.Fatal("mixed backends emitted a tensor split")
	}

	// Equal raw VRAM prefers CUDA over ROCm, and does not add the two reserves.
	cudaTie := cudaBox(gib(16), gib(64), 8)
	rocmTie := Hardware{
		Devices:       []Device{{Backend: BackendROCm, VRAMBytes: gib(16)}},
		HostRAMBytes:  gib(64),
		DiskFreeBytes: 512 * GiB,
		CPUCores:      8,
	}
	mixedTie := rocmTie
	mixedTie.Devices = []Device{
		{Index: 0, Backend: BackendROCm, VRAMBytes: gib(16)},
		{Index: 1, Backend: BackendCUDA, VRAMBytes: gib(16)},
	}
	cudaBudget, err := computeBudget(cudaTie, opts)
	if err != nil {
		t.Fatal(err)
	}
	rocmBudget, err := computeBudget(rocmTie, opts)
	if err != nil {
		t.Fatal(err)
	}
	mixedBudget, err := computeBudget(mixedTie, opts)
	if err != nil {
		t.Fatal(err)
	}
	if mixedBudget.gpu != cudaBudget.gpu || mixedBudget.gpu == rocmBudget.gpu || len(mixedBudget.perDevice) != 1 {
		t.Fatalf("tie budgets mixed %d cuda %d rocm %d devices %d", mixedBudget.gpu, cudaBudget.gpu, rocmBudget.gpu, len(mixedBudget.perDevice))
	}

	// CPU VRAM is not a second pool, and a dropped unified device must not
	// turn a larger discrete GPU into a shared-memory machine.
	withCPU := cudaBox(gib(8), gib(32), 4)
	withCPU.Devices = append(withCPU.Devices, Device{Backend: BackendCPU, VRAMBytes: gib(128)})
	cpuBudget, err := computeBudget(withCPU, opts)
	if err != nil {
		t.Fatal(err)
	}
	solo, err := computeBudget(cudaBox(gib(8), gib(32), 4), opts)
	if err != nil {
		t.Fatal(err)
	}
	if cpuBudget.gpu != solo.gpu || len(cpuBudget.perDevice) != 1 {
		t.Fatalf("cpu pooled into gpu budget %d (solo %d) devices %d", cpuBudget.gpu, solo.gpu, len(cpuBudget.perDevice))
	}
	discrete := Hardware{
		Devices: []Device{
			{Backend: BackendMetal, VRAMBytes: gib(8), Unified: true},
			{Backend: BackendCUDA, VRAMBytes: gib(48)},
		},
		HostRAMBytes:  gib(64),
		DiskFreeBytes: 512 * GiB,
		CPUCores:      8,
		UnifiedMemory: true,
	}
	discreteBudget, err := computeBudget(discrete, opts)
	if err != nil {
		t.Fatal(err)
	}
	cudaLarge, err := computeBudget(cudaBox(gib(48), gib(64), 8), opts)
	if err != nil {
		t.Fatal(err)
	}
	if discreteBudget.unified || discreteBudget.gpu != cudaLarge.gpu {
		t.Fatalf("discrete mixed unified %v budget %d, cuda budget %d", discreteBudget.unified, discreteBudget.gpu, cudaLarge.gpu)
	}
}

func TestNgramOverflowRejectsPlacement(t *testing.T) {
	opts := tightOptions()
	opts.Ngram = NgramConfig{Enabled: true, LookupN: math.MaxInt, DraftM: math.MaxInt}
	_, err := Solve(denseModel("ngram", gib(1), QuantIQ4XS, false), cudaBox(gib(24), gib(64), 8), opts)
	var fit *FitError
	if !errors.As(err, &fit) || !strings.Contains(fit.Detail, "n-gram") {
		t.Fatalf("error = %v", err)
	}
}

func assertBudget(t *testing.T, hw Hardware, plan Plan) {
	t.Helper()
	mem := plan.Memory
	if mem.GPUBytes > mem.GPUBudgetBytes {
		t.Fatalf("GPU %d exceeds budget %d", mem.GPUBytes, mem.GPUBudgetBytes)
	}
	if hw.UnifiedMemory {
		if mem.GPUBytes+mem.HostBytes > mem.HostBudgetBytes {
			t.Fatalf("unified placement %d exceeds system budget %d", mem.GPUBytes+mem.HostBytes, mem.HostBudgetBytes)
		}
	} else if mem.HostBytes > mem.HostBudgetBytes {
		t.Fatalf("host %d exceeds budget %d", mem.HostBytes, mem.HostBudgetBytes)
	}
	var devices uint64
	for _, n := range mem.PerDeviceGPUBytes {
		devices += n
	}
	if devices != mem.GPUBytes && !(devices == 0 && mem.GPUBytes == 0) {
		t.Fatalf("per-device sum %d != GPU bytes %d", devices, mem.GPUBytes)
	}
}
