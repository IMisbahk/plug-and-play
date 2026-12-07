// Package solver computes deterministic, hardware-aware llama.cpp placements.
//
// The solver is deliberately free of process, network, and secret state: it
// accepts plain hardware/model facts, enforces the IQ4_XS quality floor, models
// exact q8_0 KV-cache and host-side budgets, and emits modern llama-server
// arguments and router preset sections. All returned plans are JSON-safe and
// never contain API keys.
package solver

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/IMisbahk/plug-and-play/internal/catalog"
)

// Binary size helpers. The KV-cache calculation uses exact block accounting.
const (
	KiB = 1024
	MiB = 1024 * KiB
	GiB = 1024 * MiB

	// Q8_0BlockElements and Q8_0BlockBytes describe the ggml q8_0 block:
	// 32 signed bytes plus one fp16 scale.
	Q8_0BlockElements = 32
	Q8_0BlockBytes    = 34

	DefaultContextTokens           = 32768
	DefaultParallelSlots           = 4
	DefaultEmbeddingContext        = 8192
	DefaultSafetyFactor            = 0.90
	DefaultHostReserve      uint64 = 2 * GiB
	DefaultMTPDraftMax             = 3
	DefaultCacheRAMMiB             = 4096
	MaxMoECacheBytes        uint64 = 4 * GiB
)

var (
	// ErrInsufficientHardware reports that no safe placement exists.
	ErrInsufficientHardware = errors.New("solver: insufficient hardware")
	// ErrQuantizationFloor reports a quantization below IQ4_XS.
	ErrQuantizationFloor = errors.New("solver: quantization below IQ4_XS floor")
	// ErrInvalidModel reports malformed model facts.
	ErrInvalidModel = errors.New("solver: invalid model specification")
	// ErrInvalidOptions reports malformed solver options.
	ErrInvalidOptions = errors.New("solver: invalid options")
	// ErrInvalidFlags reports unsafe or removed llama.cpp flags.
	ErrInvalidFlags = errors.New("solver: invalid llama.cpp flags")
)

// Quant is a GGUF quantization name. Names and the IQ4_XS intelligence floor
// come from internal/catalog: AtLeastFloor, QualityRank, and DetectQuant call
// catalog.Quant so this package cannot drift from Quant.MeetsFloor. IQ4_NL and
// Q4_K_M are above the floor; Q4_K_S, Q4_K, Q4_0, and Q4_1 are below it.
// Bits-per-weight live here because the catalog does not estimate weight size.
type Quant string

// Common quantization names. Values are the catalog strings, not a second ranking.
const (
	QuantQ2K   Quant = Quant(catalog.QuantQ2_K)
	QuantQ3KS  Quant = Quant(catalog.QuantQ3_K_S)
	QuantQ3KM  Quant = Quant(catalog.QuantQ3_K_M)
	QuantQ3KL  Quant = Quant(catalog.QuantQ3_K_L)
	QuantIQ3XS Quant = Quant(catalog.QuantIQ3_XS)
	QuantIQ3M  Quant = Quant(catalog.QuantIQ3_M)
	QuantQ4_0  Quant = Quant(catalog.QuantQ4_0)
	QuantQ4_1  Quant = Quant(catalog.QuantQ4_1)
	QuantQ4KS  Quant = Quant(catalog.QuantQ4_K_S)
	QuantQ4K   Quant = Quant(catalog.QuantQ4_K)
	QuantIQ4NL Quant = Quant(catalog.QuantIQ4_NL)
	QuantQ4KM  Quant = Quant(catalog.QuantQ4_K_M)
	QuantIQ4XS Quant = Quant(catalog.QuantIQ4_XS)
	QuantQ5_0  Quant = Quant(catalog.QuantQ5_0)
	QuantQ5_1  Quant = Quant(catalog.QuantQ5_1)
	QuantQ5KS  Quant = Quant(catalog.QuantQ5_K_S)
	QuantQ5KM  Quant = Quant(catalog.QuantQ5_K_M)
	QuantQ6K   Quant = Quant(catalog.QuantQ6_K)
	QuantQ8_0  Quant = Quant(catalog.QuantQ8_0)
	QuantF16   Quant = Quant(catalog.QuantF16)
	QuantBF16  Quant = Quant(catalog.QuantBF16)
	QuantF32   Quant = Quant(catalog.QuantF32)
)

// QuantFloor is the minimum accepted quantization.
const QuantFloor = QuantIQ4XS

// quantBPW is the approximate bits per weight, including block scales, used
// only when a model does not already carry a file size.
var quantBPW = map[Quant]float64{
	Quant(catalog.QuantQ1_0):     1.50,
	Quant(catalog.QuantTQ1_0):    1.69,
	Quant(catalog.QuantIQ1_S):    1.56,
	Quant(catalog.QuantIQ1_M):    1.75,
	Quant(catalog.QuantIQ2_XXS):  2.06,
	Quant(catalog.QuantIQ2_XS):   2.31,
	Quant(catalog.QuantIQ2_S):    2.50,
	Quant(catalog.QuantIQ2_M):    2.70,
	Quant(catalog.QuantQ2_0):     2.50,
	Quant(catalog.QuantQ2_K):     3.35,
	Quant(catalog.QuantQ2_K_S):   3.10,
	Quant(catalog.QuantTQ2_0):    2.06,
	Quant(catalog.QuantIQ3_XXS):  3.06,
	Quant(catalog.QuantIQ3_XS):   3.30,
	Quant(catalog.QuantQ3_K_S):   3.50,
	Quant(catalog.QuantQ3_K_M):   3.91,
	Quant(catalog.QuantIQ3_S):    3.44,
	Quant(catalog.QuantQ3_K_L):   4.27,
	Quant(catalog.QuantIQ3_M):    3.66,
	Quant(catalog.QuantQ4_0):     4.50,
	Quant(catalog.QuantQ4_0_4_4): 4.50,
	Quant(catalog.QuantQ4_0_4_8): 4.50,
	Quant(catalog.QuantQ4_0_8_8): 4.50,
	Quant(catalog.QuantQ4_1):     5.00,
	Quant(catalog.QuantQ4_K_S):   4.58,
	Quant(catalog.QuantQ4_K):     4.70,
	Quant(catalog.QuantIQ4_XS):   4.25,
	Quant(catalog.QuantIQ4_NL):   4.50,
	Quant(catalog.QuantNVFP4):    4.00,
	Quant(catalog.QuantMXFP4):    4.25,
	Quant(catalog.QuantQ4_K_M):   4.85,
	Quant(catalog.QuantQ5_0):     5.50,
	Quant(catalog.QuantQ5_1):     6.00,
	Quant(catalog.QuantQ5_K_S):   5.54,
	Quant(catalog.QuantQ5_K_M):   5.69,
	Quant(catalog.QuantQ6_K):     6.56,
	Quant(catalog.QuantQ8_0):     8.50,
	Quant(catalog.QuantF8E4M3):   8.00,
	Quant(catalog.QuantF16):      16.00,
	Quant(catalog.QuantBF16):     16.00,
	Quant(catalog.QuantF32):      32.00,
}

// catalogQuantList is every named catalog quantization. Floor membership is
// not stored here.
func catalogQuantList() []Quant {
	names := []catalog.Quant{
		catalog.QuantF32,
		catalog.QuantF16,
		catalog.QuantBF16,
		catalog.QuantQ8_0,
		catalog.QuantQ6_K,
		catalog.QuantQ5_K_M,
		catalog.QuantQ5_K_S,
		catalog.QuantQ5_1,
		catalog.QuantQ5_0,
		catalog.QuantQ4_K_M,
		catalog.QuantQ4_K,
		catalog.QuantQ4_K_S,
		catalog.QuantQ4_1,
		catalog.QuantQ4_0,
		catalog.QuantIQ4_XS,
		catalog.QuantIQ4_NL,
		catalog.QuantQ3_K_L,
		catalog.QuantQ3_K_M,
		catalog.QuantQ3_K_S,
		catalog.QuantIQ3_M,
		catalog.QuantIQ3_S,
		catalog.QuantIQ3_XS,
		catalog.QuantIQ3_XXS,
		catalog.QuantQ2_K,
		catalog.QuantQ2_K_S,
		catalog.QuantIQ2_M,
		catalog.QuantIQ2_S,
		catalog.QuantIQ2_XS,
		catalog.QuantIQ2_XXS,
		catalog.QuantIQ1_M,
		catalog.QuantIQ1_S,
		catalog.QuantQ1_0,
		catalog.QuantQ2_0,
		catalog.QuantTQ1_0,
		catalog.QuantTQ2_0,
		catalog.QuantMXFP4,
		catalog.QuantNVFP4,
		catalog.QuantF8E4M3,
		catalog.QuantQ4_0_4_4,
		catalog.QuantQ4_0_4_8,
		catalog.QuantQ4_0_8_8,
	}
	out := make([]Quant, len(names))
	for i, name := range names {
		out[i] = Quant(name)
	}
	return out
}

// BPW returns the approximate bits per weight for q.
func (q Quant) BPW() (float64, bool) {
	bpw, ok := quantBPW[q]
	return bpw, ok
}

// QualityRank returns the catalog quality rank for q.
func (q Quant) QualityRank() (int, bool) {
	return catalog.Quant(q).Rank()
}

// AtLeastFloor reports whether q meets the catalog IQ4_XS floor.
func (q Quant) AtLeastFloor() bool {
	return catalog.Quant(q).MeetsFloor()
}

// Valid reports whether q is a quantization known to the catalog.
func (q Quant) Valid() bool {
	_, ok := catalog.Quant(q).Rank()
	return ok
}

func normalizeQuantText(s string) string {
	return strings.ToUpper(strings.ReplaceAll(strings.TrimSpace(s), "-", "_"))
}

// ParseQuant parses an exact quantization name, case-insensitively.
func ParseQuant(s string) (Quant, bool) {
	q := Quant(normalizeQuantText(s))
	if !q.Valid() {
		return "", false
	}
	return q, true
}

// DetectQuant finds the strongest known quantization token in a repo or file
// name. Token boundaries and rank come from catalog.ParseQuant. Hyphens are
// folded only inside a candidate token (IQ4-NL), not across a shard suffix
// (Q4_K_M-00001), because the catalog treats '_' plus a letter or digit as
// part of the quant name.
func DetectQuant(name string) (Quant, bool) {
	bestRank := -1
	var best Quant
	consider := func(candidate string) {
		q, ok := catalog.ParseQuant(candidate)
		if !ok {
			return
		}
		rank, rankOK := q.Rank()
		if rankOK && rank > bestRank {
			best, bestRank = Quant(q), rank
		}
	}
	consider(name)
	parts := strings.FieldsFunc(name, func(r rune) bool {
		return r == '-' || r == '.' || r == '/' || r == ' '
	})
	for size := len(parts); size >= 1; size-- {
		for i := 0; i+size <= len(parts); i++ {
			consider(strings.Join(parts[i:i+size], "_"))
		}
	}
	if bestRank < 0 {
		return "", false
	}
	return best, true
}

// AcceptedQuants returns every known quantization at or above the floor,
// strongest first. The returned slice is owned by the caller.
func AcceptedQuants() []Quant {
	out := make([]Quant, 0, 16)
	for _, q := range catalogQuantList() {
		if q.AtLeastFloor() {
			out = append(out, q)
		}
	}
	for i := 1; i < len(out); i++ {
		for j := i; j > 0; j-- {
			rj, _ := out[j].QualityRank()
			rp, _ := out[j-1].QualityRank()
			if rj < rp || (rj == rp && out[j] >= out[j-1]) {
				break
			}
			out[j], out[j-1] = out[j-1], out[j]
		}
	}
	return out
}

// Role identifies a model's serving role.
type Role string

const (
	RoleChat      Role = "chat"
	RoleEmbedding Role = "embedding"
)

// MTPConfig describes native multi-token-prediction support.
type MTPConfig struct {
	Available bool `json:"available"`
	DraftMax  int  `json:"draft_max,omitempty"`
}

// MoESpec describes mixture-of-experts weight distribution.
type MoESpec struct {
	Enabled             bool   `json:"enabled"`
	LayerCount          int    `json:"layer_count,omitempty"`
	ExpertCount         int    `json:"expert_count,omitempty"`
	ExpertsPerToken     int    `json:"experts_per_token,omitempty"`
	ExpertBytesPerLayer uint64 `json:"expert_bytes_per_layer,omitempty"`
	RouterBytesPerLayer uint64 `json:"router_bytes_per_layer,omitempty"`
}

// ModelSpec contains the model facts needed for placement. FileBytes is the
// sum of GGUF shard sizes when known; otherwise Parameters and Quant derive it.
type ModelSpec struct {
	ID            string    `json:"id"`
	Role          Role      `json:"role,omitempty"`
	Quant         Quant     `json:"quant"`
	Parameters    uint64    `json:"parameters,omitempty"`
	FileBytes     uint64    `json:"file_bytes,omitempty"`
	Layers        int       `json:"layers"`
	KVHeads       int       `json:"kv_heads"`
	HeadDim       int       `json:"head_dim"`
	EmbeddingDim  int       `json:"embedding_dim,omitempty"`
	VocabSize     int       `json:"vocab_size,omitempty"`
	ContextMax    int       `json:"context_max,omitempty"`
	MoE           MoESpec   `json:"moe,omitempty"`
	MTP           MTPConfig `json:"mtp,omitempty"`
	ModelPath     string    `json:"model_path,omitempty"`
	PresetSection string    `json:"preset_section,omitempty"`
}

// WeightBytes returns the resident weights size.
func (m ModelSpec) WeightBytes() (uint64, error) {
	if m.FileBytes > 0 {
		return m.FileBytes, nil
	}
	if m.Parameters == 0 {
		return 0, fmt.Errorf("%w: model %q has neither file bytes nor parameter count", ErrInvalidModel, m.ID)
	}
	bpw, ok := m.Quant.BPW()
	if !ok {
		return 0, fmt.Errorf("%w: model %q has unknown quantization %q", ErrInvalidModel, m.ID, m.Quant)
	}
	return uint64(math.Ceil(float64(m.Parameters) * bpw / 8)), nil
}

// ExpertBytes returns the total expert weight bytes, clamped to total weights.
func (m ModelSpec) ExpertBytes() uint64 {
	if !m.MoE.Enabled {
		return 0
	}
	layers := m.MoE.LayerCount
	if layers <= 0 {
		layers = m.Layers
	}
	if layers <= 0 {
		return 0
	}
	perLayer := m.MoE.ExpertBytesPerLayer
	if perLayer == 0 {
		total, _ := m.WeightBytes()
		perLayer = total * 3 / 4 / uint64(layers)
	}
	total := perLayer * uint64(layers)
	weights, _ := m.WeightBytes()
	if total > weights {
		total = weights
	}
	return total
}

// NonExpertBytes returns attention, embedding, and other non-expert weights.
func (m ModelSpec) NonExpertBytes() uint64 {
	weights, _ := m.WeightBytes()
	expert := m.ExpertBytes()
	if expert > weights {
		return 0
	}
	return weights - expert
}

// LayerWeightBytes estimates average non-expert bytes per transformer layer.
func (m ModelSpec) LayerWeightBytes() uint64 {
	if m.Layers <= 0 {
		return 0
	}
	non := m.NonExpertBytes()
	return (non + uint64(m.Layers) - 1) / uint64(m.Layers)
}

// Normalized applies serving defaults without changing quantization or size.
func (m ModelSpec) Normalized() ModelSpec {
	if m.Role == "" {
		m.Role = RoleChat
	}
	if m.MoE.Enabled && m.MoE.LayerCount == 0 {
		m.MoE.LayerCount = m.Layers
	}
	return m
}

// Validate checks model facts and enforces the catalog quantization floor.
func (m ModelSpec) Validate() error {
	m = m.Normalized()
	if strings.TrimSpace(m.ID) == "" {
		return fmt.Errorf("%w: missing model id", ErrInvalidModel)
	}
	if strings.ContainsAny(m.ID, "\r\n") || strings.ContainsAny(m.ModelPath, "\r\n") {
		return fmt.Errorf("%w: model %q has a multi-line id or path", ErrInvalidModel, m.ID)
	}
	if !m.Quant.Valid() {
		return fmt.Errorf("%w: model %q has unknown quantization %q", ErrInvalidModel, m.ID, m.Quant)
	}
	if !m.Quant.AtLeastFloor() {
		return fmt.Errorf("%w: model %q uses %s", ErrQuantizationFloor, m.ID, m.Quant)
	}
	if m.Layers <= 0 || m.KVHeads <= 0 || m.HeadDim <= 0 {
		return fmt.Errorf("%w: model %q needs positive layers, kv heads, and head dim", ErrInvalidModel, m.ID)
	}
	if m.ContextMax < 0 {
		return fmt.Errorf("%w: model %q has negative context limit", ErrInvalidModel, m.ID)
	}
	if m.MoE.Enabled {
		if m.MoE.LayerCount < 0 || m.MoE.ExpertCount < 0 || m.MoE.ExpertsPerToken < 0 {
			return fmt.Errorf("%w: model %q has negative MoE facts", ErrInvalidModel, m.ID)
		}
	}
	if _, err := m.WeightBytes(); err != nil {
		return err
	}
	return nil
}

// Backend identifies the GPU compute backend.
type Backend string

const (
	BackendCUDA   Backend = "cuda"
	BackendROCm   Backend = "rocm"
	BackendMetal  Backend = "metal"
	BackendVulkan Backend = "vulkan"
	BackendCPU    Backend = "cpu"
)

// Device is a single accelerator as reported by the hardware prober.
type Device struct {
	Index     int     `json:"index"`
	Name      string  `json:"name,omitempty"`
	Backend   Backend `json:"backend"`
	VRAMBytes uint64  `json:"vram_bytes"`
	Unified   bool    `json:"unified,omitempty"`
}

// Hardware is the complete resource view consumed by the solver. Unified
// systems (Apple Silicon) share HostRAMBytes between CPU and GPU.
type Hardware struct {
	Devices       []Device `json:"devices,omitempty"`
	HostRAMBytes  uint64   `json:"host_ram_bytes"`
	DiskFreeBytes uint64   `json:"disk_free_bytes,omitempty"`
	CPUCores      int      `json:"cpu_cores,omitempty"`
	UnifiedMemory bool     `json:"unified_memory,omitempty"`
}

// Validate checks hardware facts.
func (h Hardware) Validate() error {
	if h.HostRAMBytes == 0 {
		return fmt.Errorf("%w: host RAM is required", ErrInvalidOptions)
	}
	if h.CPUCores < 0 {
		return fmt.Errorf("%w: negative CPU core count", ErrInvalidOptions)
	}
	return nil
}

// NgramConfig describes the host-resident n-gram speculative lookup table.
type NgramConfig struct {
	Enabled bool `json:"enabled"`
	LookupN int  `json:"lookup_n,omitempty"`
	DraftM  int  `json:"draft_m,omitempty"`
	MinHits int  `json:"min_hits,omitempty"`
}

// Options controls a solve.
type Options struct {
	ContextTokens         int         `json:"context_tokens"`
	ParallelSlots         int         `json:"parallel_slots"`
	EnableMTP             bool        `json:"enable_mtp"`
	Embedder              *ModelSpec  `json:"embedder,omitempty"`
	EmbedderContextTokens int         `json:"embedder_context_tokens,omitempty"`
	EmbedderParallelSlots int         `json:"embedder_parallel_slots,omitempty"`
	Ngram                 NgramConfig `json:"ngram,omitempty"`
	// CacheRAMMiB: 0 selects an automatic host prompt-cache size, negative
	// disables the host prompt cache.
	CacheRAMMiB      int         `json:"cache_ram_mib,omitempty"`
	SafetyFactor     float64     `json:"safety_factor,omitempty"`
	HostReserveBytes uint64      `json:"host_reserve_bytes,omitempty"`
	MTPDraftMax      int         `json:"mtp_draft_max,omitempty"`
	FallbackModels   []ModelSpec `json:"fallback_models,omitempty"`
}

// DefaultOptions returns the production defaults.
func DefaultOptions() Options {
	return Options{
		ContextTokens:         DefaultContextTokens,
		ParallelSlots:         DefaultParallelSlots,
		EmbedderContextTokens: DefaultEmbeddingContext,
		EnableMTP:             true,
		CacheRAMMiB:           0,
		SafetyFactor:          DefaultSafetyFactor,
		HostReserveBytes:      DefaultHostReserve,
		MTPDraftMax:           DefaultMTPDraftMax,
	}
}

// Normalized fills defaults and clamps unsafe values.
func (o Options) Normalized() Options {
	if o.ContextTokens == 0 {
		o.ContextTokens = DefaultContextTokens
	}
	if o.ParallelSlots <= 0 {
		o.ParallelSlots = DefaultParallelSlots
	}
	if o.EmbedderContextTokens <= 0 {
		o.EmbedderContextTokens = DefaultEmbeddingContext
	}
	if o.EmbedderParallelSlots <= 0 {
		o.EmbedderParallelSlots = o.ParallelSlots
	}
	if o.SafetyFactor == 0 {
		o.SafetyFactor = DefaultSafetyFactor
	}
	if o.SafetyFactor < 0.50 {
		o.SafetyFactor = 0.50
	}
	if o.SafetyFactor > 0.99 {
		o.SafetyFactor = 0.99
	}
	if o.HostReserveBytes == 0 {
		o.HostReserveBytes = DefaultHostReserve
	}
	if o.MTPDraftMax <= 0 {
		o.MTPDraftMax = DefaultMTPDraftMax
	}
	if o.Ngram.Enabled {
		if o.Ngram.LookupN <= 0 {
			o.Ngram.LookupN = 12
		}
		if o.Ngram.DraftM <= 0 {
			o.Ngram.DraftM = 48
		}
		if o.Ngram.MinHits <= 0 {
			o.Ngram.MinHits = 1
		}
	}
	return o
}

// Mode describes the chosen placement strategy.
type Mode string

const (
	ModeFitFast    Mode = "fit_fast"
	ModeFitOffload Mode = "fit_offload"
)

// Badge strings match internal/tui/theme.go. The solver does not import the
// TUI package; the model view owns the styles and this package owns the words.
const (
	BadgeFast    = "[FAST]"
	BadgeOffload = "[OK · OFFLOAD]"
	BadgeTooBig  = "[TOO BIG]"
	BadgeMTP     = "[MTP ON]"
)

// Memory is a JSON-safe breakdown of the solve budget.
type Memory struct {
	ModelWeightsBytes    uint64   `json:"model_weights_bytes"`
	GPUModelWeightsBytes uint64   `json:"gpu_model_weights_bytes"`
	CPUModelWeightsBytes uint64   `json:"cpu_model_weights_bytes"`
	GPUMoEExpertBytes    uint64   `json:"gpu_moe_expert_bytes"`
	CPUMoEExpertBytes    uint64   `json:"cpu_moe_expert_bytes"`
	GPUKVBytes           uint64   `json:"gpu_kv_bytes"`
	HostKVBytes          uint64   `json:"host_kv_bytes"`
	EmbedderWeightsBytes uint64   `json:"embedder_weights_bytes,omitempty"`
	EmbedderKVBytes      uint64   `json:"embedder_kv_bytes,omitempty"`
	RuntimeOverheadBytes uint64   `json:"runtime_overhead_bytes"`
	HostOverheadBytes    uint64   `json:"host_overhead_bytes"`
	HostCacheBytes       uint64   `json:"host_cache_bytes"`
	HostNgramBytes       uint64   `json:"host_ngram_bytes"`
	MoECacheBytes        uint64   `json:"moe_cache_bytes"`
	GPUBytes             uint64   `json:"gpu_bytes"`
	HostBytes            uint64   `json:"host_bytes"`
	GPUBudgetBytes       uint64   `json:"gpu_budget_bytes"`
	HostBudgetBytes      uint64   `json:"host_budget_bytes"`
	PerDeviceGPUBytes    []uint64 `json:"per_device_gpu_bytes,omitempty"`
}

// EmbedderPlan describes co-resident embedding placement.
type EmbedderPlan struct {
	ModelID       string `json:"model_id"`
	ModelPath     string `json:"model_path,omitempty"`
	PresetSection string `json:"preset_section,omitempty"`
	Quant         Quant  `json:"quant"`
	OnGPU         bool   `json:"on_gpu"`
	GPULayers     int    `json:"gpu_layers"`
	ContextTokens int    `json:"context_tokens"`
	WeightBytes   uint64 `json:"weight_bytes"`
	KVBytes       uint64 `json:"kv_bytes"`
}

// Plan is a complete, deterministic solve result.
type Plan struct {
	ModelID       string `json:"model_id"`
	ModelPath     string `json:"model_path,omitempty"`
	PresetSection string `json:"preset_section,omitempty"`
	Quant         Quant  `json:"quant"`
	Mode          Mode   `json:"mode"`
	ContextTokens int    `json:"context_tokens"`
	ParallelSlots int    `json:"parallel_slots"`
	GPULayers     int    `json:"gpu_layers"`
	// CPUMoELayers is the llama.cpp -ncmoe count: MoE layers whose attention
	// stays on the GPU while their experts stay in host memory. Layers past
	// GPULayers are entirely on the host and are not included.
	CPUMoELayers int           `json:"cpu_moe_layers"`
	TensorSplit  []float64     `json:"tensor_split,omitempty"`
	MTP          bool          `json:"mtp"`
	MTPReason    string        `json:"mtp_reason,omitempty"`
	MTPDraftMax  int           `json:"mtp_draft_max,omitempty"`
	Threads      int           `json:"threads,omitempty"`
	Ngram        NgramConfig   `json:"ngram,omitempty"`
	CacheRAMMiB  int           `json:"cache_ram_mib,omitempty"`
	MoECacheMiB  int           `json:"moe_cache_mib,omitempty"`
	MoECPUShare  float64       `json:"moe_cpu_share,omitempty"`
	Memory       Memory        `json:"memory"`
	Embedder     *EmbedderPlan `json:"embedder,omitempty"`
}

// Badges returns the theme words for this plan. A failed solve uses BadgeTooBig
// instead of a plan.
func (p Plan) Badges() []string {
	out := make([]string, 0, 2)
	switch p.Mode {
	case ModeFitFast:
		out = append(out, BadgeFast)
	case ModeFitOffload:
		out = append(out, BadgeOffload)
	}
	if p.MTP {
		out = append(out, BadgeMTP)
	}
	return out
}

// Recommendation suggests a feasible fallback after a failed solve.
type Recommendation struct {
	Fits                   bool   `json:"fits"`
	Reason                 string `json:"reason,omitempty"`
	SuggestedModel         string `json:"suggested_model,omitempty"`
	SuggestedQuant         Quant  `json:"suggested_quant,omitempty"`
	SuggestedContextTokens int    `json:"suggested_context_tokens,omitempty"`
	SuggestedMode          Mode   `json:"suggested_mode,omitempty"`
}

// FitError describes an infeasible placement and carries a recommendation.
// Detail is a short secret-free reason such as a context or disk limit.
type FitError struct {
	ModelID            string
	RequiredGPUBytes   uint64
	AvailableGPUBytes  uint64
	RequiredHostBytes  uint64
	AvailableHostBytes uint64
	Detail             string
	Recommendation     Recommendation
}

// Error implements error without exposing any secrets.
func (e *FitError) Error() string {
	msg := fmt.Sprintf(
		"solver: insufficient hardware for %s (GPU need %s / have %s, host need %s / have %s)",
		e.ModelID,
		humanBytes(e.RequiredGPUBytes), humanBytes(e.AvailableGPUBytes),
		humanBytes(e.RequiredHostBytes), humanBytes(e.AvailableHostBytes),
	)
	if e.Detail != "" {
		msg += ": " + e.Detail
	}
	return msg
}

// Unwrap supports errors.Is(err, ErrInsufficientHardware).
func (e *FitError) Unwrap() error { return ErrInsufficientHardware }

func humanBytes(n uint64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := uint64(unit), 0
	for v := n / unit; v >= unit && exp < 5; v /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}
