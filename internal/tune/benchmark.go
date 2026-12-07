// Package tune sweeps a bounded MoE-cache and MTP grid and applies the winner
// to a llama-server presets.ini file.
//
// The sweep does not import the solver or deploy packages. Callers inject a
// Measure function (MeasureWithBench adapts internal/bench) and restart
// llama-server themselves between candidates. MTP is forced off for PCIe
// offload. A verified quantization is required, and the IQ4_XS floor is
// catalog.Quant.MeetsFloor. Removed llama.cpp flags and secret values are
// never written.
package tune

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

const (
	// PlacementFast keeps the model resident without PCIe expert offload.
	PlacementFast = "fit_fast"
	// PlacementOffload is a PCIe offload placement. MTP stays disabled.
	PlacementOffload = "fit_offload"

	// EmbeddingNone serves the chat model only.
	EmbeddingNone = "none"
	// EmbeddingDedicated writes a second preset section for a co-resident embedder.
	EmbeddingDedicated = "dedicated"
	// EmbeddingSame exposes embeddings from the primary model.
	EmbeddingSame = "same-model"

	hardCandidateCap = 24
)

// Model is the model being tuned. Path is the GGUF path written into presets.ini.
type Model struct {
	ID    string
	Path  string
	Quant string
	MoE   bool
	MTP   bool
}

// Grid is the bounded search space. Empty slices select the built-in defaults.
// MaxCandidates cannot exceed 24.
type Grid struct {
	MoECacheMiB   []int
	MoECPUShare   []float64
	MTPDraftN     []int
	MaxCandidates int
}

// ServerOptions are fixed across the sweep. Managed tuning keys in BaseOptions
// are overwritten by the winning candidate.
type ServerOptions struct {
	GPULayers       int
	GPULayersSet    bool
	CacheRAMMiB     int
	CacheIdleSlots  int
	CPUMoELayers    int
	TensorSplit     string
	NoMetrics       bool
	EmbeddingMode   string
	EmbedderSection string
	EmbedderModel   string
	EmbedderPooling string
	DraftModel      string
	BaseOptions     map[string]string
}

// Config controls one sweep.
type Config struct {
	Model         Model
	Placement     string
	DisableMTP    bool
	Grid          Grid
	Server        ServerOptions
	PresetPath    string
	PresetSection string
	ApplyPreset   bool
	Measure       MeasureFunc
	OnProgress    func(done, total int, c Candidate)
}

// MeasureFunc benchmarks one candidate. It must not include secrets in errors.
type MeasureFunc func(ctx context.Context, c Candidate) (Observation, error)

// Candidate is one point in the MoE/MTP grid.
type Candidate struct {
	Index       int     `json:"index"`
	Label       string  `json:"label"`
	MoECacheMiB int     `json:"moe_cache_mib"`
	MoECPUShare float64 `json:"moe_cpu_share"`
	MTPDraftMax int     `json:"mtp_draft_max"`
	MTPEnabled  bool    `json:"mtp_enabled"`
	MTPReason   string  `json:"mtp_reason,omitempty"`
}

// MoELabel is the short MoE cell used by the tune table.
func (c Candidate) MoELabel() string {
	if c.MoECacheMiB <= 0 {
		return "off"
	}
	label := fmt.Sprintf("%d MiB", c.MoECacheMiB)
	if c.MoECPUShare > 0 {
		label += fmt.Sprintf(" cpu %.2f", c.MoECPUShare)
	}
	return label
}

// MTPLabel is the short MTP cell used by the tune table.
func (c Candidate) MTPLabel() string {
	if !c.MTPEnabled {
		return "off"
	}
	return strconv.Itoa(c.MTPDraftMax)
}

func (c Candidate) label() string {
	return "moe=" + c.MoELabel() + " mtp=" + c.MTPLabel()
}

// Observation is one candidate's measured latency and throughput.
type Observation struct {
	TTFTMS       float64 `json:"ttft_ms"`
	TokensPerSec float64 `json:"tokens_per_sec"`
	P50MS        float64 `json:"p50_ms"`
	P95MS        float64 `json:"p95_ms"`
	P99MS        float64 `json:"p99_ms"`
	Requests     int     `json:"requests"`
	Errors       int     `json:"errors"`
}

// Result is one measured candidate.
type Result struct {
	Candidate   Candidate   `json:"candidate"`
	Observation Observation `json:"observation"`
	Flags       []string    `json:"flags"`
	OK          bool        `json:"ok"`
	Best        bool        `json:"best"`
	Error       string      `json:"error,omitempty"`
}

// Report is a finished sweep. BestIndex is -1 when every candidate failed.
type Report struct {
	Placement     string   `json:"placement"`
	Notes         []string `json:"notes,omitempty"`
	Results       []Result `json:"results"`
	BestIndex     int      `json:"best_index"`
	PresetPath    string   `json:"preset_path,omitempty"`
	PresetWritten bool     `json:"preset_written"`
}

// Candidates returns the deterministic grid for cfg.
func Candidates(cfg Config) ([]Candidate, error) {
	norm, err := cfg.normalize()
	if err != nil {
		return nil, err
	}
	return buildCandidates(norm)
}

// Sweep measures every candidate and, when requested, writes presets.ini for
// the winner. A canceled context returns the partial report.
func Sweep(ctx context.Context, cfg Config) (Report, error) {
	if cfg.Measure == nil {
		return Report{BestIndex: -1}, fmt.Errorf("tune: measure function is required")
	}
	norm, err := cfg.normalize()
	if err != nil {
		return Report{BestIndex: -1}, err
	}
	if err := validateServer(norm); err != nil {
		return Report{BestIndex: -1}, err
	}
	cands, err := buildCandidates(norm)
	if err != nil {
		return Report{BestIndex: -1}, err
	}
	report := Report{Placement: norm.Placement, BestIndex: -1, Notes: notesFor(norm)}
	bestIdx := -1
	for i, cand := range cands {
		if err := ctx.Err(); err != nil {
			return report, fmt.Errorf("tune: sweep: %w", err)
		}
		flags, ferr := cand.flags(norm.Server)
		if ferr != nil {
			return report, ferr
		}
		obs, mErr := safeMeasure(ctx, norm.Measure, cand)
		res := Result{Candidate: cand, Observation: obs, Flags: flags}
		if mErr != nil {
			res.Error = scrub(mErr.Error())
		} else if obs.Requests > 0 && obs.Errors >= obs.Requests && obs.TokensPerSec <= 0 {
			res.Error = "all measured requests failed"
		} else {
			res.OK = true
		}
		if res.OK && (bestIdx < 0 || better(res, report.Results[bestIdx])) {
			bestIdx = len(report.Results)
		}
		report.Results = append(report.Results, res)
		if norm.OnProgress != nil {
			norm.OnProgress(i+1, len(cands), cand)
		}
	}
	if err := ctx.Err(); err != nil {
		return report, fmt.Errorf("tune: sweep: %w", err)
	}
	if bestIdx < 0 {
		return report, fmt.Errorf("tune: every candidate failed")
	}
	report.BestIndex = bestIdx
	report.Results[bestIdx].Best = true
	if norm.ApplyPreset {
		if err := applyPreset(norm, report.Results[bestIdx].Candidate); err != nil {
			return report, err
		}
		report.PresetPath = norm.PresetPath
		report.PresetWritten = true
	}
	return report, nil
}

func notesFor(cfg Config) []string {
	var notes []string
	if cfg.Placement == PlacementOffload {
		notes = append(notes, "MTP disabled because placement is PCIe offload")
	}
	return notes
}

func better(a, b Result) bool {
	if a.OK != b.OK {
		return a.OK
	}
	if !a.OK {
		return a.Candidate.Index < b.Candidate.Index
	}
	if a.Observation.Errors != b.Observation.Errors {
		return a.Observation.Errors < b.Observation.Errors
	}
	if a.Observation.TokensPerSec != b.Observation.TokensPerSec {
		return a.Observation.TokensPerSec > b.Observation.TokensPerSec
	}
	if a.Observation.P95MS != b.Observation.P95MS {
		return a.Observation.P95MS < b.Observation.P95MS
	}
	if a.Observation.TTFTMS != b.Observation.TTFTMS {
		return a.Observation.TTFTMS < b.Observation.TTFTMS
	}
	return a.Candidate.Index < b.Candidate.Index
}

func safeMeasure(ctx context.Context, fn MeasureFunc, c Candidate) (obs Observation, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("tune: measure panicked: %v", p)
		}
	}()
	return fn(ctx, c)
}

func (cfg Config) normalize() (Config, error) {
	switch cfg.Placement {
	case "":
		cfg.Placement = PlacementFast
	case PlacementFast, PlacementOffload:
	default:
		return Config{}, fmt.Errorf("tune: unknown placement %q", cfg.Placement)
	}
	switch cfg.Server.EmbeddingMode {
	case "":
		cfg.Server.EmbeddingMode = EmbeddingNone
	case EmbeddingNone, EmbeddingDedicated, EmbeddingSame:
	default:
		return Config{}, fmt.Errorf("tune: unknown embedding mode %q", cfg.Server.EmbeddingMode)
	}
	if cfg.PresetSection == "" {
		cfg.PresetSection = "chat"
	}
	if err := validateName(cfg.PresetSection); err != nil {
		return Config{}, err
	}
	if cfg.Server.EmbedderSection == "" {
		cfg.Server.EmbedderSection = "embed"
	}
	if cfg.Server.EmbeddingMode == EmbeddingDedicated {
		if err := validateName(cfg.Server.EmbedderSection); err != nil {
			return Config{}, err
		}
	}
	if cfg.Server.EmbedderPooling == "" {
		cfg.Server.EmbedderPooling = "mean"
	}
	if cfg.Grid.MaxCandidates <= 0 {
		cfg.Grid.MaxCandidates = hardCandidateCap
	}
	if cfg.Grid.MaxCandidates > hardCandidateCap {
		return Config{}, fmt.Errorf("tune: candidate cap %d exceeds %d", cfg.Grid.MaxCandidates, hardCandidateCap)
	}
	if len(cfg.Grid.MoECacheMiB) == 0 {
		cfg.Grid.MoECacheMiB = []int{0, 512, 1024}
	}
	if len(cfg.Grid.MoECPUShare) == 0 {
		cfg.Grid.MoECPUShare = []float64{0, 0.5}
	}
	if len(cfg.Grid.MTPDraftN) == 0 {
		cfg.Grid.MTPDraftN = []int{0, 2, 3}
	}
	cfg.Server.BaseOptions = copyMap(cfg.Server.BaseOptions)
	if err := CheckQuant(cfg.Model.Quant, cfg.Model.Path); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func buildCandidates(cfg Config) ([]Candidate, error) {
	drafts := []int{0}
	reason := "mtp off: disabled"
	switch {
	case cfg.Placement == PlacementOffload:
		reason = "mtp off: pcie offload"
	case !cfg.Model.MTP:
		reason = "mtp off: model has no mtp head"
	case cfg.DisableMTP:
		reason = "mtp off: disabled"
	default:
		var err error
		drafts, err = normalizeDrafts(cfg.Grid.MTPDraftN)
		if err != nil {
			return nil, err
		}
		reason = ""
	}
	points, err := moePoints(cfg)
	if err != nil {
		return nil, err
	}
	seen := map[string]struct{}{}
	var out []Candidate
	for _, pt := range points {
		for _, draft := range drafts {
			key := fmt.Sprintf("%d|%.2f|%d", pt.cache, pt.share, draft)
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			cand := Candidate{
				MoECacheMiB: pt.cache,
				MoECPUShare: pt.share,
				MTPDraftMax: draft,
				MTPEnabled:  draft > 0,
				MTPReason:   reason,
			}
			if draft > 0 {
				cand.MTPReason = "mtp on"
			}
			cand.Label = cand.label()
			out = append(out, cand)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("tune: empty candidate grid")
	}
	if len(out) > cfg.Grid.MaxCandidates {
		return nil, fmt.Errorf("tune: candidate grid has %d points; cap is %d", len(out), cfg.Grid.MaxCandidates)
	}
	for i := range out {
		out[i].Index = i
	}
	return out, nil
}

type moePoint struct {
	cache int
	share float64
}

func moePoints(cfg Config) ([]moePoint, error) {
	if !cfg.Model.MoE {
		return []moePoint{{}}, nil
	}
	var points []moePoint
	for _, cache := range cfg.Grid.MoECacheMiB {
		if cache < 0 || cache > 8192 {
			return nil, fmt.Errorf("tune: moe cache %d MiB is outside 0..8192", cache)
		}
		if cache == 0 {
			points = append(points, moePoint{})
			continue
		}
		for _, raw := range cfg.Grid.MoECPUShare {
			share, err := normalizeShare(raw)
			if err != nil {
				return nil, err
			}
			points = append(points, moePoint{cache: cache, share: share})
		}
	}
	return points, nil
}

func normalizeDrafts(in []int) ([]int, error) {
	var out []int
	seen := map[int]struct{}{}
	for _, n := range in {
		if n < 0 || n > 16 {
			return nil, fmt.Errorf("tune: mtp draft %d is outside 0..16", n)
		}
		if _, ok := seen[n]; ok {
			continue
		}
		seen[n] = struct{}{}
		out = append(out, n)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("tune: empty mtp grid")
	}
	return out, nil
}

func normalizeShare(v float64) (float64, error) {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 1 {
		return 0, fmt.Errorf("tune: moe cpu share out of range")
	}
	return math.Round(v*100) / 100, nil
}

func copyMap(in map[string]string) map[string]string {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]string, len(in))
	keys := make([]string, 0, len(in))
	for k := range in {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		out[k] = in[k]
	}
	return out
}

func validateName(name string) error {
	if name == "" || len(name) > 64 {
		return fmt.Errorf("tune: invalid section name")
	}
	for i, r := range name {
		if (r < 'a' || r > 'z') && (r < 'A' || r > 'Z') && (r < '0' || r > '9') && r != '-' && r != '_' && r != '.' {
			return fmt.Errorf("tune: invalid section name")
		}
		if i == 0 && (r == '-' || r == '_' || r == '.') {
			return fmt.Errorf("tune: invalid section name")
		}
	}
	return nil
}

func canonKey(raw string) (string, error) {
	key := strings.ToLower(strings.TrimLeft(strings.TrimSpace(raw), "-"))
	if key == "" || strings.ContainsAny(key, " \t\r\n=") {
		return "", fmt.Errorf("tune: invalid option name")
	}
	for _, r := range key {
		if (r < 'a' || r > 'z') && (r < '0' || r > '9') && r != '-' {
			return "", fmt.Errorf("tune: invalid option name")
		}
	}
	switch key {
	case "no-mmap", "mlock", "defrag-thold":
		return "", fmt.Errorf("tune: option %q was removed from modern llama.cpp", key)
	case "api-key", "apikey", "hf-token", "hftoken", "access-token", "authorization", "bearer":
		return "", fmt.Errorf("tune: refusing to persist secret option %q", key)
	}
	return key, nil
}

func validateINIValue(kind, value string) error {
	if strings.TrimSpace(value) == "" {
		return fmt.Errorf("tune: %s is empty", kind)
	}
	if strings.ContainsAny(value, "\r\n#[]") || strings.ContainsRune(value, 0) {
		return fmt.Errorf("tune: %s contains an invalid character", kind)
	}
	if secretValue(value) {
		return fmt.Errorf("tune: refusing to persist a secret value in %s", kind)
	}
	return nil
}

func secretValue(v string) bool {
	l := strings.ToLower(v)
	return strings.Contains(l, "sk-pnp-") || strings.Contains(l, "hf_token") || strings.Contains(l, "bearer ")
}

func validateServer(cfg Config) error {
	s := cfg.Server
	if s.GPULayersSet && s.GPULayers < 0 {
		return fmt.Errorf("tune: negative GPU layer count")
	}
	if s.CacheRAMMiB < 0 || s.CacheIdleSlots < 0 || s.CPUMoELayers < 0 {
		return fmt.Errorf("tune: negative server option")
	}
	if err := validateTensorSplit(s.TensorSplit); err != nil {
		return err
	}
	if cfg.ApplyPreset {
		if strings.TrimSpace(cfg.PresetPath) == "" {
			return fmt.Errorf("tune: preset path is required")
		}
		if err := validateINIValue("model path", cfg.Model.Path); err != nil {
			return err
		}
		if s.EmbeddingMode == EmbeddingDedicated {
			if err := validateINIValue("embedder model", s.EmbedderModel); err != nil {
				return err
			}
		}
		if s.DraftModel != "" {
			if err := validateINIValue("draft model", s.DraftModel); err != nil {
				return err
			}
		}
	}
	for rawKey, rawValue := range s.BaseOptions {
		if _, err := canonKey(rawKey); err != nil {
			return err
		}
		if err := validateINIValue("option "+rawKey, rawValue); err != nil {
			return err
		}
	}
	if s.EmbeddingMode == EmbeddingSame {
		if err := validateINIValue("pooling", s.EmbedderPooling); err != nil {
			return err
		}
	}
	return nil
}

func validateTensorSplit(raw string) error {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	if len(parts) < 2 {
		return fmt.Errorf("tune: tensor split needs at least two devices")
	}
	for _, part := range parts {
		v, err := strconv.ParseFloat(part, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return fmt.Errorf("tune: invalid tensor split")
		}
	}
	return nil
}
