// Package catalog defines the pnp model catalog schema, its embedded offline
// fallback, GitHub ETag synchronisation, and Hugging Face GGUF discovery.
package catalog

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// SchemaVersion is the only catalog schema understood by this package.
const SchemaVersion = 1

// Role identifies how a model is used by the router.
type Role string

const (
	// RoleChat is a chat or coding model subject to the intelligence floor.
	RoleChat Role = "chat"
	// RoleEmbedding is a dedicated embedding model.
	RoleEmbedding Role = "embedding"
)

// Valid reports whether r is a known role.
func (r Role) Valid() bool { return r == RoleChat || r == RoleEmbedding }

// Quant is a normalised llama.cpp GGUF quantization name.
type Quant string

const (
	QuantUnknown Quant = ""
	QuantF32     Quant = "F32"
	QuantF16     Quant = "F16"
	QuantBF16    Quant = "BF16"

	QuantQ8_0    Quant = "Q8_0"
	QuantQ6_K    Quant = "Q6_K"
	QuantQ5_K_M  Quant = "Q5_K_M"
	QuantQ5_K_S  Quant = "Q5_K_S"
	QuantQ5_1    Quant = "Q5_1"
	QuantQ5_0    Quant = "Q5_0"
	QuantQ4_K_M  Quant = "Q4_K_M"
	QuantQ4_K    Quant = "Q4_K"
	QuantQ4_K_S  Quant = "Q4_K_S"
	QuantQ4_1    Quant = "Q4_1"
	QuantQ4_0    Quant = "Q4_0"
	QuantIQ4_XS  Quant = "IQ4_XS"
	QuantIQ4_NL  Quant = "IQ4_NL"
	QuantQ3_K_L  Quant = "Q3_K_L"
	QuantQ3_K_M  Quant = "Q3_K_M"
	QuantQ3_K_S  Quant = "Q3_K_S"
	QuantIQ3_M   Quant = "IQ3_M"
	QuantIQ3_S   Quant = "IQ3_S"
	QuantIQ3_XS  Quant = "IQ3_XS"
	QuantIQ3_XXS Quant = "IQ3_XXS"
	QuantQ2_K    Quant = "Q2_K"
	QuantQ2_K_S  Quant = "Q2_K_S"
	QuantIQ2_M   Quant = "IQ2_M"
	QuantIQ2_S   Quant = "IQ2_S"
	QuantIQ2_XS  Quant = "IQ2_XS"
	QuantIQ2_XXS Quant = "IQ2_XXS"
	QuantIQ1_M   Quant = "IQ1_M"
	QuantIQ1_S   Quant = "IQ1_S"
	QuantQ1_0    Quant = "Q1_0"
	QuantQ2_0    Quant = "Q2_0"
	QuantTQ1_0   Quant = "TQ1_0"
	QuantTQ2_0   Quant = "TQ2_0"
	QuantMXFP4   Quant = "MXFP4"
	QuantNVFP4   Quant = "NVFP4"
	QuantF8E4M3  Quant = "F8_E4M3"

	QuantQ4_0_4_4 Quant = "Q4_0_4_4"
	QuantQ4_0_4_8 Quant = "Q4_0_4_8"
	QuantQ4_0_8_8 Quant = "Q4_0_8_8"
)

// QuantIQ4XS is the strict catalog intelligence floor.
const QuantIQ4XS = QuantIQ4_XS

// quantRanks models relative quality. Values are deliberately spaced so new
// quantizations can be inserted without renumbering. IQ4_XS sits at 400;
// anything below that rank violates the product's intelligence floor.
var quantRanks = map[Quant]int{
	QuantQ1_0:     70,
	QuantTQ1_0:    76,
	QuantIQ1_S:    80,
	QuantIQ1_M:    82,
	QuantIQ2_XXS:  90,
	QuantIQ2_XS:   92,
	QuantIQ2_S:    95,
	QuantIQ2_M:    97,
	QuantQ2_0:     98,
	QuantQ2_K:     100,
	QuantQ2_K_S:   101,
	QuantTQ2_0:    103,
	QuantIQ3_XXS:  107,
	QuantIQ3_XS:   108,
	QuantQ3_K_S:   110,
	QuantQ3_K_M:   112,
	QuantIQ3_S:    113,
	QuantIQ3_M:    115,
	QuantQ3_K_L:   114,
	QuantQ4_0:     380,
	QuantQ4_0_4_4: 381,
	QuantQ4_0_4_8: 382,
	QuantQ4_0_8_8: 382,
	QuantQ4_1:     385,
	QuantQ4_K_S:   390,
	QuantQ4_K:     395,
	QuantIQ4_XS:   400,
	QuantNVFP4:    415,
	QuantIQ4_NL:   410,
	QuantMXFP4:    420,
	QuantQ4_K_M:   440,
	QuantQ5_0:     460,
	QuantQ5_1:     465,
	QuantQ5_K_S:   480,
	QuantQ5_K_M:   500,
	QuantQ6_K:     550,
	QuantQ8_0:     700,
	QuantF8E4M3:   720,
	QuantF16:      800,
	QuantBF16:     800,
	QuantF32:      900,
}

// quantFloorRank is the rank of IQ4_XS.
const quantFloorRank = 400

// Rank returns the relative quality rank of q.
func (q Quant) Rank() (int, bool) {
	if q == QuantUnknown {
		return 0, false
	}
	r, ok := quantRanks[q]
	return r, ok
}

// MeetsFloor reports whether q is at or above the IQ4_XS intelligence floor.
func (q Quant) MeetsFloor() bool {
	r, ok := q.Rank()
	return ok && r >= quantFloorRank
}

// QuantMeetsFloor reports whether q is at or above the IQ4_XS intelligence floor.
func QuantMeetsFloor(q Quant) bool { return q.MeetsFloor() }

// knownQuantNames is longest-first so IQ4_XS wins over IQ4 and Q4_K_M over Q4_K.
var knownQuantNames = func() []string {
	names := make([]string, 0, len(quantRanks))
	for q := range quantRanks {
		names = append(names, string(q))
	}
	sort.Slice(names, func(i, j int) bool {
		if len(names[i]) != len(names[j]) {
			return len(names[i]) > len(names[j])
		}
		return names[i] < names[j]
	})
	return names
}()

// ParseQuant extracts the highest-quality known quantization token from a
// filename, repository id, or catalog value. Matching is case-insensitive and
// requires token boundaries. ok is false when no known token is present.
func ParseQuant(s string) (Quant, bool) {
	upper := strings.ToUpper(s)
	var best Quant
	bestRank := -1
	for _, name := range knownQuantNames {
		for from := 0; from <= len(upper)-len(name); {
			i := strings.Index(upper[from:], name)
			if i < 0 {
				break
			}
			pos := from + i
			if quantBoundary(upper, pos, len(name)) {
				if r, ok := quantRanks[Quant(name)]; ok && r > bestRank {
					best, bestRank = Quant(name), r
				}
			}
			from = pos + 1
		}
	}
	return best, best != QuantUnknown
}

func quantBoundary(s string, pos, n int) bool {
	if pos > 0 && isAlphaNum(s[pos-1]) {
		return false
	}
	end := pos + n
	if end > len(s) {
		return false
	}
	if end < len(s) && isAlphaNum(s[end]) {
		return false
	}
	// '_' continues a quant token, so Q4_K must not match inside Q4_K_S or Q4_K_MX.
	if end < len(s) && s[end] == '_' && end+1 < len(s) && isAlphaNum(s[end+1]) {
		return false
	}
	return true
}

func isAlphaNum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

// ModelFile describes one downloadable GGUF shard.
type ModelFile struct {
	Path       string `json:"path"`
	SizeBytes  int64  `json:"size_bytes,omitempty"`
	SHA256     string `json:"sha256,omitempty"`
	ShardIndex int    `json:"shard_index,omitempty"`
	ShardTotal int    `json:"shard_total,omitempty"`
}

// Model is one curated catalog entry.
type Model struct {
	ID            string      `json:"id"`
	Role          Role        `json:"role"`
	Quantization  Quant       `json:"quantization,omitempty"`
	Name          string      `json:"name,omitempty"`
	ContextLength int         `json:"context_length,omitempty"`
	Files         []ModelFile `json:"files,omitempty"`
}

// QuantOf returns the resolved quantization for m, preferring the explicit
// catalog field and otherwise inferring it from the model id.
func (m Model) QuantOf() (Quant, bool) {
	if m.Quantization != QuantUnknown {
		if q, ok := ParseQuant(string(m.Quantization)); ok {
			return q, true
		}
	}
	return ParseQuant(m.ID)
}

// Catalog is the versioned, curated model list.
type Catalog struct {
	SchemaVersion int     `json:"schema_version"`
	Models        []Model `json:"models"`
}

// Parse decodes and validates a catalog document.
func Parse(b []byte) (Catalog, error) {
	var c Catalog
	if err := json.Unmarshal(b, &c); err != nil {
		return Catalog{}, fmt.Errorf("catalog: parse: %w", err)
	}
	if err := c.Validate(); err != nil {
		return Catalog{}, err
	}
	return c, nil
}

// Validate enforces schema, role, quantization-floor, and shard invariants.
func (c Catalog) Validate() error {
	if c.SchemaVersion != SchemaVersion {
		return fmt.Errorf("catalog: unsupported schema_version %d (want %d)", c.SchemaVersion, SchemaVersion)
	}
	if len(c.Models) == 0 {
		return fmt.Errorf("catalog: models must not be empty")
	}
	seen := make(map[string]struct{}, len(c.Models))
	for _, m := range c.Models {
		if strings.TrimSpace(m.ID) == "" {
			return fmt.Errorf("catalog: model id must not be empty")
		}
		if _, dup := seen[m.ID]; dup {
			return fmt.Errorf("catalog: duplicate model id %q", m.ID)
		}
		seen[m.ID] = struct{}{}
		if !m.Role.Valid() {
			return fmt.Errorf("catalog: model %q: invalid role %q", m.ID, m.Role)
		}
		if err := m.validate(); err != nil {
			return err
		}
	}
	return nil
}

func (m Model) validate() error {
	if m.Quantization != QuantUnknown {
		q, ok := ParseQuant(string(m.Quantization))
		if !ok {
			return fmt.Errorf("catalog: model %q: unrecognized quantization %q", m.ID, m.Quantization)
		}
		if m.Role == RoleChat && !q.MeetsFloor() {
			return fmt.Errorf("catalog: model %q: quantization %s is below the IQ4_XS floor", m.ID, q)
		}
	} else if m.Role == RoleChat {
		if q, ok := ParseQuant(m.ID); ok && !q.MeetsFloor() {
			return fmt.Errorf("catalog: model %q: quantization %s is below the IQ4_XS floor", m.ID, q)
		}
	}
	if m.ContextLength < 0 {
		return fmt.Errorf("catalog: model %q: negative context length", m.ID)
	}
	seenPaths := make(map[string]struct{}, len(m.Files))
	seenShard := make(map[int]struct{})
	shardTotal := 0
	sawShard := false
	sawPlain := false
	for _, f := range m.Files {
		if err := validateRelPath(f.Path); err != nil {
			return fmt.Errorf("catalog: model %q: file: %w", m.ID, err)
		}
		if _, dup := seenPaths[f.Path]; dup {
			return fmt.Errorf("catalog: model %q: duplicate file %q", m.ID, f.Path)
		}
		seenPaths[f.Path] = struct{}{}
		if f.SizeBytes < 0 {
			return fmt.Errorf("catalog: model %q: file %q: negative size", m.ID, f.Path)
		}
		if f.SHA256 != "" && !isSHA256Hex(f.SHA256) {
			return fmt.Errorf("catalog: model %q: file %q: sha256 must be 64 hex characters", m.ID, f.Path)
		}
		if f.ShardTotal == 0 {
			if f.ShardIndex != 0 {
				return fmt.Errorf("catalog: model %q: file %q: shard_index without shard_total", m.ID, f.Path)
			}
			sawPlain = true
			continue
		}
		sawShard = true
		if f.ShardIndex < 1 || f.ShardIndex > f.ShardTotal {
			return fmt.Errorf("catalog: model %q: file %q: shard %d/%d out of range", m.ID, f.Path, f.ShardIndex, f.ShardTotal)
		}
		if shardTotal == 0 {
			shardTotal = f.ShardTotal
		} else if shardTotal != f.ShardTotal {
			return fmt.Errorf("catalog: model %q: inconsistent shard totals", m.ID)
		}
		if _, dup := seenShard[f.ShardIndex]; dup {
			return fmt.Errorf("catalog: model %q: duplicate shard index %d", m.ID, f.ShardIndex)
		}
		seenShard[f.ShardIndex] = struct{}{}
	}
	if sawShard && sawPlain {
		return fmt.Errorf("catalog: model %q: mixed sharded and unsharded files", m.ID)
	}
	if sawShard {
		for i := 1; i <= shardTotal; i++ {
			if _, ok := seenShard[i]; !ok {
				return fmt.Errorf("catalog: model %q: missing shard %d/%d", m.ID, i, shardTotal)
			}
		}
	}
	return nil
}

func isSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') && (c < 'A' || c > 'F') {
			return false
		}
	}
	return true
}

// Model returns the model with the exact id.
func (c Catalog) Model(id string) (Model, bool) {
	for _, m := range c.Models {
		if m.ID == id {
			return m, true
		}
	}
	return Model{}, false
}

// ByRole returns all models with role r in catalog order.
func (c Catalog) ByRole(r Role) []Model {
	out := make([]Model, 0, len(c.Models))
	for _, m := range c.Models {
		if m.Role == r {
			out = append(out, m)
		}
	}
	return out
}

// PrimaryEmbedding returns the first embedding model.
func (c Catalog) PrimaryEmbedding() (Model, bool) {
	for _, m := range c.Models {
		if m.Role == RoleEmbedding {
			return m, true
		}
	}
	return Model{}, false
}

// validateRelPath rejects absolute paths, traversal, and control characters.
func validateRelPath(p string) error {
	if strings.TrimSpace(p) == "" {
		return fmt.Errorf("path must not be empty")
	}
	if strings.HasPrefix(p, "/") || strings.HasPrefix(p, `\`) {
		return fmt.Errorf("path %q must be relative", p)
	}
	if strings.ContainsAny(p, "\\\x00\r\n") {
		return fmt.Errorf("path %q contains an invalid character", p)
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("path %q contains an invalid segment", p)
		}
	}
	return nil
}

// validateRepo requires a Hugging Face namespace/name repository id.
func validateRepo(repo string) error {
	if repo == "" {
		return fmt.Errorf("catalog: hf: repository id must not be empty")
	}
	if strings.ContainsAny(repo, "\x00\r\n") || strings.Contains(repo, "://") {
		return fmt.Errorf("catalog: hf: invalid repository id %q", repo)
	}
	parts := strings.Split(repo, "/")
	if len(parts) != 2 {
		return fmt.Errorf("catalog: hf: repository id %q must be namespace/name", repo)
	}
	for _, part := range parts {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("catalog: hf: invalid repository id %q", repo)
		}
	}
	return nil
}
