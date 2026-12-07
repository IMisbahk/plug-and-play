package download

import (
	"errors"
	"fmt"
	"net/url"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/IMisbahk/plug-and-play/internal/catalog"
)

// QuantFloor is the minimum chat quantization token this downloader will fetch.
// The name and rank come from the catalog so the two packages cannot drift.
const QuantFloor = string(catalog.QuantIQ4XS)

// RoleChat applies the IQ4_XS floor. An empty Source.Role means chat.
const RoleChat = string(catalog.RoleChat)

// RoleEmbedding is the explicit exemption from the intelligence floor.
// The CLI must set it only for a catalog embedding model or an explicit
// user choice. A file name that contains "embed" is still chat.
const RoleEmbedding = string(catalog.RoleEmbedding)

// ErrQuantBelowFloor means a known chat quantization token is below IQ4_XS.
var ErrQuantBelowFloor = errors.New("download: quantization below IQ4_XS floor")

// ErrUnknownQuant means a chat or embedding source has no known quantization,
// or Source.Quant was set to a name the catalog does not define.
var ErrUnknownQuant = errors.New("download: unknown quantization")

// ErrInvalidRole means Source.Role is neither chat nor embedding.
var ErrInvalidRole = errors.New("download: invalid role")

// quantFloorRank is the catalog rank of IQ4_XS.
var quantFloorRank = func() int {
	rank, ok := catalog.QuantIQ4XS.Rank()
	if !ok {
		panic("download: catalog IQ4_XS rank missing")
	}
	return rank
}()

// quantRanks is every catalog quantization and its quality rank. Floor checks
// use this table so a token the catalog knows cannot pass as "unknown" here.
var quantRanks = mustCatalogRanks(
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
	catalog.QuantNVFP4,
	catalog.QuantMXFP4,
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
	catalog.QuantF8E4M3,
	catalog.QuantQ4_0_4_4,
	catalog.QuantQ4_0_4_8,
	catalog.QuantQ4_0_8_8,
)

func mustCatalogRanks(qs ...catalog.Quant) map[string]int {
	ranks := make(map[string]int, len(qs))
	for _, q := range qs {
		rank, ok := q.Rank()
		if !ok || string(q) == "" {
			panic("download: catalog quantization missing rank: " + q)
		}
		ranks[string(q)] = rank
	}
	return ranks
}

var quantNames = func() []string {
	names := make([]string, 0, len(quantRanks))
	for name := range quantRanks {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool {
		if len(names[i]) != len(names[j]) {
			return len(names[i]) > len(names[j])
		}
		return names[i] < names[j]
	})
	return names
}()

type quantHit struct {
	name string
	rank int
}

// enforceQuantFloor rejects an unknown quantization for every role. Chat
// sources also reject any known token below IQ4_XS, whether it was passed in
// Quant or found in the destination or URL file name. RoleEmbedding keeps a
// known quantization that sits below the floor. The repository id is not
// scanned: a high quant file may live in a repo whose name mentions an older
// quant. Shard files that omit the token must set Source.Quant.
func enforceQuantFloor(quant, filePath, rawURL, role string) error {
	base := filepath.Base(filePath)
	if base == "." || base == string(filepath.Separator) {
		base = filePath
	}
	embedding, err := embeddingRole(role)
	if err != nil {
		return fmt.Errorf("download: %s: %w", base, err)
	}
	explicit, hasExplicit, err := explicitQuant(quant)
	if err != nil {
		return fmt.Errorf("download: %s: %w", base, err)
	}
	if hasExplicit && !embedding && explicit.rank < quantFloorRank {
		return belowFloorError(base, explicit.name)
	}
	pathHits := quantTokens(filepath.Base(filePath))
	urlHits := quantTokens(urlFileName(rawURL))
	if !hasExplicit && len(pathHits)+len(urlHits) == 0 {
		return fmt.Errorf("download: %s: %w", base, ErrUnknownQuant)
	}
	if embedding {
		return nil
	}
	if name, ok := firstBelow(pathHits); ok {
		return belowFloorError(base, name)
	}
	if name, ok := firstBelow(urlHits); ok {
		return belowFloorError(base, name)
	}
	return nil
}

func embeddingRole(role string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(role)) {
	case "", RoleChat:
		return false, nil
	case RoleEmbedding:
		return true, nil
	default:
		return false, ErrInvalidRole
	}
}

func explicitQuant(quant string) (quantHit, bool, error) {
	name := strings.ToUpper(strings.TrimSpace(quant))
	if name == "" {
		return quantHit{}, false, nil
	}
	rank, ok := quantRanks[name]
	if !ok {
		return quantHit{}, false, ErrUnknownQuant
	}
	return quantHit{name: name, rank: rank}, true, nil
}

func belowFloorError(base, name string) error {
	return fmt.Errorf("download: %s: quantization %s is below the IQ4_XS floor: %w", base, name, ErrQuantBelowFloor)
}

func firstBelow(hits []quantHit) (string, bool) {
	for _, hit := range hits {
		if hit.rank < quantFloorRank {
			return hit.name, true
		}
	}
	return "", false
}

func quantTokens(text string) []quantHit {
	upper := strings.ToUpper(text)
	if upper == "" {
		return nil
	}
	var hits []quantHit
	for _, name := range quantNames {
		for from := 0; from <= len(upper)-len(name); {
			rel := strings.Index(upper[from:], name)
			if rel < 0 {
				break
			}
			pos := from + rel
			if quantBoundary(upper, pos, len(name)) {
				hits = append(hits, quantHit{name: name, rank: quantRanks[name]})
			}
			from = pos + 1
		}
	}
	return hits
}

// quantBoundary matches catalog.ParseQuant. '_' continues a quant token, so
// Q4_K does not match inside Q4_K_M or Q4_K_MX, while model_Q4_K_M still does.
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
	if end < len(s) && s[end] == '_' && end+1 < len(s) && isAlphaNum(s[end+1]) {
		return false
	}
	return true
}

func isAlphaNum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func urlFileName(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	name := path.Base(u.Path)
	if name == "." || name == "/" || name == "" {
		return ""
	}
	return name
}
