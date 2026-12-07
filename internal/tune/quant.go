package tune

import (
	"fmt"
	"sort"
	"strings"

	"github.com/IMisbahk/plug-and-play/internal/catalog"
)

// CheckQuant enforces the catalog IQ4_XS floor. catalog.Quant.MeetsFloor is
// the only floor decision. The quant must be verified by an explicit name or
// by exactly one known token in the model path. Unknown names, paths with no
// known token, and values below the floor are refused. Hyphen and case
// variants (IQ4-XS, q4-k-m) are aliases of the catalog spelling. Two different
// known tokens in the path conflict.
func CheckQuant(explicit, modelPath string) error {
	declared, err := parseExplicitQuant(explicit)
	if err != nil {
		return err
	}
	found, err := detectQuants(modelPath)
	if err != nil {
		return err
	}
	switch {
	case declared != "" && len(found) == 1 && found[0] != declared:
		return fmt.Errorf("tune: quantization %s does not match %s in the model path", declared, found[0])
	case len(found) > 1:
		names := make([]string, len(found))
		for i, q := range found {
			names[i] = string(q)
		}
		sort.Strings(names)
		return fmt.Errorf("tune: model path contains conflicting quantizations %s", strings.Join(names, ", "))
	case declared == "" && len(found) == 1:
		declared = found[0]
	}
	if declared == "" {
		return fmt.Errorf("tune: quantization is unverified")
	}
	if !declared.MeetsFloor() {
		return fmt.Errorf("tune: quantization %s is below the IQ4_XS floor", declared)
	}
	return nil
}

func parseExplicitQuant(explicit string) (catalog.Quant, error) {
	explicit = normalizeQuant(explicit)
	if explicit == "" {
		return "", nil
	}
	q := catalog.Quant(explicit)
	if _, ok := q.Rank(); !ok {
		return "", fmt.Errorf("tune: unknown quantization %s", explicit)
	}
	return q, nil
}

func normalizeQuant(s string) string {
	return strings.ToUpper(strings.ReplaceAll(strings.TrimSpace(s), "-", "_"))
}

// detectQuants lists each distinct catalog quant in modelPath. Recognition
// comes from catalog.ParseQuant. Spans are blanked so the next call can see
// another token; the boundary rule matches catalog so Q4_K does not match
// inside Q4_K_M or Q4_K_MX.
func detectQuants(modelPath string) ([]catalog.Quant, error) {
	if strings.TrimSpace(modelPath) == "" {
		return nil, nil
	}
	haystack := normalizeQuant(modelPath)
	var found []catalog.Quant
	seen := map[catalog.Quant]struct{}{}
	for {
		q, ok := catalog.ParseQuant(haystack)
		if !ok {
			return found, nil
		}
		next, blanked := blankQuant(haystack, string(q))
		if !blanked {
			return nil, fmt.Errorf("tune: could not isolate quantization %s", q)
		}
		if _, dup := seen[q]; !dup {
			seen[q] = struct{}{}
			found = append(found, q)
		}
		haystack = next
	}
}

func blankQuant(s, name string) (string, bool) {
	if name == "" || len(name) > len(s) {
		return s, false
	}
	var b strings.Builder
	b.Grow(len(s))
	blanked := false
	for i := 0; i < len(s); {
		if i+len(name) <= len(s) && s[i:i+len(name)] == name && quantTokenBoundary(s, i, len(name)) {
			b.WriteString(strings.Repeat("#", len(name)))
			i += len(name)
			blanked = true
			continue
		}
		b.WriteByte(s[i])
		i++
	}
	return b.String(), blanked
}

// quantTokenBoundary matches catalog's quant token rule: the match cannot
// start or end inside an identifier, and '_' continues a token.
func quantTokenBoundary(s string, pos, n int) bool {
	if pos > 0 && quantAlphaNum(s[pos-1]) {
		return false
	}
	end := pos + n
	if end > len(s) {
		return false
	}
	if end < len(s) && quantAlphaNum(s[end]) {
		return false
	}
	if end < len(s) && s[end] == '_' && end+1 < len(s) && quantAlphaNum(s[end+1]) {
		return false
	}
	return true
}

func quantAlphaNum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}
