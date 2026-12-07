package tune

import (
	"fmt"
	"sort"
	"strings"
)

const quantFloorRank = 12

type quantInfo struct {
	name string
	rank int
}

// quantTable is the solver's qualitative order. Ranks below IQ4_XS are refused.
var quantTable = []quantInfo{
	{"Q2_K", 1},
	{"Q3_K_S", 2},
	{"Q3_K_M", 3},
	{"IQ3_XS", 4},
	{"Q3_K_L", 5},
	{"IQ3_M", 6},
	{"Q4_0", 7},
	{"Q4_1", 8},
	{"IQ4_NL", 9},
	{"Q4_K_S", 10},
	{"Q4_K_M", 11},
	{"IQ4_XS", 12},
	{"Q5_0", 13},
	{"Q5_1", 14},
	{"Q5_K_S", 15},
	{"Q5_K_M", 16},
	{"Q6_K", 17},
	{"Q8_0", 18},
	{"F16", 19},
	{"BF16", 20},
	{"F32", 21},
}

func normalizeQuant(s string) string {
	return strings.ToUpper(strings.ReplaceAll(strings.TrimSpace(s), "-", "_"))
}

func lookupQuant(name string) (quantInfo, bool) {
	for _, q := range quantTable {
		if q.name == name {
			return q, true
		}
	}
	return quantInfo{}, false
}

// CheckQuant enforces the IQ4_XS floor. An explicit quant and a quant token in
// the model path must agree. Paths with no quant token are allowed.
func CheckQuant(explicit, modelPath string) error {
	explicit = normalizeQuant(explicit)
	var declared quantInfo
	if explicit != "" {
		q, ok := lookupQuant(explicit)
		if !ok {
			return fmt.Errorf("tune: unknown quantization %s", explicit)
		}
		declared = q
	}
	found, err := detectQuants(modelPath)
	if err != nil {
		return err
	}
	switch {
	case declared.name != "" && len(found) == 1 && found[0].name != declared.name:
		return fmt.Errorf("tune: quantization %s does not match %s in the model path", declared.name, found[0].name)
	case declared.name != "" && len(found) > 1:
		return fmt.Errorf("tune: model path contains conflicting quantizations")
	case declared.name == "" && len(found) == 1:
		declared = found[0]
	case declared.name == "" && len(found) > 1:
		return fmt.Errorf("tune: model path contains conflicting quantizations")
	}
	if declared.name != "" && declared.rank < quantFloorRank {
		return fmt.Errorf("tune: quantization %s is below the IQ4_XS floor", declared.name)
	}
	return nil
}

func detectQuants(modelPath string) ([]quantInfo, error) {
	if strings.TrimSpace(modelPath) == "" {
		return nil, nil
	}
	haystack := normalizeQuant(modelPath)
	table := append([]quantInfo(nil), quantTable...)
	sort.Slice(table, func(i, j int) bool {
		return len(table[i].name) > len(table[j].name)
	})
	var found []quantInfo
	for _, q := range table {
		if strings.Contains(haystack, q.name) {
			found = append(found, q)
			haystack = strings.ReplaceAll(haystack, q.name, "#")
		}
	}
	return found, nil
}
