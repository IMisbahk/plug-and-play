package download

import (
	"errors"
	"fmt"
	"net/url"
	"path"
	"path/filepath"
	"sort"
	"strings"
)

// QuantFloor is the minimum quantization token this downloader will fetch.
const QuantFloor = "IQ4_XS"

// ErrQuantBelowFloor means a known quantization token is below IQ4_XS.
var ErrQuantBelowFloor = errors.New("download: quantization below IQ4_XS floor")

// ErrUnknownQuant means Source.Quant was set and is not a known token.
var ErrUnknownQuant = errors.New("download: unknown quantization")

// quantFloorRank is the rank of IQ4_XS. Ranks match the catalog contract.
// This package does not import catalog; both are written in the same wave.
const quantFloorRank = 400

// quantRanks mirrors the catalog quality order. IQ4_XS is the floor.
// Q4_K and Q4_K_S sit below it; Q4_K_M and Q8_0 sit above it.
var quantRanks = map[string]int{
	"IQ1_S":    80,
	"IQ1_M":    82,
	"IQ2_XXS":  90,
	"IQ2_XS":   92,
	"IQ2_S":    95,
	"IQ2_M":    97,
	"Q2_K":     100,
	"Q2_K_S":   101,
	"IQ3_XS":   107,
	"IQ3_XXS":  108,
	"Q3_K_S":   110,
	"Q3_K_M":   112,
	"IQ3_S":    113,
	"IQ3_M":    113,
	"Q3_K_L":   114,
	"Q4_0":     380,
	"Q4_0_4_4": 381,
	"Q4_0_4_8": 382,
	"Q4_0_8_8": 382,
	"Q4_1":     385,
	"Q4_K_S":   390,
	"Q4_K":     395,
	"IQ4_XS":   400,
	"IQ4_NL":   410,
	"Q4_K_M":   440,
	"Q5_0":     460,
	"Q5_1":     465,
	"Q5_K_S":   480,
	"Q5_K_M":   500,
	"Q6_K":     550,
	"Q8_0":     700,
	"F16":      800,
	"BF16":     800,
	"F32":      900,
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

// enforceQuantFloor rejects an explicit token, destination file name, or URL
// file name that contains a known quant below IQ4_XS. Names with no known
// token are allowed so index-only shard files can pass when Quant is set by
// the caller. The repository id is not scanned: a high quant file may live in
// a repo whose name mentions an older quant.
func enforceQuantFloor(quant, filePath, rawURL string) error {
	base := filepath.Base(filePath)
	if base == "." || base == string(filepath.Separator) {
		base = filePath
	}
	if q := strings.TrimSpace(quant); q != "" {
		hits := quantTokens(q)
		if len(hits) == 0 {
			return fmt.Errorf("download: %s: %w", base, ErrUnknownQuant)
		}
		if name, ok := firstBelow(hits); ok {
			return belowFloorError(base, name)
		}
	}
	for _, text := range []string{filepath.Base(filePath), urlFileName(rawURL)} {
		if name, ok := firstBelow(quantTokens(text)); ok {
			return belowFloorError(base, name)
		}
	}
	return nil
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

// quantBoundary treats '_' as part of the token. Q4_K therefore does not match
// inside Q4_K_M, and Q4_K_MX stays an unknown name rather than a Q4_K file.
func quantBoundary(s string, pos, n int) bool {
	if pos > 0 && isQuantIdent(s[pos-1]) {
		return false
	}
	end := pos + n
	if end < len(s) && isQuantIdent(s[end]) {
		return false
	}
	return true
}

func isQuantIdent(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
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
