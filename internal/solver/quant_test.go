package solver

import (
	"os"
	"regexp"
	"testing"

	"github.com/IMisbahk/plug-and-play/internal/catalog"
)

func TestFloorMatchesCatalog(t *testing.T) {
	disputedAbove := []Quant{QuantIQ4XS, QuantIQ4NL, QuantQ4KM, Quant(catalog.QuantMXFP4), Quant(catalog.QuantNVFP4)}
	for _, q := range disputedAbove {
		if !q.AtLeastFloor() || !catalog.Quant(q).MeetsFloor() {
			t.Errorf("%s should meet the IQ4_XS floor in both solver and catalog", q)
		}
	}
	below := []Quant{QuantQ4KS, QuantQ4K, QuantQ4_0, QuantQ4_1, QuantQ3KM, QuantIQ3XS, QuantQ2K}
	for _, q := range below {
		if q.AtLeastFloor() || catalog.Quant(q).MeetsFloor() {
			t.Errorf("%s should stay below the IQ4_XS floor in both solver and catalog", q)
		}
	}

	for _, q := range catalogQuantList() {
		cq := catalog.Quant(q)
		if q.AtLeastFloor() != cq.MeetsFloor() {
			t.Errorf("%s AtLeastFloor=%v catalog MeetsFloor=%v", q, q.AtLeastFloor(), cq.MeetsFloor())
		}
		rank, ok := q.QualityRank()
		crank, cok := cq.Rank()
		if rank != crank || ok != cok {
			t.Errorf("%s rank = %d, %v; catalog = %d, %v", q, rank, ok, crank, cok)
		}
		if _, bpwOK := q.BPW(); !bpwOK {
			t.Errorf("%s is missing a bits-per-weight estimate", q)
		}
	}

	nl, _ := QuantIQ4NL.QualityRank()
	km, _ := QuantQ4KM.QualityRank()
	floor, _ := QuantIQ4XS.QualityRank()
	ks, _ := QuantQ4KS.QualityRank()
	if nl <= floor || km <= floor || ks >= floor {
		t.Fatalf("rank order NL=%d Q4_K_M=%d floor=%d Q4_K_S=%d", nl, km, floor, ks)
	}
}

func TestCatalogQuantConstantsCovered(t *testing.T) {
	src, err := os.ReadFile("../catalog/types.go")
	if err != nil {
		t.Fatalf("read catalog quant source: %v", err)
	}
	re := regexp.MustCompile(`Quant[A-Za-z0-9_]+\s+Quant\s*=\s*"([^"]+)"`)
	seen := map[string]bool{}
	for _, q := range catalogQuantList() {
		seen[string(q)] = true
	}
	matches := re.FindAllSubmatch(src, -1)
	if len(matches) < 40 {
		t.Fatalf("catalog quant scan found %d names", len(matches))
	}
	for _, match := range matches {
		name := string(match[1])
		cq, ok := catalog.ParseQuant(name)
		if !ok || string(cq) != name {
			t.Fatalf("catalog quant %q did not round-trip through ParseQuant", name)
		}
		q := Quant(name)
		if q.AtLeastFloor() != cq.MeetsFloor() {
			t.Errorf("%s floor disagrees with catalog.MeetsFloor", name)
		}
		if !seen[name] {
			t.Errorf("catalog quant %s is missing from the solver enumeration", name)
		}
		if _, ok := q.BPW(); !ok {
			t.Errorf("catalog quant %s has no solver bits-per-weight", name)
		}
	}
}

func TestDetectQuantUsesCatalogBoundaries(t *testing.T) {
	tests := []struct {
		name  string
		want  Quant
		floor bool
	}{
		{"Qwen3-30B-A3B-IQ4_XS.gguf", QuantIQ4XS, true},
		{"model-IQ4-NL.gguf", QuantIQ4NL, true},
		{"model-Q4_K_M-00001-of-00002.gguf", QuantQ4KM, true},
		{"foo-BF16.gguf", QuantBF16, true},
		{"foo-F16.gguf", QuantF16, true},
		{"foo-Q4_K_S.gguf", QuantQ4KS, false},
		{"foo-Q4_0.gguf", QuantQ4_0, false},
		{"foo-Q4_K.gguf", QuantQ4K, false},
		{"Q4_K_MX", "", false},
		{"MYQ4_K_M", "", false},
	}
	for _, tt := range tests {
		got, ok := DetectQuant(tt.name)
		if tt.want == "" {
			if ok {
				t.Errorf("DetectQuant(%q) = %s, want no match", tt.name, got)
			}
			continue
		}
		if !ok || got != tt.want {
			t.Errorf("DetectQuant(%q) = %s, %v; want %s", tt.name, got, ok, tt.want)
		}
		if got.AtLeastFloor() != tt.floor {
			t.Errorf("DetectQuant(%q) floor = %v, want %v", tt.name, got.AtLeastFloor(), tt.floor)
		}
	}
	exact, ok := ParseQuant("iq4-nl")
	if !ok || exact != QuantIQ4NL || !exact.AtLeastFloor() {
		t.Fatalf("ParseQuant(iq4-nl) = %s, %v", exact, ok)
	}
	if _, ok := ParseQuant("model-IQ4_NL.gguf"); ok {
		t.Fatal("ParseQuant is exact and should reject a filename")
	}
}

func TestAcceptedQuantsFollowCatalogFloor(t *testing.T) {
	got := AcceptedQuants()
	if len(got) == 0 || got[0] != QuantF32 {
		t.Fatalf("AcceptedQuants starts with %v", got)
	}
	prev := 1 << 30
	seen := map[Quant]bool{}
	for _, q := range got {
		if !q.AtLeastFloor() {
			t.Errorf("accepted quant %s is below the floor", q)
		}
		rank, _ := q.QualityRank()
		if rank > prev {
			t.Errorf("accepted quant %s is out of rank order", q)
		}
		prev = rank
		seen[q] = true
	}
	for _, q := range []Quant{QuantIQ4XS, QuantIQ4NL, QuantQ4KM, QuantQ8_0} {
		if !seen[q] {
			t.Errorf("accepted list missing %s", q)
		}
	}
	for _, q := range []Quant{QuantQ4KS, QuantQ4K, QuantQ4_0, QuantQ4_1, QuantQ3KL} {
		if seen[q] {
			t.Errorf("accepted list includes below-floor %s", q)
		}
	}
}
