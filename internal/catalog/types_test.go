package catalog

import (
	"errors"
	"strings"
	"testing"
)

func TestParseQuant(t *testing.T) {
	tests := []struct {
		in   string
		want Quant
		ok   bool
	}{
		{"model-Q4_K_M-00001-of-00002.gguf", QuantQ4_K_M, true},
		{"Qwen3-30B-A3B-IQ4_XS.gguf", QuantIQ4_XS, true},
		{"foo-Q3_K_L.gguf", QuantQ3_K_L, true},
		{"foo-BF16.gguf", QuantBF16, true},
		{"foo-F16.gguf", QuantF16, true},
		{"foo-Q8_0.gguf", QuantQ8_0, true},
		{"q4_k_m", QuantQ4_K_M, true},
		{"Q4_K_S", QuantQ4_K_S, true},
		{"Q4_0", QuantQ4_0, true},
		{"Q4_0_4_4", QuantQ4_0_4_4, true},
		{"model_Q4_K_M.gguf", QuantQ4_K_M, true},
		{"foo-MXFP4.gguf", QuantMXFP4, true},
		{"foo-TQ1_0.gguf", QuantTQ1_0, true},
		{"Q2_K", QuantQ2_K, true},
		{"Qwen3.5-9B-abliterated", QuantUnknown, false},
		{"model.gguf", QuantUnknown, false},
		{"MYQ4_K_M", QuantUnknown, false},
		{"Q4_K_MX", QuantUnknown, false},
		{"", QuantUnknown, false},
	}
	for _, tt := range tests {
		got, ok := ParseQuant(tt.in)
		if got != tt.want || ok != tt.ok {
			t.Errorf("ParseQuant(%q) = %q, %v; want %q, %v", tt.in, got, ok, tt.want, tt.ok)
		}
	}
}

func TestQuantFloor(t *testing.T) {
	tests := []struct {
		q    Quant
		want bool
	}{
		{QuantIQ4_XS, true},
		{QuantQ4_K_M, true},
		{QuantQ8_0, true},
		{QuantF16, true},
		{QuantIQ4_NL, true},
		{QuantMXFP4, true},
		{QuantNVFP4, true},
		{QuantF8E4M3, true},
		{QuantQ4_K_S, false},
		{QuantQ4_K, false},
		{QuantQ4_0, false},
		{QuantQ4_1, false},
		{QuantQ3_K_L, false},
		{QuantQ2_K, false},
		{QuantTQ1_0, false},
		{QuantTQ2_0, false},
		{QuantQ1_0, false},
		{QuantQ2_0, false},
		{QuantIQ1_S, false},
		{QuantUnknown, false},
	}
	for _, tt := range tests {
		if got := tt.q.MeetsFloor(); got != tt.want {
			t.Errorf("%s.MeetsFloor() = %v; want %v", tt.q, got, tt.want)
		}
	}
}

func TestQuantFromFileType(t *testing.T) {
	tests := map[uint32]Quant{
		0:  QuantF32,
		1:  QuantF16,
		2:  QuantQ4_0,
		3:  QuantQ4_1,
		14: QuantQ4_K_S,
		15: QuantQ4_K_M,
		26: QuantIQ3_S,
		30: QuantIQ4_XS,
		32: QuantBF16,
		36: QuantTQ1_0,
		38: QuantMXFP4,
		40: QuantQ1_0,
		42: QuantF8E4M3,
	}
	for ft, want := range tests {
		got, ok := QuantFromFileType(ft)
		if !ok || got != want {
			t.Errorf("QuantFromFileType(%d) = %q, %v; want %q", ft, got, ok, want)
		}
	}
	if _, ok := QuantFromFileType(9999); ok {
		t.Fatal("unknown file type should not resolve")
	}
}

func validCatalog() Catalog {
	return Catalog{
		SchemaVersion: SchemaVersion,
		Models: []Model{
			{ID: "acme/chat-Q4_K_M", Role: RoleChat, Quantization: QuantQ4_K_M},
			{ID: "acme/embed", Role: RoleEmbedding, Quantization: QuantQ8_0},
		},
	}
}

func TestCatalogValidate(t *testing.T) {
	c := validCatalog()
	if err := c.Validate(); err != nil {
		t.Fatalf("valid catalog: %v", err)
	}
	if m, ok := c.Model("acme/embed"); !ok || m.Role != RoleEmbedding {
		t.Fatalf("Model lookup failed: %#v %v", m, ok)
	}
	if got := c.ByRole(RoleChat); len(got) != 1 || got[0].ID != "acme/chat-Q4_K_M" {
		t.Fatalf("ByRole = %#v", got)
	}
	if m, ok := c.PrimaryEmbedding(); !ok || m.ID != "acme/embed" {
		t.Fatalf("PrimaryEmbedding = %#v %v", m, ok)
	}
}

func TestCatalogValidateRejects(t *testing.T) {
	tests := []struct {
		name string
		cat  Catalog
	}{
		{"schema", Catalog{SchemaVersion: 2, Models: []Model{{ID: "a", Role: RoleChat}}}},
		{"empty", Catalog{SchemaVersion: SchemaVersion}},
		{"empty id", Catalog{SchemaVersion: SchemaVersion, Models: []Model{{Role: RoleChat}}}},
		{"bad role", Catalog{SchemaVersion: SchemaVersion, Models: []Model{{ID: "a", Role: "other"}}}},
		{"duplicate", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat}, {ID: "a", Role: RoleChat},
		}}},
		{"below floor", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Quantization: QuantQ2_K},
		}}},
		{"unknown quant", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Quantization: "Q9_9"},
		}}},
		{"bad file path", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Files: []ModelFile{{Path: "../x.gguf"}}},
		}}},
		{"shard index", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Files: []ModelFile{{Path: "x.gguf", ShardIndex: 3, ShardTotal: 2}}},
		}}},
		{"shard totals", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Files: []ModelFile{
				{Path: "a.gguf", ShardIndex: 1, ShardTotal: 2},
				{Path: "b.gguf", ShardIndex: 1, ShardTotal: 3},
			}},
		}}},
		{"missing shard", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Files: []ModelFile{
				{Path: "a.gguf", ShardIndex: 1, ShardTotal: 2},
			}},
		}}},
		{"duplicate shard", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Files: []ModelFile{
				{Path: "a.gguf", ShardIndex: 1, ShardTotal: 1},
				{Path: "b.gguf", ShardIndex: 1, ShardTotal: 1},
			}},
		}}},
		{"bad sha", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Files: []ModelFile{{Path: "a.gguf", SHA256: "abcd"}}},
		}}},
		{"quant in id", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "acme/model-Q2_K", Role: RoleChat},
		}}},
		{"negative size", Catalog{SchemaVersion: SchemaVersion, Models: []Model{
			{ID: "a", Role: RoleChat, Files: []ModelFile{{Path: "a.gguf", SizeBytes: -1}}},
		}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.cat.Validate(); err == nil {
				t.Fatal("expected validation error")
			}
		})
	}
}

func TestCompleteShardsValidate(t *testing.T) {
	c := Catalog{SchemaVersion: SchemaVersion, Models: []Model{{
		ID:   "acme/chat",
		Role: RoleChat,
		Files: []ModelFile{
			{Path: "a-00001-of-00002.gguf", ShardIndex: 1, ShardTotal: 2, SHA256: strings.Repeat("ab", 32)},
			{Path: "a-00002-of-00002.gguf", ShardIndex: 2, ShardTotal: 2},
		},
	}}}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestEmbeddingMayUseLowerQuant(t *testing.T) {
	c := Catalog{SchemaVersion: SchemaVersion, Models: []Model{
		{ID: "embed", Role: RoleEmbedding, Quantization: QuantQ4_0},
	}}
	if err := c.Validate(); err != nil {
		t.Fatalf("embedding should not be floor-limited: %v", err)
	}
}

func TestValidateRelPath(t *testing.T) {
	good := []string{"a.gguf", "dir/a.gguf", "dir with space/a.gguf"}
	for _, p := range good {
		if err := validateRelPath(p); err != nil {
			t.Errorf("validateRelPath(%q): %v", p, err)
		}
	}
	bad := []string{"", "/a", `\a`, "a/../b", "a//b", "a\x00b", "a\rb"}
	for _, p := range bad {
		if err := validateRelPath(p); err == nil {
			t.Errorf("validateRelPath(%q) unexpectedly succeeded", p)
		}
	}
}

func TestParseErrorIsWrapped(t *testing.T) {
	_, err := Parse([]byte("{"))
	if err == nil {
		t.Fatal("expected error")
	}
	if errors.Is(err, ErrNoGGUF) {
		t.Fatal("unexpected sentinel")
	}
}
