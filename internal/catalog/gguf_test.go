package catalog

import (
	"bytes"
	"encoding/binary"
	"testing"
)

type ggufBuilder struct{ bytes.Buffer }

func (b *ggufBuilder) u32(v uint32) {
	_ = binary.Write(&b.Buffer, binary.LittleEndian, v)
}

func (b *ggufBuilder) u64(v uint64) {
	_ = binary.Write(&b.Buffer, binary.LittleEndian, v)
}

func (b *ggufBuilder) str(s string) {
	b.u64(uint64(len(s)))
	b.WriteString(s)
}

func (b *ggufBuilder) kvString(key, value string) {
	b.str(key)
	b.u32(8)
	b.str(value)
}

func (b *ggufBuilder) kvU32(key string, value uint32) {
	b.str(key)
	b.u32(4)
	b.u32(value)
}

func (b *ggufBuilder) kvStringArray(key string, values []string) {
	b.str(key)
	b.u32(9)
	b.u32(8)
	b.u64(uint64(len(values)))
	for _, v := range values {
		b.str(v)
	}
}

func testGGUF() []byte {
	var b ggufBuilder
	b.WriteString("GGUF")
	b.u32(3)
	b.u64(2)
	b.u64(6)
	b.kvString("general.architecture", "qwen3moe")
	b.kvString("general.name", "Test Model")
	b.kvU32("general.file_type", 15)
	b.kvU32("qwen3moe.context_length", 32768)
	b.kvU32("qwen3moe.embedding_length", 2048)
	b.kvStringArray("tokenizer.ggml.tokens", []string{"a", "bb", "ccc"})
	return b.Bytes()
}

func TestParseGGUFHeader(t *testing.T) {
	h, err := ParseGGUFHeader(testGGUF())
	if err != nil {
		t.Fatal(err)
	}
	if h.Magic != GGUFMagic || h.Version != 3 || h.TensorCount != 2 || h.MetadataCount != 6 {
		t.Fatalf("header: %#v", h)
	}
	if h.Architecture != "qwen3moe" || h.Name != "Test Model" {
		t.Fatalf("metadata: %#v", h)
	}
	if h.FileType != 15 || h.Quant != QuantQ4_K_M {
		t.Fatalf("file type: %#v", h)
	}
	if h.ContextLength != 32768 || h.EmbeddingLength != 2048 {
		t.Fatalf("dimensions: %#v", h)
	}
	if h.Truncated {
		t.Fatal("header reported truncated")
	}
}

func TestParseGGUFHeaderTruncated(t *testing.T) {
	full := testGGUF()
	// Stop inside the token array, after architecture and file_type were read.
	cut := len(full) - 4
	h, err := ParseGGUFHeader(full[:cut])
	if err != nil {
		t.Fatal(err)
	}
	if !h.Truncated {
		t.Fatal("expected truncated header")
	}
	if h.Architecture != "qwen3moe" || h.Quant != QuantQ4_K_M {
		t.Fatalf("partial metadata lost: %#v", h)
	}
}

func TestParseGGUFHeaderBadMagic(t *testing.T) {
	if _, err := ParseGGUFHeader([]byte("NOPE")); err == nil {
		t.Fatal("expected bad magic error")
	}
	if _, err := ParseGGUFHeader([]byte("GG")); err == nil {
		t.Fatal("expected short header error")
	}
}

func TestParseGGUFHeaderRejectsUnsupportedVersion(t *testing.T) {
	var b ggufBuilder
	b.WriteString("GGUF")
	b.u32(1)
	b.u64(0)
	b.u64(0)
	if _, err := ParseGGUFHeader(b.Bytes()); err == nil {
		t.Fatal("expected unsupported version error")
	}
}

func TestParseGGUFHeaderSkipsPrecedingValues(t *testing.T) {
	var b ggufBuilder
	b.WriteString("GGUF")
	b.u32(3)
	b.u64(0)
	b.u64(3)
	b.str("general.alignment")
	b.u32(4) // uint32
	b.u32(32)
	b.str("some.flag")
	b.u32(7) // bool
	b.WriteByte(1)
	b.kvU32("general.file_type", 2)
	h, err := ParseGGUFHeader(b.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if h.FileType != 2 || h.Quant != QuantQ4_0 || h.Quant.MeetsFloor() {
		t.Fatalf("file type 2 must stay below the floor: %#v", h)
	}
	if h.Truncated {
		t.Fatal("header reported truncated")
	}
}

func TestParseGGUFHeaderTinyTruncation(t *testing.T) {
	h, err := ParseGGUFHeader([]byte("GGUF"))
	if err != nil {
		t.Fatal(err)
	}
	if !h.Truncated || h.Magic != GGUFMagic {
		t.Fatalf("header: %#v", h)
	}
}
