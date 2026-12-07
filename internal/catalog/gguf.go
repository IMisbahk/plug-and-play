package catalog

import (
	"fmt"
	"strings"
)

// GGUFMagic is the four-byte GGUF file signature.
const GGUFMagic = "GGUF"

// GGUFProbeBytes is the fixed Range window used for header inspection.
const GGUFProbeBytes = 64 << 10

// GGUFHeader contains the safe subset of metadata pnp needs before download.
type GGUFHeader struct {
	Magic           string
	Version         uint32
	TensorCount     uint64
	MetadataCount   uint64
	Architecture    string
	Name            string
	FileType        uint32
	Quant           Quant
	ContextLength   uint64
	EmbeddingLength uint64
	BlockCount      uint64
	Truncated       bool
	TotalSize       int64
}

// ggufFileTypeQuant maps llama.cpp LLAMA_FTYPE_* values stored in
// general.file_type. Removed legacy ids stay mapped to a below-floor quant
// so a mislabeled filename cannot promote them over the IQ4_XS floor.
var ggufFileTypeQuant = map[uint32]Quant{
	0:  QuantF32,
	1:  QuantF16,
	2:  QuantQ4_0,
	3:  QuantQ4_1,
	4:  QuantQ4_1, // removed MOSTLY_Q4_1_SOME_F16
	5:  QuantQ4_0, // removed MOSTLY_Q4_2
	6:  QuantQ4_0, // removed MOSTLY_Q4_3
	7:  QuantQ8_0,
	8:  QuantQ5_0,
	9:  QuantQ5_1,
	10: QuantQ2_K,
	11: QuantQ3_K_S,
	12: QuantQ3_K_M,
	13: QuantQ3_K_L,
	14: QuantQ4_K_S,
	15: QuantQ4_K_M,
	16: QuantQ5_K_S,
	17: QuantQ5_K_M,
	18: QuantQ6_K,
	19: QuantIQ2_XXS,
	20: QuantIQ2_XS,
	21: QuantQ2_K_S,
	22: QuantIQ3_XS,
	23: QuantIQ3_XXS,
	24: QuantIQ1_S,
	25: QuantIQ4_NL,
	26: QuantIQ3_S,
	27: QuantIQ3_M,
	28: QuantIQ2_S,
	29: QuantIQ2_M,
	30: QuantIQ4_XS,
	31: QuantIQ1_M,
	32: QuantBF16,
	33: QuantQ4_0_4_4, // removed; runtime-repacked Q4_0
	34: QuantQ4_0_4_8,
	35: QuantQ4_0_8_8,
	36: QuantTQ1_0,
	37: QuantTQ2_0,
	38: QuantMXFP4,
	39: QuantNVFP4,
	40: QuantQ1_0,
	41: QuantQ2_0,
	42: QuantF8E4M3,
}

// QuantFromFileType resolves a GGUF general.file_type value.
func QuantFromFileType(t uint32) (Quant, bool) {
	q, ok := ggufFileTypeQuant[t]
	return q, ok
}

// ParseGGUFHeader parses the beginning of a GGUF file. Truncated is reported
// when the available bytes end inside the metadata block; already-decoded
// fields are still returned so callers can make a best-effort decision.
func ParseGGUFHeader(b []byte) (GGUFHeader, error) {
	var h GGUFHeader
	if len(b) < 4 {
		return h, fmt.Errorf("catalog: gguf: header too short")
	}
	if string(b[:4]) != GGUFMagic {
		return h, fmt.Errorf("catalog: gguf: invalid magic")
	}
	h.Magic = GGUFMagic
	r := &ggufReader{b: b, off: 4}
	version, ok := r.u32()
	if !ok {
		h.Truncated = true
		return h, nil
	}
	h.Version = version
	if version < 2 || version > 3 {
		return h, fmt.Errorf("catalog: gguf: unsupported version %d", version)
	}
	tensors, ok := r.u64()
	if !ok {
		h.Truncated = true
		return h, nil
	}
	h.TensorCount = tensors
	kvs, ok := r.u64()
	if !ok {
		h.Truncated = true
		return h, nil
	}
	h.MetadataCount = kvs

	for i := uint64(0); i < kvs; i++ {
		key, ok := r.str()
		if !ok {
			break
		}
		typ, ok := r.u32()
		if !ok {
			break
		}
		ok, err := r.capture(key, typ, &h)
		if err != nil {
			return h, fmt.Errorf("catalog: gguf: metadata %q: %w", key, err)
		}
		if !ok {
			break
		}
	}
	h.Truncated = r.truncated
	return h, nil
}

type ggufReader struct {
	b         []byte
	off       int
	truncated bool
}

func (r *ggufReader) remaining() int { return len(r.b) - r.off }

func (r *ggufReader) skip(n int) bool {
	if n < 0 || n > r.remaining() {
		r.truncated = true
		r.off = len(r.b)
		return false
	}
	r.off += n
	return true
}

func (r *ggufReader) u32() (uint32, bool) {
	if r.remaining() < 4 {
		r.truncated = true
		r.off = len(r.b)
		return 0, false
	}
	b := r.b[r.off : r.off+4]
	r.off += 4
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24, true
}

func (r *ggufReader) u64() (uint64, bool) {
	lo, ok := r.u32()
	if !ok {
		return 0, false
	}
	hi, ok := r.u32()
	if !ok {
		return 0, false
	}
	return uint64(lo) | uint64(hi)<<32, true
}

func (r *ggufReader) str() (string, bool) {
	n, ok := r.u64()
	if !ok {
		return "", false
	}
	if n > uint64(r.remaining()) {
		r.truncated = true
		r.off = len(r.b)
		return "", false
	}
	s := string(r.b[r.off : r.off+int(n)])
	r.off += int(n)
	return s, true
}

func (r *ggufReader) capture(key string, typ uint32, h *GGUFHeader) (bool, error) {
	switch typ {
	case 8: // string
		s, ok := r.str()
		if ok {
			switch key {
			case "general.architecture":
				h.Architecture = s
			case "general.name":
				h.Name = s
			}
		}
		return ok, nil
	case 4: // uint32
		v, ok := r.u32()
		if ok {
			h.captureUint(key, uint64(v))
		}
		return ok, nil
	case 5: // int32
		v, ok := r.u32()
		if ok {
			if int32(v) >= 0 {
				h.captureUint(key, uint64(int32(v)))
			}
		}
		return ok, nil
	case 10, 11: // uint64 / int64
		v, ok := r.u64()
		if ok && (typ == 10 || int64(v) >= 0) {
			h.captureUint(key, v)
		}
		return ok, nil
	default:
		return r.skipValue(typ, 0)
	}
}

func (h *GGUFHeader) captureUint(key string, v uint64) {
	if key == "general.file_type" {
		h.FileType = uint32(v)
		if q, ok := QuantFromFileType(uint32(v)); ok {
			h.Quant = q
		}
	}
	switch {
	case strings.HasSuffix(key, ".context_length"):
		h.ContextLength = v
	case strings.HasSuffix(key, ".embedding_length"):
		h.EmbeddingLength = v
	case strings.HasSuffix(key, ".block_count"):
		h.BlockCount = v
	}
}

func fixedGGUFSize(typ uint32) (int, bool) {
	switch typ {
	case 0, 1, 7:
		return 1, true
	case 2, 3:
		return 2, true
	case 4, 5, 6:
		return 4, true
	case 10, 11, 12:
		return 8, true
	default:
		return 0, false
	}
}

const maxGGUFArrayDepth = 8

func (r *ggufReader) skipValue(typ uint32, depth int) (bool, error) {
	if depth > maxGGUFArrayDepth {
		return false, fmt.Errorf("array nesting too deep")
	}
	if size, ok := fixedGGUFSize(typ); ok {
		return r.skip(size), nil
	}
	switch typ {
	case 8: // string
		_, ok := r.str()
		return ok, nil
	case 9: // array
		elem, ok := r.u32()
		if !ok {
			return false, nil
		}
		count, ok := r.u64()
		if !ok {
			return false, nil
		}
		if count > 1<<31 {
			return false, fmt.Errorf("array count too large")
		}
		if size, fixed := fixedGGUFSize(elem); fixed {
			if size <= 0 || count > uint64(r.remaining())/uint64(size) {
				r.truncated = true
				r.off = len(r.b)
				return false, nil
			}
			return r.skip(int(count * uint64(size))), nil
		}
		if elem != 8 && elem != 9 {
			return false, fmt.Errorf("unsupported array element type %d", elem)
		}
		for i := uint64(0); i < count; i++ {
			ok, err := r.skipValue(elem, depth+1)
			if err != nil || !ok {
				return ok, err
			}
		}
		return true, nil
	default:
		return false, fmt.Errorf("unknown value type %d", typ)
	}
}
