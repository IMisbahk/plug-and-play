package solver

import "testing"

func TestKVBytesExact(t *testing.T) {
	// 32 tokens * 1 head * 32 dims = 1024 elements = 32 q8_0 blocks.
	// Each block is 34 bytes. K and V are counted separately.
	if got, want := KVBytes(32, 1, 1, 32), uint64(2*32*34); got != want {
		t.Fatalf("KVBytes exact block = %d, want %d", got, want)
	}
	// 33 elements round up to 2 blocks, per tensor, times K and V.
	if got, want := KVBytes(1, 1, 1, 33), uint64(2*2*34); got != want {
		t.Fatalf("KVBytes partial block = %d, want %d", got, want)
	}
	if KVBytes(0, 1, 1, 32) != 0 || KVBytes(32, 0, 1, 32) != 0 {
		t.Fatal("non-positive dimensions should produce an empty cache")
	}
	base := KVBytes(32*1024, 48, 4, 128)
	if KVBytes(64*1024, 48, 4, 128) != base*2 {
		t.Fatal("64K q8_0 KV cache should be exactly twice 32K")
	}
	if KVBytes(128*1024, 48, 4, 128) != base*4 {
		t.Fatal("128K q8_0 KV cache should be exactly four times 32K")
	}
	if KVBytesForLayers(128*1024, 48, 4, 128) != KVBytes(128*1024, 48, 4, 128) {
		t.Fatal("KVBytesForLayers drifted from KVBytes")
	}
}

func TestKVBytesOverflowFailsClosed(t *testing.T) {
	got := KVBytes(int(^uint(0)>>1), 1024, 1024, 1024)
	if got != ^uint64(0) {
		t.Fatalf("overflow KVBytes = %d, want max uint64", got)
	}
}

func TestNgramBytes(t *testing.T) {
	cfg := NgramConfig{Enabled: true, LookupN: 12, DraftM: 48}
	// entry = 32 + 4*(12+48) = 272
	// 70 * 272 * 10 / 7 = 27200, already 64-byte aligned.
	if got, want := NgramBytes(70, cfg), uint64(27200); got != want {
		t.Fatalf("NgramBytes = %d, want %d", got, want)
	}
	if NgramBytes(70, NgramConfig{}) != 0 {
		t.Fatal("disabled n-gram table should be empty")
	}
	if NgramBytes(4096, cfg) == 0 {
		t.Fatal("enabled n-gram table should consume host memory")
	}
}

func TestOverheadMonotonic(t *testing.T) {
	small := RuntimeOverheadBytes(4096, 1)
	large := RuntimeOverheadBytes(128*1024, 8)
	if large <= small {
		t.Fatalf("runtime overhead did not grow: %d <= %d", large, small)
	}
	if EmbedderOverheadBytes(8192) >= small {
		t.Fatal("embedder overhead should stay under a full chat runtime reserve")
	}
	if CPUOverheadBytes() == 0 || BackendReserveBytes(BackendCUDA) <= BackendReserveBytes(BackendMetal) {
		t.Fatal("backend reserves are inconsistent")
	}
	if BackendReserveBytes(BackendCPU) != 0 {
		t.Fatal("CPU backend has no driver reserve")
	}
}
