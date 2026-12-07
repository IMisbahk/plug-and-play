package tune

import (
	"strings"
	"testing"
)

func TestCheckQuant(t *testing.T) {
	tests := []struct {
		name     string
		explicit string
		path     string
		wantErr  string
	}{
		{name: "path iq4 xs", path: "/models/Qwen-IQ4_XS.gguf"},
		{name: "path case alias", path: "/models/Qwen-iq4_xs.gguf"},
		{name: "path hyphen alias", path: "/models/qwen-iq4-xs.gguf"},
		{name: "explicit hyphen alias", explicit: "iq4-xs"},
		{name: "explicit q4 k m alias", explicit: "q4-k-m"},
		{name: "q4 k m above floor", explicit: "Q4_K_M"},
		{name: "q4 k m path", path: "/models/qwen-Q4_K_M.gguf"},
		{name: "iq4 nl above floor", explicit: "IQ4_NL"},
		{name: "iq4 nl path alias", path: "/models/qwen-iq4-nl.gguf"},
		{name: "explicit verifies plain path", explicit: "Q8_0", path: "/models/plain.gguf"},
		{name: "explicit agrees with path", explicit: "Q4_K_M", path: "/models/qwen-q4-k-m.gguf"},
		{name: "bf16", explicit: "BF16"},
		{name: "f16 path", path: "/models/embed-F16.gguf"},
		{name: "mxfp4", explicit: "MXFP4"},
		{name: "nvfp4 path", path: "model-NVFP4.gguf"},
		{name: "f8 e4m3", explicit: "F8_E4M3"},
		{name: "same quant twice", path: "/models/Q8_0/shard-Q8_0.gguf"},
		{name: "mismatch", explicit: "IQ4_XS", path: "/models/Qwen-Q8_0.gguf", wantErr: "does not match"},
		{name: "conflict", path: "/models/Qwen-Q8_0-Q4_K_M.gguf", wantErr: "conflicting"},
		{name: "conflict names", path: "/models/Qwen-Q4_K_M-Q8_0.gguf", wantErr: "Q4_K_M, Q8_0"},
		{name: "conflict aliases", path: "/models/Qwen-IQ4-XS-Q4-K-S.gguf", wantErr: "conflicting"},
		{name: "conflict with explicit", explicit: "IQ4_XS", path: "/models/Q8_0-Q4_K_M.gguf", wantErr: "conflicting"},
		{name: "below q4 k", explicit: "Q4_K", wantErr: "IQ4_XS"},
		{name: "below q4 k path", path: "/models/Qwen-Q4_K.gguf", wantErr: "IQ4_XS"},
		{name: "below q4 k s", explicit: "Q4_K_S", wantErr: "below"},
		{name: "below q4 0", path: "/models/Qwen-Q4_0.gguf", wantErr: "IQ4_XS"},
		{name: "below q4 1", explicit: "Q4_1", wantErr: "below"},
		{name: "below q4 0 4 4", path: "model-Q4_0_4_4.gguf", wantErr: "quantization Q4_0_4_4 is below"},
		{name: "below q2 k", path: "/models/Qwen-Q2_K.gguf", wantErr: "IQ4_XS"},
		{name: "unknown explicit", explicit: "nope", wantErr: "unknown"},
		{name: "unknown glued explicit", explicit: "MYQ4_K_M", wantErr: "unknown"},
		{name: "unknown suffix explicit", explicit: "Q4_K_MX", wantErr: "unknown"},
		{name: "unverified empty", wantErr: "unverified"},
		{name: "unverified plain path", path: "/models/plain.gguf", wantErr: "unverified"},
		{name: "unverified glued path", path: "/models/MYQ4_K_M.gguf", wantErr: "unverified"},
		{name: "unverified suffix path", path: "/models/Q4_K_MX.gguf", wantErr: "unverified"},
		{name: "unverified id only filename", path: "/models/Qwen3.5-9B-abliterated.gguf", wantErr: "unverified"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckQuant(tt.explicit, tt.path)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("err = %v; want substring %q", err, tt.wantErr)
			}
		})
	}
}

func TestCandidatesRejectsUnverifiedQuant(t *testing.T) {
	_, err := Candidates(Config{Model: Model{Path: "/models/plain.gguf", MoE: true, MTP: true}})
	if err == nil || !strings.Contains(err.Error(), "unverified") {
		t.Fatalf("err = %v", err)
	}
	_, err = Candidates(Config{Model: Model{Path: "/models/qwen-Q4_0.gguf", MoE: true}})
	if err == nil || !strings.Contains(err.Error(), "IQ4_XS") {
		t.Fatalf("err = %v", err)
	}
}
