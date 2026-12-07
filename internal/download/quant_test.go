package download

import (
	"errors"
	"testing"
)

func TestEnforceQuantFloor(t *testing.T) {
	const repo = "https://huggingface.co/org/Qwen-Q2_K-GGUF/resolve/main/"
	tests := []struct {
		name    string
		quant   string
		path    string
		rawURL  string
		wantErr error
	}{
		{name: "iq4 xs file", path: "model-IQ4_XS.gguf", rawURL: repo + "model-IQ4_XS.gguf"},
		{name: "q4 k m is above floor", path: "weights-Q4_K_M.gguf", rawURL: repo + "weights-Q4_K_M.gguf"},
		{name: "q8 embed", quant: "q8_0", path: "embed.gguf", rawURL: repo + "embed.gguf"},
		{name: "iq4 nl", quant: "IQ4_NL", path: "model.gguf", rawURL: repo + "model.gguf"},
		{name: "f16", path: "model-F16.gguf", rawURL: repo + "model-F16.gguf"},
		{name: "no token", path: "model-00001-of-00003.gguf", rawURL: repo + "model-00001-of-00003.gguf"},
		{name: "unknown explicit suffix", path: "Q4_K_MX.gguf", rawURL: repo + "Q4_K_MX.gguf"},
		{name: "repo name is not scanned", path: "model-Q8_0.gguf", rawURL: repo + "model-Q8_0.gguf"},
		{name: "q2 file", path: "model-Q2_K.gguf", rawURL: repo + "model-Q2_K.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q4 k s", path: "model-Q4_K_S.gguf", rawURL: repo + "model-Q4_K_S.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q4 k", quant: "Q4_K", path: "model.gguf", rawURL: repo + "model.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q4 0", path: "model-Q4_0.gguf", rawURL: repo + "model-Q4_0.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q3", path: "weights.gguf", rawURL: repo + "model-Q3_K_M.gguf", wantErr: ErrQuantBelowFloor},
		{name: "mixed name", path: "model-Q8_0-Q2_K.gguf", rawURL: repo + "model-Q8_0-Q2_K.gguf", wantErr: ErrQuantBelowFloor},
		{name: "unknown explicit", quant: "nope", path: "model.gguf", rawURL: repo + "model.gguf", wantErr: ErrUnknownQuant},
		{name: "glued token is unknown", quant: "MYQ4_K_M", path: "model.gguf", rawURL: repo + "model.gguf", wantErr: ErrUnknownQuant},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := enforceQuantFloor(tt.quant, tt.path, tt.rawURL)
			if tt.wantErr == nil {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("error = %v, want %v", err, tt.wantErr)
			}
		})
	}
	if QuantFloor != "IQ4_XS" {
		t.Fatalf("floor = %s", QuantFloor)
	}
}
