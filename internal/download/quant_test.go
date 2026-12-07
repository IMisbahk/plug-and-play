package download

import (
	"errors"
	"testing"

	"github.com/IMisbahk/plug-and-play/internal/catalog"
)

func TestEnforceQuantFloor(t *testing.T) {
	const repo = "https://huggingface.co/org/Qwen-Q2_K-GGUF/resolve/main/"
	tests := []struct {
		name    string
		quant   string
		role    string
		path    string
		rawURL  string
		wantErr error
	}{
		{name: "iq4 xs file", path: "model-IQ4_XS.gguf", rawURL: repo + "model-IQ4_XS.gguf"},
		{name: "q4 k m is above floor", path: "weights-Q4_K_M.gguf", rawURL: repo + "weights-Q4_K_M.gguf"},
		{name: "underscore name", path: "model_Q4_K_M.gguf", rawURL: repo + "model_Q4_K_M.gguf"},
		{name: "q8 embed", quant: "q8_0", path: "embed.gguf", rawURL: repo + "embed.gguf"},
		{name: "iq4 nl", quant: "IQ4_NL", path: "model.gguf", rawURL: repo + "model.gguf"},
		{name: "f16", path: "model-F16.gguf", rawURL: repo + "model-F16.gguf"},
		{name: "nvfp4", path: "model-NVFP4.gguf", rawURL: repo + "model-NVFP4.gguf"},
		{name: "mxfp4", path: "model-MXFP4.gguf", rawURL: repo + "model-MXFP4.gguf"},
		{name: "f8 e4m3", path: "model-F8_E4M3.gguf", rawURL: repo + "model-F8_E4M3.gguf"},
		{name: "shard quant supplied by caller", quant: "IQ4_XS", path: "model-00001-of-00003.gguf", rawURL: repo + "model-00001-of-00003.gguf"},
		{name: "repo name is not scanned", path: "model-Q8_0.gguf", rawURL: repo + "model-Q8_0.gguf"},
		{name: "explicit embedding below floor", quant: "Q4_0", role: RoleEmbedding, path: "embed.gguf", rawURL: repo + "embed.gguf"},
		{name: "embedding role is case insensitive", quant: "q4_0", role: "Embedding", path: "embed.gguf", rawURL: repo + "embed.gguf"},
		{name: "embedding filename below floor", role: RoleEmbedding, path: "embed-Q4_0.gguf", rawURL: repo + "embed-Q4_0.gguf"},
		{name: "shard without quant fails closed", path: "model-00001-of-00003.gguf", rawURL: repo + "model-00001-of-00003.gguf", wantErr: ErrUnknownQuant},
		{name: "unknown suffix fails closed", path: "Q4_K_MX.gguf", rawURL: repo + "Q4_K_MX.gguf", wantErr: ErrUnknownQuant},
		{name: "plain name fails closed", path: "model.gguf", rawURL: repo + "model.gguf", wantErr: ErrUnknownQuant},
		{name: "embedding still needs a known quant", role: RoleEmbedding, path: "embed.gguf", rawURL: repo + "embed.gguf", wantErr: ErrUnknownQuant},
		{name: "filename embedding is not implied", path: "embed-Q4_0.gguf", rawURL: repo + "embed-Q4_0.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q2 file", path: "model-Q2_K.gguf", rawURL: repo + "model-Q2_K.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q1 file", path: "model-Q1_0.gguf", rawURL: repo + "model-Q1_0.gguf", wantErr: ErrQuantBelowFloor},
		{name: "tq1 file", path: "model-TQ1_0.gguf", rawURL: repo + "model-TQ1_0.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q4 k s", path: "model-Q4_K_S.gguf", rawURL: repo + "model-Q4_K_S.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q4 k", quant: "Q4_K", path: "model.gguf", rawURL: repo + "model.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q4 0", path: "model-Q4_0.gguf", rawURL: repo + "model-Q4_0.gguf", wantErr: ErrQuantBelowFloor},
		{name: "q3", path: "weights.gguf", rawURL: repo + "model-Q3_K_M.gguf", wantErr: ErrQuantBelowFloor},
		{name: "mixed name", path: "model-Q8_0-Q2_K.gguf", rawURL: repo + "model-Q8_0-Q2_K.gguf", wantErr: ErrQuantBelowFloor},
		{name: "explicit above file below", quant: "Q8_0", path: "model-Q2_K.gguf", rawURL: repo + "model-Q2_K.gguf", wantErr: ErrQuantBelowFloor},
		{name: "unknown explicit", quant: "nope", path: "model.gguf", rawURL: repo + "model.gguf", wantErr: ErrUnknownQuant},
		{name: "glued token is unknown", quant: "MYQ4_K_M", path: "model.gguf", rawURL: repo + "model.gguf", wantErr: ErrUnknownQuant},
		{name: "embedding unknown explicit", quant: "nope", role: RoleEmbedding, path: "embed.gguf", rawURL: repo + "embed.gguf", wantErr: ErrUnknownQuant},
		{name: "invalid role", role: "draft", path: "model-Q8_0.gguf", rawURL: repo + "model-Q8_0.gguf", wantErr: ErrInvalidRole},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := enforceQuantFloor(tt.quant, tt.path, tt.rawURL, tt.role)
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
	if QuantFloor != string(catalog.QuantIQ4XS) {
		t.Fatalf("floor = %s, catalog = %s", QuantFloor, catalog.QuantIQ4XS)
	}
	if RoleChat != "chat" || RoleEmbedding != "embedding" {
		t.Fatalf("roles = %s %s", RoleChat, RoleEmbedding)
	}
}

func TestQuantRanksMatchCatalog(t *testing.T) {
	if quantRanks["IQ3_M"] != 115 {
		t.Fatalf("IQ3_M rank = %d, want catalog 115", quantRanks["IQ3_M"])
	}
	floor, ok := catalog.QuantIQ4XS.Rank()
	if !ok || floor != quantFloorRank || quantFloorRank != 400 {
		t.Fatalf("floor rank = %d catalog %d ok %v", quantFloorRank, floor, ok)
	}
	required := []string{"Q1_0", "Q2_0", "TQ1_0", "TQ2_0", "NVFP4", "MXFP4", "F8_E4M3", "IQ4_XS", "Q4_K", "Q4_K_M"}
	for _, name := range required {
		rank, ok := quantRanks[name]
		if !ok {
			t.Fatalf("missing catalog quant %s", name)
		}
		got, known := catalog.Quant(name).Rank()
		if !known || got != rank {
			t.Fatalf("%s rank = %d, catalog %d known %v", name, rank, got, known)
		}
		if (rank >= quantFloorRank) != catalog.Quant(name).MeetsFloor() {
			t.Fatalf("%s floor disagrees with catalog", name)
		}
	}
	for name, rank := range quantRanks {
		got, known := catalog.Quant(name).Rank()
		if !known || got != rank {
			t.Fatalf("%s rank = %d, catalog %d known %v", name, rank, got, known)
		}
	}
}
