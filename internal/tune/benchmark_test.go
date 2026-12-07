package tune

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/IMisbahk/plug-and-play/internal/bench"
)

func okMeasure(tps float64) MeasureFunc {
	return func(context.Context, Candidate) (Observation, error) {
		return Observation{TokensPerSec: tps, Requests: 1, P95MS: 10, TTFTMS: 5}, nil
	}
}

func TestCandidatesDefaultGridAndOffload(t *testing.T) {
	cfg := Config{Model: Model{Path: "/models/qwen-IQ4_XS.gguf", MoE: true, MTP: true}}
	got, err := Candidates(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 15 {
		t.Fatalf("len = %d", len(got))
	}
	if got[0].Label != "moe=off mtp=off" || !strings.Contains(got[len(got)-1].Label, "mtp=3") {
		t.Fatalf("labels %q .. %q", got[0].Label, got[len(got)-1].Label)
	}
	for _, c := range got {
		flags, err := c.flags(ServerOptions{})
		if err != nil {
			t.Fatal(err)
		}
		joined := strings.Join(flags, " ")
		if strings.Contains(joined, "no-mmap") || strings.Contains(joined, "mlock") || strings.Contains(joined, "defrag-thold") {
			t.Fatalf("removed flag in %s", joined)
		}
		if !strings.Contains(joined, "-fa on") || !strings.Contains(joined, "--kv-unified") || !strings.Contains(joined, "--cache-type-k q8_0") {
			t.Fatalf("missing modern flags: %s", joined)
		}
	}

	cfg.Placement = PlacementOffload
	off, err := Candidates(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(off) != 5 {
		t.Fatalf("offload len = %d", len(off))
	}
	for _, c := range off {
		if c.MTPEnabled || c.MTPDraftMax != 0 || !strings.Contains(c.MTPReason, "offload") {
			t.Fatalf("mtp leaked: %+v", c)
		}
		flags, err := c.flags(ServerOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(strings.Join(flags, " "), "spec-") {
			t.Fatalf("offload flags = %v", flags)
		}
	}
}

func TestSweepRejectsFloorAndSelectsWinner(t *testing.T) {
	var calls int
	measure := func(context.Context, Candidate) (Observation, error) {
		calls++
		return Observation{}, nil
	}
	_, err := Sweep(context.Background(), Config{
		Model:   Model{Path: "/models/qwen-Q4_K.gguf", MoE: true, MTP: true},
		Measure: measure,
	})
	if err == nil || !strings.Contains(err.Error(), "IQ4_XS") || calls != 0 {
		t.Fatalf("below floor err=%v calls=%d", err, calls)
	}
	_, err = Sweep(context.Background(), Config{
		Model:   Model{Path: "/models/plain.gguf", MoE: true, MTP: true},
		Measure: measure,
	})
	if err == nil || !strings.Contains(err.Error(), "unverified") || calls != 0 {
		t.Fatalf("unverified err=%v calls=%d", err, calls)
	}
	report, err := Sweep(context.Background(), Config{
		Model: Model{Path: "/models/qwen-Q4_K_M.gguf", Quant: "Q4_K_M"},
		Measure: func(context.Context, Candidate) (Observation, error) {
			calls++
			return Observation{TokensPerSec: 1, Requests: 1}, nil
		},
	})
	if err != nil || calls != 1 || len(report.Results) != 1 || !report.Results[0].OK {
		t.Fatalf("Q4_K_M sweep err=%v calls=%d report=%+v", err, calls, report)
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "presets.ini")
	if err := os.WriteFile(path, []byte("[embed]\nmodel = /models/old-embed-Q8_0.gguf\nctx-size = 8192\n"), 0600); err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		Model:         Model{ID: "qwen", Path: "/models/qwen-IQ4_XS.gguf", Quant: "IQ4_XS", MoE: true, MTP: true},
		PresetPath:    path,
		ApplyPreset:   true,
		PresetSection: "chat",
		Server: ServerOptions{
			GPULayersSet: true,
			GPULayers:    99,
			CacheRAMMiB:  4096,
			BaseOptions:  map[string]string{"ctx-size": "32768", "fa": "off"},
		},
		Measure: func(_ context.Context, c Candidate) (Observation, error) {
			tps := 10.0
			if c.MoECacheMiB == 1024 && c.MoECPUShare == 0.5 && c.MTPDraftMax == 3 {
				tps = 40
			}
			return Observation{TokensPerSec: tps, Requests: 2, Errors: 0, P95MS: 8, TTFTMS: 3}, nil
		},
	}
	report, err = Sweep(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !report.PresetWritten || report.BestIndex < 0 || !report.Results[report.BestIndex].Best {
		t.Fatalf("report = %+v", report)
	}
	best := report.Results[report.BestIndex].Candidate
	if best.MoECacheMiB != 1024 || best.MTPDraftMax != 3 {
		t.Fatalf("winner = %+v", best)
	}
	body, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	text := string(body)
	for _, want := range []string{
		"[chat]",
		"model = /models/qwen-IQ4_XS.gguf",
		"ctx-size = 32768",
		"fa = on",
		"kv-unified = true",
		"cache-type-k = q8_0",
		"cache-type-v = q8_0",
		"cache-ram = 4096",
		"n-gpu-layers = 99",
		"moe-cache-mib = 1024",
		"moe-cache-cpu-share = 0.50",
		"spec-type = draft-mtp",
		"spec-draft-n-max = 3",
		"[embed]",
		"ctx-size = 8192",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("missing %q in\n%s", want, text)
		}
	}
	if strings.Contains(text, "no-mmap") || strings.Contains(text, "fa = off") {
		t.Fatalf("bad flags survived:\n%s", text)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatalf("mode = %o", info.Mode().Perm())
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("leftover files: %v", entries)
	}
	rendered, err := report.Render(false, nil, nil)
	if err != nil || strings.Contains(rendered, "\x1b") {
		t.Fatalf("text = %q (%v)", rendered, err)
	}
	js, err := report.Render(true, os.Stdin, os.Stdout)
	if err != nil || strings.Contains(js, "\x1b") {
		t.Fatal(err)
	}
	var decoded Report
	if err := json.Unmarshal([]byte(js), &decoded); err != nil {
		t.Fatal(err)
	}
}

func TestSweepSecretsPanicCancelAndCap(t *testing.T) {
	secret := "sk-pnp-tunesecret"
	report, err := Sweep(context.Background(), Config{
		Model: Model{Path: "/models/qwen-Q8_0.gguf"},
		Measure: func(context.Context, Candidate) (Observation, error) {
			return Observation{}, errString("backend " + secret + " \x1b[31mfailed\x1b[0m")
		},
	})
	if err == nil || !strings.Contains(err.Error(), "every candidate failed") {
		t.Fatalf("err = %v", err)
	}
	blob := report.Text()
	if strings.Contains(blob, secret) || strings.Contains(blob, "\x1b") || !strings.Contains(blob, "[REDACTED]") {
		t.Fatalf("report leaked: %s", blob)
	}

	_, err = Sweep(context.Background(), Config{
		Model:   Model{Path: "/m.gguf", Quant: "IQ4_XS"},
		Measure: okMeasure(1),
		Server:  ServerOptions{BaseOptions: map[string]string{"no-mmap": "true"}},
	})
	if err == nil || !strings.Contains(err.Error(), "no-mmap") {
		t.Fatalf("removed flag err = %v", err)
	}
	_, err = Sweep(context.Background(), Config{
		Model:   Model{Path: "/m.gguf", Quant: "IQ4_XS"},
		Measure: okMeasure(1),
		Server:  ServerOptions{BaseOptions: map[string]string{"api-key": secret}},
	})
	if err == nil || strings.Contains(err.Error(), secret) || !strings.Contains(err.Error(), "secret") {
		t.Fatalf("secret option err = %v", err)
	}

	panicked, err := Sweep(context.Background(), Config{
		Model: Model{Path: "/m.gguf", Quant: "IQ4_XS"},
		Measure: func(context.Context, Candidate) (Observation, error) {
			panic("explode " + secret)
		},
	})
	if err == nil {
		t.Fatal("expected failure")
	}
	if strings.Contains(panicked.Text(), secret) || !strings.Contains(panicked.Results[0].Error, "panicked") {
		t.Fatalf("panic result = %+v", panicked.Results[0])
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = Sweep(ctx, Config{Model: Model{Path: "/m.gguf", Quant: "IQ4_XS"}, Measure: okMeasure(1)})
	if err == nil || !strings.Contains(err.Error(), "canceled") {
		t.Fatalf("cancel err = %v", err)
	}

	caches := make([]int, 0, 10)
	for i := 1; i <= 10; i++ {
		caches = append(caches, i*100)
	}
	_, err = Candidates(Config{
		Model: Model{MoE: true, MTP: true, Path: "/m.gguf", Quant: "IQ4_XS"},
		Grid:  Grid{MoECacheMiB: caches, MoECPUShare: []float64{0, 0.5}, MTPDraftN: []int{0, 2, 3}},
	})
	if err == nil || !strings.Contains(err.Error(), "cap") {
		t.Fatalf("cap err = %v", err)
	}
}

func TestMeasureWithBench(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"usage\":{\"completion_tokens\":2,\"prompt_tokens\":1}}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	report, err := Sweep(context.Background(), Config{
		Model:   Model{Path: "/models/qwen-Q6_K.gguf"},
		Measure: MeasureWithBench(bench.Config{BaseURL: srv.URL, Model: "qwen", Requests: 1, Concurrency: 1, MaxTokens: 8}),
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(report.Results) != 1 || !report.Results[0].OK || report.Results[0].Observation.Requests != 1 {
		t.Fatalf("adapter report = %+v", report.Results)
	}
}

type errString string

func (e errString) Error() string { return string(e) }

func TestApplyCandidatePreservesRouterOptions(t *testing.T) {
	path := filepath.Join(t.TempDir(), "presets.ini")
	initial := "[chat]\nmodel = /models/qwen-IQ4_XS.gguf\nctx-size = 65536\nn-gpu-layers = 42\ntensor-split = 1,2\nmoe-cache-mib = 1\n"
	if err := os.WriteFile(path, []byte(initial), 0600); err != nil {
		t.Fatal(err)
	}
	cfg := Config{Model: Model{Path: "/models/qwen-IQ4_XS.gguf", Quant: "IQ4_XS", MoE: true}, PresetPath: path, PresetSection: "chat"}
	candidates, err := Candidates(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := ApplyCandidate(cfg, candidates[len(candidates)-1]); err != nil {
		t.Fatal(err)
	}
	result, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{"ctx-size = 65536", "n-gpu-layers = 42", "tensor-split = 1,2"} {
		if !strings.Contains(string(result), value) {
			t.Fatalf("missing %s in %s", value, result)
		}
	}
	if err := ApplyCandidate(cfg, Candidate{MoECacheMiB: 999999}); err == nil {
		t.Fatal("accepted candidate outside grid")
	}
}
