package tui

import (
	"errors"
	"strings"
	"testing"
)

func TestModelsViewBrowseFilterAndFloor(t *testing.T) {
	solves := 0
	m := NewModelsViewModel(ModelsViewOptions{
		Theme: coreTestTheme(),
		Models: []ModelInfo{
			{ID: "qwen", Name: "Qwen4", Repo: "owner/Qwen", Role: "chat", Quant: "IQ4_XS", ParamsB: 35, ContextTokens: 32768, Description: "primary sk-pnp-supersecret"},
			{ID: "gemma", Name: "Gemma", Repo: "owner/Gemma", Quant: "Q4_K_M", ParamsB: 26, Tags: []string{"code"}},
			{ID: "tiny", Name: "Tiny", Repo: "owner/Tiny", Quant: "Q4_0", ParamsB: 9},
		},
		Solver: ModelSolverFunc(func(info ModelInfo) (ModelFit, error) {
			solves++
			return ModelFit{
				Fit: true, Fast: info.ID == "qwen", MTP: info.ID == "qwen", Offload: info.ID == "gemma",
				VRAMGB: 24, TokensPerSec: 80,
				Memory: MemoryBreakdown{WeightsGB: 18, KVCacheGB: 2, HostNGRAMGB: 0.4, EmbedderGB: 0.6, OverheadGB: 1},
				Flags:  []string{"-fa on", "--no-mmap", "--api-key sk-pnp-supersecret", "--mlock", "--cache-type-k q8_0"},
				Reason: "fits in VRAM",
			}, nil
		}),
	})
	if solves != 1 {
		t.Fatalf("initial solves = %d", solves)
	}
	if got := (MemoryBreakdown{WeightsGB: 1.5, KVCacheGB: 0.5}).TotalGB(); got != 2 {
		t.Fatalf("total = %v", got)
	}
	view := m.View()
	if !view.AltScreen {
		t.Fatal("models view must use the alternate screen")
	}
	content := view.Content
	for _, needle := range []string{"Qwen4", "SOLVER X-RAY", "[FAST]", "[MTP ON]", "18.00 GB", "estimated 80.0 tok/s"} {
		if !strings.Contains(content, needle) {
			t.Fatalf("view missing %q:\n%s", needle, content)
		}
	}
	if strings.Contains(content, "sk-pnp-supersecret") || strings.Contains(content, "--no-mmap") {
		t.Fatal("description or hidden flags leaked a secret")
	}

	m, _ = updateCore[ModelsViewModel](t, m, coreKey("f"))
	content = m.View().Content
	if strings.Contains(content, "--no-mmap") || strings.Contains(content, "--mlock") || strings.Contains(content, "sk-pnp-supersecret") {
		t.Fatal("flag pane rendered a removed flag or a secret")
	}
	if !strings.Contains(content, "-fa on") || !strings.Contains(content, "--api-key [redacted]") || !strings.Contains(content, "--cache-type-k q8_0") {
		t.Fatalf("sanitized flags missing:\n%s", content)
	}

	before := solves
	m, _ = updateCore[ModelsViewModel](t, m, coreKey("down"))
	selected, ok := m.Selected()
	if !ok || selected.ID != "gemma" || solves != before+1 {
		t.Fatalf("selected=%+v ok=%v solves=%d", selected, ok, solves)
	}
	if !strings.Contains(m.View().Content, "[OK · OFFLOAD]") || strings.Contains(m.View().Content, "[FAST]") {
		t.Fatalf("offload badge missing:\n%s", m.View().Content)
	}

	m.SetFilter("tiny")
	selected, ok = m.Selected()
	if !ok || selected.ID != "tiny" {
		t.Fatalf("filtered selection = %+v", selected)
	}
	content = m.View().Content
	if strings.Contains(content, "[FAST]") || strings.Contains(content, "[MTP ON]") || !strings.Contains(content, "below IQ4_XS") {
		t.Fatalf("floor override missing:\n%s", content)
	}

	m.SetFilter("zzzz-no-model")
	if _, ok := m.Selected(); ok {
		t.Fatal("empty filter should clear the selection")
	}
	if !strings.Contains(m.View().Content, "no models match") {
		t.Fatal("missing empty filter state")
	}

	m, cmd := updateCore[ModelsViewModel](t, m, coreKey("q"))
	if cmd == nil || !m.Quitting() {
		t.Fatal("q should quit the browser")
	}
}

func TestModelsViewNoSolverAndResize(t *testing.T) {
	m := NewModelsViewModel(ModelsViewOptions{
		Theme:  coreTestTheme(),
		Width:  80,
		Height: 20,
		Models: []ModelInfo{{ID: "qwen", Name: "Qwen4", Quant: "IQ4_XS"}},
	})
	_, err := m.Fit()
	if err == nil || !strings.Contains(err.Error(), "no solver") {
		t.Fatalf("err = %v", err)
	}
	if !strings.Contains(m.View().Content, "no solver attached") {
		t.Fatal("solver error was not rendered")
	}
	m, _ = updateCore[ModelsViewModel](t, m, coreKey("/"))
	if !m.Filtering() {
		t.Fatal("slash should focus the filter")
	}
	m, _ = updateCore[ModelsViewModel](t, m, coreKey("esc"))
	if m.Filtering() {
		t.Fatal("esc should leave filter mode")
	}
}

func TestModelsViewSolverErrorAndPaging(t *testing.T) {
	models := make([]ModelInfo, 0, 12)
	for i := 0; i < 12; i++ {
		models = append(models, ModelInfo{ID: string(rune('a' + i)), Name: "Model", Quant: "Q8_0"})
	}
	m := NewModelsViewModel(ModelsViewOptions{
		Theme:  coreTestTheme(),
		Height: 18,
		Models: models,
		Solver: ModelSolverFunc(func(ModelInfo) (ModelFit, error) {
			return ModelFit{}, errors.New("solver: boom sk-pnp-supersecret")
		}),
	})
	if strings.Contains(m.View().Content, "sk-pnp-supersecret") {
		t.Fatal("solver error leaked a secret")
	}
	m, _ = updateCore[ModelsViewModel](t, m, coreKey("end"))
	if selected, _ := m.Selected(); selected.ID != "l" {
		t.Fatalf("end selected %q", selected.ID)
	}
	m, _ = updateCore[ModelsViewModel](t, m, coreKey("home"))
	if selected, _ := m.Selected(); selected.ID != "a" {
		t.Fatalf("home selected %q", selected.ID)
	}
	m, _ = updateCore[ModelsViewModel](t, m, coreKey("pgdown"))
	if selected, _ := m.Selected(); selected.ID == "a" {
		t.Fatal("page down stayed on the first model")
	}
}

func TestQuantFloorAndFlagSanitizer(t *testing.T) {
	if quantBelowFloor("IQ4_XS") || quantBelowFloor("Q4_K_M") || quantBelowFloor("Q8_0") || quantBelowFloor("mystery") {
		t.Fatal("floor rejected an allowed or unknown quant")
	}
	for _, below := range []string{"Q4_0", "Q4_K", "IQ3_M", "q2_k"} {
		if !quantBelowFloor(below) {
			t.Fatalf("%s should be below IQ4_XS", below)
		}
	}
	got := sanitizeDisplayedFlags([]string{"--no-mmap", "--defrag-thold", "-fa on --mlock", "--api-key=hunter2"})
	if len(got) != 2 || got[0] != "-fa on" || got[1] != "--api-key=[redacted]" {
		t.Fatalf("flags = %#v", got)
	}
}
