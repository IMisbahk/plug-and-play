package solver

import (
	"errors"
	"strings"
	"testing"
)

func TestFlagsModernAndPresets(t *testing.T) {
	model := denseModel("chat", gib(4), QuantIQ4XS, true)
	model.PresetSection = "chat"
	embedder := denseModel("embed", gib(1), QuantQ8_0, false)
	embedder.Role = RoleEmbedding
	embedder.PresetSection = "embed"
	opts := tightOptions()
	opts.Embedder = &embedder
	opts.CacheRAMMiB = 1024
	plan, err := Solve(model, cudaBox(gib(24), gib(64), 8), opts)
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	flags, err := BuildFlags(plan)
	if err != nil {
		t.Fatalf("BuildFlags: %v", err)
	}
	primary := strings.Join(flags.Primary, " ")
	for _, want := range []string{
		"-fa on",
		"-ngl",
		"--kv-unified",
		"--cache-type-k q8_0",
		"--cache-type-v q8_0",
		"--cache-ram 1024",
		"--cache-idle-slots",
		"--spec-type draft-mtp",
		"--spec-draft-n-max",
	} {
		if !strings.Contains(primary, want) {
			t.Errorf("primary flags missing %q in %s", want, primary)
		}
	}
	process := strings.Join(flags.Process, " ")
	for _, want := range []string{"--models-preset presets.ini", "--host 127.0.0.1", "--port 9931", "--metrics", "--api-key ${PNP_LLAMA_API_KEY}"} {
		if !strings.Contains(process, want) {
			t.Errorf("process flags missing %q in %s", want, process)
		}
	}
	if strings.Contains(primary, "--api-key") || strings.Contains(flags.PresetsINI, "api-key") {
		t.Fatal("model preset must not carry the API key")
	}
	for _, bad := range []string{"--no-mmap", "--mlock", "--defrag-thold", "sk-pnp-", "hf_token"} {
		blob := primary + "\n" + process + "\n" + flags.PresetsINI
		if strings.Contains(strings.ToLower(blob), strings.ToLower(bad)) {
			t.Fatalf("flags contain %s", bad)
		}
	}
	if !strings.Contains(flags.PresetsINI, "[chat]") || !strings.Contains(flags.PresetsINI, "[embed]") {
		t.Fatalf("presets:\n%s", flags.PresetsINI)
	}
	if !strings.Contains(flags.PresetsINI, "embeddings = true") || !strings.Contains(flags.PresetsINI, "pooling = mean") {
		t.Fatalf("embedder preset missing embeddings settings:\n%s", flags.PresetsINI)
	}
	if !strings.Contains(flags.PresetsINI, "flash-attn = true") || !strings.Contains(flags.PresetsINI, "n-gpu-layers = ") {
		t.Fatalf("preset missing modern options:\n%s", flags.PresetsINI)
	}
	joined := strings.Join(flags.Embedder, " ")
	if strings.Contains(joined, "--spec-type") {
		t.Fatalf("embedder flags enabled MTP: %s", joined)
	}
}

func TestFlagsDisableMTPOnPCIe(t *testing.T) {
	model := denseModel("pcie", gib(40), QuantIQ4XS, true)
	plan, err := Solve(model, cudaBox(gib(24), gib(64), 16), tightOptions())
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	if plan.MTP || plan.Mode != ModeFitOffload {
		t.Fatalf("plan mode=%s mtp=%v", plan.Mode, plan.MTP)
	}
	flags, err := BuildFlags(plan)
	if err != nil {
		t.Fatal(err)
	}
	blob := strings.Join(flags.Primary, " ") + "\n" + flags.PresetsINI
	if strings.Contains(blob, "spec-type") || strings.Contains(blob, "draft-mtp") {
		t.Fatalf("PCIe offload emitted MTP flags:\n%s", blob)
	}
	if !strings.Contains(blob, "-ngl") && !strings.Contains(flags.PresetsINI, "n-gpu-layers") {
		t.Fatal("offload plan lost the GPU layer flag")
	}
}

func TestMoEFlags(t *testing.T) {
	model := denseModel("moe", gib(10), QuantIQ4XS, true)
	model.Layers = 32
	model.MoE = MoESpec{Enabled: true, LayerCount: 32, ExpertBytesPerLayer: 256 * MiB}
	plan, err := Solve(model, cudaBox(gib(8), gib(32), 8), tightOptions())
	if err != nil {
		t.Fatal(err)
	}
	flags, err := BuildFlags(plan)
	if err != nil {
		t.Fatal(err)
	}
	blob := strings.Join(flags.Primary, " ") + "\n" + flags.PresetsINI
	for _, want := range []string{"-ncmoe", "--moe-cache-mib", "--moe-cache-cpu-share", "n-cpu-moe = ", "moe-cache-mib = ", "moe-cache-cpu-share = "} {
		if !strings.Contains(blob, want) {
			t.Errorf("missing %q in\n%s", want, blob)
		}
	}
	if strings.Contains(blob, "draft-mtp") {
		t.Fatal("MoE PCIe offload kept MTP")
	}
}

func TestMultiGPUTensorSplitFlag(t *testing.T) {
	hw := Hardware{
		Devices: []Device{
			{Backend: BackendCUDA, VRAMBytes: gib(24)},
			{Backend: BackendCUDA, VRAMBytes: gib(24)},
		},
		HostRAMBytes:  gib(64),
		DiskFreeBytes: gib(200),
		CPUCores:      16,
	}
	plan, err := Solve(denseModel("split", gib(8), QuantQ5KM, true), hw, tightOptions())
	if err != nil {
		t.Fatal(err)
	}
	flags, err := BuildFlags(plan)
	if err != nil {
		t.Fatal(err)
	}
	blob := strings.Join(flags.Primary, " ") + "\n" + flags.PresetsINI
	if !strings.Contains(blob, "--tensor-split") || !strings.Contains(flags.PresetsINI, "tensor-split = ") {
		t.Fatalf("missing tensor split:\n%s", blob)
	}
}

func TestRemovedFlagsRejected(t *testing.T) {
	for _, arg := range []string{"--no-mmap", "--mlock", "--defrag-thold", "--no-mmap=true"} {
		if err := ValidateArgv([]string{arg}); !errors.Is(err, ErrInvalidFlags) {
			t.Errorf("ValidateArgv(%s) = %v", arg, err)
		}
	}
	if err := ValidateArgv([]string{"--api-key", "sk-pnp-secret"}); !errors.Is(err, ErrInvalidFlags) {
		t.Fatalf("secret flag error = %v", err)
	}
	plan := Plan{ModelID: "x", Mode: ModeFitFast, ContextTokens: 1024, ParallelSlots: 1, MTP: true, MTPReason: "MTP disabled on PCIe offload", MTPDraftMax: 3}
	if _, err := BuildFlags(plan); !errors.Is(err, ErrInvalidFlags) {
		t.Fatalf("contradictory MTP plan error = %v", err)
	}
}
