package hw

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestProbeNVIDIAMemoryTiers(t *testing.T) {
	tiers := []struct {
		name, gpuName, cc, arch string
		mib                     uint64
	}{
		{name: "8gb", gpuName: "NVIDIA GeForce RTX 4060", cc: "8.9", arch: "ada", mib: 8192},
		{name: "16gb", gpuName: "NVIDIA GeForce RTX 4060 Ti", cc: "8.9", arch: "ada", mib: 16384},
		{name: "24gb-3090", gpuName: "NVIDIA GeForce RTX 3090", cc: "8.6", arch: "ampere", mib: 24576},
		{name: "24gb-a10g", gpuName: "NVIDIA A10G", cc: "8.6", arch: "ampere", mib: 24576},
		{name: "48gb", gpuName: "NVIDIA RTX 6000 Ada Generation", cc: "8.9", arch: "ada", mib: 49152},
		{name: "96gb-blackwell", gpuName: "NVIDIA RTX PRO 6000 Blackwell", cc: "10.0", arch: "blackwell", mib: 98304},
	}
	for _, tc := range tiers {
		t.Run(tc.name, func(t *testing.T) {
			row := fmt.Sprintf("0, %s, %d, 1024, %d, 560.35.03, %s", tc.gpuName, tc.mib, tc.mib-1024, tc.cc)
			p := mustProbe(t, nvidiaOptions(nvidiaCSV(row)))
			if p.Backend != BackendCUDA || p.AppleSilicon || len(p.GPUs) != 1 {
				t.Fatalf("backend %s gpus %d apple %v", p.Backend, len(p.GPUs), p.AppleSilicon)
			}
			g := p.GPUs[0]
			if g.Name != tc.gpuName || g.Vendor != VendorNVIDIA || g.Architecture != tc.arch || g.ComputeCapability != tc.cc {
				t.Fatalf("%#v", g)
			}
			if g.MemoryTotal != tc.mib*MiB || g.MemoryUsed != 1024*MiB || g.MemoryFree != (tc.mib-1024)*MiB || g.VRAMGiB() != float64(tc.mib)/1024 {
				t.Fatalf("memory %#v gib %.3f", g, g.VRAMGiB())
			}
			if g.DriverVersion != "560.35.03" {
				t.Fatal(g.DriverVersion)
			}
			assertHostDisk(t, p)
			hw := p.SolverHardware("/data/models")
			if hw.UnifiedMemory || hw.Devices[0].VRAMBytes != tc.mib*MiB || hw.CPUCores != 16 || hw.HostRAMBytes != 64*GiB {
				t.Fatalf("%#v", hw)
			}
			diag := p.DiagnosticGPU()
			if diag.Vendor != "nvidia" || diag.Devices[0].VRAMTotalMiB != tc.mib || diag.Devices[0].VRAMFreeMiB != tc.mib-1024 {
				t.Fatalf("%#v", diag)
			}
			if len(p.Warnings) != 0 {
				t.Fatalf("warnings %v", p.Warnings)
			}
			if !p.ProbedAt.Equal(time.Unix(1700000000, 0).UTC()) {
				t.Fatal(p.ProbedAt)
			}
		})
	}
}

func TestProbeMultiGPU(t *testing.T) {
	raw := nvidiaCSV(
		"1, NVIDIA RTX PRO 6000 Blackwell, 98304, 0, 98304, 570.00, 10.0",
		"0, NVIDIA GeForce RTX 4060, 8192, 0, 8192, 560.28, 8.9",
	)
	p := mustProbe(t, nvidiaOptions(raw))
	if p.GPUCount() != 2 || p.GPUs[0].Index != 0 || p.GPUs[0].Name != "NVIDIA GeForce RTX 4060" || p.GPUs[1].Architecture != "blackwell" {
		t.Fatalf("%#v", p.GPUs)
	}
	primary, _ := p.PrimaryGPU()
	largest, _ := p.LargestGPU()
	if primary.Index != 0 || largest.MemoryTotal != 96*GiB {
		t.Fatalf("primary %s largest %s", primary.Name, largest.Name)
	}
	if p.TotalVRAM() != 104*GiB {
		t.Fatalf("total %d", p.TotalVRAM())
	}
	hw := p.SolverHardware("")
	if len(hw.Devices) != 2 || hw.Devices[0].Index != 0 || hw.Devices[1].VRAMBytes != 96*GiB {
		t.Fatalf("%#v", hw.Devices)
	}

	pair := mustProbe(t, nvidiaOptions(nvidiaCSV(
		"1, NVIDIA GeForce RTX 3090, 24576, 200, 24376, 550.54.15, 8.6",
		"0, NVIDIA GeForce RTX 3090, 24576, 100, 24476, 550.54.15, 8.6",
	)))
	if pair.TotalVRAM() != 48*GiB || pair.GPUs[0].MemoryUsed != 100*MiB || pair.GPUs[1].Index != 1 {
		t.Fatalf("%#v", pair.GPUs)
	}
}

func TestProbeAppleSilicon(t *testing.T) {
	cases := []struct {
		name              string
		brand             string
		mem               uint64
		logical, physical int
		arch, gpuName     string
	}{
		{name: "32gb-m2-pro", brand: "Apple M2 Pro", mem: 32 * GiB, logical: 10, physical: 10, arch: "apple-m2-pro", gpuName: "Apple M2 Pro"},
		{name: "64gb-m3-max", brand: "Apple M3 Max", mem: 64 * GiB, logical: 16, physical: 16, arch: "apple-m3-max", gpuName: "Apple M3 Max"},
	}
	free := darwinFreeBytes()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			values := appleValues(tc.brand, tc.mem, tc.logical, tc.physical)
			opts := testOptions("darwin", "arm64", darwinRunner(values, darwinVMStat), appleFS(), "sysctl")
			p := mustProbe(t, opts)
			if !p.AppleSilicon || p.Backend != BackendMetal || p.OS.Distro != "macOS 15.1" || p.OS.Kernel != "24.1.0" {
				t.Fatalf("os %#v apple %v backend %s", p.OS, p.AppleSilicon, p.Backend)
			}
			if p.CPU.Model != tc.brand || p.CPU.LogicalCores != tc.logical || p.CPU.PhysicalCores != tc.physical {
				t.Fatalf("cpu %#v", p.CPU)
			}
			if p.Memory.Total != tc.mem || p.Memory.Free != free || p.Memory.Used != tc.mem-free {
				t.Fatalf("mem total %d free %d used %d", p.Memory.Total, p.Memory.Free, p.Memory.Used)
			}
			if len(p.GPUs) != 1 {
				t.Fatalf("gpus %#v", p.GPUs)
			}
			g := p.GPUs[0]
			if g.Name != tc.gpuName || g.Architecture != tc.arch || !g.UnifiedMemory || !g.Integrated || g.Vendor != VendorApple {
				t.Fatalf("%#v", g)
			}
			if g.MemoryTotal != tc.mem || g.MemoryFree != free || g.MemoryUsed != p.Memory.Used {
				t.Fatalf("gpu mem %#v", g)
			}
			hw := p.SolverHardware("/data")
			if !hw.UnifiedMemory || hw.HostRAMBytes != tc.mem || hw.Devices[0].VRAMBytes != tc.mem || !hw.Devices[0].Unified || hw.CPUCores != tc.logical {
				t.Fatalf("%#v", hw)
			}
			if p.TotalVRAM() != tc.mem {
				t.Fatalf("vram %d", p.TotalVRAM())
			}
			if len(p.Warnings) != 0 {
				t.Fatalf("warnings %v", p.Warnings)
			}
		})
	}
}

func TestProbeAppleSiliconUnknownBrand(t *testing.T) {
	values := appleValues("", 32*GiB, 8, 8)
	p := mustProbe(t, testOptions("darwin", "arm64", darwinRunner(values, darwinVMStat), appleFS()))
	if !p.AppleSilicon || p.GPUs[0].Name != "Apple Silicon GPU" || p.GPUs[0].Architecture != "apple-silicon" {
		t.Fatalf("%#v", p.GPUs)
	}
}

func TestProbeIntelMacDiscreteGPU(t *testing.T) {
	values := appleValues("Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz", 16*GiB, 12, 6)
	values["hw.optional.arm64"] = "0"
	display := []byte(`{"SPDisplaysDataType":[{"sppci_model":"AMD Radeon Pro 5500M","spdisplays_vram":"4 GB","spdisplays_vendor":"AMD (0x1002)","spdisplays_metal":"Supported"}]}`)
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		switch name {
		case "sysctl":
			if len(args) == 2 && args[0] == "-n" {
				if v, ok := values[args[1]]; ok {
					return []byte(v + "\n"), nil
				}
			}
			return nil, fmt.Errorf("unknown sysctl %v", args)
		case "vm_stat":
			return []byte(darwinVMStat), nil
		case "system_profiler":
			return display, nil
		default:
			return nil, fmt.Errorf("unexpected %s", name)
		}
	}}
	p := mustProbe(t, testOptions("darwin", "amd64", runner, appleFS(), "system_profiler"))
	if p.AppleSilicon || p.Backend != BackendMetal || len(p.GPUs) != 1 || p.GPUs[0].Vendor != VendorAMD || p.GPUs[0].MemoryTotal != 4*GiB {
		t.Fatalf("apple %v backend %s gpu %#v", p.AppleSilicon, p.Backend, p.GPUs)
	}
}

func TestProbeAMDSysfsAndFallback(t *testing.T) {
	fsys := linuxHostFS()
	fsys.files["/sys/class/drm/card0/device/vendor"] = []byte("0x10de\n")
	fsys.files["/sys/class/drm/card1/device/vendor"] = []byte("0x1002\n")
	fsys.files["/sys/class/drm/card1/device/product_name"] = []byte("Radeon RX 7900 XTX\n")
	fsys.files["/sys/class/drm/card1/device/mem_info_vram_total"] = []byte(strconv.FormatUint(24*GiB, 10))
	fsys.files["/sys/class/drm/card1/device/mem_info_vram_used"] = []byte(strconv.FormatUint(1*GiB, 10))
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		return nil, fmt.Errorf("unexpected %s", name)
	}}
	p := mustProbe(t, testOptions("linux", "amd64", runner, fsys))
	if p.Backend != BackendROCm || len(p.GPUs) != 1 || p.GPUs[0].Index != 1 || p.GPUs[0].Architecture != "rdna3" || p.GPUs[0].MemoryTotal != 24*GiB || p.GPUs[0].MemoryFree != 23*GiB {
		t.Fatalf("%#v warnings %v", p.GPUs, p.Warnings)
	}

	igpu := linuxHostFS()
	igpu.files["/sys/class/drm/card0/device/vendor"] = []byte("0x1002\n")
	igpu.files["/sys/class/drm/card0/device/mem_info_gtt_total"] = []byte(strconv.FormatUint(8*GiB, 10))
	igpu.files["/sys/class/drm/card0/device/mem_info_gtt_used"] = []byte(strconv.FormatUint(1*GiB, 10))
	p = mustProbe(t, testOptions("linux", "amd64", runner, igpu))
	if !p.GPUs[0].UnifiedMemory || !p.GPUs[0].Integrated || p.GPUs[0].MemoryTotal != 8*GiB || !p.SolverHardware("").UnifiedMemory {
		t.Fatalf("%#v", p.GPUs[0])
	}
}

func TestProbeVulkanWhenVendorMemoryMissing(t *testing.T) {
	fsys := linuxHostFS()
	fsys.files["/sys/class/drm/card0/device/vendor"] = []byte("0x1002\n")
	summary := []byte("GPU0:\n\tdeviceName = NVIDIA GeForce RTX 3090\n\tdriverVersion = 550.54.15\n")
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		if name == "vulkaninfo" {
			return summary, nil
		}
		return nil, fmt.Errorf("unexpected %s", name)
	}}
	p := mustProbe(t, testOptions("linux", "amd64", runner, fsys, "vulkaninfo"))
	if p.Backend != BackendVulkan || len(p.GPUs) != 1 || p.GPUs[0].MemoryTotal != 0 || p.GPUs[0].Architecture != "ampere" {
		t.Fatalf("%#v", p.GPUs)
	}
	if !warningContains(p, "unknown memory size") {
		t.Fatalf("warnings %v", p.Warnings)
	}
}

func TestProbeFallsThroughVendorFailure(t *testing.T) {
	amd := []byte(`{"card0":{"Card series":"Radeon RX 7900 XTX","VRAM Total Memory (B)":"25769803776","VRAM Total Used Memory (B)":"0"}}`)
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		switch name {
		case "nvidia-smi":
			return nil, errors.New("query failed sk-pnp-supersecretvalue")
		case "rocm-smi":
			return amd, nil
		default:
			return nil, fmt.Errorf("unexpected %s", name)
		}
	}}
	p := mustProbe(t, testOptions("linux", "amd64", runner, linuxHostFS(), "nvidia-smi", "rocm-smi"))
	if p.Backend != BackendROCm || p.GPUs[0].MemoryTotal != 24*GiB {
		t.Fatalf("%#v", p.GPUs)
	}
	joined := strings.Join(p.Warnings, "\n")
	if strings.Contains(joined, "supersecretvalue") || strings.Contains(joined, "sk-pnp-") || !strings.Contains(joined, "[redacted]") {
		t.Fatalf("warnings %q", joined)
	}
	if runner.callCount("vulkaninfo") != 0 {
		t.Fatal("vulkan ran after amd success")
	}
}

func TestProbeContextCancellation(t *testing.T) {
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		return nil, fmt.Errorf("unexpected %s", name)
	}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := ProbeWith(ctx, testOptions("linux", "amd64", runner, linuxHostFS(), "nvidia-smi"))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err %v", err)
	}
	if runner.callCount("nvidia-smi") != 0 {
		t.Fatal("probe ran after cancel")
	}

	runner = &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		if name == "nvidia-smi" {
			return nil, context.Canceled
		}
		return []byte(`{}`), nil
	}}
	_, err = ProbeWith(context.Background(), testOptions("linux", "amd64", runner, linuxHostFS(), "nvidia-smi", "rocm-smi"))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err %v", err)
	}
	if runner.callCount("rocm-smi") != 0 {
		t.Fatal("amd probe ran after cancellation")
	}
}

func TestProbeCPUOnlyAndDegradedHost(t *testing.T) {
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		return nil, fmt.Errorf("unexpected %s", name)
	}}
	p := mustProbe(t, testOptions("linux", "arm64", runner, linuxHostFS()))
	if p.Backend != BackendCPU || p.HasGPU() || p.OS.Arch != "arm64" || p.OS.Distro != "Ubuntu 24.04 LTS" || p.OS.Kernel != "6.8.0-test" {
		t.Fatalf("%#v warnings %v", p.OS, p.Warnings)
	}
	if !warningContains(p, "no GPU detected") {
		t.Fatal(p.Warnings)
	}
	hw := p.SolverHardware("/data")
	if len(hw.Devices) != 0 || hw.HostRAMBytes != 64*GiB || hw.CPUCores != 16 || hw.DiskFreeBytes != 900<<30 {
		t.Fatalf("%#v", hw)
	}

	fsys := linuxHostFS()
	delete(fsys.files, "/proc/meminfo")
	p = mustProbe(t, testOptions("linux", "amd64", runner, fsys))
	if p.Memory.Total != 0 || !warningContains(p, "host memory total unavailable") || p.CPU.LogicalCores != 16 {
		t.Fatalf("mem %d cores %d warnings %v", p.Memory.Total, p.CPU.LogicalCores, p.Warnings)
	}

	bad := &failingFS{base: linuxHostFS(), fail: map[string]error{
		"/proc/cpuinfo": errors.New("read sk-pnp-leakedsecret"),
	}}
	p = mustProbe(t, testOptions("linux", "amd64", runner, bad))
	joined := strings.Join(p.Warnings, "\n")
	if strings.Contains(joined, "leakedsecret") || !strings.Contains(joined, "cpuinfo") || !strings.Contains(joined, "[redacted]") {
		t.Fatalf("warnings %q", joined)
	}

	opts := testOptions("freebsd", "amd64", runner, &fakeFS{})
	p = mustProbe(t, opts)
	if p.CPU.LogicalCores != 16 || p.Backend != BackendCPU || !warningContains(p, "unsupported platform") || !warningContains(p, "host memory total unavailable") {
		t.Fatalf("%#v %v", p.CPU, p.Warnings)
	}
}

func TestProbeDisks(t *testing.T) {
	fsys := &fakeFS{statfs: map[string][3]uint64{
		"/data": {50, 10, 8},
	}, files: linuxHostFS().files}
	opts := testOptions("linux", "amd64", &fakeRunner{fn: func(string, []string) ([]byte, error) {
		return nil, errors.New("no tools")
	}}, fsys)
	opts.DiskPaths = []string{"/data", "/data/", "/data/.", "/missing", ""}
	p := mustProbe(t, opts)
	if len(p.Disks) != 1 || p.Disks[0].Path != "/data" || p.Disks[0].Available != 8 {
		t.Fatalf("%#v", p.Disks)
	}
	if !warningContains(p, "/missing") {
		t.Fatal(p.Warnings)
	}
	if _, ok := p.DiskFor("/data/models/gguf"); !ok {
		t.Fatal("nested path")
	}
}

func TestRedactSecretsLeavesOrdinaryErrors(t *testing.T) {
	if got := redactSecrets("exit status 1"); got != "exit status 1" {
		t.Fatal(got)
	}
	if got := redactSecrets("token=abc hf_12345678 bearer sk-live"); !strings.Contains(got, "[redacted]") || strings.Contains(got, "hf_12345678") {
		t.Fatal(got)
	}
}

func mustProbe(t *testing.T, opts Options) *Profile {
	t.Helper()
	p, err := ProbeWith(context.Background(), opts)
	if err != nil {
		t.Fatalf("probe: %v", err)
	}
	return p
}

func nvidiaOptions(query []byte) Options {
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		if name != nvidiaSMIBin {
			return nil, fmt.Errorf("unexpected %s", name)
		}
		return query, nil
	}}
	return testOptions("linux", "amd64", runner, linuxHostFS(), nvidiaSMIBin)
}

func assertHostDisk(t *testing.T, p *Profile) {
	t.Helper()
	if p.Memory.Total != 64*GiB || p.Memory.Available != 48*GiB || p.CPU.LogicalCores != 16 || p.CPU.PhysicalCores != 8 {
		t.Fatalf("host mem %#v cpu %#v", p.Memory, p.CPU)
	}
	disk, ok := p.DiskFor("/data/models")
	if !ok || disk.Available != 900<<30 || disk.Total != 2*(1<<40) {
		t.Fatalf("disk %#v", disk)
	}
}

func appleValues(brand string, mem uint64, logical, physical int) map[string]string {
	return map[string]string{
		"machdep.cpu.brand_string": brand,
		"hw.optional.arm64":        "1",
		"hw.ncpu":                  strconv.Itoa(logical),
		"hw.physicalcpu":           strconv.Itoa(physical),
		"hw.memsize":               strconv.FormatUint(mem, 10),
		"kern.osrelease":           "24.1.0",
		"kern.osproductversion":    "15.1",
		"hw.pagesize":              "16384",
	}
}

func appleFS() *fakeFS {
	return &fakeFS{statfs: map[string][3]uint64{"/data": {1 << 40, 1 << 39, 400 << 30}}}
}

func darwinFreeBytes() uint64 {
	return (100000 + 200000 + 50000) * 16384
}

func warningContains(p *Profile, part string) bool {
	for _, w := range p.Warnings {
		if strings.Contains(w, part) {
			return true
		}
	}
	return false
}

type failingFS struct {
	base *fakeFS
	fail map[string]error
}

func (f failingFS) ReadFile(name string) ([]byte, error) {
	if err, ok := f.fail[name]; ok {
		return nil, err
	}
	return f.base.ReadFile(name)
}

func (f failingFS) Statfs(path string) (uint64, uint64, uint64, error) {
	return f.base.Statfs(path)
}
