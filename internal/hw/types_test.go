package hw

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestProfileHelpers(t *testing.T) {
	var none *Profile
	if _, ok := none.PrimaryGPU(); ok || none.HasGPU() || none.GPUCount() != 0 || none.TotalVRAM() != 0 {
		t.Fatal("nil profile")
	}
	if _, ok := none.DiskFor("/data"); ok {
		t.Fatal("nil disk")
	}
	if hw := none.SolverHardware("/data"); hw.HostRAMBytes != 0 || len(hw.Devices) != 0 {
		t.Fatalf("nil solver view %#v", hw)
	}
	if diag := none.DiagnosticGPU(); diag.Vendor != "" || len(diag.Devices) != 0 {
		t.Fatalf("nil diagnostic %#v", diag)
	}

	p := &Profile{
		GPUs: []GPU{
			{Index: 2, Name: "small", MemoryTotal: 8 * GiB, Backend: BackendCUDA},
			{Index: 0, Name: "primary", MemoryTotal: 24 * GiB, Backend: BackendCUDA},
		},
		Disks: []Disk{
			{Path: "/", Total: 100, Free: 40, Available: 40},
			{Path: "/data", Total: 50, Free: 10, Available: 8},
		},
	}
	primary, ok := p.PrimaryGPU()
	if !ok || primary.Name != "primary" {
		t.Fatalf("primary %#v", primary)
	}
	largest, ok := p.LargestGPU()
	if !ok || largest.Name != "primary" {
		t.Fatalf("largest %#v", largest)
	}
	if p.TotalVRAM() != 32*GiB || !p.HasGPU() || p.GPUCount() != 2 {
		t.Fatalf("inventory total=%d count=%d", p.TotalVRAM(), p.GPUCount())
	}
	disk, ok := p.DiskFor("/data/models")
	if !ok || disk.Path != "/data" || disk.Available != 8 {
		t.Fatalf("disk %#v", disk)
	}
	root, ok := p.DiskFor("/database")
	if !ok || root.Path != "/" {
		t.Fatalf("root prefix %#v", root)
	}
	if _, ok := p.DiskFor("relative"); ok {
		t.Fatal("relative path matched")
	}

	over := Disk{Total: 50, Free: 10}
	if over.Used() != 40 || over.UsedPercent() != 80 {
		t.Fatalf("used %d %.1f", over.Used(), over.UsedPercent())
	}
	if (Disk{Total: 10, Free: 40}).Used() != 0 || (Disk{}).UsedPercent() != 0 {
		t.Fatal("empty disk")
	}
	if (Memory{Total: 100, Used: 250}).UsedPercent() != 100 || (Memory{}).UsedPercent() != 0 {
		t.Fatal("memory percent")
	}
	if (Metrics{MemTotal: 200, MemUsed: 50}).MemPercent() != 25 {
		t.Fatal("live memory percent")
	}
	sample := Metrics{GPUs: []GPUMetrics{{Index: 3, UtilizationPercent: 10}}}
	if _, ok := sample.GPU(1); ok {
		t.Fatal("missing gpu sample")
	}
	got, ok := sample.GPU(3)
	if !ok || got.UtilizationPercent != 10 {
		t.Fatal(got)
	}
}

func TestHostParsers(t *testing.T) {
	cpu := parseProcCPUInfo(linuxCPUInfo("AMD Ryzen 9 7950X 16-Core Processor", 1, 8, 2))
	if cpu.LogicalCores != 16 || cpu.PhysicalCores != 8 || cpu.MHz != 4200 || !strings.Contains(cpu.Model, "Ryzen") {
		t.Fatalf("%#v", cpu)
	}

	mem := parseMeminfo([]byte("MemTotal: 16777216 kB\nMemFree: 1048576 kB\nBuffers: 1048576 kB\nCached: 2097152 kB\nSReclaimable: 1048576 kB\nSwapTotal: 1048576 kB\nSwapFree: 524288 kB\n"))
	if mem.Total != 16*GiB || mem.Available != 5*GiB || mem.Used != 11*GiB || mem.SwapTotal != 1*GiB || mem.SwapFree != 512*MiB {
		t.Fatalf("%#v", mem)
	}

	total, idle, ok := parseProcStat([]byte("cpu  100 0 0 100 0 0 0 0 100 0\ncpu0 1 0 0 1\n"))
	if !ok || total != 200 || idle != 100 {
		t.Fatalf("stat total=%d idle=%d ok=%v", total, idle, ok)
	}
	if _, _, ok := parseProcStat([]byte("intr 1\n")); ok {
		t.Fatal("expected no aggregate cpu line")
	}

	page, pages := parseVMStat([]byte("Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages free: 1.\nPages purgeable: 2.\nPages inactive: 3.\nPages speculative: 4.\nPages wired down: 9.\n"))
	if page != 4096 || pages != 10 {
		t.Fatalf("vm_stat page=%d pages=%d", page, pages)
	}
	load, ok := parseLoadAvg([]byte("{ 1.50 1.00 0.75 }\n"))
	if !ok || load != 1.5 {
		t.Fatalf("load %v %v", load, ok)
	}
	if got := parseOSRelease([]byte("NAME=Ubuntu\nPRETTY_NAME=\"Ubuntu 24.04 LTS\"\n")); got != "Ubuntu 24.04 LTS" {
		t.Fatal(got)
	}
}

func TestNvidiaArchitectureNames(t *testing.T) {
	cases := []struct {
		cc, name, want string
	}{
		{"8.6", "NVIDIA GeForce RTX 3090", "ampere"},
		{"8.6", "NVIDIA A10G", "ampere"},
		{"8.9", "NVIDIA GeForce RTX 4060", "ada"},
		{"8.9", "NVIDIA RTX 6000 Ada Generation", "ada"},
		{"9.0", "NVIDIA H100 80GB HBM3", "hopper"},
		{"10.0", "NVIDIA RTX PRO 6000 Blackwell", "blackwell"},
		{"12.0", "NVIDIA Graphics Device", "blackwell"},
		{"", "NVIDIA GeForce RTX 5090", "blackwell"},
		{"", "NVIDIA RTX 5000 Ada Generation", "ada"},
		{"", "NVIDIA A10G", "ampere"},
		{"", "NVIDIA A100-SXM4-80GB", "ampere"},
		{"", "Quadro RTX 3000", "turing"},
		{"", "NVIDIA L4", "ada"},
		{"", "NVIDIA L40S", "ada"},
	}
	for _, tc := range cases {
		if got := nvidiaArchitecture(tc.cc, tc.name); got != tc.want {
			t.Errorf("%s cc %q: got %q want %q", tc.name, tc.cc, got, tc.want)
		}
	}
}

func TestParseNvidiaRows(t *testing.T) {
	raw := []byte("index, name, memory.total, memory.used, memory.free, driver_version, compute_cap\n" +
		"1, NVIDIA GeForce RTX 3090, 24576, 100, 24476, 550.54.15, 8.6\n" +
		"0, \"NVIDIA, Custom\", 8192, 0, 8192, 560.28, 8.9\n" +
		"2, NVIDIA A10G, 23028, 0, 23028, 535.129.03, 8.6\n")
	gpus, err := parseNvidiaSMI(raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 3 {
		t.Fatalf("len %d", len(gpus))
	}
	if gpus[0].Name != "NVIDIA, Custom" || gpus[0].MemoryTotal != 8192*MiB || gpus[0].Architecture != "ada" {
		t.Fatalf("first %#v", gpus[0])
	}
	if gpus[2].Name != "NVIDIA A10G" || gpus[2].MemoryTotal != 23028*MiB || gpus[2].Architecture != "ampere" {
		t.Fatalf("a10g %#v", gpus[2])
	}
	metrics, err := parseNvidiaMetrics(nvidiaCSV("0, 77, 40, 4096, 24576, 65, 220.5, [N/A]"))
	if err != nil {
		t.Fatal(err)
	}
	if len(metrics) != 1 || metrics[0].UtilizationPercent != 77 || metrics[0].MemoryTotal != 24576*MiB ||
		metrics[0].PowerWatts != 220.5 || metrics[0].FanPercent != 0 || metrics[0].TemperatureC != 65 {
		t.Fatalf("%#v", metrics)
	}
}

func TestParseAMDAndVulkan(t *testing.T) {
	legacy := []byte(`{"card0":{"Card series":"Radeon RX 7900 XTX","VRAM Total Memory":"24576","VRAM Total Used Memory":"1024","Driver version":"6.1.0"}}`)
	gpus, err := parseRocmSMI(legacy)
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 1 || gpus[0].MemoryTotal != 24576*MiB || gpus[0].MemoryUsed != 1024*MiB || gpus[0].Architecture != "rdna3" || gpus[0].Backend != BackendROCm {
		t.Fatalf("%#v", gpus)
	}
	bytesJSON := []byte(`{"card0":{"Card series":"AMD Instinct MI300X","VRAM Total Memory (B)":"206158430208","VRAM Total Used Memory (B)":"1048576"}}`)
	gpus, err = parseRocmSMI(bytesJSON)
	if err != nil {
		t.Fatal(err)
	}
	if gpus[0].MemoryTotal != 206158430208 || gpus[0].Architecture != "cdna3" || gpus[0].MemoryFree != 206158430208-1048576 {
		t.Fatalf("%#v", gpus[0])
	}
	metrics, err := parseRocmMetrics([]byte(`{"card0":{"GPU use (%)":"55","Temperature (Sensor edge) (C)":"70.4","Average Graphics Package Power (W)":"120","Fan speed (%)":"30"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if metrics[0].UtilizationPercent != 55 || metrics[0].TemperatureC != 70.4 || metrics[0].PowerWatts != 120 || metrics[0].FanPercent != 30 {
		t.Fatalf("%#v", metrics[0])
	}

	summary := []byte("GPU1:\n\tdeviceName = AMD Radeon RX 7900 XTX\n\tdriverVersion = 2.0.0\nGPU0:\n\tdeviceName = NVIDIA GeForce RTX 3090\n\tdriverVersion = 550.54.15\n")
	vgpus, err := parseVulkanSummary(summary)
	if err != nil {
		t.Fatal(err)
	}
	if len(vgpus) != 2 || vgpus[0].Index != 0 || vgpus[0].Backend != BackendVulkan || vgpus[0].Architecture != "ampere" || vgpus[1].Architecture != "rdna3" {
		t.Fatalf("%#v", vgpus)
	}
	byID, err := parseVulkanSummary([]byte("GPU0:\n\tvendorID = 0x1002\n\tdeviceName = gfx1100\n"))
	if err != nil || len(byID) != 1 || byID[0].Vendor != VendorAMD || byID[0].Backend != BackendVulkan {
		t.Fatalf("%#v err %v", byID, err)
	}

	displays := []byte(`{"SPDisplaysDataType":[{"sppci_model":"AMD Radeon Pro 5500M","spdisplays_vram":"4 GB","spdisplays_vendor":"AMD (0x1002)"},{"_name":"Intel Iris","spdisplays_vram_shared":"1536 MB"}]}`)
	dgpus, err := parseSystemProfilerDisplays(displays)
	if err != nil {
		t.Fatal(err)
	}
	if dgpus[0].MemoryTotal != 4*GiB || dgpus[0].Vendor != VendorAMD || dgpus[0].Backend != BackendMetal || !dgpus[1].Integrated || dgpus[1].MemoryTotal != 1536*MiB {
		t.Fatalf("%#v", dgpus)
	}
	if dgpus[1].Vendor != VendorIntel || !dgpus[1].UnifiedMemory {
		t.Fatalf("igpu %#v", dgpus[1])
	}
}

func TestSolverHardwareDoesNotCombineBackends(t *testing.T) {
	p := &Profile{GPUs: []GPU{
		{Index: 0, Vendor: VendorNVIDIA, Backend: BackendCUDA, Name: "NVIDIA GeForce RTX 4060", MemoryTotal: 8 * GiB},
		{Index: 1, Vendor: VendorAMD, Backend: BackendROCm, Name: "Radeon RX 7900 XTX", MemoryTotal: 24 * GiB},
	}}
	if p.TotalVRAM() != 24*GiB {
		t.Fatalf("largest pool %d", p.TotalVRAM())
	}
	hw := p.SolverHardware("")
	if len(hw.Devices) != 1 || hw.Devices[0].Backend != BackendROCm || hw.Devices[0].VRAMBytes != 24*GiB || hw.UnifiedMemory {
		t.Fatalf("%#v", hw)
	}
	pools := p.VRAMPools()
	if len(pools) != 2 || pools[0].Backend != BackendROCm || pools[0].Bytes != 24*GiB || pools[1].Bytes != 8*GiB {
		t.Fatalf("%#v", pools)
	}

	tied := &Profile{GPUs: []GPU{
		{Index: 0, Vendor: VendorAMD, Backend: BackendROCm, Name: "Radeon", MemoryTotal: 24 * GiB},
		{Index: 1, Vendor: VendorNVIDIA, Backend: BackendCUDA, Name: "RTX", MemoryTotal: 24 * GiB},
	}}
	if tied.TotalVRAM() != 24*GiB || tied.capacityBackend() != BackendCUDA {
		t.Fatalf("tie total %d backend %s", tied.TotalVRAM(), tied.capacityBackend())
	}
	tiedHW := tied.SolverHardware("")
	if len(tiedHW.Devices) != 1 || tiedHW.Devices[0].Backend != BackendCUDA {
		t.Fatalf("%#v", tiedHW.Devices)
	}

	p.Backend = BackendCUDA
	hw = p.SolverHardware("")
	if p.TotalVRAM() != 8*GiB || len(hw.Devices) != 1 || hw.Devices[0].Backend != BackendCUDA || hw.Devices[0].VRAMBytes != 8*GiB {
		t.Fatalf("explicit total %d devices %#v", p.TotalVRAM(), hw.Devices)
	}
}

func TestSnapshotsAndJSON(t *testing.T) {
	p := &Profile{
		CPU:    CPU{LogicalCores: 16, PhysicalCores: 8},
		Memory: Memory{Total: 64 * GiB, Available: 48 * GiB, Used: 16 * GiB},
		Disks:  []Disk{{Path: "/data", Total: 2 << 40, Free: 1 << 40, Available: 900 << 30}},
		GPUs: []GPU{{
			Index: 0, Vendor: VendorNVIDIA, Backend: BackendCUDA, Name: "NVIDIA GeForce RTX 3090",
			MemoryTotal: 24 * GiB, MemoryFree: 20 * GiB, DriverVersion: "550.54.15",
		}},
		Backend: BackendCUDA,
	}
	hw := p.SolverHardware("/data/models")
	if hw.HostRAMBytes != 64*GiB || hw.CPUCores != 16 || hw.UnifiedMemory || hw.DiskFreeBytes != 900<<30 ||
		len(hw.Devices) != 1 || hw.Devices[0].VRAMBytes != 24*GiB || hw.Devices[0].Backend != BackendCUDA {
		t.Fatalf("%#v", hw)
	}
	diag := p.DiagnosticGPU()
	if diag.Vendor != "nvidia" || diag.Devices[0].VRAMTotalMiB != 24576 || diag.Devices[0].VRAMFreeMiB != 20480 || diag.Devices[0].Driver != "550.54.15" {
		t.Fatalf("%#v", diag)
	}
	if mem := p.Memory.Diagnostic(); mem.TotalMiB != 64*1024 || mem.AvailableMiB != 48*1024 {
		t.Fatalf("%#v", mem)
	}
	if disk := p.Disks[0].Diagnostic(); disk.FreeMiB != (900<<30)/MiB {
		t.Fatalf("%#v", disk)
	}
	view := (Metrics{
		CPUPercent: 150,
		MemUsed:    16 * GiB,
		MemTotal:   64 * GiB,
		GPUs:       []GPUMetrics{{Index: 0, UtilizationPercent: 77, MemoryUsed: 4 * GiB, MemoryTotal: 24 * GiB, TemperatureC: 65.5, PowerWatts: 220.5}},
	}).CockpitHardware(p, p.Disks[0])
	if view.CPUPct != 100 || len(view.GPUs) != 1 || view.GPUs[0].Name != "NVIDIA GeForce RTX 3090" || view.GPUs[0].TempC != 66 || view.GPUs[0].UtilPct != 77 || view.DiskFree != 900<<30 {
		t.Fatalf("%#v", view)
	}

	body, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	text := string(body)
	if strings.Contains(text, "apple_silicon") || strings.Contains(text, "sk-") || strings.Contains(text, "\x1b") {
		t.Fatalf("unsafe json %s", text)
	}
	var back Profile
	if err := json.Unmarshal(body, &back); err != nil {
		t.Fatal(err)
	}
	if back.Backend != BackendCUDA || back.GPUs[0].MemoryTotal != 24*GiB {
		t.Fatalf("%#v", back)
	}
	var solver map[string]any
	raw, err := json.Marshal(hw)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &solver); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"devices", "host_ram_bytes", "disk_free_bytes", "cpu_cores"} {
		if _, ok := solver[key]; !ok {
			t.Fatalf("missing %s in %s", key, raw)
		}
	}
}
