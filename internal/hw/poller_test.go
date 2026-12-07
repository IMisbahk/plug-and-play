package hw

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestPollerDefaultIntervalAndLatest(t *testing.T) {
	if DefaultInterval != time.Second {
		t.Fatalf("interval %s", DefaultInterval)
	}
	p := NewPoller(nil)
	if p.Interval() != time.Second {
		t.Fatal(p.Interval())
	}
	if got := NewPoller(nil, WithInterval(0), WithInterval(-time.Second)); got.Interval() != time.Second {
		t.Fatal(got.Interval())
	}
	if got := NewPoller(nil, WithInterval(5*time.Second)); got.Interval() != 5*time.Second {
		t.Fatal(got.Interval())
	}
	if _, ok := p.Latest(); ok {
		t.Fatal("latest before run")
	}

	var n atomic.Int64
	p = NewPoller(nil, WithInterval(time.Hour), WithSampler(SamplerFunc(func(context.Context, *Profile) (Metrics, error) {
		i := n.Add(1)
		return Metrics{At: time.Unix(i, 0).UTC(), CPUPercent: float64(i)}, nil
	})))
	ctx := context.Background()
	p.sample(ctx)
	p.sample(ctx)
	p.sample(ctx)
	latest, ok := p.Latest()
	if !ok || latest.CPUPercent != 3 {
		t.Fatalf("latest %#v", latest)
	}
	got := <-p.Updates()
	if got.CPUPercent != 3 {
		t.Fatalf("update %v", got.CPUPercent)
	}
	select {
	case extra := <-p.Updates():
		t.Fatalf("extra sample %v", extra.CPUPercent)
	default:
	}
}

func TestPollerStopsAndSecondRunIsIdle(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	started := make(chan struct{})
	var once sync.Once
	block := make(chan struct{})
	p := NewPoller(nil, WithInterval(time.Hour), WithSampler(SamplerFunc(func(context.Context, *Profile) (Metrics, error) {
		once.Do(func() { close(started) })
		<-block
		return Metrics{At: time.Unix(1, 0).UTC()}, nil
	})))
	done := make(chan struct{})
	go func() {
		p.Run(ctx)
		close(done)
	}()
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("poller did not sample")
	}
	second := make(chan struct{})
	go func() {
		p.Run(ctx)
		close(second)
	}()
	select {
	case <-second:
	case <-time.After(time.Second):
		t.Fatal("second Run blocked")
	}
	close(block)
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("poller did not stop")
	}
}

func TestPollerRecordsErrorAndConcurrentReaders(t *testing.T) {
	boom := errors.New("sampler failed")
	p := NewPoller(nil, WithSampler(SamplerFunc(func(context.Context, *Profile) (Metrics, error) {
		return Metrics{At: time.Unix(1, 0).UTC(), CPUPercent: 1}, boom
	})))
	p.sample(context.Background())
	if !errors.Is(p.Err(), boom) {
		t.Fatal(p.Err())
	}
	if latest, ok := p.Latest(); !ok || latest.CPUPercent != 1 {
		t.Fatalf("%#v", latest)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var n atomic.Int64
	live := NewPoller(nil, WithInterval(time.Millisecond), WithSampler(SamplerFunc(func(context.Context, *Profile) (Metrics, error) {
		i := n.Add(1)
		return Metrics{At: time.Unix(0, i).UTC(), CPUPercent: float64(i)}, nil
	})))
	go live.Run(ctx)
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			deadline := time.Now().Add(40 * time.Millisecond)
			for time.Now().Before(deadline) {
				live.Latest()
				_ = live.Err()
			}
		}()
	}
	wg.Wait()
}

func TestLinuxCPUDeltaAndNvidiaSample(t *testing.T) {
	base := linuxHostFS()
	fsys := &scriptFS{
		files:  base.files,
		statfs: base.statfs,
		seq: map[string][][]byte{
			"/proc/stat": {
				procStatLine(0, 100),
				procStatLine(50, 150),
			},
		},
	}
	query := nvidiaCSV("0, NVIDIA GeForce RTX 3090, 24576, 1024, 23552, 550.54.15, 8.6")
	metrics := nvidiaCSV("0, 77, 40, 4096, 24576, 65, 220.5, 45")
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		if name != nvidiaSMIBin {
			return nil, fmt.Errorf("unexpected %s", name)
		}
		if strings.Contains(strings.Join(args, " "), "utilization.gpu") {
			return metrics, nil
		}
		return query, nil
	}}
	opts := testOptions("linux", "amd64", runner, fsys, nvidiaSMIBin)
	profile := mustProbe(t, opts)
	fsys.seq["/proc/stat"] = [][]byte{procStatLine(0, 100), procStatLine(50, 150)}
	sampler := NewSampler(profile, opts)
	first, err := sampler.Sample(context.Background(), profile)
	if err != nil {
		t.Fatal(err)
	}
	second, err := sampler.Sample(context.Background(), profile)
	if err != nil {
		t.Fatal(err)
	}
	if first.CPUPercent != 0 || second.CPUPercent != 50 || second.MemTotal != 64*GiB || second.MemUsed != 16*GiB {
		t.Fatalf("first %.1f second %.1f mem %d/%d", first.CPUPercent, second.CPUPercent, second.MemUsed, second.MemTotal)
	}
	gpu, ok := second.GPU(0)
	if !ok || gpu.UtilizationPercent != 77 || gpu.MemoryTotal != 24*GiB || gpu.PowerWatts != 220.5 || gpu.FanPercent != 45 {
		t.Fatalf("%#v", gpu)
	}
	view := second.CockpitHardware(profile, profile.Disks[0])
	if view.GPUs[0].Name != "NVIDIA GeForce RTX 3090" || view.GPUs[0].TempC != 65 || view.CPUPct != 50 {
		t.Fatalf("%#v", view)
	}
}

func TestMixedVendorSamplesStayOnDevice(t *testing.T) {
	nvidiaQuery := nvidiaCSV("0, NVIDIA GeForce RTX 3090, 8192, 0, 8192, 550.54.15, 8.6")
	amdQuery := []byte(`{"card0":{"Card series":"Radeon RX 7900 XTX","VRAM Total Memory (B)":"25769803776","VRAM Total Used Memory (B)":"0"}}`)
	summary := []byte("GPU0:\n\tdeviceName = NVIDIA GeForce RTX 3090\nGPU1:\n\tdeviceName = AMD Radeon RX 7900 XTX\n")
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		joined := strings.Join(args, " ")
		switch name {
		case nvidiaSMIBin:
			if strings.Contains(joined, "utilization.gpu") {
				return nvidiaCSV("0, 11, 10, 100, 8192, 60, 200, 30"), nil
			}
			return nvidiaQuery, nil
		case rocmSMIBin:
			if strings.Contains(joined, "showuse") {
				return []byte(`{"card0":{"GPU use (%)":"70","Temperature (Sensor edge) (C)":"80"}}`), nil
			}
			return amdQuery, nil
		case "vulkaninfo":
			return summary, nil
		default:
			return nil, fmt.Errorf("unexpected %s", name)
		}
	}}
	opts := testOptions("linux", "amd64", runner, linuxHostFS(), nvidiaSMIBin, rocmSMIBin, "vulkaninfo")
	profile := mustProbe(t, opts)
	if profile.Backend != BackendROCm || profile.GPUs[0].Vendor != VendorNVIDIA || profile.GPUs[1].Vendor != VendorAMD {
		t.Fatalf("backend %s gpus %#v", profile.Backend, profile.GPUs)
	}
	sample, err := NewSampler(profile, opts).Sample(context.Background(), profile)
	if err != nil {
		t.Fatal(err)
	}
	nvidia, ok := sample.GPU(profile.GPUs[0].Index)
	if !ok || nvidia.UtilizationPercent != 11 || nvidia.MemoryTotal != 8*GiB {
		t.Fatalf("nvidia %#v", nvidia)
	}
	amd, ok := sample.GPU(profile.GPUs[1].Index)
	if !ok || amd.UtilizationPercent != 70 || amd.TemperatureC != 80 || amd.MemoryTotal != 24*GiB {
		t.Fatalf("amd %#v", amd)
	}
	view := sample.CockpitHardware(profile, profile.Disks[0])
	if len(view.GPUs) != 2 || view.GPUs[0].Name != "NVIDIA GeForce RTX 3090" || view.GPUs[1].Name != "Radeon RX 7900 XTX" {
		t.Fatalf("%#v", view.GPUs)
	}
}

func TestAMDBackfillAndAppleLiveMemory(t *testing.T) {
	profile := &Profile{
		CPU:    CPU{LogicalCores: 8},
		Memory: Memory{Total: 64 * GiB},
		GPUs: []GPU{{
			Index: 0, Vendor: VendorAMD, Backend: BackendROCm, Name: "Radeon RX 7900 XTX", MemoryTotal: 24 * GiB,
		}},
	}
	runner := &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		if name == rocmSMIBin {
			return []byte(`{"card0":{"GPU use (%)":"55","Temperature (Sensor edge) (C)":"70"}}`), nil
		}
		return nil, fmt.Errorf("unexpected %s", name)
	}}
	opts := testOptions("linux", "amd64", runner, linuxHostFS())
	sample, err := NewSampler(profile, opts).Sample(context.Background(), profile)
	if err != nil {
		t.Fatal(err)
	}
	gpu, ok := sample.GPU(0)
	if !ok || gpu.UtilizationPercent != 55 || gpu.MemoryTotal != 24*GiB || gpu.TemperatureC != 70 {
		t.Fatalf("%#v", gpu)
	}

	runner = &fakeRunner{fn: func(name string, args []string) ([]byte, error) {
		return nil, errors.New("rocm-smi missing output")
	}}
	opts.Runner = runner
	sample, err = NewSampler(profile, opts).Sample(context.Background(), profile)
	if err == nil || len(sample.GPUs) != 1 || sample.GPUs[0].MemoryTotal != 24*GiB || sample.MemTotal != 64*GiB {
		t.Fatalf("err %v sample %#v", err, sample)
	}

	values := appleValues("Apple M2 Pro", 32*GiB, 8, 8)
	values["vm.loadavg"] = "{ 4.00 1.00 1.00 }"
	apple := mustProbe(t, testOptions("darwin", "arm64", darwinRunner(values, darwinVMStat), appleFS()))
	opts = testOptions("darwin", "arm64", darwinRunner(values, darwinVMStat), appleFS())
	opts.NumCPU = 16
	sample, err = NewSampler(apple, opts).Sample(context.Background(), apple)
	if err != nil {
		t.Fatal(err)
	}
	if sample.CPUPercent != 50 || sample.MemTotal != 32*GiB {
		t.Fatalf("cpu %.1f mem %d", sample.CPUPercent, sample.MemTotal)
	}
	gpu, ok = sample.GPU(0)
	if !ok || gpu.MemoryTotal != sample.MemTotal || gpu.MemoryUsed != sample.MemUsed || gpu.MemoryUtilizationPercent != sample.MemPercent() {
		t.Fatalf("gpu %#v mem %.1f", gpu, sample.MemPercent())
	}

	values["vm.loadavg"] = "{ 100.00 1.00 1.00 }"
	opts.Runner = darwinRunner(values, darwinVMStat)
	sample, err = NewSampler(apple, opts).Sample(context.Background(), apple)
	if err != nil || sample.CPUPercent != 100 {
		t.Fatalf("cpu %.1f err %v", sample.CPUPercent, err)
	}
}

func procStatLine(user, idle uint64) []byte {
	return []byte(fmt.Sprintf("cpu  %d 0 0 %d 0 0 0 0 0 0\n", user, idle))
}

type scriptFS struct {
	mu     sync.Mutex
	files  map[string][]byte
	seq    map[string][][]byte
	statfs map[string][3]uint64
}

func (s *scriptFS) ReadFile(name string) ([]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if seq, ok := s.seq[name]; ok && len(seq) > 0 {
		b := seq[0]
		if len(seq) > 1 {
			s.seq[name] = seq[1:]
		}
		return append([]byte(nil), b...), nil
	}
	if b, ok := s.files[name]; ok {
		return append([]byte(nil), b...), nil
	}
	return nil, errors.New("missing " + name)
}

func (s *scriptFS) Statfs(path string) (uint64, uint64, uint64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if v, ok := s.statfs[path]; ok {
		return v[0], v[1], v[2], nil
	}
	return 0, 0, 0, errors.New("missing " + path)
}
