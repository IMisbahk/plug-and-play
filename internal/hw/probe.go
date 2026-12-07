package hw

import (
	"context"
	"errors"
	"fmt"
	"sort"
)

// Probe inspects the current machine using host defaults.
func Probe(ctx context.Context) (*Profile, error) { return ProbeWith(ctx, Options{}) }

// ProbeWith inspects the machine described by opts. Individual probe failures
// are collected as warnings so a partially degraded host still yields a usable
// profile; the only hard failure is context cancellation.
func ProbeWith(ctx context.Context, opts Options) (*Profile, error) {
	opts = opts.withDefaults()
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("hw: probe: %w", err)
	}

	p := &Profile{
		OS:       OSInfo{Platform: opts.GOOS, Arch: opts.GOARCH},
		ProbedAt: opts.Now(),
	}

	switch opts.GOOS {
	case "linux":
		probeHostLinux(opts, p)
	case "darwin":
		if err := probeHostDarwin(ctx, opts, p); err != nil {
			return nil, fmt.Errorf("hw: probe: %w", err)
		}
	default:
		p.CPU.LogicalCores = opts.NumCPU
		p.CPU.PhysicalCores = opts.NumCPU
		p.warnf("unsupported platform %s/%s; CPU and memory probes are unavailable", opts.GOOS, opts.GOARCH)
		if p.Memory.Total == 0 {
			p.warnf("host memory total unavailable")
		}
	}
	if p.CPU.LogicalCores == 0 {
		p.CPU.LogicalCores = opts.NumCPU
	}
	if p.CPU.PhysicalCores == 0 {
		p.CPU.PhysicalCores = p.CPU.LogicalCores
	}

	disks, diskWarnings := probeDisks(opts.FS, opts.DiskPaths)
	p.Disks = disks
	p.Warnings = append(p.Warnings, diskWarnings...)

	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("hw: probe: %w", err)
	}

	var gpus []GPU
	switch opts.GOOS {
	case "darwin":
		appleGPUs, appleSilicon, err := probeAppleGPU(ctx, opts, p.Memory)
		if err != nil {
			if ctxErr := contextError(ctx, err); ctxErr != nil {
				return nil, fmt.Errorf("hw: probe: %w", ctxErr)
			}
			p.warnf("apple GPU probe: %v", err)
		}
		p.AppleSilicon = appleSilicon
		gpus = appleGPUs
	default:
		var err error
		gpus, err = probeLinuxGPUs(ctx, opts, p)
		if err != nil {
			return nil, fmt.Errorf("hw: probe: %w", err)
		}
	}

	sort.Slice(gpus, func(i, j int) bool { return gpus[i].Index < gpus[j].Index })
	p.GPUs = gpus
	p.Backend = selectBackend(gpus)
	for _, g := range gpus {
		if g.MemoryTotal == 0 && g.Name != "" {
			p.warnf("device %s has unknown memory size", g.Name)
		}
	}
	if len(gpus) == 0 {
		p.warnf("no GPU detected; using CPU backend")
	}
	return p, nil
}

// probeLinuxGPUs collects NVIDIA, AMD, and Vulkan devices. Vendor probes are
// not short-circuited: a mixed host keeps every vendor that responds. Vulkan
// devices that safely duplicate a vendor device are removed; the rest stay,
// with a warning when the match is ambiguous. Context cancellation is fatal;
// every other failure is a warning and the remaining probes still run.
func probeLinuxGPUs(ctx context.Context, opts Options, p *Profile) ([]GPU, error) {
	probes := []struct {
		name string
		fn   func(context.Context, Options) ([]GPU, error)
	}{
		{"nvidia", probeNVIDIA},
		{"amd", probeAMD},
	}
	var vendor []GPU
	for _, probe := range probes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		gpus, err := probe.fn(ctx, opts)
		if err != nil {
			if ctxErr := contextError(ctx, err); ctxErr != nil {
				return nil, ctxErr
			}
			p.warnf("%s GPU probe: %v", probe.name, err)
			continue
		}
		vendor = append(vendor, gpus...)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var vulkan []GPU
	gpus, err := probeVulkan(ctx, opts)
	if err != nil {
		if ctxErr := contextError(ctx, err); ctxErr != nil {
			return nil, ctxErr
		}
		p.warnf("%s GPU probe: %v", "vulkan", err)
	} else {
		vulkan = gpus
	}
	merged, notes := mergeGPUInventory(vendor, vulkan)
	for _, note := range notes {
		p.warnf("%s", note)
	}
	return merged, nil
}

// contextError reports err when it means the probe context is done.
func contextError(ctx context.Context, err error) error {
	if err == nil {
		return ctx.Err()
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	return nil
}
