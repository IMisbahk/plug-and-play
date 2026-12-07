package hw

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
)

// probeHostLinux populates CPU, memory, and OS details from procfs/sysfs.
func probeHostLinux(opts Options, p *Profile) {
	if b, err := opts.FS.ReadFile("/proc/cpuinfo"); err == nil {
		p.CPU = parseProcCPUInfo(b)
	} else if !errors.Is(err, fs.ErrNotExist) {
		p.warnf("read /proc/cpuinfo: %v", err)
	}
	if b, err := opts.FS.ReadFile("/proc/meminfo"); err == nil {
		p.Memory = parseMeminfo(b)
	} else if !errors.Is(err, fs.ErrNotExist) {
		p.warnf("read /proc/meminfo: %v", err)
	}
	if b, err := opts.FS.ReadFile("/proc/sys/kernel/osrelease"); err == nil {
		p.OS.Kernel = strings.TrimSpace(string(b))
	}
	if b, err := opts.FS.ReadFile("/etc/os-release"); err == nil {
		p.OS.Distro = parseOSRelease(b)
	}
	if p.Memory.Total == 0 {
		p.warnf("host memory total unavailable")
	}
}

// probeHostDarwin populates CPU, memory, and OS details using sysctl/vm_stat.
// Context cancellation aborts the probe. A missing sysctl key is ignored.
func probeHostDarwin(ctx context.Context, opts Options, p *Profile) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var ctxFailed error
	read := func(key string) (string, error) {
		if ctxFailed != nil {
			return "", ctxFailed
		}
		if err := ctx.Err(); err != nil {
			ctxFailed = err
			return "", err
		}
		v, err := readSysctl(ctx, opts, key)
		if cerr := contextError(ctx, err); cerr != nil {
			ctxFailed = cerr
			return "", cerr
		}
		return v, err
	}
	if v, err := read("machdep.cpu.brand_string"); ctxFailed != nil {
		return ctxFailed
	} else if err == nil {
		p.CPU.Model = v
	}
	if v, err := read("hw.ncpu"); ctxFailed != nil {
		return ctxFailed
	} else if err == nil {
		if n, ok := parseInt(v); ok && n > 0 {
			p.CPU.LogicalCores = int(n)
		}
	}
	if v, err := read("hw.physicalcpu"); ctxFailed != nil {
		return ctxFailed
	} else if err == nil {
		if n, ok := parseInt(v); ok && n > 0 {
			p.CPU.PhysicalCores = int(n)
		}
	}
	if v, err := read("hw.memsize"); ctxFailed != nil {
		return ctxFailed
	} else if err == nil {
		if n, ok := parseUint(v); ok {
			p.Memory.Total = n
		}
	}
	if v, err := read("kern.osrelease"); ctxFailed != nil {
		return ctxFailed
	} else if err == nil {
		p.OS.Kernel = v
	}
	if v, err := read("kern.osproductversion"); ctxFailed != nil {
		return ctxFailed
	} else if err == nil {
		p.OS.Distro = "macOS " + v
	}
	var pageSize uint64
	if v, err := read("hw.pagesize"); ctxFailed != nil {
		return ctxFailed
	} else if err == nil {
		pageSize, _ = parseUint(v)
	}
	out, err := opts.Runner.Run(ctx, "vm_stat")
	if cerr := contextError(ctx, err); cerr != nil {
		return cerr
	}
	if err != nil {
		p.warnf("vm_stat: %v", err)
	} else {
		ps, freePages := parseVMStat(out)
		if pageSize == 0 {
			pageSize = ps
		}
		if pageSize == 0 {
			pageSize = 4096
		}
		if freePages > 0 {
			free := freePages * pageSize
			p.Memory.Free = free
			p.Memory.Available = free
		}
	}
	if p.Memory.Total > 0 {
		if p.Memory.Available > p.Memory.Total {
			p.Memory.Available = p.Memory.Total
		}
		p.Memory.Used = p.Memory.Total - p.Memory.Available
	} else {
		p.warnf("host memory total unavailable")
	}
	return nil
}

// probeDisks stats each requested path, de-duplicating clean paths.
func probeDisks(fsys FileSystem, paths []string) ([]Disk, []string) {
	var disks []Disk
	var warnings []string
	seen := make(map[string]struct{}, len(paths))
	for _, path := range paths {
		if path == "" {
			continue
		}
		clean := filepath.Clean(path)
		if _, ok := seen[clean]; ok {
			continue
		}
		seen[clean] = struct{}{}
		total, free, avail, err := fsys.Statfs(clean)
		if err != nil {
			warnings = append(warnings, redactSecrets(fmt.Sprintf("disk %s: %v", clean, err)))
			continue
		}
		disks = append(disks, Disk{Path: clean, Total: total, Free: free, Available: avail})
	}
	return disks, warnings
}

// parseProcCPUInfo extracts model, logical CPU count, and physical core count.
func parseProcCPUInfo(data []byte) CPU {
	var cpu CPU
	var logical int
	physical := make(map[string]struct{})
	var physicalID, coreID string
	var cpuCores int
	var havePhysical, haveCore bool

	for _, line := range strings.Split(string(data), "\n") {
		key, val, ok := splitKeyValue(line)
		if !ok {
			continue
		}
		switch key {
		case "processor":
			logical++
			havePhysical, haveCore = false, false
		case "model name", "Processor", "Hardware", "cpu model":
			if cpu.Model == "" {
				cpu.Model = val
			}
		case "cpu MHz":
			if f, ok := parseFloat(val); ok && cpu.MHz == 0 {
				cpu.MHz = f
			}
		case "physical id":
			physicalID, havePhysical = val, true
		case "core id":
			coreID, haveCore = val, true
			if havePhysical && haveCore {
				physical[physicalID+":"+coreID] = struct{}{}
			}
		case "cpu cores":
			if n, ok := parseInt(val); ok && n > 0 {
				cpuCores = int(n)
			}
		}
	}

	cpu.LogicalCores = logical
	switch {
	case len(physical) > 0:
		cpu.PhysicalCores = len(physical)
	case cpuCores > 0:
		cpu.PhysicalCores = cpuCores
	default:
		cpu.PhysicalCores = logical
	}
	return cpu
}

// parseMeminfo converts procfs kB values into bytes.
func parseMeminfo(data []byte) Memory {
	vals := make(map[string]uint64)
	for _, line := range strings.Split(string(data), "\n") {
		key, val, ok := splitKeyValue(line)
		if !ok {
			continue
		}
		n, ok := parseUint(val)
		if !ok {
			continue
		}
		vals[key] = n * 1024
	}

	m := Memory{
		Total:     vals["MemTotal"],
		Free:      vals["MemFree"],
		SwapTotal: vals["SwapTotal"],
		SwapFree:  vals["SwapFree"],
	}
	if avail, ok := vals["MemAvailable"]; ok {
		m.Available = avail
	} else {
		m.Available = m.Free + vals["Buffers"] + vals["Cached"] + vals["SReclaimable"]
	}
	if m.Available > m.Total {
		m.Available = m.Total
	}
	if m.Total >= m.Available {
		m.Used = m.Total - m.Available
	}
	return m
}

// parseProcStat returns aggregate CPU jiffies and idle jiffies from procfs.
func parseProcStat(data []byte) (total, idle uint64, ok bool) {
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "cpu ") {
			continue
		}
		fields := strings.Fields(line)[1:]
		if len(fields) < 4 {
			return 0, 0, false
		}
		for i, f := range fields {
			n, parsed := parseUint(f)
			if !parsed {
				continue
			}
			// guest and guest_nice are already included in user and nice.
			if i < 8 {
				total += n
			}
			if i == 3 || i == 4 {
				idle += n
			}
		}
		return total, idle, true
	}
	return 0, 0, false
}

// parseVMStat extracts the page size and free-ish page count from vm_stat.
func parseVMStat(data []byte) (pageSize, freePages uint64) {
	const marker = "page size of "
	lines := strings.Split(string(data), "\n")
	for _, line := range lines {
		if idx := strings.Index(line, marker); idx >= 0 {
			rest := line[idx+len(marker):]
			end := strings.IndexAny(rest, " \t")
			if end < 0 {
				end = len(rest)
			}
			if n, ok := parseUint(rest[:end]); ok {
				pageSize = n
			}
			break
		}
	}
	for _, line := range lines {
		key, val, ok := splitKeyValue(line)
		if !ok {
			continue
		}
		switch key {
		case "Pages free", "Pages inactive", "Pages speculative", "Pages purgeable":
			val = strings.TrimSuffix(strings.TrimSpace(val), ".")
			if n, ok := parseUint(val); ok {
				freePages += n
			}
		}
	}
	return pageSize, freePages
}

// parseLoadAvg extracts the one-minute load average from vm.loadavg output.
func parseLoadAvg(data []byte) (float64, bool) {
	s := strings.TrimSpace(string(data))
	s = strings.TrimPrefix(s, "{")
	s = strings.TrimSuffix(s, "}")
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return 0, false
	}
	return parseFloat(fields[0])
}

// parseOSRelease extracts PRETTY_NAME from /etc/os-release.
func parseOSRelease(data []byte) string {
	const key = "PRETTY_NAME="
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, key) {
			return strings.Trim(strings.TrimPrefix(line, key), `"'`)
		}
	}
	return ""
}

func readSysctl(ctx context.Context, opts Options, key string) (string, error) {
	out, err := opts.Runner.Run(ctx, "sysctl", "-n", key)
	if err != nil {
		return "", fmt.Errorf("hw: sysctl %s: %w", key, err)
	}
	return strings.TrimSpace(string(out)), nil
}

func splitKeyValue(line string) (key, val string, ok bool) {
	idx := strings.IndexAny(line, ":\t")
	if idx < 0 {
		return "", "", false
	}
	key = strings.TrimSpace(strings.TrimSuffix(line[:idx], ":"))
	val = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(line[idx+1:]), ":"))
	if key == "" {
		return "", "", false
	}
	return key, val, true
}

func parseUint(s string) (uint64, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false
	}
	if i := strings.IndexAny(s, " \t"); i >= 0 {
		s = s[:i]
	}
	n, err := strconv.ParseUint(s, 10, 64)
	if err != nil {
		return 0, false
	}
	return n, true
}

func parseInt(s string) (int64, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false
	}
	if i := strings.IndexAny(s, " \t"); i >= 0 {
		s = s[:i]
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return 0, false
	}
	return n, true
}

func parseFloat(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false
	}
	if i := strings.IndexAny(s, " \t"); i >= 0 {
		s = s[:i]
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	return f, true
}

func (p *Profile) warnf(format string, args ...any) {
	p.Warnings = append(p.Warnings, redactSecrets(fmt.Sprintf(format, args...)))
}
