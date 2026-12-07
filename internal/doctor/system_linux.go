//go:build linux

package doctor

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

// DefaultMemoryProbe reads host memory from /proc/meminfo.
func DefaultMemoryProbe() (func(context.Context) (MemoryInfo, error), error) {
	if _, err := os.Stat("/proc/meminfo"); err != nil {
		return nil, fmt.Errorf("doctor: memory probe: %w", err)
	}
	return func(context.Context) (MemoryInfo, error) {
		f, err := os.Open("/proc/meminfo")
		if err != nil {
			return MemoryInfo{}, fmt.Errorf("doctor: read meminfo: %w", err)
		}
		defer func() { _ = f.Close() }()
		var total, available, free uint64
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			fields := strings.Fields(sc.Text())
			if len(fields) < 2 {
				continue
			}
			v, err := strconv.ParseUint(fields[1], 10, 64)
			if err != nil {
				continue
			}
			switch fields[0] {
			case "MemTotal:":
				total = v
			case "MemAvailable:":
				available = v
			case "MemFree:":
				free = v
			}
		}
		if err := sc.Err(); err != nil {
			return MemoryInfo{}, fmt.Errorf("doctor: scan meminfo: %w", err)
		}
		if available == 0 {
			available = free
		}
		return MemoryInfo{TotalMiB: total / 1024, AvailableMiB: available / 1024}, nil
	}, nil
}

// DefaultDiskProbe reports free space for the filesystem containing path.
func DefaultDiskProbe() func(context.Context, string) (DiskInfo, error) {
	return func(_ context.Context, path string) (DiskInfo, error) {
		var st unix.Statfs_t
		if err := unix.Statfs(path, &st); err != nil {
			return DiskInfo{}, fmt.Errorf("doctor: statfs %s: %w", path, err)
		}
		bsize := uint64(st.Bsize)
		return DiskInfo{
			TotalMiB: st.Blocks * bsize / (1024 * 1024),
			FreeMiB:  st.Bavail * bsize / (1024 * 1024),
		}, nil
	}
}
