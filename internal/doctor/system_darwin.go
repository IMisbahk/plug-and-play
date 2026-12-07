//go:build darwin

package doctor

import (
	"context"
	"fmt"

	"golang.org/x/sys/unix"
)

// DefaultMemoryProbe reads physical memory with sysctl. macOS does not expose a
// simple "available" counter through sysctl, so total memory is reported as the
// upper bound.
func DefaultMemoryProbe() (func(context.Context) (MemoryInfo, error), error) {
	total, err := unix.SysctlUint64("hw.memsize")
	if err != nil {
		return nil, fmt.Errorf("doctor: sysctl hw.memsize: %w", err)
	}
	return func(context.Context) (MemoryInfo, error) {
		mib := total / (1024 * 1024)
		return MemoryInfo{TotalMiB: mib, AvailableMiB: mib}, nil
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
