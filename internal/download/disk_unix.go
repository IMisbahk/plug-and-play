//go:build unix

package download

import "syscall"

func diskFree(path string) (uint64, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0, err
	}
	return uint64(st.Bavail) * uint64(st.Bsize), nil
}

// allocatedBytes reports bytes reserved on disk for path. POSIX block counts
// are in 512-byte units. A missing file or a sparse hole reports 0 so a
// truncated .part file is not treated as fully written.
func allocatedBytes(path string) int64 {
	var st syscall.Stat_t
	if err := syscall.Stat(path, &st); err != nil || st.Blocks <= 0 {
		return 0
	}
	return int64(st.Blocks) * 512
}
