package download

import (
	"errors"
	"fmt"
)

// ErrInsufficientSpace means the destination filesystem cannot hold the
// download plus the configured reserve.
var ErrInsufficientSpace = errors.New("download: insufficient disk space")

// ErrDiskCheckUnsupported means free-space probing is unavailable on this
// platform; the downloader proceeds without the pre-flight check.
var ErrDiskCheckUnsupported = errors.New("download: disk space check unsupported")

// StatfsFunc reports the free bytes available to unprivileged users at path.
// It is injectable so tests never touch the real filesystem budget.
type StatfsFunc func(path string) (free uint64, err error)

// InsufficientSpaceError carries the exact pre-flight numbers.
type InsufficientSpaceError struct {
	Path string
	Need uint64
	Free uint64
}

func (e *InsufficientSpaceError) Error() string {
	return fmt.Sprintf("download: insufficient disk space in %s: need %d bytes, %d available", e.Path, e.Need, e.Free)
}

// Unwrap allows errors.Is(err, ErrInsufficientSpace).
func (e *InsufficientSpaceError) Unwrap() error { return ErrInsufficientSpace }

// checkDisk verifies that dir can hold need more bytes. Free space already
// consumed by a resumable .part file is credited by the caller via need.
func checkDisk(statfs StatfsFunc, dir string, need uint64) error {
	if statfs == nil {
		return nil
	}
	free, err := statfs(dir)
	if err != nil {
		if errors.Is(err, ErrDiskCheckUnsupported) {
			return nil
		}
		return fmt.Errorf("download: inspect free space in %s: %w", dir, err)
	}
	if free < need {
		return &InsufficientSpaceError{Path: dir, Need: need, Free: free}
	}
	return nil
}
