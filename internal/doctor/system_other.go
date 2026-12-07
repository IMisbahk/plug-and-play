//go:build !linux && !darwin

package doctor

import (
	"context"
	"fmt"
)

// DefaultMemoryProbe is unavailable on this platform; pass an explicit probe.
func DefaultMemoryProbe() (func(context.Context) (MemoryInfo, error), error) {
	return nil, fmt.Errorf("doctor: host memory probe is unsupported on this platform")
}

// DefaultDiskProbe is unavailable on this platform; pass an explicit probe.
func DefaultDiskProbe() func(context.Context, string) (DiskInfo, error) {
	return nil
}
