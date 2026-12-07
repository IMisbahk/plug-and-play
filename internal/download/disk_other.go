//go:build !unix

package download

func diskFree(string) (uint64, error) { return 0, ErrDiskCheckUnsupported }

func allocatedBytes(string) int64 { return 0 }
