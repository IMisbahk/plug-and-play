package download

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCheckDisk(t *testing.T) {
	if err := checkDisk(nil, t.TempDir(), 10); err != nil {
		t.Fatal(err)
	}
	if err := checkDisk(func(string) (uint64, error) {
		return 0, ErrDiskCheckUnsupported
	}, t.TempDir(), 10); err != nil {
		t.Fatal(err)
	}
	err := checkDisk(func(string) (uint64, error) { return 5, nil }, "/models", 10)
	var space *InsufficientSpaceError
	if !errors.As(err, &space) || !errors.Is(err, ErrInsufficientSpace) {
		t.Fatalf("space error = %v", err)
	}
	if space.Need != 10 || space.Free != 5 || space.Path != "/models" {
		t.Fatalf("space details = %+v", space)
	}
	if err := checkDisk(func(string) (uint64, error) {
		return 0, errors.New("statfs failed")
	}, "/models", 1); err == nil || !strings.Contains(err.Error(), "/models") {
		t.Fatalf("wrapped statfs error = %v", err)
	}
}

func TestDiskFreeAndAllocatedBytes(t *testing.T) {
	dir := t.TempDir()
	free, err := diskFree(dir)
	if err != nil {
		t.Fatal(err)
	}
	if free == 0 {
		t.Fatal("expected free space in the temp directory")
	}
	missing := filepath.Join(dir, "absent.part")
	if got := allocatedBytes(missing); got != 0 {
		t.Fatalf("missing allocated = %d", got)
	}

	written := filepath.Join(dir, "written.part")
	body := bytesRepeat('a', 64<<10)
	if err := os.WriteFile(written, body, 0o644); err != nil {
		t.Fatal(err)
	}
	if got := allocatedBytes(written); got <= 0 {
		t.Fatalf("written allocated = %d", got)
	}

	sparse := filepath.Join(dir, "sparse.part")
	f, err := os.Create(sparse)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(8 << 20); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	got := allocatedBytes(sparse)
	if got >= 8<<20 {
		t.Fatalf("sparse allocated = %d, logical size was credited", got)
	}
}
