package connect

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func writeAtomic(path string, data []byte, perm os.FileMode) (err error) {
	if path == "" || strings.ContainsRune(path, 0) {
		return fmt.Errorf("connect: empty path")
	}
	dir := filepath.Dir(path)
	if err = os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("connect: create directory: %w", err)
	}
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+"-*.tmp")
	if err != nil {
		return fmt.Errorf("connect: create temporary file: %w", err)
	}
	name := f.Name()
	defer func() {
		if err != nil {
			_ = os.Remove(name)
		}
	}()
	if err = f.Chmod(perm); err != nil {
		_ = f.Close()
		return fmt.Errorf("connect: chmod: %w", err)
	}
	if _, err = f.Write(data); err != nil {
		_ = f.Close()
		return fmt.Errorf("connect: write: %w", err)
	}
	if err = f.Sync(); err != nil {
		_ = f.Close()
		return fmt.Errorf("connect: sync: %w", err)
	}
	if err = f.Close(); err != nil {
		return fmt.Errorf("connect: close: %w", err)
	}
	if err = os.Rename(name, path); err != nil {
		return fmt.Errorf("connect: replace: %w", err)
	}
	if d, derr := os.Open(dir); derr == nil {
		_ = d.Sync()
		_ = d.Close()
	}
	return nil
}
