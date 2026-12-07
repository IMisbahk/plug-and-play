package deploy

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// writeAtomic writes data to path through a synced sibling temporary file and
// an atomic rename. The parent directory is created with private permissions.
func writeAtomic(path string, data []byte, perm os.FileMode) (err error) {
	if path == "" {
		return errors.New("deploy: empty path")
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("deploy: create directory for %s: %w", filepath.Base(path), err)
	}
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+"-*.tmp")
	if err != nil {
		return fmt.Errorf("deploy: create temporary file for %s: %w", filepath.Base(path), err)
	}
	name := f.Name()
	committed := false
	defer func() {
		if !committed {
			_ = os.Remove(name)
		}
	}()

	if err = f.Chmod(perm); err == nil {
		_, err = f.Write(data)
	}
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return fmt.Errorf("deploy: write %s: %w", filepath.Base(path), err)
	}
	if err = os.Rename(name, path); err != nil {
		return fmt.Errorf("deploy: replace %s: %w", filepath.Base(path), err)
	}
	committed = true
	syncDir(dir)
	return nil
}

// syncDir flushes directory metadata after a rename when the OS supports it.
func syncDir(path string) {
	d, err := os.Open(path)
	if err != nil {
		return
	}
	_ = d.Sync()
	_ = d.Close()
}

// removeIfExists removes path, treating a missing file as success.
func removeIfExists(path string) error {
	err := os.Remove(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("deploy: remove %s: %w", filepath.Base(path), err)
	}
	return nil
}
