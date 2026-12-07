package deploy

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

var (
	maxExtractFile    int64 = 2 << 30
	maxExtractTotal   int64 = 4 << 30
	maxExtractEntries       = 100000
)

// ErrUnsafeArchive reports an archive entry that could escape the extraction
// root or an unsupported archive entry type.
var ErrUnsafeArchive = errors.New("deploy: unsafe llama-server archive")

// extractArchive extracts a zip or tar.gz archive into dst. Symbolic links,
// hard links, device nodes, absolute paths, and parent traversal are rejected.
func extractArchive(archivePath, dst string) error {
	f, err := os.Open(archivePath)
	if err != nil {
		return fmt.Errorf("deploy: open archive: %w", err)
	}
	header := make([]byte, 4)
	n, readErr := io.ReadFull(f, header)
	if closeErr := f.Close(); readErr != nil && !errors.Is(readErr, io.ErrUnexpectedEOF) && !errors.Is(readErr, io.EOF) {
		return fmt.Errorf("deploy: inspect archive: %w", readErr)
	} else if closeErr != nil {
		return fmt.Errorf("deploy: close archive: %w", closeErr)
	}
	header = header[:n]
	switch {
	case len(header) >= 4 && header[0] == 'P' && header[1] == 'K' && header[2] == 3 && header[3] == 4:
		return extractZip(archivePath, dst)
	case len(header) >= 2 && header[0] == 0x1f && header[1] == 0x8b:
		return extractTarGz(archivePath, dst)
	default:
		return fmt.Errorf("%w: unsupported archive format", ErrUnsafeArchive)
	}
}

func extractZip(path, dst string) error {
	reader, err := zip.OpenReader(path)
	if err != nil {
		return fmt.Errorf("deploy: open zip archive: %w", err)
	}
	defer func() { _ = reader.Close() }()
	var total int64
	for count, entry := range reader.File {
		if count >= maxExtractEntries {
			return fmt.Errorf("%w: archive has too many entries", ErrUnsafeArchive)
		}
		name := entry.Name
		if strings.ContainsRune(name, 0) {
			return fmt.Errorf("%w: entry name contains NUL", ErrUnsafeArchive)
		}
		mode := entry.Mode()
		if mode&(os.ModeSymlink|os.ModeDevice|os.ModeNamedPipe|os.ModeSocket) != 0 {
			return fmt.Errorf("%w: unsupported entry %q", ErrUnsafeArchive, name)
		}
		target, err := secureJoin(dst, name)
		if err != nil {
			return err
		}
		if mode.IsDir() || strings.HasSuffix(name, "/") || strings.HasSuffix(name, `\`) {
			if err := os.MkdirAll(target, 0755); err != nil {
				return fmt.Errorf("deploy: create archive directory: %w", err)
			}
			continue
		}
		size := int64(entry.UncompressedSize64)
		if size < 0 || size > maxExtractFile {
			return fmt.Errorf("%w: file %q is too large", ErrUnsafeArchive, name)
		}
		total += size
		if total > maxExtractTotal {
			return fmt.Errorf("%w: archive is too large", ErrUnsafeArchive)
		}
		src, err := entry.Open()
		if err != nil {
			return fmt.Errorf("deploy: open archive entry %q: %w", name, err)
		}
		err = writeArchiveFile(target, src, size, mode)
		closeErr := src.Close()
		if err == nil {
			err = closeErr
		}
		if err != nil {
			return fmt.Errorf("deploy: extract %q: %w", name, err)
		}
	}
	return nil
}

func extractTarGz(path, dst string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("deploy: open archive: %w", err)
	}
	defer func() { _ = f.Close() }()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return fmt.Errorf("deploy: open gzip stream: %w", err)
	}
	defer func() { _ = gz.Close() }()
	reader := tar.NewReader(gz)
	var total int64
	count := 0
	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("deploy: read tar archive: %w", err)
		}
		count++
		if count > maxExtractEntries {
			return fmt.Errorf("%w: archive has too many entries", ErrUnsafeArchive)
		}
		if strings.ContainsRune(header.Name, 0) {
			return fmt.Errorf("%w: entry name contains NUL", ErrUnsafeArchive)
		}
		switch header.Typeflag {
		case tar.TypeXHeader, tar.TypeXGlobalHeader:
			if _, err := io.Copy(io.Discard, io.LimitReader(reader, 1<<20)); err != nil {
				return fmt.Errorf("deploy: read tar metadata: %w", err)
			}
			continue
		case tar.TypeDir:
			target, err := secureJoin(dst, header.Name)
			if err != nil {
				return err
			}
			if err := os.MkdirAll(target, 0755); err != nil {
				return fmt.Errorf("deploy: create archive directory: %w", err)
			}
		case tar.TypeReg, tar.TypeRegA:
			if header.Size < 0 || header.Size > maxExtractFile {
				return fmt.Errorf("%w: file %q is too large", ErrUnsafeArchive, header.Name)
			}
			total += header.Size
			if total > maxExtractTotal {
				return fmt.Errorf("%w: archive is too large", ErrUnsafeArchive)
			}
			target, err := secureJoin(dst, header.Name)
			if err != nil {
				return err
			}
			mode := os.FileMode(header.Mode).Perm()
			if err := writeArchiveFile(target, reader, header.Size, mode); err != nil {
				return fmt.Errorf("deploy: extract %q: %w", header.Name, err)
			}
		default:
			return fmt.Errorf("%w: unsupported entry %q", ErrUnsafeArchive, header.Name)
		}
	}
}

func writeArchiveFile(target string, src io.Reader, size int64, mode os.FileMode) (err error) {
	if err = os.MkdirAll(filepath.Dir(target), 0755); err != nil {
		return err
	}
	mode &= 0777
	if mode&0111 != 0 {
		mode = 0755
	} else {
		mode = 0644
	}
	f, err := os.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode)
	if err != nil {
		return err
	}
	defer func() {
		closeErr := f.Close()
		if err != nil {
			_ = os.Remove(target)
			return
		}
		if closeErr != nil {
			err = closeErr
			_ = os.Remove(target)
		}
	}()
	written, err := io.Copy(f, io.LimitReader(src, size))
	if err != nil {
		return err
	}
	if written != size {
		return fmt.Errorf("short entry: expected %d bytes, copied %d", size, written)
	}
	return f.Sync()
}

func secureJoin(root, name string) (string, error) {
	if strings.ContainsRune(name, 0) {
		return "", fmt.Errorf("%w: entry name contains NUL", ErrUnsafeArchive)
	}
	name = strings.ReplaceAll(name, `\`, "/")
	if name == "" || name == "." {
		return "", fmt.Errorf("%w: empty entry name", ErrUnsafeArchive)
	}
	clean := filepath.Clean(name)
	if filepath.IsAbs(clean) || filepath.VolumeName(clean) != "" {
		return "", fmt.Errorf("%w: absolute entry %q", ErrUnsafeArchive, name)
	}
	if clean == ".." || strings.HasPrefix(clean, "../") {
		return "", fmt.Errorf("%w: traversal entry %q", ErrUnsafeArchive, name)
	}
	target := filepath.Join(root, clean)
	rel, err := filepath.Rel(root, target)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("%w: entry %q escapes root", ErrUnsafeArchive, name)
	}
	return target, nil
}
