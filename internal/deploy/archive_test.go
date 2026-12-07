package deploy

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

type archiveEntry struct {
	name string
	body []byte
	mode os.FileMode
	dir  bool
	link string
}

func mustZip(t *testing.T, entries []archiveEntry) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, entry := range entries {
		header := &zip.FileHeader{Name: entry.name, Method: zip.Deflate}
		switch {
		case entry.link != "":
			header.SetMode(os.ModeSymlink | 0777)
			entry.body = []byte(entry.link)
		case entry.dir:
			header.Name = entry.name
			if header.Name[len(header.Name)-1] != '/' {
				header.Name += "/"
			}
			header.SetMode(os.ModeDir | 0755)
		default:
			mode := entry.mode
			if mode == 0 {
				mode = 0644
			}
			header.SetMode(mode)
		}
		writer, err := zw.CreateHeader(header)
		if err != nil {
			t.Fatal(err)
		}
		if !entry.dir {
			if _, err := writer.Write(entry.body); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func mustTarGz(t *testing.T, entries []archiveEntry) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, entry := range entries {
		header := &tar.Header{Name: entry.name, Mode: 0644}
		switch {
		case entry.link != "":
			header.Typeflag = tar.TypeSymlink
			header.Linkname = entry.link
		case entry.dir:
			header.Typeflag = tar.TypeDir
			header.Mode = 0755
		default:
			header.Typeflag = tar.TypeReg
			header.Size = int64(len(entry.body))
			if entry.mode != 0 {
				header.Mode = int64(entry.mode.Perm())
			}
		}
		if err := tw.WriteHeader(header); err != nil {
			t.Fatal(err)
		}
		if header.Typeflag == tar.TypeReg {
			if _, err := tw.Write(entry.body); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestExtractZipAndTar(t *testing.T) {
	entries := []archiveEntry{
		{name: "README", body: []byte("hi"), mode: 0644},
		{name: "build/bin/llama-server", body: []byte("#!/bin/sh\n"), mode: 0755},
	}
	for _, raw := range [][]byte{mustZip(t, entries), mustTarGz(t, entries)} {
		dst := t.TempDir()
		if err := extractArchive(writeTemp(t, raw), dst); err != nil {
			t.Fatal(err)
		}
		binary := filepath.Join(dst, "build", "bin", "llama-server")
		info, err := os.Stat(binary)
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0755 {
			t.Fatalf("binary mode %o", info.Mode().Perm())
		}
		readme, err := os.Stat(filepath.Join(dst, "README"))
		if err != nil {
			t.Fatal(err)
		}
		if readme.Mode().Perm() != 0644 {
			t.Fatalf("readme mode %o", readme.Mode().Perm())
		}
	}
}

func TestExtractRejectsUnsafe(t *testing.T) {
	cases := [][]archiveEntry{
		{{name: "../evil", body: []byte("x")}},
		{{name: "/tmp/evil", body: []byte("x")}},
		{{name: `..\..\evil`, body: []byte("x")}},
		{{name: "link", link: "/tmp/evil"}},
	}
	for _, entries := range cases {
		for _, raw := range [][]byte{mustZip(t, entries), mustTarGz(t, entries)} {
			err := extractArchive(writeTemp(t, raw), t.TempDir())
			if !errors.Is(err, ErrUnsafeArchive) {
				t.Fatalf("entries %#v error = %v", entries[0].name, err)
			}
		}
	}
	if err := extractArchive(writeTemp(t, []byte("not-an-archive")), t.TempDir()); !errors.Is(err, ErrUnsafeArchive) {
		t.Fatalf("format error = %v", err)
	}
}

func TestExtractLimits(t *testing.T) {
	oldFile, oldTotal, oldCount := maxExtractFile, maxExtractTotal, maxExtractEntries
	t.Cleanup(func() {
		maxExtractFile = oldFile
		maxExtractTotal = oldTotal
		maxExtractEntries = oldCount
	})
	maxExtractFile = 4
	maxExtractTotal = 100
	maxExtractEntries = 100
	err := extractArchive(writeTemp(t, mustZip(t, []archiveEntry{{name: "big", body: []byte("12345")}})), t.TempDir())
	if !errors.Is(err, ErrUnsafeArchive) {
		t.Fatalf("file limit error = %v", err)
	}
	maxExtractFile = 10
	maxExtractTotal = 5
	err = extractArchive(writeTemp(t, mustTarGz(t, []archiveEntry{
		{name: "a", body: []byte("123")},
		{name: "b", body: []byte("456")},
	})), t.TempDir())
	if !errors.Is(err, ErrUnsafeArchive) {
		t.Fatalf("total limit error = %v", err)
	}
	maxExtractTotal = 100
	maxExtractEntries = 1
	err = extractArchive(writeTemp(t, mustZip(t, []archiveEntry{
		{name: "a", body: []byte("a")},
		{name: "b", body: []byte("b")},
	})), t.TempDir())
	if !errors.Is(err, ErrUnsafeArchive) {
		t.Fatalf("count limit error = %v", err)
	}
}

func writeTemp(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "archive.bin")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path
}
