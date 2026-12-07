package deploy

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func TestSelectLlamaAsset(t *testing.T) {
	assets := []LlamaAsset{
		{Name: "llama-b1-bin-ubuntu-x64.zip"},
		{Name: "llama-b1-bin-ubuntu-cuda-12.4-x64.zip"},
		{Name: "llama-b1-bin-ubuntu-vulkan-x64.zip"},
		{Name: "llama-b1-bin-win-cpu-x64.zip"},
		{Name: "llama-b1-bin-macos-arm64.zip"},
		{Name: "llama-b1-bin-macos-x64.zip"},
		{Name: "cudart-llama-bin-win-cuda-12.4-x64.zip"},
		{Name: "llama-b1-src.tar.gz"},
		{Name: "b-ubuntu-x64.zip"},
		{Name: "a-ubuntu-x64.zip"},
	}
	got, err := SelectLlamaAsset("linux", "amd64", assets)
	if err != nil {
		t.Fatal(err)
	}
	if got.Name != "a-ubuntu-x64.zip" {
		t.Fatalf("linux/amd64 selected %s", got.Name)
	}
	got, err = SelectLlamaAsset("darwin", "arm64", assets)
	if err != nil {
		t.Fatal(err)
	}
	if got.Name != "llama-b1-bin-macos-arm64.zip" {
		t.Fatalf("darwin/arm64 selected %s", got.Name)
	}
	got, err = SelectLlamaAsset("windows", "amd64", assets)
	if err != nil {
		t.Fatal(err)
	}
	if got.Name != "llama-b1-bin-win-cpu-x64.zip" {
		t.Fatalf("windows/amd64 selected %s", got.Name)
	}
	_, err = SelectLlamaAsset("windows", "arm64", []LlamaAsset{{Name: "llama-b1-bin-darwin-arm64.zip"}})
	if !errors.Is(err, ErrNoCompatibleAsset) {
		t.Fatalf("darwin asset for windows: %v", err)
	}
	got, err = SelectLlamaAsset("linux", "amd64", []LlamaAsset{{Name: "llama-b1-bin-ubuntu-cuda-12.4-x64.zip"}})
	if err != nil || got.Name == "" {
		t.Fatalf("cuda fallback: %v %s", err, got.Name)
	}
}

func TestInstallLlamaServer(t *testing.T) {
	payload := []byte("#!/bin/sh\necho llama\n")
	archive := mustZip(t, []archiveEntry{
		{name: "README", body: []byte("docs"), mode: 0644},
		{name: "llama-server", body: payload, mode: 0755},
		{name: "nested/llama-server", body: []byte("other"), mode: 0755},
	})
	sum := sha256.Sum256(archive)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	var hits atomic.Int32
	var sawAuth atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if r.Header.Get("Authorization") != "" {
			sawAuth.Store(true)
		}
		switch r.URL.Path {
		case "/llama.zip":
			_, _ = w.Write(archive)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	secret := "ghp_supersecrettokenvalue"
	installer := &LlamaInstaller{
		Client:     srv.Client(),
		APIBase:    srv.URL,
		OS:         "linux",
		Arch:       "amd64",
		Token:      secret,
		Repository: "ggml-org/llama.cpp",
	}
	release := LlamaRelease{
		Tag: "b1",
		Assets: []LlamaAsset{{
			Name:   "llama-b1-bin-ubuntu-x64.zip",
			URL:    srv.URL + "/llama.zip",
			Size:   int64(len(archive)),
			Digest: digest,
		}},
	}
	dst := t.TempDir()
	installed, err := installer.Install(context.Background(), release, dst)
	if err != nil {
		t.Fatal(err)
	}
	if sawAuth.Load() {
		t.Fatal("download request carried credentials")
	}
	body, err := os.ReadFile(installed.Binary)
	if err != nil {
		t.Fatal(err)
	}
	if !bytesEqual(body, payload) {
		t.Fatalf("installed the nested binary: %q", body)
	}
	info, err := os.Stat(installed.Binary)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm()&0111 == 0 {
		t.Fatalf("binary mode %o", info.Mode().Perm())
	}
	if hits.Load() != 1 {
		t.Fatalf("hits %d", hits.Load())
	}
	again, err := installer.Install(context.Background(), release, dst)
	if err != nil {
		t.Fatal(err)
	}
	if again.Binary != installed.Binary || hits.Load() != 1 {
		t.Fatalf("reinstall hits %d binary %s", hits.Load(), again.Binary)
	}
	assertNoTemps(t, dst)

	bad := release
	bad.Assets[0].Digest = "sha256:" + strings.Repeat("ab", 32)
	bad.Tag = "b2"
	_, err = installer.Install(context.Background(), bad, dst)
	if !errors.Is(err, ErrChecksumMismatch) {
		t.Fatalf("checksum error = %v", err)
	}
	if strings.Contains(err.Error(), secret) {
		t.Fatal("checksum error leaked token")
	}
	if _, err := os.Stat(filepath.Join(dst, "llama-b2")); !os.IsNotExist(err) {
		t.Fatal("failed install left a version directory")
	}
}

func TestInstallUsesChecksumFile(t *testing.T) {
	archive := mustZip(t, []archiveEntry{{name: "bin/llama-server", body: []byte("server"), mode: 0755}})
	sum := sha256.Sum256(archive)
	name := "llama-b3-bin-ubuntu-arm64.zip"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/sums":
			fmt.Fprintf(w, "%s  %s\n", hex.EncodeToString(sum[:]), name)
		case "/bin":
			_, _ = w.Write(archive)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	installer := &LlamaInstaller{Client: srv.Client(), APIBase: srv.URL, OS: "linux", Arch: "arm64"}
	installed, err := installer.Install(context.Background(), LlamaRelease{
		Tag: "b3",
		Assets: []LlamaAsset{
			{Name: name, URL: srv.URL + "/bin", Size: int64(len(archive))},
			{Name: "sha256sums.txt", URL: srv.URL + "/sums", Size: 80},
		},
	}, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(installed.Binary, filepath.Join("bin", "llama-server")) {
		t.Fatalf("binary %s", installed.Binary)
	}
}

func TestInstallRejectsUntrustedHost(t *testing.T) {
	secret := "ghp_supersecrettokenvalue"
	installer := &LlamaInstaller{APIBase: "https://api.github.com", Token: secret, OS: "linux", Arch: "amd64"}
	_, err := installer.Install(context.Background(), LlamaRelease{
		Tag: "b4",
		Assets: []LlamaAsset{{
			Name: "llama-b4-bin-ubuntu-x64.zip",
			URL:  "http://169.254.169.254/latest/meta-data",
		}},
	}, t.TempDir())
	if !errors.Is(err, ErrAssetHost) {
		t.Fatalf("host error = %v", err)
	}
	if strings.Contains(err.Error(), secret) {
		t.Fatal("host error leaked token")
	}
	_, err = installer.Install(context.Background(), LlamaRelease{
		Tag: "b4",
		Assets: []LlamaAsset{{
			Name: "llama-b4-bin-ubuntu-x64.zip",
			URL:  "https://github.com/file.zip?token=supersecretvalue",
		}},
	}, t.TempDir())
	if err == nil || strings.Contains(err.Error(), "supersecretvalue") {
		t.Fatalf("query error = %v", err)
	}
}

func TestLatestReleaseRedactsToken(t *testing.T) {
	secret := "ghp_supersecrettokenvalue"
	installer := &LlamaInstaller{
		Client:     errDoer{token: secret},
		APIBase:    "https://api.github.com",
		Repository: "ggml-org/llama.cpp",
		Token:      secret,
	}
	_, err := installer.LatestRelease(context.Background())
	if err == nil || strings.Contains(err.Error(), secret) || !strings.Contains(err.Error(), "[redacted]") {
		t.Fatalf("error = %v", err)
	}
}

func TestLatestReleaseSendsToken(t *testing.T) {
	secret := "ghp_supersecrettokenvalue"
	var ok atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") == "Bearer "+secret {
			ok.Store(true)
		}
		_ = json.NewEncoder(w).Encode(LlamaRelease{Tag: "b9"})
	}))
	defer srv.Close()
	installer := &LlamaInstaller{Client: srv.Client(), APIBase: srv.URL, Repository: "ggml-org/llama.cpp", Token: secret}
	release, err := installer.LatestRelease(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if release.Tag != "b9" || !ok.Load() {
		t.Fatalf("tag %s auth %v", release.Tag, ok.Load())
	}
}

func TestLlamaRouterArgs(t *testing.T) {
	secret := "sk-pnp-EXAMPLEKEY0123456789"
	args, err := LlamaRouterArgs("/opt/pnp/presets.ini", secret)
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(args, " ")
	want := "--models-preset /opt/pnp/presets.ini --host 127.0.0.1 --port 9931 --metrics --api-key " + secret
	if got != want {
		t.Fatalf("args %s", got)
	}
	for _, removed := range []string{"--no-mmap", "--mlock", "--defrag-thold"} {
		if strings.Contains(got, removed) {
			t.Fatalf("router args contain %s", removed)
		}
	}
	if _, err := LlamaRouterArgs("presets.ini", secret); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("relative path error = %v", err)
	}
	_, err = LlamaRouterArgs("/opt/pnp/presets.ini", "")
	if !errors.Is(err, ErrInvalidConfig) || strings.Contains(err.Error(), secret) {
		t.Fatalf("empty key error = %v", err)
	}
}

func TestInstallValidation(t *testing.T) {
	installer := &LlamaInstaller{OS: "linux", Arch: "amd64"}
	if _, err := installer.Install(context.Background(), LlamaRelease{Tag: "../b"}, "relative"); err == nil {
		t.Fatal("expected validation error")
	}
	if _, err := installer.Install(context.Background(), LlamaRelease{Tag: "b1"}, "relative"); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("relative dir = %v", err)
	}
}

type errDoer struct{ token string }

func (d errDoer) Do(*http.Request) (*http.Response, error) {
	return nil, fmt.Errorf("network failed %s", d.token)
}

func bytesEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
