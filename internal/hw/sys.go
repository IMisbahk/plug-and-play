package hw

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strings"
	"syscall"
	"time"
)

// Runner executes an external binary and returns its standard output.
// Implementations must honor context cancellation.
type Runner interface {
	Run(ctx context.Context, name string, args ...string) ([]byte, error)
}

// FileSystem abstracts the filesystem reads and statfs calls used by probes.
type FileSystem interface {
	ReadFile(name string) ([]byte, error)
	Statfs(path string) (total, free, available uint64, err error)
}

// Options injects host facilities and overrides for deterministic probing.
// The zero value probes the current machine.
type Options struct {
	GOOS      string
	GOARCH    string
	NumCPU    int
	Runner    Runner
	FS        FileSystem
	LookPath  func(string) (string, error)
	Getenv    func(string) string
	Now       func() time.Time
	DiskPaths []string
}

func (o Options) withDefaults() Options {
	if o.GOOS == "" {
		o.GOOS = runtime.GOOS
	}
	if o.GOARCH == "" {
		o.GOARCH = runtime.GOARCH
	}
	if o.NumCPU <= 0 {
		o.NumCPU = runtime.NumCPU()
	}
	if o.Runner == nil {
		o.Runner = execRunner{}
	}
	if o.FS == nil {
		o.FS = osFS{}
	}
	if o.LookPath == nil {
		o.LookPath = exec.LookPath
	}
	if o.Getenv == nil {
		o.Getenv = os.Getenv
	}
	if o.Now == nil {
		o.Now = time.Now
	}
	if len(o.DiskPaths) == 0 {
		if wd, err := os.Getwd(); err == nil && wd != "" {
			o.DiskPaths = []string{wd}
		} else {
			o.DiskPaths = []string{"."}
		}
	}
	return o
}

type execRunner struct{}

func (execRunner) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err == nil {
		return out, nil
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, fmt.Errorf("hw: %s: %w", name, ctxErr)
	}
	detail := strings.TrimSpace(stderr.String())
	if len(detail) > 2048 {
		detail = detail[:2048]
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) && detail == "" {
		detail = strings.TrimSpace(string(exitErr.Stderr))
		if len(detail) > 2048 {
			detail = detail[:2048]
		}
	}
	detail = redactSecrets(detail)
	if detail != "" {
		return nil, fmt.Errorf("hw: %s: %w: %s", name, err, detail)
	}
	return nil, fmt.Errorf("hw: %s: %w", name, err)
}

type osFS struct{}

func (osFS) ReadFile(name string) ([]byte, error) { return os.ReadFile(name) }

func (osFS) Statfs(path string) (total, free, available uint64, err error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0, 0, 0, err
	}
	bsize := uint64(st.Bsize)
	return bsize * st.Blocks, bsize * st.Bfree, bsize * st.Bavail, nil
}

// secretPatterns cover credentials that must never surface in warnings,
// command errors, or JSON snapshots. The patterns are intentionally narrow.
var secretPatterns = []*regexp.Regexp{
	regexp.MustCompile(`sk-pnp-[A-Za-z0-9_-]+`),
	regexp.MustCompile(`\bsk-[A-Za-z0-9]{16,}\b`),
	regexp.MustCompile(`hf_[A-Za-z0-9]{8,}`),
	regexp.MustCompile(`(?i)bearer\s+[A-Za-z0-9._\-]+`),
	regexp.MustCompile(`(?i)(api[_-]?key|token|secret)\s*[:=]\s*\S+`),
}

func redactSecrets(s string) string {
	for _, pattern := range secretPatterns {
		s = pattern.ReplaceAllString(s, "[redacted]")
	}
	return s
}

// DiskUsage probes capacity for a single path using the host filesystem.
// It is used by the downloader for pre-flight checks.
func DiskUsage(path string) (Disk, error) {
	total, free, avail, err := osFS{}.Statfs(path)
	if err != nil {
		return Disk{}, fmt.Errorf("hw: disk %s: %w", path, err)
	}
	return Disk{Path: path, Total: total, Free: free, Available: avail}, nil
}
