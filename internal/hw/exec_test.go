package hw

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

func TestExecRunnerRedactsTruncatesAndCancels(t *testing.T) {
	_, err := (execRunner{}).Run(context.Background(), "sh", "-c", "echo sk-pnp-supersecretvalue >&2; exit 1")
	if err == nil || strings.Contains(err.Error(), "supersecretvalue") || !strings.Contains(err.Error(), "[redacted]") {
		t.Fatalf("redact: %v", err)
	}

	payload := strings.Repeat("A", 5000)
	_, err = (execRunner{}).Run(context.Background(), "sh", "-c", `printf '%s' "$1" >&2; exit 1`, "sh", payload)
	if err == nil {
		t.Fatal("expected stderr failure")
	}
	if strings.Count(err.Error(), "A") > 2048 {
		t.Fatalf("stderr not truncated: %d", strings.Count(err.Error(), "A"))
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	_, err = (execRunner{}).Run(ctx, "sleep", "30")
	if time.Since(start) > 2*time.Second {
		t.Fatal("cancel was ignored")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err %v", err)
	}
}

func TestDiskUsage(t *testing.T) {
	disk, err := DiskUsage(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if disk.Total == 0 || disk.Available > disk.Total || disk.Free > disk.Total {
		t.Fatalf("%#v", disk)
	}
	if _, err := DiskUsage("/no/such/pnp-hw-path"); err == nil || !strings.Contains(err.Error(), "hw: disk") {
		t.Fatal(err)
	}
}
