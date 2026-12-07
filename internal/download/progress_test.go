package download

import (
	"strings"
	"sync"
	"testing"
	"time"
)

func TestTrackerSnapshotETA(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	tr := NewTracker(1000, 0, start)
	tr.SetChunks(1, 4)
	tr.Add(250)
	snap := tr.SnapshotAt(start.Add(time.Second))
	if snap.Bytes != 250 || snap.Total != 1000 {
		t.Fatalf("bytes/total = %d/%d", snap.Bytes, snap.Total)
	}
	if snap.Percent != 25 {
		t.Fatalf("percent = %v, want 25", snap.Percent)
	}
	if snap.Speed != 250 {
		t.Fatalf("speed = %v, want 250", snap.Speed)
	}
	if !snap.ETAKnown || snap.ETA != 3*time.Second {
		t.Fatalf("eta = %v known=%v, want 3s", snap.ETA, snap.ETAKnown)
	}
	if snap.ChunksDone != 1 || snap.ChunksTotal != 4 {
		t.Fatalf("chunks = %d/%d", snap.ChunksDone, snap.ChunksTotal)
	}
	if snap.Complete {
		t.Fatal("unexpected complete snapshot")
	}
}

func TestTrackerResumeSpeedIgnoresRecoveredBytes(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	tr := NewTracker(1000, 500, start)
	tr.Add(100)
	snap := tr.SnapshotAt(start.Add(time.Second))
	if snap.Bytes != 600 || snap.Percent != 60 {
		t.Fatalf("bytes = %d percent = %v", snap.Bytes, snap.Percent)
	}
	if snap.Speed != 100 {
		t.Fatalf("speed = %v, want only newly transferred bytes", snap.Speed)
	}
	if snap.ETA != 4*time.Second {
		t.Fatalf("eta = %v, want 4s", snap.ETA)
	}
}

func TestTrackerUnknownTotalAndComplete(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	unknown := NewTracker(0, 0, start)
	unknown.Add(10)
	if s := unknown.SnapshotAt(start.Add(time.Second)); s.ETAKnown || s.Complete || s.Percent != 0 {
		t.Fatalf("unknown total snapshot = %+v", s)
	}

	done := NewTracker(10, 0, start)
	done.Add(10)
	s := done.SnapshotAt(start.Add(time.Second))
	if !s.Complete || s.ETAKnown || s.Percent != 100 {
		t.Fatalf("complete snapshot = %+v", s)
	}
}

func TestTrackerRollback(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	tr := NewTracker(100, 0, start)
	tr.Add(40)
	tr.Rollback(15)
	s := tr.SnapshotAt(start.Add(time.Second))
	if s.Bytes != 25 || s.Speed != 25 {
		t.Fatalf("after rollback = %+v", s)
	}
}

func TestTrackerRollbackFloorsAtZero(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	tr := NewTracker(100, 0, start)
	tr.Add(10)
	tr.Rollback(40)
	if tr.Done() != 0 || tr.Transferred() != 0 {
		t.Fatalf("done=%d transferred=%d", tr.Done(), tr.Transferred())
	}
	s := tr.SnapshotAt(start.Add(time.Second))
	if s.Bytes < 0 || s.Speed < 0 || s.Percent < 0 {
		t.Fatalf("negative snapshot = %+v", s)
	}
}

func TestFormatETA(t *testing.T) {
	cases := []struct {
		d    time.Duration
		want string
	}{
		{0, "0s"},
		{400 * time.Millisecond, "0s"},
		{45 * time.Second, "45s"},
		{2*time.Minute + 5*time.Second, "2m05s"},
		{time.Hour + 2*time.Minute + 3*time.Second, "1h02m03s"},
	}
	for _, tt := range cases {
		if got := formatETA(tt.d); got != tt.want {
			t.Errorf("formatETA(%s) = %q, want %q", tt.d, got, tt.want)
		}
	}
}

func TestTrackerConcurrentAddAndSnapshot(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	tr := NewTracker(1_000_000, 0, start)
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 500; j++ {
				tr.Add(1)
				_ = tr.SnapshotAt(start.Add(time.Duration(j) * time.Millisecond))
			}
		}()
	}
	wg.Wait()
	if got := tr.Done(); got != 8000 {
		t.Fatalf("done = %d, want 8000", got)
	}
	if got := tr.Transferred(); got != 8000 {
		t.Fatalf("transferred = %d, want 8000", got)
	}
}

func TestSnapshotStringIsANSIFree(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	tr := NewTracker(1<<20, 0, start)
	tr.Add(256 << 10)
	s := tr.SnapshotAt(start.Add(time.Second)).String()
	if strings.Contains(s, "\x1b") {
		t.Fatalf("snapshot contains ANSI: %q", s)
	}
	if !strings.Contains(s, "%") || !strings.Contains(s, "ETA") {
		t.Fatalf("snapshot missing fields: %q", s)
	}
	named := tr.SnapshotAt(start.Add(time.Second))
	named.Path = "/var/models/model-Q8_0.gguf"
	text := named.String()
	if !strings.Contains(text, "model-Q8_0.gguf") {
		t.Fatalf("snapshot missing file name: %q", text)
	}
	if strings.Contains(text, "token=") || strings.Contains(text, "hf_") {
		t.Fatalf("snapshot leaked a secret: %q", text)
	}
}

func TestFormatBytes(t *testing.T) {
	cases := map[int64]string{
		0:       "0 B",
		512:     "512 B",
		1024:    "1.0 KiB",
		1536:    "1.5 KiB",
		1 << 20: "1.0 MiB",
		3 << 30: "3.0 GiB",
		-1:      "0 B",
		2500000: "2.4 MiB",
	}
	for in, want := range cases {
		if got := FormatBytes(in); got != want {
			t.Errorf("FormatBytes(%d) = %q, want %q", in, got, want)
		}
	}
}
