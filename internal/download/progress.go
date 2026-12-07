package download

import (
	"fmt"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"
)

// Snapshot is an immutable view of one file's download progress. It is safe
// to serialize as JSON and contains no URLs, tokens, or other secrets.
// DownloadAll identifies the file with Path so concurrent shard callbacks
// stay attributable. The CLI should render filepath.Base(Path) and must not
// treat Path as a remote URL.
type Snapshot struct {
	Path        string        `json:"path,omitempty"`
	Bytes       int64         `json:"bytes"`
	Total       int64         `json:"total"`
	Percent     float64       `json:"percent"`
	Speed       float64       `json:"speed_bps"`
	ETA         time.Duration `json:"eta_ns"`
	ETAKnown    bool          `json:"eta_known"`
	Elapsed     time.Duration `json:"elapsed_ns"`
	ChunksDone  int64         `json:"chunks_done"`
	ChunksTotal int64         `json:"chunks_total"`
	Complete    bool          `json:"complete"`
}

// Tracker owns lock-free counters for a single transfer. It is safe for
// concurrent use by all range workers and by an observer polling snapshots.
type Tracker struct {
	total       atomic.Int64
	done        atomic.Int64
	transferred atomic.Int64
	chunksDone  atomic.Int64
	chunksTotal atomic.Int64
	startedAt   time.Time
}

// NewTracker creates a tracker for total bytes of work. alreadyDone counts
// bytes recovered from a resume and does not contribute to measured speed.
func NewTracker(total, alreadyDone int64, startedAt time.Time) *Tracker {
	t := &Tracker{startedAt: startedAt}
	t.total.Store(total)
	if alreadyDone > 0 {
		t.done.Store(alreadyDone)
	}
	return t
}

// SetTotal updates the expected size discovered from the server.
func (t *Tracker) SetTotal(total int64) { t.total.Store(total) }

// SetChunks records the number of already-completed and total chunks.
func (t *Tracker) SetChunks(done, total int64) {
	t.chunksDone.Store(done)
	t.chunksTotal.Store(total)
}

// ChunkDone marks one chunk as complete.
func (t *Tracker) ChunkDone() { t.chunksDone.Add(1) }

// Add records freshly transferred bytes.
func (t *Tracker) Add(n int64) {
	if n <= 0 {
		return
	}
	t.done.Add(n)
	t.transferred.Add(n)
}

// Rollback removes bytes from a failed attempt before they are retried.
// The counters never go negative, so a retried chunk cannot publish a
// backwards progress percent.
func (t *Tracker) Rollback(n int64) {
	if n <= 0 {
		return
	}
	floorSub(&t.done, n)
	floorSub(&t.transferred, n)
}

func floorSub(counter *atomic.Int64, n int64) {
	for {
		current := counter.Load()
		next := current - n
		if next < 0 {
			next = 0
		}
		if counter.CompareAndSwap(current, next) {
			return
		}
	}
}

// Done reports all bytes present in the destination, including resumed bytes.
func (t *Tracker) Done() int64 { return t.done.Load() }

// Transferred reports bytes fetched during this invocation only.
func (t *Tracker) Transferred() int64 { return t.transferred.Load() }

// Snapshot returns a snapshot using the current wall clock.
func (t *Tracker) Snapshot() Snapshot { return t.SnapshotAt(time.Now()) }

// SnapshotAt returns a snapshot at an explicit instant, which keeps tests
// deterministic.
func (t *Tracker) SnapshotAt(now time.Time) Snapshot {
	total := t.total.Load()
	done := t.done.Load()
	if done < 0 {
		done = 0
	}
	if total > 0 && done > total {
		done = total
	}
	transferred := t.transferred.Load()
	if transferred < 0 {
		transferred = 0
	}
	s := Snapshot{
		Bytes:       done,
		Total:       total,
		ChunksDone:  t.chunksDone.Load(),
		ChunksTotal: t.chunksTotal.Load(),
	}
	if total > 0 {
		s.Percent = float64(done) / float64(total) * 100
		s.Complete = done >= total
	}
	elapsed := now.Sub(t.startedAt)
	if elapsed < 0 {
		elapsed = 0
	}
	s.Elapsed = elapsed
	if secs := elapsed.Seconds(); secs > 0 {
		s.Speed = float64(transferred) / secs
	}
	if total > 0 && done < total && s.Speed > 0 {
		remaining := float64(total - done)
		s.ETA = time.Duration(remaining / s.Speed * float64(time.Second))
		s.ETAKnown = true
	}
	return s
}

// String renders a compact, ANSI-free progress line suitable for plain
// terminals, logs, and JSON-adjacent tooling.
func (s Snapshot) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%5.1f%%", s.Percent)
	fmt.Fprintf(&b, "  %s/s", FormatBytes(int64(s.Speed)))
	if s.ETAKnown {
		fmt.Fprintf(&b, "  ETA %s", formatETA(s.ETA))
	} else if s.Complete {
		fmt.Fprintf(&b, "  ETA 0s")
	} else {
		fmt.Fprintf(&b, "  ETA --")
	}
	if base := filepath.Base(s.Path); base != "." && base != string(filepath.Separator) && base != "" {
		fmt.Fprintf(&b, "  %s", base)
	}
	return b.String()
}

// FormatBytes renders a byte count using binary units without color or locale
// dependencies.
func FormatBytes(n int64) string {
	if n < 0 {
		n = 0
	}
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for v := n / unit; v >= unit && exp < 4; v /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(n)/float64(div), "KMGTPE"[exp])
}

func formatETA(d time.Duration) string {
	if d < time.Second {
		return "0s"
	}
	d = d.Round(time.Second)
	if d >= time.Hour {
		return fmt.Sprintf("%dh%02dm%02ds", int(d/time.Hour), int(d/time.Minute)%60, int(d/time.Second)%60)
	}
	if d >= time.Minute {
		return fmt.Sprintf("%dm%02ds", int(d/time.Minute), int(d/time.Second)%60)
	}
	return fmt.Sprintf("%ds", int(d/time.Second))
}
