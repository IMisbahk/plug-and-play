package bench

import (
	"math"
	"testing"
	"time"
)

func TestBuildDistPercentiles(t *testing.T) {
	if got := buildDist(nil); got.Count != 0 || got.P50MS != 0 {
		t.Fatalf("empty = %+v", got)
	}
	got := buildDist([]float64{10, 20, 30, 40, 100, math.NaN(), -1})
	if got.Count != 5 {
		t.Fatalf("count = %d", got.Count)
	}
	p50, p95, p99 := got.Percentiles()
	if got.MinMS < 9 || got.MinMS > 11 || got.MaxMS < 90 || got.MaxMS > 110 {
		t.Fatalf("range = %+v", got)
	}
	if p50 > p95 || p95 > p99 || p99 > got.MaxMS+0.1 || p50 < got.MinMS-0.1 {
		t.Fatalf("percentiles p50=%v p95=%v p99=%v dist=%+v", p50, p95, p99, got)
	}
}

func TestDurationMS(t *testing.T) {
	if got := durationMS(10 * time.Millisecond); math.Abs(got-10) > 0.001 {
		t.Fatalf("10ms = %v", got)
	}
}
