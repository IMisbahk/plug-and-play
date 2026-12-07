package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"sync"
	"testing"
	"time"
)

type testClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *testClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *testClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func TestMetricsPercentilesAndRing(t *testing.T) {
	clock := &testClock{t: time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)}
	m := newMetrics(clock.Now)
	for i := 0; i < 100; i++ {
		m.Observe(RequestRecord{ID: uint64(i + 1), Status: 200, ttftUS: 20_000, tpotUS: 1_000, durationUS: 30_000, OutputTokens: 1, UsageReported: true})
	}
	snap, err := m.Snapshot(Window5m)
	if err != nil {
		t.Fatal(err)
	}
	near(t, snap.TTFT.P50Ms, 20)
	near(t, snap.TTFT.P95Ms, 20)
	near(t, snap.TTFT.P99Ms, 20)
	near(t, snap.E2E.P50Ms, 30)
	if snap.TTFT.Count != 100 || snap.Requests != 100 {
		t.Fatalf("counts %+v requests %d", snap.TTFT, snap.Requests)
	}
	if math.IsNaN(snap.TTFT.P50Ms) || math.IsInf(snap.TPOT.P99Ms, 0) {
		t.Fatalf("non-finite %+v", snap.TTFT)
	}
	for i := 0; i < 5; i++ {
		m.Observe(RequestRecord{ID: uint64(101 + i), Status: 200})
	}
	recent := m.Recent(100)
	if len(recent) != 100 || recent[0].ID != 6 || recent[len(recent)-1].ID != 105 {
		t.Fatalf("ring %d first %d last %d", len(recent), recent[0].ID, recent[len(recent)-1].ID)
	}
	raw, err := json.Marshal(snap)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte{0x1b}) {
		t.Fatal("ansi in metrics json")
	}
}

func TestMetricsWindowExpiry(t *testing.T) {
	clock := &testClock{t: time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)}
	m := newMetrics(clock.Now)
	m.Observe(RequestRecord{Status: 200, ttftUS: 5_000, durationUS: 8_000, OutputTokens: 2, UsageReported: false})
	clock.Advance(4 * time.Minute)
	five, err := m.Snapshot(Window5m)
	if err != nil || five.TTFT.Count != 1 {
		t.Fatalf("4m %+v %v", five.TTFT, err)
	}
	clock.Advance(2 * time.Minute)
	five, err = m.Snapshot(Window5m)
	if err != nil || five.TTFT.Count != 0 {
		t.Fatalf("6m %+v %v", five.TTFT, err)
	}
	hour, err := m.Snapshot(Window1h)
	if err != nil || hour.TTFT.Count != 1 || hour.E2E.Count != 1 {
		t.Fatalf("1h %+v e2e %+v %v", hour.TTFT, hour.E2E, err)
	}
	all, err := m.Snapshot(WindowAll)
	if err != nil || all.TTFT.Count != 1 {
		t.Fatalf("all %+v %v", all.TTFT, err)
	}
	if all.UsageMissing != 1 {
		t.Fatalf("usage missing %d", all.UsageMissing)
	}
	if _, err := m.Snapshot("nope"); !errors.Is(err, ErrInvalidWindow) {
		t.Fatalf("window err %v", err)
	}
}

func TestMetricsConcurrentObserve(t *testing.T) {
	m := NewMetrics()
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			m.Observe(RequestRecord{Status: 200, ttftUS: 1000, Error: "sk-pnp-LEAKED"})
		}()
	}
	wg.Wait()
	snap, err := m.Snapshot(WindowAll)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Requests != 32 || snap.TTFT.Count != 32 {
		t.Fatalf("%+v", snap)
	}
	for _, rec := range snap.Recent {
		if bytes.Contains([]byte(rec.Error), []byte("sk-pnp-")) {
			t.Fatalf("secret in ring: %s", rec.Error)
		}
	}
}

func TestMetricsPercentileOrder(t *testing.T) {
	m := newMetrics(time.Now)
	for i := 0; i < 90; i++ {
		m.Observe(RequestRecord{Status: 200, ttftUS: 10_000})
	}
	for i := 0; i < 10; i++ {
		m.Observe(RequestRecord{Status: 200, ttftUS: 50_000})
	}
	snap, err := m.Snapshot(WindowAll)
	if err != nil {
		t.Fatal(err)
	}
	if snap.TTFT.P99Ms < snap.TTFT.P95Ms || snap.TTFT.P95Ms < snap.TTFT.P50Ms {
		t.Fatalf("order %+v", snap.TTFT)
	}
	near(t, snap.TTFT.P50Ms, 10)
	near(t, snap.TTFT.P99Ms, 50)
}

func near(t *testing.T, got, want float64) {
	t.Helper()
	tol := math.Max(0.05, math.Abs(want)*0.02)
	if math.Abs(got-want) > tol {
		t.Fatalf("got %v want %v tol %v", got, want, tol)
	}
}
