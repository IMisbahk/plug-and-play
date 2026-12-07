package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

func TestPoolLeastInflightDrainAndFallback(t *testing.T) {
	pool, err := NewPool([]UpstreamSpec{
		{ID: "a", URL: "http://127.0.0.1:9"},
		{ID: "b", URL: "http://127.0.0.1:10"},
	}, PoolOptions{})
	if err != nil {
		t.Fatal(err)
	}
	first := pool.Acquire(nil)
	if first.ID() != "a" {
		t.Fatalf("first %s", first.ID())
	}
	second := pool.Acquire(nil)
	if second.ID() != "b" {
		t.Fatalf("second %s", second.ID())
	}
	second.Release()
	if !pool.Drain("a") {
		t.Fatal("drain")
	}
	third := pool.Acquire(nil)
	if third.ID() != "b" {
		t.Fatalf("after drain %s", third.ID())
	}
	third.Done(http.StatusServiceUnavailable, nil)
	first.Release()
	fallback := pool.Acquire(nil)
	if fallback == nil || fallback.ID() != "b" {
		t.Fatal("expected unhealthy fallback")
	}
	fallback.Release()
	if !pool.Drain("b") {
		t.Fatal("drain b")
	}
	if pool.Acquire(nil) != nil {
		t.Fatal("drained pool still admitted")
	}
	if err := pool.WaitIdle(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestPoolHealthKeepsSecretAndIgnoresClientDeadline(t *testing.T) {
	var got string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Get("Authorization")
		w.WriteHeader(http.StatusNoContent)
	}))
	defer up.Close()
	pool, err := NewPool([]UpstreamSpec{{ID: "local", URL: up.URL}}, PoolOptions{APIKey: "super-secret-key"})
	if err != nil {
		t.Fatal(err)
	}
	pool.CheckNow(context.Background())
	if got != "Bearer super-secret-key" {
		t.Fatalf("auth %q", got)
	}
	raw, _ := json.Marshal(pool.Status())
	if bytesHas(raw, "super-secret-key") {
		t.Fatalf("status leaked secret: %s", raw)
	}
	if !pool.Status()[0].Healthy {
		t.Fatal("expected healthy")
	}
	h := pool.Acquire(nil)
	h.Done(0, context.DeadlineExceeded)
	if !pool.Status()[0].Healthy {
		t.Fatal("client deadline marked upstream unhealthy")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	pool.CheckNow(ctx)
	if !pool.Status()[0].Healthy {
		t.Fatal("canceled health check cleared health")
	}
}

func TestPoolRejectsBadSpecs(t *testing.T) {
	if _, err := NewPool(nil, PoolOptions{}); err == nil {
		t.Fatal("empty pool")
	}
	if _, err := NewPool([]UpstreamSpec{{ID: "a", URL: "http://user:pw@127.0.0.1:1"}}, PoolOptions{}); err == nil {
		t.Fatal("userinfo")
	}
	if _, err := NewPool([]UpstreamSpec{{ID: "a", URL: "http://127.0.0.1:1"}, {ID: "a", URL: "http://127.0.0.1:2"}}, PoolOptions{}); err == nil {
		t.Fatal("duplicate")
	}
}

func TestPoolConcurrentAcquire(t *testing.T) {
	pool, err := NewPool([]UpstreamSpec{{ID: "a", URL: "http://127.0.0.1:9"}, {ID: "b", URL: "http://127.0.0.1:10"}}, PoolOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			h := pool.Acquire(nil)
			if h != nil {
				time.Sleep(time.Millisecond)
				h.Release()
			}
		}()
	}
	wg.Wait()
	if pool.InFlight() != 0 {
		t.Fatalf("inflight %d", pool.InFlight())
	}
}

func bytesHas(b []byte, s string) bool {
	return len(s) > 0 && len(b) >= len(s) && stringIndex(b, s) >= 0
}

func stringIndex(b []byte, s string) int {
	for i := 0; i+len(s) <= len(b); i++ {
		if string(b[i:i+len(s)]) == s {
			return i
		}
	}
	return -1
}
