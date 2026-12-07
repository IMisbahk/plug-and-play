package proxy

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

func TestUsageQueueFlushesAndCountsFailures(t *testing.T) {
	var mu sync.Mutex
	var got []UsageRecord
	d := newUsageDispatcher(UsageSinkFunc(func(context.Context, UsageRecord) error {
		mu.Lock()
		got = append(got, UsageRecord{RequestID: 1})
		mu.Unlock()
		return nil
	}), 8)
	d.enqueue(UsageRecord{RequestID: 1, KeyID: "k"})
	d.enqueue(UsageRecord{RequestID: 1, KeyID: "k"})
	d.close()
	mu.Lock()
	n := len(got)
	mu.Unlock()
	if n != 2 {
		t.Fatalf("flushed %d", n)
	}

	fail := newUsageDispatcher(UsageSinkFunc(func(context.Context, UsageRecord) error {
		return errors.New("ledger unavailable")
	}), 1)
	fail.enqueue(UsageRecord{RequestID: 2})
	fail.close()
	if fail.failed.Load() != 1 {
		t.Fatalf("failed %d", fail.failed.Load())
	}
}

func TestUsageQueueDropsWhenSinkBlocks(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var once sync.Once
	d := newUsageDispatcher(UsageSinkFunc(func(context.Context, UsageRecord) error {
		once.Do(func() { close(started) })
		<-release
		return nil
	}), 1)
	d.enqueue(UsageRecord{RequestID: 1})
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("usage worker did not start")
	}
	d.enqueue(UsageRecord{RequestID: 2})
	d.enqueue(UsageRecord{RequestID: 3})
	if d.dropped.Load() != 1 {
		t.Fatalf("dropped %d", d.dropped.Load())
	}
	close(release)
	d.close()
}
