package proxy

import (
	"context"
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultUsageQueue = 1024
	usageWriteTimeout = 5 * time.Second
)

// usageDispatcher decouples request serving from SQLite ledger writes. The
// channel is bounded; if the ledger stalls, records are dropped and counted
// rather than blocking inference responses.
type usageDispatcher struct {
	sink    UsageSink
	queue   chan UsageRecord
	done    chan struct{}
	closed  atomic.Bool
	dropped atomic.Int64
	failed  atomic.Int64
	mu      sync.Mutex
	wg      sync.WaitGroup
}

func newUsageDispatcher(sink UsageSink, size int) *usageDispatcher {
	if size <= 0 {
		size = defaultUsageQueue
	}
	d := &usageDispatcher{
		sink:  sink,
		queue: make(chan UsageRecord, size),
		done:  make(chan struct{}),
	}
	d.wg.Add(1)
	go d.run()
	return d
}

func (d *usageDispatcher) enqueue(record UsageRecord) {
	if d == nil || d.sink == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed.Load() {
		d.dropped.Add(1)
		return
	}
	select {
	case d.queue <- record:
	default:
		d.dropped.Add(1)
	}
}

func (d *usageDispatcher) run() {
	defer d.wg.Done()
	for {
		select {
		case record := <-d.queue:
			d.write(record)
		case <-d.done:
			for {
				select {
				case record := <-d.queue:
					d.write(record)
				default:
					return
				}
			}
		}
	}
}

func (d *usageDispatcher) write(record UsageRecord) {
	ctx, cancel := context.WithTimeout(context.Background(), usageWriteTimeout)
	defer cancel()
	if err := d.sink.RecordUsage(ctx, record); err != nil {
		d.failed.Add(1)
	}
}

func (d *usageDispatcher) close() {
	if d == nil {
		return
	}
	d.mu.Lock()
	if !d.closed.Swap(true) {
		close(d.done)
	}
	d.mu.Unlock()
	d.wg.Wait()
}
