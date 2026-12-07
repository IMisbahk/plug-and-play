package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/IMisbahk/plug-and-play/internal/hw"
	"github.com/IMisbahk/plug-and-play/internal/keys"
	"github.com/IMisbahk/plug-and-play/internal/proxy"
	"github.com/IMisbahk/plug-and-play/internal/tui"
	"github.com/IMisbahk/plug-and-play/internal/tui/top"
	"github.com/spf13/cobra"
)

type cockpit struct{ a *app }

func dur(ms float64) time.Duration { return time.Duration(ms * float64(time.Millisecond)) }
func latency(p proxy.Percentiles) top.LatencyStats {
	return top.LatencyStats{P50: dur(p.P50Ms), P95: dur(p.P95Ms), P99: dur(p.P99Ms), Count: p.Count}
}
func (x cockpit) Snapshot(ctx context.Context) (top.Snapshot, error) {
	resp, e := x.a.control(ctx, http.MethodGet, "/v1/telemetry")
	if e != nil {
		return top.Snapshot{}, e
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return top.Snapshot{}, fmt.Errorf("telemetry: %s", resp.Status)
	}
	var t proxy.Telemetry
	if e = json.NewDecoder(resp.Body).Decode(&t); e != nil {
		return top.Snapshot{}, e
	}
	s := top.Snapshot{At: time.Now(), Proxy: top.ProxyInfo{Addr: t.Addr, Uptime: time.Duration(t.Metrics.UptimeSeconds * float64(time.Second))}, Percentiles: map[top.Window]top.PercentileSet{}}
	for _, w := range []top.Window{top.Window5m, top.Window1h, top.WindowAll} {
		p := t.Windows[w.String()]
		s.Percentiles[w] = top.PercentileSet{TTFT: latency(p.TTFT), E2E: latency(p.E2E), Requests: p.E2E.Count}
	}
	for _, u := range t.Upstreams {
		s.Proxy.Upstreams = append(s.Proxy.Upstreams, top.Upstream{Name: u.ID, Healthy: u.Healthy, Inflight: int(u.InFlight)})
	}
	for _, r := range t.Metrics.Recent {
		s.Requests = append(s.Requests, top.RequestRecord{ID: strconv.FormatUint(r.ID, 10), At: r.At, Model: r.Model, KeyName: r.KeyID, Status: r.Status, TTFT: dur(r.TTFTMs), Latency: dur(r.DurationMs), TokIn: int(r.InputTokens), TokOut: int(r.OutputTokens), Stream: r.Stream, Upstream: r.Upstream, Path: r.Path, Reason: r.Error})
	}
	if t.Scrape != nil {
		s.SlotsError = t.Scrape.SlotsError
		for _, slot := range t.Scrape.Slots {
			state := slot.State
			if slot.IsProcessing {
				state = "processing"
			}
			s.Slots = append(s.Slots, top.SlotRecord{ID: slot.ID, State: state, CtxUsed: slot.NPast, CtxTotal: slot.NCtx})
		}
	}
	profile, probeErr := hw.Probe(ctx)
	if probeErr == nil {
		s.Hardware.RAMTotal, s.Hardware.RAMUsed = profile.Memory.Total, profile.Memory.Used
		for _, g := range profile.GPUs {
			s.Hardware.GPUs = append(s.Hardware.GPUs, top.GPUInfo{Name: g.Name, VRAMTotal: g.MemoryTotal, VRAMUsed: g.MemoryUsed})
		}
		if len(profile.Disks) > 0 {
			s.Hardware.DiskTotal, s.Hardware.DiskFree = profile.Disks[0].Total, profile.Disks[0].Available
		}
	}
	logs, logErr := x.a.control(ctx, http.MethodGet, "/v1/logs")
	if logErr == nil {
		var entries proxy.LogsResponse
		if logs.StatusCode == http.StatusOK && json.NewDecoder(logs.Body).Decode(&entries) == nil {
			for _, entry := range entries.Events {
				s.Logs = append(s.Logs, top.LogEntry{At: entry.At, Level: entry.Level, Source: "proxy", Message: entry.Message})
			}
		}
		logs.Body.Close()
	}
	store, e := x.a.store()
	if e != nil {
		return s, e
	}
	defer store.Close()
	ks, e := store.ListKeys(ctx)
	if e != nil {
		return s, e
	}
	for _, k := range ks {
		s.Keys = append(s.Keys, keyRecord(k))
	}
	return s, nil
}
func keyRecord(k keys.Key) top.KeyRecord {
	return top.KeyRecord{ID: k.ID, Name: k.Name, Prefix: k.Prefix, Created: k.CreatedAt, RPM: k.RPM, TPM: k.TPM, Revoked: k.Revoked()}
}
func (x cockpit) MintKey(ctx context.Context, s top.KeySpec) (top.MintedKey, error) {
	store, e := x.a.store()
	if e != nil {
		return top.MintedKey{}, e
	}
	defer store.Close()
	k, e := store.CreateKey(ctx, keys.CreateRequest{Name: s.Name, RPM: s.RPM, TPM: s.TPM})
	if e != nil {
		return top.MintedKey{}, e
	}
	if e = x.a.reload(ctx); e != nil {
		return top.MintedKey{}, e
	}
	return top.MintedKey{KeyRecord: keyRecord(k.Key), Secret: k.Secret}, nil
}
func (x cockpit) RevokeKey(ctx context.Context, id string) error {
	store, e := x.a.store()
	if e != nil {
		return e
	}
	defer store.Close()
	if e = store.RevokeKey(ctx, id); e != nil {
		return e
	}
	return x.a.reload(ctx)
}
func (a *app) registerTop(root *cobra.Command) {
	root.AddCommand(&cobra.Command{Use: "top", Short: "Open the telemetry cockpit", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		if !tui.Interactive(a.json, os.Stdin, os.Stdout) {
			return fmt.Errorf("top requires an interactive terminal")
		}
		src := cockpit{a}
		_, e := tea.NewProgram(top.New(src, top.WithKeyAdmin(src))).Run()
		return e
	}})
}
