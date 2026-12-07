package cli

import (
	"context"
	"fmt"
	"math"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/IMisbahk/plug-and-play/internal/keys"
	"github.com/IMisbahk/plug-and-play/internal/proxy"
	"github.com/spf13/cobra"
)

func usage(r proxy.UsageRecord) keys.Usage {
	return keys.Usage{Requests: 1, PromptTokens: r.InputTokens, CompletionTokens: r.OutputTokens}
}
func nonnegative(v float64) int64 {
	if v <= 0 {
		return 0
	}
	return int64(math.Floor(v))
}
func (a *app) proxyConfig(ctx context.Context, upstream []string, addr, secret string) (proxy.Config, *keys.Store, error) {
	store, e := a.store()
	if e != nil {
		return proxy.Config{}, nil, e
	}
	m, e := keys.NewManager(ctx, store)
	if e != nil {
		store.Close()
		return proxy.Config{}, nil, e
	}
	specs := make([]proxy.UpstreamSpec, len(upstream))
	for i, u := range upstream {
		specs[i] = proxy.UpstreamSpec{ID: fmt.Sprintf("worker-%d", i+1), URL: u}
	}
	sock, e := a.sock()
	if e != nil {
		store.Close()
		return proxy.Config{}, nil, e
	}
	d, e := a.dir()
	if e != nil {
		store.Close()
		return proxy.Config{}, nil, e
	}
	if e = os.MkdirAll(d, 0700); e != nil {
		store.Close()
		return proxy.Config{}, nil, e
	}
	auth := proxy.AuthFunc(func(_ context.Context, token string) (proxy.Principal, error) {
		k, ok := m.Authenticate(token)
		if !ok {
			return proxy.Principal{}, proxy.ErrUnauthorized
		}
		return proxy.Principal{KeyID: k.ID, Name: k.Name}, nil
	})
	limiter := proxy.LimiterFunc(func(ctx context.Context, p proxy.Principal, n int64) (proxy.Decision, error) {
		k, e := m.GetKey(ctx, p.KeyID)
		if e != nil {
			return proxy.Decision{}, e
		}
		v, e := m.Allow(ctx, k, n)
		if e != nil {
			return proxy.Decision{}, e
		}
		return proxy.Decision{Allowed: v.Allowed, RetryAfter: v.RetryAfter, Reason: string(v.Reason), LimitRequests: int64(k.RPM), LimitTokens: int64(k.TPM), RemainingRequests: nonnegative(v.RPMRemaining), RemainingTokens: nonnegative(v.TPMRemaining), Reservation: proxy.Reservation{ID: string(v.Reservation.ID), KeyID: v.Reservation.KeyID, Estimate: v.Reservation.Estimate}}, nil
	})
	settler := proxy.SettlerFuncs{ReconcileFn: func(ctx context.Context, r proxy.Reservation, u proxy.UsageRecord) error {
		return m.Reconcile(ctx, keys.ReservationID(r.ID), usage(u))
	}, ReleaseFn: func(_ context.Context, r proxy.Reservation) error { return m.Release(keys.ReservationID(r.ID)) }}
	sink := proxy.UsageSinkFunc(func(ctx context.Context, u proxy.UsageRecord) error {
		k, e := m.GetKey(ctx, u.KeyID)
		if e != nil {
			return e
		}
		return m.RecordUsage(ctx, k, usage(u))
	})
	return proxy.Config{Addr: addr, Upstreams: specs, Authenticator: auth, Limiter: limiter, Settler: settler, UsageSink: sink, UpstreamAPIKey: secret, SocketPath: sock, ReloadKeys: m.Refresh}, store, nil
}
func (a *app) registerProxy(root *cobra.Command) {
	var addr string
	var upstream []string
	cmd := &cobra.Command{Use: "proxy", Short: "Run the loopback telemetry proxy", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		ctx, stop := signal.NotifyContext(c.Context(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		cfg, s, e := a.proxyConfig(ctx, upstream, addr, os.Getenv("PNP_LLAMA_API_KEY"))
		if e != nil {
			return e
		}
		defer s.Close()
		p, e := proxy.New(cfg)
		if e != nil {
			return e
		}
		if e = p.Start(ctx); e != nil {
			return e
		}
		if e = a.output(c, map[string]string{"listening": p.Addr()}); e != nil {
			return e
		}
		<-ctx.Done()
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return p.Shutdown(shutdown)
	}}
	cmd.Flags().StringVar(&addr, "listen", "127.0.0.1:8081", "loopback listening address")
	cmd.Flags().StringSliceVar(&upstream, "upstream", []string{"http://127.0.0.1:9931"}, "llama-server URLs")
	root.AddCommand(cmd)
}
