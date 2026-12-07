// Package proxy implements the loopback multi-tenant inference proxy that sits
// between Caddy/Open WebUI and one or more llama-server upstreams.
//
// The package deliberately depends on small local interfaces instead of
// concrete types from sibling packages. internal/keys is owned by a different
// agent and is adapted in the CLI layer. Manager methods do not match these
// interfaces directly:
//
//	proxy.New(proxy.Config{
//	    Addr: proxy.DefaultAddr,
//	    Upstreams: []proxy.UpstreamSpec{{ID: "local", URL: "http://127.0.0.1:9931"}},
//	    UpstreamAPIKey: internalKey,
//	    SocketPath: socketPath,
//	    Authenticator: proxy.AuthFunc(func(ctx context.Context, token string) (proxy.Principal, error) {
//	        key, ok := manager.Authenticate(token)
//	        if !ok {
//	            return proxy.Principal{}, proxy.ErrUnauthorized
//	        }
//	        return proxy.Principal{KeyID: key.ID, Name: key.Name}, nil
//	    }),
//	    Limiter: proxy.LimiterFunc(func(ctx context.Context, principal proxy.Principal, estimated int64) (proxy.Decision, error) {
//	        // Load keys.Key by principal.KeyID and call the identity-aware Allow.
//	        // Copy the returned reservation ID onto proxy.Decision.Reservation.
//	        // An empty ID means no monthly hold. Do not pass negative sentinels.
//	        return proxy.Decision{Allowed: true}, nil
//	    }),
//	    Settler: proxy.SettlerFuncs{
//	        ReconcileFn: func(ctx context.Context, reservation proxy.Reservation, record proxy.UsageRecord) error {
//	            // keys.Reconcile(ctx, reservation.ID, usage) for this ID only.
//	            return nil
//	        },
//	        ReleaseFn: func(ctx context.Context, reservation proxy.Reservation) error {
//	            // keys.Release(reservation.ID) for this ID only.
//	            return nil
//	        },
//	    },
//	    ReloadKeys: manager.Refresh,
//	})
//
// Do not adapt a FIFO keys.Release(keyID) or a RecordUsage that drops the oldest
// hold. Those methods attribute one request's usage to a different in-flight
// reservation when completions return out of order. Allow must return the
// reservation ID for every hold it creates. Reconcile and Release must touch
// only that ID, be idempotent for an unknown ID, and leave the hold in place
// when Reconcile returns an error. The proxy settles on the request goroutine
// with a detached context, exactly once, and does not send held reservations
// through the droppable usage queue.
//
// Authentication, revocation, RPM/TPM accounting, and the SQLite usage ledger
// remain owned by internal/keys. The proxy only enforces the decision returned
// by those interfaces and never logs bearer tokens, request bodies, or
// Authorization headers. Responses stream without whole-body buffering, and
// all control-plane payloads are deterministic JSON with no ANSI escapes.
package proxy
