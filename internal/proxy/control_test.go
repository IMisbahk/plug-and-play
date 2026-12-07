package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestControlRoutesRedactAndRejectMethods(t *testing.T) {
	ctl, err := NewControl(ControlOptions{
		SocketPath: filepath.Join(t.TempDir(), "pnp.sock"),
		Now:        func() time.Time { return time.Unix(1, 0).UTC() },
		Telemetry: func(_ context.Context, window string) (Telemetry, error) {
			switch window {
			case Window5m, Window1h, WindowAll:
				return Telemetry{}, nil
			default:
				return Telemetry{}, fmt.Errorf("%w: %q", ErrInvalidWindow, window)
			}
		},
		Reload: func(context.Context) error {
			return errors.New("boom sk-pnp-SUPERSECRET")
		},
		Logs: func(int) (LogsResponse, error) {
			return LogsResponse{
				Events:   []LogEntry{{Message: "saw sk-pnp-SUPERSECRET"}},
				Requests: []RequestRecord{{Path: "/v1/chat", Error: "sk-pnp-SUPERSECRET"}},
			}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	bad := httptest.NewRecorder()
	ctl.Handler().ServeHTTP(bad, httptest.NewRequest(http.MethodPost, "/v1/telemetry", nil))
	if bad.Code != http.StatusMethodNotAllowed {
		t.Fatalf("telemetry method %d", bad.Code)
	}
	win := httptest.NewRecorder()
	ctl.Handler().ServeHTTP(win, httptest.NewRequest(http.MethodGet, "/v1/telemetry?window=sk-pnp-SUPERSECRET", nil))
	if win.Code != http.StatusBadRequest || bytes.Contains(win.Body.Bytes(), []byte("sk-pnp-")) {
		t.Fatalf("window %d %s", win.Code, win.Body.String())
	}
	reload := httptest.NewRecorder()
	ctl.Handler().ServeHTTP(reload, httptest.NewRequest(http.MethodPost, "/v1/keys/reload", nil))
	if reload.Code != http.StatusInternalServerError || bytes.Contains(reload.Body.Bytes(), []byte("sk-pnp-")) || bytes.Contains(reload.Body.Bytes(), []byte{0x1b}) {
		t.Fatalf("reload %d %s", reload.Code, reload.Body.String())
	}
	logs := httptest.NewRecorder()
	ctl.Handler().ServeHTTP(logs, httptest.NewRequest(http.MethodGet, "/v1/logs", nil))
	if logs.Code != http.StatusOK || bytes.Contains(logs.Body.Bytes(), []byte("sk-pnp-")) {
		t.Fatalf("logs %s", logs.Body.String())
	}
}

func TestControlSocketPermissions(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "pnp.sock")
	ctl, err := NewControl(ControlOptions{
		SocketPath: path,
		Telemetry: func(context.Context, string) (Telemetry, error) {
			return Telemetry{Window: Window5m}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := ctl.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ctl.Close() })
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Fatalf("mode %o", fi.Mode().Perm())
	}
	client := &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
		var d net.Dialer
		return d.DialContext(ctx, "unix", path)
	}}}
	resp, err := client.Get("http://pnp/v1/telemetry")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	var payload Telemetry
	if err := json.Unmarshal(body, &payload); err != nil || payload.Window != Window5m {
		t.Fatalf("payload %s %v", body, err)
	}
	if bytes.Contains(body, []byte{0x1b}) {
		t.Fatal("ansi")
	}
}

func TestControlStaleAndBusySocket(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "pnp.sock")
	ln, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	busy, err := NewControl(ControlOptions{SocketPath: path, Telemetry: func(context.Context, string) (Telemetry, error) {
		return Telemetry{}, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	if err := busy.Start(); err == nil {
		_ = busy.Close()
		t.Fatal("expected busy socket")
	}
	_ = ln.Close()
	stale, err := NewControl(ControlOptions{SocketPath: path, Telemetry: func(context.Context, string) (Telemetry, error) {
		return Telemetry{}, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	if err := stale.Start(); err != nil {
		t.Fatal(err)
	}
	if err := stale.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("nope"), 0o600); err != nil {
		t.Fatal(err)
	}
	blocked, err := NewControl(ControlOptions{SocketPath: path, Telemetry: func(context.Context, string) (Telemetry, error) {
		return Telemetry{}, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	if err := blocked.Start(); err == nil {
		_ = blocked.Close()
		t.Fatal("expected non-socket path to fail")
	}
}
