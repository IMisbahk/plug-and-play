package deploy

import (
	"context"
	"encoding/json"
	"encoding/xml"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

type scriptedRunner struct {
	mu    sync.Mutex
	calls [][]string
	fn    func(name string, args []string) ([]byte, error)
}

func (r *scriptedRunner) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	recorded := append([]string{name}, args...)
	r.calls = append(r.calls, append([]string(nil), recorded...))
	if r.fn == nil {
		return nil, nil
	}
	return r.fn(name, args)
}

func (r *scriptedRunner) joined() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, len(r.calls))
	for i, call := range r.calls {
		out[i] = strings.Join(call, " ")
	}
	return out
}

func testSpec() ServiceSpec {
	return ServiceSpec{
		Name:             "pnp",
		Executable:       "/usr/local/bin/pnp",
		Arguments:        []string{"serve", "hello world", "100%"},
		WorkingDirectory: "/var/lib/pnp",
		Environment:      map[string]string{"LOG_LEVEL": "info"},
		EnvironmentFile:  "/var/lib/pnp/env",
		LogPath:          "/var/log/pnp.log",
	}
}

func TestSystemdUnitSnapshot(t *testing.T) {
	data, err := SystemdUnit(testSpec())
	if err != nil {
		t.Fatal(err)
	}
	want := `[Unit]
Description=Plug-and-Play inference node
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart="/usr/local/bin/pnp" "serve" "hello world" "100%%"
WorkingDirectory="/var/lib/pnp"
EnvironmentFile=/var/lib/pnp/env
Environment="LOG_LEVEL=info"
Restart=on-failure
RestartSec=2
LimitNOFILE=65536
StandardOutput=append:/var/log/pnp.log
StandardError=append:/var/log/pnp.log

[Install]
WantedBy=default.target
`
	if string(data) != want {
		t.Fatalf("unit:\n%s", data)
	}
	for _, removed := range []string{"no-mmap", "mlock", "defrag-thold"} {
		if strings.Contains(string(data), removed) {
			t.Fatalf("unit contains %s", removed)
		}
	}
}

func TestLaunchdPlist(t *testing.T) {
	spec := testSpec()
	spec.EnvironmentFile = ""
	spec.Restart = "always"
	spec.Arguments = []string{"serve", "a&b<c>"}
	data, err := LaunchdPlist(spec)
	if err != nil {
		t.Fatal(err)
	}
	dec := xml.NewDecoder(strings.NewReader(string(data)))
	for {
		_, err := dec.Token()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	text := string(data)
	for _, needle := range []string{"<key>Label</key>", "<string>com.pnp.pnp</string>", "<string>a&amp;b&lt;c&gt;</string>", "<true/>"} {
		if !strings.Contains(text, needle) {
			t.Fatalf("missing %s in\n%s", needle, text)
		}
	}
	spec.EnvironmentFile = "/var/lib/pnp/env"
	if _, err := LaunchdPlist(spec); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("environment file error = %v", err)
	}
	spec.EnvironmentFile = ""
	spec.Restart = "no"
	data, err = LaunchdPlist(spec)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), "<key>KeepAlive</key>\n<false/>") {
		t.Fatalf("keepalive:\n%s", data)
	}
}

func TestServiceLifecycle(t *testing.T) {
	secret := "sk-pnp-EXAMPLEKEY0123456789"
	home := t.TempDir()
	runner := &scriptedRunner{}
	root := 0
	spec := testSpec()
	spec.EnvironmentFile = ""
	spec.Environment = map[string]string{"LLAMA_API_KEY": secret}
	spec.Arguments = []string{"--api-key", secret}
	svc, err := NewService(spec, &ServiceOptions{
		GOOS:    "linux",
		HomeDir: home,
		UID:     &root,
		Runner:  runner,
	})
	if err != nil {
		t.Fatal(err)
	}
	if svc.UID != 0 {
		t.Fatalf("uid %d", svc.UID)
	}
	if err := svc.Install(context.Background()); err != nil {
		t.Fatal(err)
	}
	path, err := svc.UnitPath()
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatalf("mode %o", info.Mode().Perm())
	}
	body, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(body), secret) {
		t.Fatal("unit file should retain the key")
	}
	runner.fn = func(name string, args []string) ([]byte, error) {
		line := strings.Join(args, " ")
		if strings.Contains(line, "is-active") {
			return []byte("active\n"), nil
		}
		if strings.Contains(line, "start") {
			return []byte("boom " + secret), fmtError(secret)
		}
		return nil, nil
	}
	err = svc.Start(context.Background())
	if err == nil || strings.Contains(err.Error(), secret) {
		t.Fatalf("start error leaked or succeeded: %v", err)
	}
	runner.fn = func(name string, args []string) ([]byte, error) {
		return []byte("active\nsecret=" + secret), nil
	}
	status, err := svc.Status(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(status)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), secret) || !status.Running || status.Detail != "active" {
		t.Fatalf("status %s running %v", raw, status.Running)
	}

	runner.calls = nil
	runner.fn = func(name string, args []string) ([]byte, error) {
		line := strings.Join(args, " ")
		if strings.Contains(line, " stop ") || strings.Contains(line, " disable ") {
			return []byte("not loaded"), &ExitError{Command: name, Code: 4, Err: errors.New("exit status 4")}
		}
		return nil, nil
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := svc.Uninstall(context.Background()); err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(runner.joined(), "\n")
	for _, needle := range []string{"systemctl --user stop pnp.service", "systemctl --user disable pnp.service", "systemctl --user daemon-reload"} {
		if !strings.Contains(joined, needle) {
			t.Fatalf("missing %s in\n%s", needle, joined)
		}
	}
}

func TestLaunchdStatusHidesSecrets(t *testing.T) {
	secret := "sk-pnp-EXAMPLEKEY0123456789"
	home := t.TempDir()
	runner := &scriptedRunner{fn: func(name string, args []string) ([]byte, error) {
		if name == "launchctl" && len(args) > 0 && args[0] == "print" {
			return []byte("state = running\nenv=" + secret + "\n"), nil
		}
		return nil, nil
	}}
	spec := ServiceSpec{
		Name:        "pnp",
		Executable:  "/usr/local/bin/pnp",
		Arguments:   []string{"serve"},
		Environment: map[string]string{"LLAMA_API_KEY": secret},
	}
	svc, err := NewService(spec, &ServiceOptions{GOOS: "darwin", HomeDir: home, Runner: runner})
	if err != nil {
		t.Fatal(err)
	}
	path, err := svc.UnitPath()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("plist"), 0600); err != nil {
		t.Fatal(err)
	}
	status, err := svc.Status(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(status)
	if !status.Running || status.Detail != "running" || strings.Contains(string(raw), secret) {
		t.Fatalf("status %s", raw)
	}
	runner.calls = nil
	if err := svc.Stop(context.Background()); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(runner.joined(), "\n"), "launchctl kill SIGTERM gui/") {
		t.Fatalf("stop calls %v", runner.joined())
	}
}

func TestServiceRejectsUnsupported(t *testing.T) {
	home := t.TempDir()
	spec := ServiceSpec{Name: "pnp", Executable: "/usr/local/bin/pnp"}
	if _, err := NewService(spec, &ServiceOptions{GOOS: "windows", HomeDir: home}); err == nil {
		t.Fatal("expected unsupported platform")
	}
	bad := -1
	if _, err := NewService(spec, &ServiceOptions{GOOS: "linux", HomeDir: home, UID: &bad}); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("uid error = %v", err)
	}
	if _, err := NewService(ServiceSpec{Name: "pnp", Executable: "pnp"}, &ServiceOptions{GOOS: "linux", HomeDir: home}); !errors.Is(err, ErrInvalidConfig) {
		t.Fatal("expected relative executable error")
	}
}

func fmtError(secret string) error {
	return errors.New("start failed " + secret)
}
