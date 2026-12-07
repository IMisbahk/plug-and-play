package deploy

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const stackSecret = "sk-pnp-EXAMPLEKEY0123456789"

func publicStack(t *testing.T, dir string, noUI bool) *DockerStack {
	t.Helper()
	cfg := StackConfig{
		Domain:      "example.com",
		Email:       "ops@example.com",
		WebUIAPIKey: stackSecret,
		NoUI:        noUI,
	}
	if noUI {
		cfg.WebUIAPIKey = ""
	}
	stack, err := NewDockerStack(dir, cfg, &scriptedRunner{})
	if err != nil {
		t.Fatal(err)
	}
	return stack
}

func TestDockerPublicSnapshot(t *testing.T) {
	dir := t.TempDir()
	stack := publicStack(t, dir, false)
	files, err := stack.Render()
	if err != nil {
		t.Fatal(err)
	}
	compose := string(files[ComposeFile])
	caddy := string(files[Caddyfile])
	env := string(files[EnvFile])
	if env != "PNP_WEBUI_API_KEY="+stackSecret+"\n" {
		t.Fatalf("env %q", env)
	}
	if strings.Contains(compose, stackSecret) || strings.Contains(caddy, stackSecret) {
		t.Fatal("compose or Caddyfile embedded the API key")
	}
	for _, needle := range []string{
		"\nservices:\n",
		"\n  caddy:\n",
		"\n  open-webui:\n",
		"\nvolumes:\n",
		`"80:80"`,
		`"443:443"`,
		"127.0.0.1:3000:8080",
		"OPENAI_API_BASE_URL=http://host.docker.internal:8081/v1",
		"OPENAI_API_KEY=${PNP_WEBUI_API_KEY}",
		"host.docker.internal:host-gateway",
	} {
		if !strings.Contains(compose, needle) {
			t.Fatalf("compose missing %s\n%s", needle, compose)
		}
	}
	if strings.Contains(compose, "0.0.0.0") {
		t.Fatalf("compose publishes on all interfaces\n%s", compose)
	}
	api := caddy[strings.Index(caddy, "api.example.com {"):]
	if strings.Contains(api, "encode ") {
		t.Fatalf("API site compresses SSE\n%s", api)
	}
	for _, needle := range []string{
		"flush_interval -1",
		"Access-Control-Allow-Origin",
		"Strict-Transport-Security",
		"email ops@example.com",
		"reverse_proxy host.docker.internal:8081",
		"reverse_proxy open-webui:8080",
	} {
		if !strings.Contains(caddy, needle) {
			t.Fatalf("caddy missing %s\n%s", needle, caddy)
		}
	}
	if strings.Count(caddy, "flush_interval -1") != 2 {
		t.Fatalf("flush count\n%s", caddy)
	}
	again, err := stack.Render()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(files[ComposeFile], again[ComposeFile]) || !bytes.Equal(files[Caddyfile], again[Caddyfile]) {
		t.Fatal("render is not deterministic")
	}
	raw, err := stack.MarshalSummaryJSON()
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte(stackSecret)) || !bytes.Contains(raw, []byte("api.example.com")) {
		t.Fatalf("summary %s", raw)
	}
}

func TestDockerLocalAndNoUI(t *testing.T) {
	dir := t.TempDir()
	local, err := NewDockerStack(dir, StackConfig{Local: true, WebUIAPIKey: stackSecret}, &scriptedRunner{})
	if err != nil {
		t.Fatal(err)
	}
	files, err := local.Render()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := files[Caddyfile]; ok {
		t.Fatal("local mode rendered Caddy")
	}
	compose := string(files[ComposeFile])
	if strings.Contains(compose, "caddy:") || strings.Contains(compose, `"80:80"`) || strings.Contains(compose, stackSecret) {
		t.Fatalf("local compose\n%s", compose)
	}
	if !strings.Contains(compose, "127.0.0.1:3000:8080") {
		t.Fatalf("local port\n%s", compose)
	}

	public := publicStack(t, dir, true)
	files, err = public.Render()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := files[EnvFile]; ok {
		t.Fatal("no-ui stack wrote an env file")
	}
	blob := string(files[ComposeFile]) + string(files[Caddyfile])
	if strings.Contains(blob, "open-webui") || strings.Contains(blob, stackSecret) {
		t.Fatalf("no-ui blob\n%s", blob)
	}
	if strings.Count(string(files[Caddyfile]), "flush_interval -1") != 1 {
		t.Fatalf("no-ui caddy\n%s", files[Caddyfile])
	}

	off, err := NewDockerStack(dir, StackConfig{Local: true, NoUI: true}, &scriptedRunner{})
	if err != nil {
		t.Fatal(err)
	}
	files, err = off.Render()
	if err != nil || len(files) != 0 {
		t.Fatalf("disabled render %v %v", files, err)
	}
}

func TestDockerWriteAndDestroy(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "stack")
	runner := &scriptedRunner{}
	stack, err := NewDockerStack(dir, StackConfig{Domain: "example.com", WebUIAPIKey: stackSecret}, runner)
	if err != nil {
		t.Fatal(err)
	}
	if err := stack.Write(); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{ComposeFile, Caddyfile, EnvFile} {
		info, err := os.Stat(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0600 {
			t.Fatalf("%s mode %o", name, info.Mode().Perm())
		}
	}
	parent, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if parent.Mode().Perm() != 0700 {
		t.Fatalf("dir mode %o", parent.Mode().Perm())
	}
	assertNoTemps(t, dir)
	if err := stack.Up(context.Background()); err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(runner.joined(), "\n")
	wantUp := "docker compose --project-directory " + dir + " -f " + filepath.Join(dir, ComposeFile) + " up -d --remove-orphans"
	if !strings.Contains(joined, wantUp) {
		t.Fatalf("up calls\n%s", joined)
	}
	runner.calls = nil
	if err := stack.Destroy(context.Background()); err != nil {
		t.Fatal(err)
	}
	wantDown := "docker compose --project-directory " + dir + " -f " + filepath.Join(dir, ComposeFile) + " down --remove-orphans --volumes"
	if !strings.Contains(strings.Join(runner.joined(), "\n"), wantDown) {
		t.Fatalf("down calls\n%s", strings.Join(runner.joined(), "\n"))
	}
	for _, name := range []string{ComposeFile, Caddyfile, EnvFile} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Fatalf("%s still exists: %v", name, err)
		}
	}
}

func TestDockerScrubsSecret(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "stack")
	runner := &scriptedRunner{fn: func(name string, args []string) ([]byte, error) {
		return []byte("boom " + stackSecret), errors.New("compose failed " + stackSecret)
	}}
	stack, err := NewDockerStack(dir, StackConfig{Local: true, WebUIAPIKey: stackSecret}, runner)
	if err != nil {
		t.Fatal(err)
	}
	err = stack.Up(context.Background())
	if err == nil || strings.Contains(err.Error(), stackSecret) || !strings.Contains(err.Error(), "[redacted]") {
		t.Fatalf("error = %v", err)
	}
}

func TestDockerRejectsBadConfig(t *testing.T) {
	dir := t.TempDir()
	cases := []StackConfig{
		{Domain: "example.com"},
		{Domain: "bad domain", WebUIAPIKey: stackSecret},
		{Domain: "example.com", WebUIAPIKey: stackSecret, ProjectName: "PNP"},
		{Domain: "example.com", WebUIAPIKey: "bad key"},
		{Local: true, ProxyURL: "http://user:secret@127.0.0.1:8081", WebUIAPIKey: stackSecret},
		{Local: true, ProxyURL: "http://127.0.0.1:8081/v1", WebUIAPIKey: stackSecret},
	}
	for _, cfg := range cases {
		_, err := NewDockerStack(dir, cfg, &scriptedRunner{})
		if !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("config %#v error = %v", cfg.ProjectName, err)
		}
		if strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), stackSecret) {
			t.Fatalf("config error leaked: %v", err)
		}
	}
	if _, err := NewDockerStack("relative", StackConfig{Local: true, NoUI: true}, nil); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("relative dir = %v", err)
	}
}

func TestDockerDisableStopsPreviousStack(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "stack")
	runner := &scriptedRunner{}
	first, err := NewDockerStack(dir, StackConfig{Local: true, WebUIAPIKey: stackSecret}, runner)
	if err != nil {
		t.Fatal(err)
	}
	if err := first.Write(); err != nil {
		t.Fatal(err)
	}
	off, err := NewDockerStack(dir, StackConfig{Local: true, NoUI: true}, runner)
	if err != nil {
		t.Fatal(err)
	}
	if err := off.Up(context.Background()); err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(runner.joined(), "\n")
	if !strings.Contains(joined, " down --remove-orphans") || strings.Contains(joined, "--volumes") {
		t.Fatalf("disable calls\n%s", joined)
	}
	if _, err := os.Stat(filepath.Join(dir, ComposeFile)); !os.IsNotExist(err) {
		t.Fatalf("compose remains: %v", err)
	}
}
