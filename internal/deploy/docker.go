package deploy

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"text/template"
)

const (
	// ComposeFile is the generated Compose file name.
	ComposeFile = "docker-compose.yml"
	// Caddyfile is the generated Caddy configuration name.
	Caddyfile = "Caddyfile"
	// EnvFile is the generated Compose environment file name.
	EnvFile = ".env"
)

//go:embed templates/Caddyfile.tpl templates/docker-compose.yml.tpl
var stackTemplateFS embed.FS

var stackTemplates = template.Must(template.New("deploy").
	Option("missingkey=error").
	ParseFS(stackTemplateFS, "templates/*.tpl"))

// StackConfig configures the Caddy + Open WebUI Docker stack.
type StackConfig struct {
	ProjectName string
	// Domain is the root domain; chat and api subdomains are derived when the
	// corresponding explicit override is empty.
	Domain     string
	ChatDomain string
	APIDomain  string
	Email      string

	Local bool
	NoUI  bool

	// ProxyURL is reachable from inside the Compose network. The default is
	// the host loopback exposed through host.docker.internal.
	ProxyURL      string
	WebUIUpstream string
	CaddyImage    string
	WebUIImage    string

	// WebUIAPIKey is written to a 0600 .env file and injected into Open WebUI.
	// It is never embedded in Compose, the Caddyfile, or errors.
	WebUIAPIKey string

	proxyUpstream string
}

// DockerStack renders, starts, and destroys the containerized edge stack.
type DockerStack struct {
	Runner CommandRunner
	Dir    string
	Config StackConfig
}

// NewDockerStack validates configuration and returns a stack rooted at dir.
func NewDockerStack(dir string, cfg StackConfig, runner CommandRunner) (*DockerStack, error) {
	if dir == "" || !filepath.IsAbs(dir) {
		return nil, invalid("docker stack directory must be an absolute path")
	}
	if runner == nil {
		runner = ExecRunner{}
	}
	stack := &DockerStack{Runner: runner, Dir: dir, Config: cfg}
	normalized, err := stack.normalize()
	if err != nil {
		return nil, err
	}
	stack.Config = normalized
	return stack, nil
}

// Enabled reports whether the stack has any services to run.
func (c StackConfig) Enabled() bool { return !(c.Local && c.NoUI) }

// Render returns the generated files keyed by base name. A disabled stack
// renders no files.
func (s *DockerStack) Render() (map[string][]byte, error) {
	cfg, err := s.normalize()
	if err != nil {
		return nil, err
	}
	files := make(map[string][]byte)
	if !cfg.Enabled() {
		return files, nil
	}
	data := stackTemplateData{
		ProjectName:   cfg.ProjectName,
		CaddyImage:    cfg.CaddyImage,
		WebUIImage:    cfg.WebUIImage,
		ChatDomain:    cfg.ChatDomain,
		APIDomain:     cfg.APIDomain,
		Email:         cfg.Email,
		WebUIUpstream: cfg.WebUIUpstream,
		ProxyURL:      cfg.ProxyURL,
		ProxyUpstream: cfg.proxyUpstream,
		WebUIPublish:  WebUIPublish,
		Public:        !cfg.Local,
		UI:            !cfg.NoUI,
	}
	var compose bytes.Buffer
	if err := stackTemplates.ExecuteTemplate(&compose, "docker-compose.yml.tpl", data); err != nil {
		return nil, fmt.Errorf("deploy: render compose: %w", err)
	}
	files[ComposeFile] = normalizedDocument(compose.Bytes())
	if data.Public {
		var caddy bytes.Buffer
		if err := stackTemplates.ExecuteTemplate(&caddy, "Caddyfile.tpl", data); err != nil {
			return nil, fmt.Errorf("deploy: render Caddyfile: %w", err)
		}
		files[Caddyfile] = normalizedDocument(caddy.Bytes())
	}
	if data.UI {
		files[EnvFile] = []byte("PNP_WEBUI_API_KEY=" + cfg.WebUIAPIKey + "\n")
	}
	return files, nil
}

// Write atomically persists the generated files and removes stale files from a
// previous mode.
func (s *DockerStack) Write() error {
	files, err := s.Render()
	if err != nil {
		return err
	}
	if len(files) == 0 {
		return s.removeGenerated()
	}
	if err := os.MkdirAll(s.Dir, 0700); err != nil {
		return fmt.Errorf("deploy: create stack directory: %w", err)
	}
	for _, name := range []string{ComposeFile, Caddyfile, EnvFile} {
		data, ok := files[name]
		if !ok {
			if err := removeIfExists(filepath.Join(s.Dir, name)); err != nil {
				return err
			}
			continue
		}
		if err := writeAtomic(filepath.Join(s.Dir, name), data, 0600); err != nil {
			return err
		}
	}
	return nil
}

// Up writes the stack and starts it with docker compose. A disabled stack
// stops any previously generated project and removes its files.
func (s *DockerStack) Up(ctx context.Context) error {
	cfg, err := s.normalize()
	if err != nil {
		return err
	}
	s.Config = cfg
	if !cfg.Enabled() {
		if err := s.Down(ctx, false); err != nil {
			return err
		}
		return s.removeGenerated()
	}
	if err := s.Write(); err != nil {
		return err
	}
	_, err = s.compose(ctx, "up", "-d", "--remove-orphans")
	return err
}

// Down stops the stack. removeVolumes also deletes named volumes.
func (s *DockerStack) Down(ctx context.Context, removeVolumes bool) error {
	composePath := filepath.Join(s.Dir, ComposeFile)
	if _, err := os.Stat(composePath); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("deploy: inspect compose file: %w", err)
	}
	args := []string{"down", "--remove-orphans"}
	if removeVolumes {
		args = append(args, "--volumes")
	}
	_, err := s.compose(ctx, args...)
	return err
}

// Destroy stops the stack and removes every generated file, including the
// secret-bearing .env. Named volumes are removed as part of the clean destroy.
func (s *DockerStack) Destroy(ctx context.Context) error {
	if err := s.Down(ctx, true); err != nil {
		return err
	}
	return s.removeGenerated()
}

func (s *DockerStack) removeGenerated() error {
	var errs []error
	for _, name := range []string{ComposeFile, Caddyfile, EnvFile} {
		if err := removeIfExists(filepath.Join(s.Dir, name)); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (s *DockerStack) compose(ctx context.Context, args ...string) ([]byte, error) {
	if s.Runner == nil {
		return nil, errors.New("deploy: nil command runner")
	}
	if s.Dir == "" || !filepath.IsAbs(s.Dir) {
		return nil, invalid("docker stack directory must be an absolute path")
	}
	base := []string{"compose", "--project-directory", s.Dir, "-f", filepath.Join(s.Dir, ComposeFile)}
	_, err := s.Runner.Run(ctx, "docker", append(base, args...)...)
	if err != nil {
		return nil, s.scrub(err)
	}
	return nil, nil
}

func (s *DockerStack) scrub(err error) error {
	if err == nil {
		return nil
	}
	var secrets []string
	if len(s.Config.WebUIAPIKey) >= 8 {
		secrets = append(secrets, s.Config.WebUIAPIKey)
	}
	return fmt.Errorf("deploy: docker: %s", scrubSecrets(err.Error(), secrets))
}

// StackSummary is a log-safe description of the rendered stack. It never
// includes the WebUI API key.
type StackSummary struct {
	Project    string   `json:"project"`
	Local      bool     `json:"local"`
	Public     bool     `json:"public"`
	UI         bool     `json:"ui"`
	ChatDomain string   `json:"chat_domain,omitempty"`
	APIDomain  string   `json:"api_domain,omitempty"`
	Files      []string `json:"files,omitempty"`
}

// Summary returns the files and domains that will be written.
func (s *DockerStack) Summary() (StackSummary, error) {
	cfg, err := s.normalize()
	if err != nil {
		return StackSummary{}, err
	}
	files, err := s.Render()
	if err != nil {
		return StackSummary{}, err
	}
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)
	summary := StackSummary{
		Project: cfg.ProjectName,
		Local:   cfg.Local,
		Public:  !cfg.Local,
		UI:      !cfg.NoUI && cfg.Enabled(),
		Files:   names,
	}
	if summary.Public {
		summary.APIDomain = cfg.APIDomain
	}
	if summary.Public && summary.UI {
		summary.ChatDomain = cfg.ChatDomain
	}
	return summary, nil
}

// MarshalSummaryJSON encodes Summary without the API key.
func (s *DockerStack) MarshalSummaryJSON() ([]byte, error) {
	summary, err := s.Summary()
	if err != nil {
		return nil, err
	}
	raw, err := json.Marshal(summary)
	if err != nil {
		return nil, fmt.Errorf("deploy: encode stack summary: %w", err)
	}
	if key := s.Config.WebUIAPIKey; len(key) >= 8 && bytes.Contains(raw, []byte(key)) {
		return nil, errors.New("deploy: stack summary included a secret")
	}
	return raw, nil
}

type stackTemplateData struct {
	ProjectName   string
	CaddyImage    string
	WebUIImage    string
	ChatDomain    string
	APIDomain     string
	Email         string
	WebUIUpstream string
	ProxyURL      string
	ProxyUpstream string
	WebUIPublish  string
	Public        bool
	UI            bool
}

func (s *DockerStack) normalize() (StackConfig, error) {
	if s.Dir == "" {
		return StackConfig{}, invalid("docker stack directory is empty")
	}
	cfg := s.Config
	if cfg.ProjectName == "" {
		cfg.ProjectName = "pnp"
	}
	if !validProjectName(cfg.ProjectName) {
		return StackConfig{}, invalid("project name %q is invalid", cfg.ProjectName)
	}
	if cfg.CaddyImage == "" {
		cfg.CaddyImage = "caddy:2.10"
	}
	if cfg.WebUIImage == "" {
		cfg.WebUIImage = "ghcr.io/open-webui/open-webui:main"
	}
	if cfg.ProxyURL == "" {
		cfg.ProxyURL = "http://host.docker.internal:" + ProxyBindPort
	}
	cfg.ProxyURL = strings.TrimRight(cfg.ProxyURL, "/")
	if err := validateHTTPURL(cfg.ProxyURL); err != nil {
		return StackConfig{}, err
	}
	upstream, err := proxyEndpoint(cfg.ProxyURL)
	if err != nil {
		return StackConfig{}, err
	}
	cfg.proxyUpstream = upstream
	if cfg.WebUIUpstream == "" {
		cfg.WebUIUpstream = "open-webui:8080"
	}
	if err := validateUpstream(cfg.WebUIUpstream); err != nil {
		return StackConfig{}, err
	}
	if err := validateImageRef("caddy image", cfg.CaddyImage); err != nil {
		return StackConfig{}, err
	}
	if err := validateImageRef("WebUI image", cfg.WebUIImage); err != nil {
		return StackConfig{}, err
	}
	if err := ValidateEmail(cfg.Email); err != nil {
		return StackConfig{}, err
	}
	if cfg.ChatDomain == "" && cfg.Domain != "" {
		cfg.ChatDomain = "chat." + cfg.Domain
	}
	if cfg.APIDomain == "" && cfg.Domain != "" {
		cfg.APIDomain = "api." + cfg.Domain
	}
	if cfg.ChatDomain != "" {
		if err := ValidateDomain(cfg.ChatDomain); err != nil {
			return StackConfig{}, err
		}
	}
	if cfg.APIDomain != "" {
		if err := ValidateDomain(cfg.APIDomain); err != nil {
			return StackConfig{}, err
		}
	}
	if !cfg.Local {
		if cfg.APIDomain == "" {
			return StackConfig{}, invalid("public stack requires an API domain")
		}
		if !cfg.NoUI && cfg.ChatDomain == "" {
			return StackConfig{}, invalid("public stack with UI requires a chat domain")
		}
	}
	if !cfg.NoUI {
		if err := validateAPIKey(cfg.WebUIAPIKey); err != nil {
			return StackConfig{}, err
		}
	}
	return cfg, nil
}

func proxyEndpoint(raw string) (string, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return "", invalid("proxy URL is invalid")
	}
	if u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return "", invalid("proxy URL must not include user info, a query, or a fragment")
	}
	if u.Path != "" && u.Path != "/" {
		return "", invalid("proxy URL must not include a path")
	}
	if u.Port() == "" {
		return "", invalid("proxy URL must include a port")
	}
	if err := validateUpstream(u.Host); err != nil {
		return "", err
	}
	return u.Host, nil
}

func normalizedDocument(data []byte) []byte {
	return append(bytes.TrimSpace(data), '\n')
}

func validProjectName(name string) bool {
	if name == "" || len(name) > 63 {
		return false
	}
	for i, r := range name {
		if !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_') {
			return false
		}
		if i == 0 && !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9')) {
			return false
		}
	}
	return true
}

func validateUpstream(upstream string) error {
	if upstream == "" || strings.ContainsAny(upstream, " \t\r\n") {
		return invalid("upstream %q is invalid", upstream)
	}
	if strings.Contains(upstream, "://") {
		return validateHTTPURL(upstream)
	}
	if strings.Contains(upstream, "/") {
		return invalid("upstream %q must be host:port", upstream)
	}
	return nil
}

func validateImageRef(field, image string) error {
	if image == "" || len(image) > 255 || strings.ContainsAny(image, " \t\r\n") {
		return invalid("%s %q is invalid", field, image)
	}
	for _, r := range image {
		if !isASCIIAlnum(r) && !strings.ContainsRune("._/:@-", r) {
			return invalid("%s %q contains an invalid character", field, image)
		}
	}
	if strings.HasPrefix(image, "-") {
		return invalid("%s %q is invalid", field, image)
	}
	return nil
}
