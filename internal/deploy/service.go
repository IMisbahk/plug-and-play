package deploy

import (
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// ExitError is a command failure that preserves the process status. Its Error
// text does not include command output, which may contain secrets.
type ExitError struct {
	Command string
	Code    int
	Err     error
}

func (e *ExitError) Error() string {
	if e == nil {
		return "deploy: command failed"
	}
	if e.Err != nil {
		return fmt.Sprintf("deploy: run %s: %v", e.Command, e.Err)
	}
	return fmt.Sprintf("deploy: run %s: exit status %d", e.Command, e.Code)
}

func (e *ExitError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func (e *ExitError) ExitCode() int {
	if e == nil {
		return -1
	}
	return e.Code
}

// ExecRunner runs commands without a shell so operator-supplied values cannot
// be interpreted as shell syntax.
type ExecRunner struct{}

// Run implements CommandRunner.
func (ExecRunner) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			return out, &ExitError{Command: name, Code: exit.ExitCode(), Err: err}
		}
		return out, fmt.Errorf("deploy: run %s: %w", name, err)
	}
	return out, nil
}

// ServiceSpec describes the long-running pnp server process.
type ServiceSpec struct {
	Name             string
	Description      string
	Executable       string
	Arguments        []string
	WorkingDirectory string
	Environment      map[string]string
	EnvironmentFile  string
	LogPath          string
	Restart          string
}

// Service manages a systemd user unit on Linux or a launchd agent on macOS.
type Service struct {
	Spec            ServiceSpec
	GOOS            string
	Runner          CommandRunner
	UID             int
	HomeDir         string
	SystemdDir      string
	LaunchAgentsDir string
}

// ServiceOptions overrides platform defaults. A nil option pointer uses the
// current OS, home directory, and user ID.
type ServiceOptions struct {
	GOOS string
	// UID overrides the launchd GUI domain user. Nil uses the current process
	// user, which preserves root (0) instead of treating it as unset.
	UID             *int
	HomeDir         string
	Runner          CommandRunner
	SystemdDir      string
	LaunchAgentsDir string
}

// ServiceStatus is a log-safe service state summary.
type ServiceStatus struct {
	Installed bool   `json:"installed"`
	Running   bool   `json:"running"`
	Detail    string `json:"detail,omitempty"`
}

// NewService validates spec and resolves platform paths.
func NewService(spec ServiceSpec, opts *ServiceOptions) (*Service, error) {
	if opts == nil {
		opts = &ServiceOptions{}
	}
	if spec.Name == "" {
		spec.Name = "pnp"
	}
	if err := validateServiceSpec(spec); err != nil {
		return nil, err
	}
	goos := opts.GOOS
	if goos == "" {
		goos = runtime.GOOS
	}
	home := opts.HomeDir
	if home == "" {
		var err error
		home, err = os.UserHomeDir()
		if err != nil {
			return nil, fmt.Errorf("deploy: resolve home directory: %w", err)
		}
	}
	if !filepath.IsAbs(home) {
		return nil, invalid("home directory must be absolute")
	}
	uid := os.Getuid()
	if opts.UID != nil {
		if *opts.UID < 0 {
			return nil, invalid("service uid is negative")
		}
		uid = *opts.UID
	}
	runner := opts.Runner
	if runner == nil {
		runner = ExecRunner{}
	}
	s := &Service{
		Spec:            spec,
		GOOS:            goos,
		Runner:          runner,
		UID:             uid,
		HomeDir:         home,
		SystemdDir:      opts.SystemdDir,
		LaunchAgentsDir: opts.LaunchAgentsDir,
	}
	if opts.SystemdDir != "" && !filepath.IsAbs(opts.SystemdDir) {
		return nil, invalid("systemd directory must be absolute")
	}
	if opts.LaunchAgentsDir != "" && !filepath.IsAbs(opts.LaunchAgentsDir) {
		return nil, invalid("LaunchAgents directory must be absolute")
	}
	if s.SystemdDir == "" {
		s.SystemdDir = filepath.Join(home, ".config", "systemd", "user")
	}
	if s.LaunchAgentsDir == "" {
		s.LaunchAgentsDir = filepath.Join(home, "Library", "LaunchAgents")
	}
	if _, err := s.Platform(); err != nil {
		return nil, err
	}
	return s, nil
}

// Platform returns "systemd" or "launchd".
func (s *Service) Platform() (string, error) {
	switch s.GOOS {
	case "linux":
		return "systemd", nil
	case "darwin":
		return "launchd", nil
	default:
		return "", fmt.Errorf("deploy: service manager is unsupported on %s", s.GOOS)
	}
}

// UnitPath returns the platform service file location.
func (s *Service) UnitPath() (string, error) {
	platform, err := s.Platform()
	if err != nil {
		return "", err
	}
	if platform == "launchd" {
		return filepath.Join(s.LaunchAgentsDir, s.launchdLabel()+".plist"), nil
	}
	return filepath.Join(s.SystemdDir, s.Spec.Name+".service"), nil
}

// Install writes the service definition and, on Linux, reloads systemd.
func (s *Service) Install(ctx context.Context) error {
	data, path, err := s.Render()
	if err != nil {
		return err
	}
	if err := writeAtomic(path, data, 0600); err != nil {
		return fmt.Errorf("deploy: install service: %w", err)
	}
	if platform, _ := s.Platform(); platform == "systemd" {
		if _, err := s.run(ctx, "systemctl", "--user", "daemon-reload"); err != nil {
			return s.scrub(fmt.Errorf("deploy: reload systemd: %w", err))
		}
	}
	return nil
}

// Render returns the service definition and its destination path.
func (s *Service) Render() ([]byte, string, error) {
	path, err := s.UnitPath()
	if err != nil {
		return nil, "", err
	}
	platform, err := s.Platform()
	if err != nil {
		return nil, "", err
	}
	if platform == "launchd" {
		data, err := LaunchdPlist(s.Spec)
		return data, path, err
	}
	data, err := SystemdUnit(s.Spec)
	return data, path, err
}

// Enable registers the service for the next login/boot.
func (s *Service) Enable(ctx context.Context) error {
	platform, err := s.Platform()
	if err != nil {
		return err
	}
	if platform == "systemd" {
		if _, err := s.run(ctx, "systemctl", "--user", "enable", s.Spec.Name+".service"); err != nil {
			return s.scrub(fmt.Errorf("deploy: enable service: %w", err))
		}
		return nil
	}
	status, err := s.status(ctx)
	if err != nil {
		return err
	}
	if status.Detail != "loaded" && !status.Running {
		path, err := s.UnitPath()
		if err != nil {
			return err
		}
		if _, err := s.run(ctx, "launchctl", "bootstrap", s.launchdDomain(), path); err != nil {
			return s.scrub(fmt.Errorf("deploy: load launchd agent: %w", err))
		}
	}
	return nil
}

// Start starts the installed service.
func (s *Service) Start(ctx context.Context) error {
	platform, err := s.Platform()
	if err != nil {
		return err
	}
	if platform == "systemd" {
		if _, err := s.run(ctx, "systemctl", "--user", "start", s.Spec.Name+".service"); err != nil {
			return s.scrub(fmt.Errorf("deploy: start service: %w", err))
		}
		return nil
	}
	if err := s.Enable(ctx); err != nil {
		return err
	}
	if _, err := s.run(ctx, "launchctl", "kickstart", "-k", s.launchdTarget()); err != nil {
		return s.scrub(fmt.Errorf("deploy: start launchd agent: %w", err))
	}
	return nil
}

// Stop stops the running service without removing its definition.
func (s *Service) Stop(ctx context.Context) error {
	platform, err := s.Platform()
	if err != nil {
		return err
	}
	if platform == "systemd" {
		if _, err := s.run(ctx, "systemctl", "--user", "stop", s.Spec.Name+".service"); err != nil {
			return s.scrub(fmt.Errorf("deploy: stop service: %w", err))
		}
		return nil
	}
	status, err := s.status(ctx)
	if err != nil {
		return err
	}
	if !status.Running {
		return nil
	}
	if _, err := s.run(ctx, "launchctl", "kill", "SIGTERM", s.launchdTarget()); err != nil {
		return s.scrub(fmt.Errorf("deploy: stop launchd agent: %w", err))
	}
	return nil
}

// Restart restarts the service, loading it first on macOS when necessary.
func (s *Service) Restart(ctx context.Context) error {
	platform, err := s.Platform()
	if err != nil {
		return err
	}
	if platform == "systemd" {
		if _, err := s.run(ctx, "systemctl", "--user", "restart", s.Spec.Name+".service"); err != nil {
			return s.scrub(fmt.Errorf("deploy: restart service: %w", err))
		}
		return nil
	}
	if err := s.Enable(ctx); err != nil {
		return err
	}
	if _, err := s.run(ctx, "launchctl", "kickstart", "-k", s.launchdTarget()); err != nil {
		return s.scrub(fmt.Errorf("deploy: restart launchd agent: %w", err))
	}
	return nil
}

// Status reports whether the definition exists and the process is running.
func (s *Service) Status(ctx context.Context) (ServiceStatus, error) {
	return s.status(ctx)
}

func (s *Service) status(ctx context.Context) (ServiceStatus, error) {
	path, err := s.UnitPath()
	if err != nil {
		return ServiceStatus{}, err
	}
	_, statErr := os.Stat(path)
	installed := statErr == nil
	if statErr != nil && !errors.Is(statErr, os.ErrNotExist) {
		return ServiceStatus{}, fmt.Errorf("deploy: inspect service: %w", statErr)
	}
	platform, err := s.Platform()
	if err != nil {
		return ServiceStatus{}, err
	}
	if platform == "systemd" {
		out, runErr := s.run(ctx, "systemctl", "--user", "is-active", s.Spec.Name+".service")
		detail := firstLine(string(out))
		detail = scrubSecrets(detail, s.secrets())
		status := ServiceStatus{Installed: installed, Running: detail == "active", Detail: detail}
		if runErr != nil && detail == "" {
			return status, s.scrub(fmt.Errorf("deploy: query systemd: %w", runErr))
		}
		return status, nil
	}
	if !installed {
		return ServiceStatus{Installed: false, Detail: "missing"}, nil
	}
	out, runErr := s.run(ctx, "launchctl", "print", s.launchdTarget())
	if runErr != nil {
		if missingUnit(runErr, out) {
			return ServiceStatus{Installed: true, Detail: "not loaded"}, nil
		}
		return ServiceStatus{}, s.scrub(fmt.Errorf("deploy: query launchd: %w", runErr))
	}
	running := strings.Contains(string(out), "state = running")
	status := ServiceStatus{Installed: true, Running: running, Detail: "loaded"}
	if running {
		status.Detail = "running"
	}
	return status, nil
}

// Uninstall stops, unregisters, and removes the service definition.
func (s *Service) Uninstall(ctx context.Context) error {
	path, err := s.UnitPath()
	if err != nil {
		return err
	}
	platform, err := s.Platform()
	if err != nil {
		return err
	}
	if platform == "systemd" {
		if out, err := s.run(ctx, "systemctl", "--user", "stop", s.Spec.Name+".service"); err != nil && !missingUnit(err, out) {
			return s.scrub(fmt.Errorf("deploy: stop service: %w", err))
		}
		if out, err := s.run(ctx, "systemctl", "--user", "disable", s.Spec.Name+".service"); err != nil && !missingUnit(err, out) {
			return s.scrub(fmt.Errorf("deploy: disable service: %w", err))
		}
		if err := removeIfExists(path); err != nil {
			return err
		}
		if _, err := s.run(ctx, "systemctl", "--user", "daemon-reload"); err != nil {
			return s.scrub(fmt.Errorf("deploy: reload systemd: %w", err))
		}
		return nil
	}
	status, err := s.status(ctx)
	if err != nil {
		return err
	}
	if status.Running || status.Detail == "loaded" || status.Detail == "running" {
		if out, err := s.run(ctx, "launchctl", "bootout", s.launchdTarget()); err != nil && !missingUnit(err, out) {
			return s.scrub(fmt.Errorf("deploy: unload launchd agent: %w", err))
		}
	}
	return removeIfExists(path)
}

// Destroy is an alias for Uninstall used by the lifecycle command.
func (s *Service) Destroy(ctx context.Context) error { return s.Uninstall(ctx) }

func (s *Service) run(ctx context.Context, name string, args ...string) ([]byte, error) {
	if s == nil || s.Runner == nil {
		return nil, errors.New("deploy: nil command runner")
	}
	return s.Runner.Run(ctx, name, args...)
}

func (s *Service) scrub(err error) error {
	if err == nil {
		return nil
	}
	msg := scrubSecrets(err.Error(), s.secrets())
	if msg == err.Error() {
		return err
	}
	return errors.New(msg)
}

func (s *Service) secrets() []string {
	if s == nil {
		return nil
	}
	var out []string
	for _, value := range s.Spec.Environment {
		if len(value) >= 8 {
			out = append(out, value)
		}
	}
	args := s.Spec.Arguments
	for i, arg := range args {
		if len(arg) >= 8 && (strings.Contains(arg, "sk-pnp-") || strings.HasPrefix(arg, "ghp_") || strings.HasPrefix(arg, "github_pat_")) {
			out = append(out, arg)
		}
		if (arg == "--api-key" || arg == "--hf-token") && i+1 < len(args) && len(args[i+1]) >= 8 {
			out = append(out, args[i+1])
		}
	}
	return out
}

func missingUnit(err error, out []byte) bool {
	var exit *ExitError
	if errors.As(err, &exit) {
		switch exit.Code {
		case 3, 4, 5:
			return true
		}
	}
	text := strings.ToLower(string(out))
	if err != nil {
		text += " " + strings.ToLower(err.Error())
	}
	for _, phrase := range []string{
		"not found",
		"not loaded",
		"does not exist",
		"no such file",
		"could not find service",
		"no such process",
	} {
		if strings.Contains(text, phrase) {
			return true
		}
	}
	return false
}

func firstLine(text string) string {
	text = strings.TrimSpace(text)
	if i := strings.IndexAny(text, "\r\n"); i >= 0 {
		text = strings.TrimSpace(text[:i])
	}
	return text
}

func (s *Service) launchdLabel() string {
	if strings.Contains(s.Spec.Name, ".") {
		return s.Spec.Name
	}
	return "com.pnp." + s.Spec.Name
}

func (s *Service) launchdDomain() string { return "gui/" + strconv.Itoa(s.UID) }

func (s *Service) launchdTarget() string {
	return s.launchdDomain() + "/" + s.launchdLabel()
}

// SystemdUnit renders a user-level systemd unit.
func SystemdUnit(spec ServiceSpec) ([]byte, error) {
	if spec.Name == "" {
		spec.Name = "pnp"
	}
	if err := validateServiceSpec(spec); err != nil {
		return nil, err
	}
	description := spec.Description
	if description == "" {
		description = "Plug-and-Play inference node"
	}
	restart := spec.Restart
	if restart == "" {
		restart = "on-failure"
	}
	var b strings.Builder
	b.WriteString("[Unit]\n")
	fmt.Fprintf(&b, "Description=%s\n", description)
	b.WriteString("After=network-online.target\n")
	b.WriteString("Wants=network-online.target\n\n")
	b.WriteString("[Service]\n")
	b.WriteString("Type=simple\n")
	b.WriteString("ExecStart=")
	b.WriteString(systemdQuote(spec.Executable))
	for _, arg := range spec.Arguments {
		b.WriteString(" ")
		b.WriteString(systemdQuote(arg))
	}
	b.WriteString("\n")
	if spec.WorkingDirectory != "" {
		fmt.Fprintf(&b, "WorkingDirectory=%s\n", systemdQuote(spec.WorkingDirectory))
	}
	if spec.EnvironmentFile != "" {
		fmt.Fprintf(&b, "EnvironmentFile=%s\n", spec.EnvironmentFile)
	}
	for _, key := range sortedKeys(spec.Environment) {
		fmt.Fprintf(&b, "Environment=%s\n", systemdQuote(key+"="+spec.Environment[key]))
	}
	fmt.Fprintf(&b, "Restart=%s\n", restart)
	b.WriteString("RestartSec=2\n")
	b.WriteString("LimitNOFILE=65536\n")
	if spec.LogPath != "" {
		fmt.Fprintf(&b, "StandardOutput=append:%s\n", spec.LogPath)
		fmt.Fprintf(&b, "StandardError=append:%s\n", spec.LogPath)
	} else {
		b.WriteString("StandardOutput=journal\n")
		b.WriteString("StandardError=journal\n")
	}
	b.WriteString("\n[Install]\n")
	b.WriteString("WantedBy=default.target\n")
	return []byte(b.String()), nil
}

// LaunchdPlist renders a launchd agent property list.
func LaunchdPlist(spec ServiceSpec) ([]byte, error) {
	if spec.Name == "" {
		spec.Name = "pnp"
	}
	if err := validateServiceSpec(spec); err != nil {
		return nil, err
	}
	if spec.EnvironmentFile != "" {
		return nil, invalid("launchd cannot load an environment file; expand variables into Environment")
	}
	label := spec.Name
	if !strings.Contains(label, ".") {
		label = "com.pnp." + label
	}
	var b strings.Builder
	b.WriteString("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
	b.WriteString("<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" ")
	b.WriteString("\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n")
	b.WriteString("<plist version=\"1.0\">\n<dict>\n")
	plistKey(&b, "Label")
	plistString(&b, label)
	plistKey(&b, "ProgramArguments")
	b.WriteString("<array>\n")
	plistString(&b, spec.Executable)
	for _, arg := range spec.Arguments {
		plistString(&b, arg)
	}
	b.WriteString("</array>\n")
	if spec.WorkingDirectory != "" {
		plistKey(&b, "WorkingDirectory")
		plistString(&b, spec.WorkingDirectory)
	}
	if len(spec.Environment) > 0 {
		plistKey(&b, "EnvironmentVariables")
		b.WriteString("<dict>\n")
		for _, key := range sortedKeys(spec.Environment) {
			plistKey(&b, key)
			plistString(&b, spec.Environment[key])
		}
		b.WriteString("</dict>\n")
	}
	plistKey(&b, "RunAtLoad")
	b.WriteString("<true/>\n")
	plistKey(&b, "KeepAlive")
	switch spec.Restart {
	case "no":
		b.WriteString("<false/>\n")
	case "always":
		b.WriteString("<true/>\n")
	default:
		b.WriteString("<dict>\n")
		plistKey(&b, "SuccessfulExit")
		b.WriteString("<false/>\n")
		b.WriteString("</dict>\n")
	}
	plistKey(&b, "ThrottleInterval")
	b.WriteString("<integer>2</integer>\n")
	if spec.LogPath != "" {
		plistKey(&b, "StandardOutPath")
		plistString(&b, spec.LogPath)
		plistKey(&b, "StandardErrorPath")
		plistString(&b, spec.LogPath)
	}
	b.WriteString("</dict>\n</plist>\n")
	return []byte(b.String()), nil
}

func validateServiceSpec(spec ServiceSpec) error {
	if err := ValidateName(spec.Name); err != nil {
		return err
	}
	if spec.Executable == "" || !filepath.IsAbs(spec.Executable) {
		return invalid("service executable must be an absolute path")
	}
	if err := validateSingleLine("service executable", spec.Executable); err != nil {
		return err
	}
	for _, arg := range spec.Arguments {
		if err := validateSingleLine("service argument", arg); err != nil {
			return err
		}
	}
	if spec.WorkingDirectory != "" {
		if !filepath.IsAbs(spec.WorkingDirectory) {
			return invalid("working directory must be an absolute path")
		}
		if err := validateSingleLine("working directory", spec.WorkingDirectory); err != nil {
			return err
		}
	}
	if spec.EnvironmentFile != "" {
		if !filepath.IsAbs(spec.EnvironmentFile) {
			return invalid("environment file must be an absolute path")
		}
		if strings.ContainsAny(spec.EnvironmentFile, " \t\r\n") {
			return invalid("environment file path contains whitespace")
		}
	}
	if spec.LogPath != "" {
		if !filepath.IsAbs(spec.LogPath) {
			return invalid("log path must be an absolute path")
		}
		if strings.ContainsAny(spec.LogPath, " \t\r\n") {
			return invalid("log path contains whitespace")
		}
	}
	for key, value := range spec.Environment {
		if !validEnvKey(key) {
			return invalid("environment key %q is invalid", key)
		}
		if err := validateSingleLine("environment value", value); err != nil {
			return err
		}
	}
	switch spec.Restart {
	case "", "no", "always", "on-failure", "on-abnormal", "on-abort", "on-watchdog":
	default:
		return invalid("restart policy %q is unsupported", spec.Restart)
	}
	return nil
}

func validEnvKey(key string) bool {
	if key == "" {
		return false
	}
	for i, r := range key {
		if !isASCIIAlnum(r) && r != '_' {
			return false
		}
		if i == 0 && r >= '0' && r <= '9' {
			return false
		}
	}
	return true
}

func systemdQuote(value string) string {
	value = strings.ReplaceAll(value, "%", "%%")
	value = strings.ReplaceAll(value, `\`, `\\`)
	value = strings.ReplaceAll(value, `"`, `\"`)
	return `"` + value + `"`
}

func plistKey(b *strings.Builder, key string) {
	b.WriteString("<key>")
	b.WriteString(plistEscape(key))
	b.WriteString("</key>\n")
}

func plistString(b *strings.Builder, value string) {
	b.WriteString("<string>")
	b.WriteString(plistEscape(value))
	b.WriteString("</string>\n")
}

func plistEscape(value string) string {
	var b bytes.Buffer
	_ = xml.EscapeText(&b, []byte(value))
	return b.String()
}
