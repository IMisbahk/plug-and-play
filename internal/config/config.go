// Package config provides paths and atomic configuration persistence.
package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// Config contains persistent operator settings. Secret-bearing files are private.
type Config struct {
	Domain         string `json:"domain,omitempty"`
	Local          bool   `json:"local,omitempty"`
	Model          string `json:"model,omitempty"`
	HFToken        string `json:"hf_token,omitempty"`
	InternalAPIKey string `json:"internal_api_key,omitempty"`
	WebUIAPIKey    string `json:"webui_api_key,omitempty"`
}

// Paths identifies the XDG locations used by pnp.
type Paths struct{ ConfigDir, DataDir, CacheDir string }

func xdg(env, fallback string) (string, error) {
	if p := os.Getenv(env); p != "" && filepath.IsAbs(p) {
		return filepath.Join(p, "pnp"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return "", fmt.Errorf("config: resolve home directory: %w", err)
	}
	return filepath.Join(home, fallback, "pnp"), nil
}

func DefaultPaths() (Paths, error) {
	c, err := xdg("XDG_CONFIG_HOME", ".config")
	if err != nil {
		return Paths{}, err
	}
	d, err := xdg("XDG_DATA_HOME", ".local/share")
	if err != nil {
		return Paths{}, err
	}
	a, err := xdg("XDG_CACHE_HOME", ".cache")
	if err != nil {
		return Paths{}, err
	}
	return Paths{c, d, a}, nil
}

// Load reads a JSON config from path.
func Load(path string) (Config, error) {
	var c Config
	b, err := os.ReadFile(path)
	if err != nil {
		return c, fmt.Errorf("config: read: %w", err)
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return c, fmt.Errorf("config: parse: %w", err)
	}
	return c, nil
}

// Save writes a private JSON config using a synced sibling temporary file.
func Save(path string, c Config) (err error) {
	b, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return fmt.Errorf("config: encode: %w", err)
	}
	b = append(b, '\n')
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return fmt.Errorf("config: create directory: %w", err)
	}
	f, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+"-*.tmp")
	if err != nil {
		return fmt.Errorf("config: create temporary file: %w", err)
	}
	name := f.Name()
	defer func() { _ = os.Remove(name) }()
	if err = f.Chmod(0600); err == nil {
		_, err = f.Write(b)
	}
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return fmt.Errorf("config: write: %w", err)
	}
	if err = os.Rename(name, path); err != nil {
		return fmt.Errorf("config: replace: %w", err)
	}
	return nil
}

// IsMissing reports whether a config file has not been created yet.
func IsMissing(err error) bool { return errors.Is(err, os.ErrNotExist) }
