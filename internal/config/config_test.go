package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSaveLoad(t *testing.T) {
	p := filepath.Join(t.TempDir(), "pnp", "config.json")
	want := Config{Domain: "example.org", HFToken: "secret"}
	if err := Save(p, want); err != nil {
		t.Fatal(err)
	}
	got, err := Load(p)
	if err != nil || got != want {
		t.Fatalf("load: %#v, %v", got, err)
	}
	st, err := os.Stat(p)
	if err != nil || st.Mode().Perm() != 0600 {
		t.Fatalf("mode: %v %v", st, err)
	}
	if err := Save(p, Config{Local: true}); err != nil {
		t.Fatal(err)
	}
	got, err = Load(p)
	if err != nil || !got.Local || got.HFToken != "" {
		t.Fatalf("replace: %#v, %v", got, err)
	}
}
func TestDefaultPaths(t *testing.T) {
	root := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", root)
	t.Setenv("XDG_DATA_HOME", root)
	t.Setenv("XDG_CACHE_HOME", root)
	p, err := DefaultPaths()
	if err != nil || p.ConfigDir != filepath.Join(root, "pnp") || p.DataDir != p.ConfigDir || p.CacheDir != p.ConfigDir {
		t.Fatalf("paths: %#v %v", p, err)
	}
}
