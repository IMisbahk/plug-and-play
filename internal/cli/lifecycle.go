package cli

import (
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/IMisbahk/plug-and-play/internal/catalog"
	"github.com/IMisbahk/plug-and-play/internal/config"
	"github.com/IMisbahk/plug-and-play/internal/deploy"
	"github.com/IMisbahk/plug-and-play/internal/hw"
	"github.com/IMisbahk/plug-and-play/internal/keys"
	"github.com/IMisbahk/plug-and-play/internal/solver"
	"github.com/spf13/cobra"
)

func writePrivate(path string, b []byte) error {
	dir := filepath.Dir(path)
	if e := os.MkdirAll(dir, 0700); e != nil {
		return e
	}
	f, e := os.CreateTemp(dir, ".pnp-*.tmp")
	if e != nil {
		return e
	}
	name := f.Name()
	defer os.Remove(name)
	if e = f.Chmod(0600); e == nil {
		_, e = f.Write(b)
	}
	if e == nil {
		e = f.Sync()
	}
	closeErr := f.Close()
	if e != nil {
		return e
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(name, path)
}
func (a *app) registerLifecycle(root *cobra.Command) {
	var spec, domain string
	var local, noUI bool
	var contextTokens int
	init := &cobra.Command{Use: "init", Short: "Deploy a node from a verified model specification", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		if spec == "" {
			return fmt.Errorf("init: --spec is required (a solver model specification with a local GGUF path)")
		}
		b, e := os.ReadFile(spec)
		if e != nil {
			return e
		}
		var model solver.ModelSpec
		if e = json.Unmarshal(b, &model); e != nil {
			return fmt.Errorf("init: model specification: %w", e)
		}
		if !filepath.IsAbs(model.ModelPath) {
			return fmt.Errorf("init: model_path must be absolute")
		}
		st, e := os.Stat(model.ModelPath)
		if e != nil {
			return fmt.Errorf("init: model file: %w", e)
		}
		if !st.Mode().IsRegular() {
			return fmt.Errorf("init: model path must be a file")
		}
		f, err := os.Open(model.ModelPath)
		if err != nil {
			return fmt.Errorf("init: inspect model: %w", err)
		}
		headerBytes, err := io.ReadAll(io.LimitReader(f, 65536))
		closeErr := f.Close()
		if err != nil {
			return fmt.Errorf("init: inspect model header: %w", err)
		}
		if closeErr != nil {
			return closeErr
		}
		header, err := catalog.ParseGGUFHeader(headerBytes)
		if err != nil || header.Quant == catalog.QuantUnknown || !header.Quant.MeetsFloor() {
			return fmt.Errorf("init: model header does not establish the IQ4_XS floor")
		}
		if string(model.Quant) != string(header.Quant) {
			return fmt.Errorf("init: model quantization does not match GGUF header")
		}
		if model.FileBytes == 0 {
			model.FileBytes = uint64(st.Size())
		}
		if !local {
			if domain == "" {
				return fmt.Errorf("init: --domain is required outside local mode")
			}
			if a.offline {
				return fmt.Errorf("init: public deployment requires DNS verification")
			}
			v := deploy.NewDNSValidator()
			for _, host := range []string{"api." + domain, "chat." + domain} {
				if noUI && host == "chat."+domain {
					continue
				}
				if _, e = v.Preflight(c.Context(), host); e != nil {
					return e
				}
			}
		}
		profile, e := hw.Probe(c.Context())
		if e != nil {
			return e
		}
		probe := profile.SolverHardware("")
		hardware := solver.Hardware{HostRAMBytes: probe.HostRAMBytes, DiskFreeBytes: probe.DiskFreeBytes, CPUCores: probe.CPUCores, UnifiedMemory: probe.UnifiedMemory}
		for _, d := range probe.Devices {
			hardware.Devices = append(hardware.Devices, solver.Device{Index: d.Index, Name: d.Name, Backend: solver.Backend(d.Backend), VRAMBytes: d.VRAMBytes, Unified: d.Unified})
		}
		opts := solver.DefaultOptions()
		opts.ContextTokens = contextTokens
		plan, e := solver.Solve(model, hardware, opts)
		if e != nil {
			return e
		}
		flags, e := solver.BuildFlags(plan)
		if e != nil {
			return e
		}
		dir, e := a.dir()
		if e != nil {
			return e
		}
		dir, e = filepath.Abs(dir)
		if e != nil {
			return e
		}
		if e = os.MkdirAll(dir, 0700); e != nil {
			return e
		}
		binary := filepath.Join(dir, "bin", "llama-server")
		if _, e = os.Stat(binary); os.IsNotExist(e) {
			if a.offline {
				return fmt.Errorf("init: llama-server missing in offline mode")
			}
			installed, err := deploy.NewLlamaInstaller().InstallLatest(c.Context(), filepath.Join(dir, "bin"))
			if err != nil {
				return err
			}
			binary = installed.Binary
		} else if e != nil {
			return e
		}
		paths, e := config.DefaultPaths()
		if e != nil {
			return e
		}
		configPath := filepath.Join(paths.ConfigDir, "config.json")
		cfg, e := config.Load(configPath)
		if e != nil && !config.IsMissing(e) {
			return e
		}
		if cfg.InternalAPIKey == "" {
			cfg.InternalAPIKey, e = keys.GenerateSecret(rand.Reader)
			if e != nil {
				return e
			}
		}
		cfg.Domain = domain
		cfg.Local = local
		cfg.Model = model.ID
		if !noUI && cfg.WebUIAPIKey == "" {
			store, err := a.store()
			if err != nil {
				return err
			}
			credential, err := store.CreateKey(c.Context(), keys.CreateRequest{Name: "open-webui", Role: keys.RoleService})
			closeErr := store.Close()
			if err != nil {
				return err
			}
			if closeErr != nil {
				return closeErr
			}
			cfg.WebUIAPIKey = credential.Secret
		}
		if e = config.Save(configPath, cfg); e != nil {
			return e
		}
		presetPath := filepath.Join(dir, "presets.ini")
		if e = writePrivate(presetPath, []byte(flags.PresetsINI)); e != nil {
			return fmt.Errorf("init: write presets: %w", e)
		}
		llamaArgs, e := deploy.LlamaRouterArgs(presetPath, cfg.InternalAPIKey)
		if e != nil {
			return e
		}
		llama, e := deploy.NewService(deploy.ServiceSpec{Name: "pnp-llama", Description: "Plug-and-Play inference router", Executable: binary, Arguments: llamaArgs}, nil)
		if e != nil {
			return e
		}
		executable, e := os.Executable()
		if e != nil {
			return e
		}
		px, e := deploy.NewService(deploy.ServiceSpec{Name: "pnp", Description: "Plug-and-Play telemetry proxy", Executable: executable, Arguments: []string{"--data-dir", dir, "proxy"}, Environment: map[string]string{"PNP_LLAMA_API_KEY": cfg.InternalAPIKey}}, nil)
		if e != nil {
			return e
		}
		for _, s := range []*deploy.Service{llama, px} {
			if e = s.Install(c.Context()); e != nil {
				return e
			}
			if e = s.Enable(c.Context()); e != nil {
				return e
			}
			if e = s.Start(c.Context()); e != nil {
				return e
			}
		}
		stack, e := deploy.NewDockerStack(filepath.Join(dir, "stack"), deploy.StackConfig{Domain: domain, Local: local, NoUI: noUI, WebUIAPIKey: cfg.WebUIAPIKey}, nil)
		if e != nil {
			return e
		}
		if e = stack.Up(c.Context()); e != nil {
			return e
		}
		return a.output(c, map[string]any{"model": model.ID, "mode": plan.Mode, "local": local, "ui": !noUI})
	}}
	init.Flags().StringVar(&spec, "spec", "", "JSON model specification with a local GGUF path")
	init.Flags().StringVar(&domain, "domain", "", "public domain")
	init.Flags().BoolVar(&local, "local", false, "deploy without public DNS or TLS")
	init.Flags().BoolVar(&noUI, "no-ui", false, "omit Open WebUI")
	init.Flags().IntVar(&contextTokens, "context", 32768, "context size in tokens")
	root.AddCommand(init)
}
