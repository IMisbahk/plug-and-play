package cli

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	tea "charm.land/bubbletea/v2"
	"github.com/IMisbahk/plug-and-play/internal/catalog"
	"github.com/IMisbahk/plug-and-play/internal/download"
	"github.com/IMisbahk/plug-and-play/internal/hw"
	"github.com/IMisbahk/plug-and-play/internal/solver"
	"github.com/IMisbahk/plug-and-play/internal/tui"
	"github.com/spf13/cobra"
)

func (a *app) registerModels(root *cobra.Command) {
	m := &cobra.Command{Use: "model", Short: "Discover and download models"}
	root.AddCommand(m)
	var specPath string
	list := &cobra.Command{Use: "list", Short: "List curated models", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		p, e := a.dir()
		if e != nil {
			return e
		}
		s, e := catalog.NewSyncer(catalog.SyncOptions{CachePath: filepath.Join(p, "catalog.json"), Offline: a.offline})
		if e != nil {
			return e
		}
		v, e := s.Sync(c.Context())
		if e != nil {
			return e
		}
		if tui.Interactive(a.json, os.Stdin, os.Stdout) {
			var modelSpec solver.ModelSpec
			var hardware solver.Hardware
			if specPath != "" {
				raw, err := os.ReadFile(specPath)
				if err != nil {
					return err
				}
				if err = json.Unmarshal(raw, &modelSpec); err != nil {
					return err
				}
				profile, err := hw.Probe(c.Context())
				if err != nil {
					return err
				}
				sh := profile.SolverHardware("")
				hardware = solver.Hardware{HostRAMBytes: sh.HostRAMBytes, CPUCores: sh.CPUCores, DiskFreeBytes: sh.DiskFreeBytes, UnifiedMemory: sh.UnifiedMemory}
				for _, d := range sh.Devices {
					hardware.Devices = append(hardware.Devices, solver.Device{Index: d.Index, Name: d.Name, Backend: solver.Backend(d.Backend), VRAMBytes: d.VRAMBytes, Unified: d.Unified})
				}
			}
			solve := tui.ModelSolverFunc(func(info tui.ModelInfo) (tui.ModelFit, error) {
				if specPath == "" || info.ID != modelSpec.ID {
					return tui.ModelFit{}, fmt.Errorf("model metadata unavailable; supply a matching --spec")
				}
				plan, err := solver.Solve(modelSpec, hardware, solver.DefaultOptions())
				if err != nil {
					return tui.ModelFit{}, err
				}
				flags, err := solver.BuildFlags(plan)
				if err != nil {
					return tui.ModelFit{}, err
				}
				const gib = float64(1 << 30)
				mem := plan.Memory
				return tui.ModelFit{Fit: true, Fast: plan.Mode == solver.ModeFitFast, Offload: plan.Mode == solver.ModeFitOffload, MTP: plan.MTP, VRAMGB: float64(mem.GPUBudgetBytes) / gib, Flags: flags.Primary, Memory: tui.MemoryBreakdown{WeightsGB: float64(mem.ModelWeightsBytes) / gib, KVCacheGB: float64(mem.GPUKVBytes+mem.HostKVBytes) / gib, HostNGRAMGB: float64(mem.HostNgramBytes) / gib, EmbedderGB: float64(mem.EmbedderWeightsBytes+mem.EmbedderKVBytes) / gib, OverheadGB: float64(mem.RuntimeOverheadBytes+mem.HostOverheadBytes) / gib}}, nil
			})
			models := make([]tui.ModelInfo, 0, len(v.Catalog.Models))
			for _, item := range v.Catalog.Models {
				models = append(models, tui.ModelInfo{ID: item.ID, Name: item.Name, Repo: item.ID, Role: string(item.Role), Quant: func() string {
					if item.ID == modelSpec.ID {
						return string(modelSpec.Quant)
					}
					return string(item.Quantization)
				}(), ContextTokens: item.ContextLength})
			}
			_, err := tea.NewProgram(tui.NewModelsViewModel(tui.ModelsViewOptions{Models: models, Solver: solve})).Run()
			return err
		}
		return a.output(c, v.Catalog)
	}}
	list.Flags().StringVar(&specPath, "spec", "", "solver model specification for X-Ray")
	m.AddCommand(list)
	m.AddCommand(&cobra.Command{Use: "inspect ID", Short: "Show a curated model", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		p, e := a.dir()
		if e != nil {
			return e
		}
		s, e := catalog.NewSyncer(catalog.SyncOptions{CachePath: filepath.Join(p, "catalog.json"), Offline: a.offline})
		if e != nil {
			return e
		}
		v, e := s.Sync(c.Context())
		if e != nil {
			return e
		}
		model, ok := v.Catalog.Model(args[0])
		if !ok {
			return fmt.Errorf("model not found")
		}
		return a.output(c, model)
	}})
	var limit int
	search := &cobra.Command{Use: "search QUERY", Short: "Search Hugging Face GGUF repositories", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		if a.offline {
			return fmt.Errorf("search unavailable offline")
		}
		h, e := catalog.NewHFClient(os.Getenv("HF_TOKEN"))
		if e != nil {
			return e
		}
		v, e := h.SearchGGUF(c.Context(), args[0], limit)
		if e != nil {
			return e
		}
		return a.output(c, v)
	}}
	search.Flags().IntVar(&limit, "limit", 20, "maximum results")
	m.AddCommand(search)
	var revision, role string
	add := &cobra.Command{Use: "add REPO", Short: "Resolve a Hugging Face GGUF repository", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		if a.offline {
			return fmt.Errorf("resolve unavailable offline")
		}
		h, e := catalog.NewHFClient(os.Getenv("HF_TOKEN"))
		if e != nil {
			return e
		}
		v, e := h.Resolve(c.Context(), args[0], revision, catalog.Role(role))
		if e != nil {
			return e
		}
		return a.output(c, v)
	}}
	add.Flags().StringVar(&revision, "revision", "main", "repository revision")
	add.Flags().StringVar(&role, "role", "chat", "chat or embedding")
	m.AddCommand(add)
	var rev, dest, dlrole string
	dl := &cobra.Command{Use: "download REPO", Short: "Resolve and download model shards", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		if a.offline {
			return fmt.Errorf("download unavailable offline")
		}
		h, e := catalog.NewHFClient(os.Getenv("HF_TOKEN"))
		if e != nil {
			return e
		}
		v, e := h.Resolve(c.Context(), args[0], rev, catalog.Role(dlrole))
		if e != nil {
			return e
		}
		if dest == "" {
			d, e := a.dir()
			if e != nil {
				return e
			}
			dest = filepath.Join(d, "models")
		}
		src := make([]download.Source, 0, len(v.Files))
		for _, f := range v.Files {
			src = append(src, download.Source{URL: f.URL, Path: filepath.Join(dest, filepath.Base(f.Path)), Size: f.Size, SHA256: f.SHA256, Quant: string(v.Quant), Role: dlrole})
		}
		result, e := download.New(download.Options{}).DownloadAll(c.Context(), src)
		if e != nil {
			return e
		}
		return a.output(c, result)
	}}
	dl.Flags().StringVar(&rev, "revision", "main", "repository revision")
	dl.Flags().StringVar(&dest, "dir", "", "destination directory")
	dl.Flags().StringVar(&dlrole, "role", "chat", "chat or embedding")
	m.AddCommand(dl)
}
