package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/IMisbahk/plug-and-play/internal/bench"
	"github.com/IMisbahk/plug-and-play/internal/deploy"
	"github.com/IMisbahk/plug-and-play/internal/solver"
	"github.com/IMisbahk/plug-and-play/internal/tune"
	"github.com/spf13/cobra"
)

func (a *app) registerTune(root *cobra.Command) {
	var planPath, presetPath string
	var apply, moe, mtp bool
	var requests int
	cmd := &cobra.Command{Use: "tune", Short: "Sweep MoE and MTP settings on the running router", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) (retErr error) {
		if planPath == "" {
			return fmt.Errorf("tune: --plan is required")
		}
		raw, e := os.ReadFile(planPath)
		if e != nil {
			return e
		}
		var plan solver.Plan
		if e = json.Unmarshal(raw, &plan); e != nil {
			return fmt.Errorf("tune: plan: %w", e)
		}
		if plan.ModelID == "" {
			var wrapped struct {
				Plan solver.Plan `json:"plan"`
			}
			if err := json.Unmarshal(raw, &wrapped); err != nil {
				return fmt.Errorf("tune: plan: %w", err)
			}
			plan = wrapped.Plan
		}
		if _, e = solver.BuildFlags(plan); e != nil {
			return e
		}
		if presetPath == "" {
			d, e := a.dir()
			if e != nil {
				return e
			}
			presetPath = filepath.Join(d, "presets.ini")
		}
		original, e := os.ReadFile(presetPath)
		if e != nil {
			return fmt.Errorf("tune: read current presets: %w", e)
		}
		exe, e := os.Executable()
		if e != nil {
			return e
		}
		svc, e := deploy.NewService(deploy.ServiceSpec{Name: "pnp-llama", Executable: exe}, nil)
		if e != nil {
			return e
		}
		cfg := tune.Config{Model: tune.Model{ID: plan.ModelID, Path: plan.ModelPath, Quant: string(plan.Quant), MoE: moe, MTP: mtp}, Placement: string(plan.Mode), PresetPath: presetPath, PresetSection: plan.PresetSection, ApplyPreset: false, Server: tune.ServerOptions{GPULayers: plan.GPULayers, GPULayersSet: true, CacheRAMMiB: plan.CacheRAMMiB, CPUMoELayers: plan.CPUMoELayers}}
		if cfg.PresetSection == "" {
			cfg.PresetSection = plan.ModelID
		}
		measure := tune.MeasureWithBench(bench.Config{BaseURL: a.endpoint, APIKey: a.key, Model: plan.ModelID, Requests: requests})
		touched := false
		keep := false
		defer func() {
			if !touched {
				return
			}
			if !keep {
				if err := writePrivate(presetPath, original); err != nil {
					retErr = errors.Join(retErr, fmt.Errorf("tune: restore presets: %w", err))
					return
				}
			}
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			if err := svc.Restart(ctx); err != nil {
				retErr = errors.Join(retErr, fmt.Errorf("tune: restart router: %w", err))
			}
		}()
		cfg.Measure = func(ctx context.Context, candidate tune.Candidate) (tune.Observation, error) {
			if err := tune.ApplyCandidate(cfg, candidate); err != nil {
				return tune.Observation{}, err
			}
			touched = true
			if err := svc.Restart(ctx); err != nil {
				return tune.Observation{}, err
			}
			readyCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
			defer cancel()
			if err := waitReady(readyCtx, "http://127.0.0.1:9931/health"); err != nil {
				return tune.Observation{}, err
			}
			return measure(ctx, candidate)
		}
		report, e := tune.Sweep(c.Context(), cfg)
		if e != nil {
			return e
		}
		if apply {
			if err := tune.ApplyCandidate(cfg, report.Results[report.BestIndex].Candidate); err != nil {
				return err
			}
			report.PresetPath = presetPath
			report.PresetWritten = true
		}
		keep = apply
		if a.json {
			return a.output(c, report)
		}
		_, e = fmt.Fprint(c.OutOrStdout(), report.Text())
		return e
	}}
	cmd.Flags().StringVar(&planPath, "plan", "", "solver plan JSON file")
	cmd.Flags().StringVar(&presetPath, "preset", "", "router presets file")
	cmd.Flags().BoolVar(&apply, "apply", false, "retain winning candidate")
	cmd.Flags().BoolVar(&moe, "moe", false, "sweep MoE options")
	cmd.Flags().BoolVar(&mtp, "mtp", false, "sweep MTP options")
	cmd.Flags().IntVar(&requests, "requests", 4, "benchmark requests per candidate")
	root.AddCommand(cmd)
}
func waitReady(ctx context.Context, url string) error {
	client := &http.Client{Timeout: 2 * time.Second}
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		req, e := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if e != nil {
			return e
		}
		resp, e := client.Do(req)
		if e == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("tune: router readiness: %w", ctx.Err())
		case <-ticker.C:
		}
	}
}
