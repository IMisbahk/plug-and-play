package cli

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/IMisbahk/plug-and-play/internal/hw"
	"github.com/IMisbahk/plug-and-play/internal/solver"
	"github.com/spf13/cobra"
)

func (a *app) registerSolve(root *cobra.Command) {
	var contextTokens int
	cmd := &cobra.Command{Use: "solve MODEL.json", Short: "Solve placement for a model specification", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		b, e := os.ReadFile(args[0])
		if e != nil {
			return e
		}
		var model solver.ModelSpec
		if e = json.Unmarshal(b, &model); e != nil {
			return fmt.Errorf("model specification: %w", e)
		}
		p, e := hw.Probe(c.Context())
		if e != nil {
			return e
		}
		h := solver.Hardware{HostRAMBytes: p.Memory.Total, CPUCores: p.CPU.LogicalCores}
		if len(p.Disks) > 0 {
			h.DiskFreeBytes = p.Disks[0].Available
		}
		sh := p.SolverHardware("")
		h.UnifiedMemory = sh.UnifiedMemory
		for _, d := range sh.Devices {
			h.Devices = append(h.Devices, solver.Device{Index: d.Index, Name: d.Name, Backend: solver.Backend(d.Backend), VRAMBytes: d.VRAMBytes, Unified: d.Unified})
		}
		opts := solver.DefaultOptions()
		opts.ContextTokens = contextTokens
		plan, e := solver.Solve(model, h, opts)
		if e != nil {
			return e
		}
		flags, e := solver.BuildFlags(plan)
		if e != nil {
			return e
		}
		return a.output(c, map[string]any{"plan": plan, "flags": flags})
	}}
	cmd.Flags().IntVar(&contextTokens, "context", 32768, "context size in tokens")
	root.AddCommand(cmd)
}
