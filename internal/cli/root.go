// Package cli wires the operator command line to pnp subsystems.
package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/IMisbahk/plug-and-play/internal/config"
	"github.com/IMisbahk/plug-and-play/internal/tui"
	"github.com/spf13/cobra"
)

type app struct {
	json, offline                  bool
	endpoint, key, dataDir, socket string
}

// New returns the operator command tree.
func New() *cobra.Command {
	a := &app{}
	root := &cobra.Command{Use: "pnp", Short: "Plug-and-Play inference node", SilenceUsage: true, SilenceErrors: true}
	root.PersistentFlags().BoolVar(&a.json, "json", false, "emit JSON")
	root.PersistentFlags().BoolVar(&a.offline, "offline", false, "avoid catalog network refresh")
	root.PersistentFlags().StringVar(&a.endpoint, "endpoint", "http://127.0.0.1:8081", "proxy URL")
	root.PersistentFlags().StringVar(&a.key, "key", "", "API key (or PNP_API_KEY)")
	root.PersistentFlags().StringVar(&a.dataDir, "data-dir", "", "override data directory")
	root.PersistentFlags().StringVar(&a.socket, "socket", "", "control socket path")
	root.PersistentPreRun = func(*cobra.Command, []string) {
		if a.key == "" {
			a.key = os.Getenv("PNP_API_KEY")
		}
	}
	defaultHelp := root.HelpFunc()
	root.SetHelpFunc(func(c *cobra.Command, args []string) {
		if tui.Interactive(a.json, os.Stdin, os.Stdout) {
			fmt.Fprintln(c.OutOrStdout(), lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("#875FFF")).Render("Plug-and-Play"))
		}
		defaultHelp(c, args)
	})
	root.RunE = func(c *cobra.Command, args []string) error {
		if !tui.Interactive(a.json, os.Stdin, os.Stdout) {
			return c.Help()
		}
		result, err := tea.NewProgram(tui.NewHomeModel(tui.HomeOptions{})).Run()
		if err != nil {
			return err
		}
		home, ok := result.(tui.HomeModel)
		if !ok {
			return nil
		}
		choice, ok := home.Selected()
		if !ok {
			return nil
		}
		next := New()
		next.SetArgs(splitCommand(choice.ID))
		next.SetIn(c.InOrStdin())
		next.SetOut(c.OutOrStdout())
		next.SetErr(c.ErrOrStderr())
		return next.ExecuteContext(c.Context())
	}
	a.registerKeys(root)
	a.registerProxy(root)
	a.registerTop(root)
	a.registerInfra(root)
	a.registerSolve(root)
	a.registerLifecycle(root)
	a.registerTune(root)
	a.registerObserve(root)
	a.registerInteract(root)
	a.registerModels(root)
	root.AddCommand(&cobra.Command{Use: "version", Short: "Show version", RunE: func(c *cobra.Command, _ []string) error {
		return a.output(c, map[string]string{"version": "development"})
	}})
	return root
}
func splitCommand(s string) []string {
	var out []string
	start := 0
	for i := 0; i <= len(s); i++ {
		if i == len(s) || s[i] == ' ' {
			if i > start {
				out = append(out, s[start:i])
			}
			start = i + 1
		}
	}
	return out
}
func (a *app) dir() (string, error) {
	if a.dataDir != "" {
		return a.dataDir, nil
	}
	p, e := config.DefaultPaths()
	return p.DataDir, e
}
func (a *app) sock() (string, error) {
	if a.socket != "" {
		return a.socket, nil
	}
	d, e := a.dir()
	return filepath.Join(d, "pnp.sock"), e
}
func (a *app) output(c *cobra.Command, v any) error {
	b, e := json.MarshalIndent(v, "", "  ")
	if e != nil {
		return e
	}
	_, e = fmt.Fprintln(c.OutOrStdout(), string(b))
	return e
}
func (a *app) control(ctx context.Context, method, path string) (*http.Response, error) {
	sock, e := a.sock()
	if e != nil {
		return nil, e
	}
	t := &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, "unix", sock)
	}}
	client := &http.Client{Transport: t, Timeout: 5 * time.Second}
	req, e := http.NewRequestWithContext(ctx, method, "http://pnp"+path, nil)
	if e != nil {
		return nil, e
	}
	return client.Do(req)
}
