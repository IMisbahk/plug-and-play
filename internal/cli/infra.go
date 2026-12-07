package cli

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/IMisbahk/plug-and-play/internal/bench"
	"github.com/IMisbahk/plug-and-play/internal/deploy"
	"github.com/spf13/cobra"
)

func (a *app) service() (*deploy.Service, error) {
	exe, e := os.Executable()
	if e != nil {
		return nil, e
	}
	return deploy.NewService(deploy.ServiceSpec{Name: "pnp", Description: "Plug-and-Play telemetry proxy", Executable: exe, Arguments: []string{"proxy"}}, nil)
}
func (a *app) registerInfra(root *cobra.Command) {
	svc := &cobra.Command{Use: "service", Short: "Manage the proxy user service"}
	root.AddCommand(svc)
	for _, op := range []string{"install", "enable", "start", "stop", "restart", "status", "uninstall"} {
		action := op
		svc.AddCommand(&cobra.Command{Use: action, Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
			s, e := a.service()
			if e != nil {
				return e
			}
			switch action {
			case "install":
				e = s.Install(c.Context())
			case "enable":
				e = s.Enable(c.Context())
			case "start":
				e = s.Start(c.Context())
			case "stop":
				e = s.Stop(c.Context())
			case "restart":
				e = s.Restart(c.Context())
			case "uninstall":
				e = s.Uninstall(c.Context())
			case "status":
				v, err := s.Status(c.Context())
				if err != nil {
					return err
				}
				return a.output(c, v)
			}
			if e != nil {
				return e
			}
			return a.output(c, map[string]string{"service": action})
		}})
	}
	root.AddCommand(&cobra.Command{Use: "logs", Short: "Read recent proxy logs", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		r, e := a.control(c.Context(), http.MethodGet, "/v1/logs")
		if e != nil {
			return e
		}
		defer r.Body.Close()
		if r.StatusCode != 200 {
			return fmt.Errorf("logs: %s", r.Status)
		}
		var v any
		if e = json.NewDecoder(r.Body).Decode(&v); e != nil {
			return e
		}
		return a.output(c, v)
	}})
	dns := &cobra.Command{Use: "dns", Short: "Inspect public DNS"}
	dns.AddCommand(&cobra.Command{Use: "check DOMAIN", Short: "Validate DNS against the public IP", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		if a.offline {
			return fmt.Errorf("DNS preflight unavailable offline")
		}
		v, e := deploy.NewDNSValidator().Preflight(c.Context(), args[0])
		if e != nil {
			return e
		}
		return a.output(c, v)
	}})
	root.AddCommand(dns)
	llama := &cobra.Command{Use: "llama", Short: "Manage llama-server binaries"}
	llama.AddCommand(&cobra.Command{Use: "install", Args: cobra.NoArgs, Short: "Install the latest llama-server release", RunE: func(c *cobra.Command, _ []string) error {
		if a.offline {
			return fmt.Errorf("installation unavailable offline")
		}
		d, e := a.dir()
		if e != nil {
			return e
		}
		v, e := deploy.NewLlamaInstaller().InstallLatest(c.Context(), filepath.Join(d, "bin"))
		if e != nil {
			return e
		}
		return a.output(c, v)
	}})
	root.AddCommand(llama)
	var model string
	var runs int
	kv := &cobra.Command{Use: "cache-bench", Short: "Benchmark KV prefix cache", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		v, e := bench.RunKV(c.Context(), bench.KVConfig{BaseURL: a.endpoint, APIKey: a.key, Model: model, Runs: runs, Timeout: time.Minute})
		if e != nil {
			return e
		}
		if a.json {
			return a.output(c, v)
		}
		_, e = fmt.Fprint(c.OutOrStdout(), v.Text())
		return e
	}}
	kv.Flags().StringVar(&model, "model", "", "model name")
	kv.Flags().IntVar(&runs, "runs", 3, "number of cold/warm pairs")
	root.AddCommand(kv)
}
