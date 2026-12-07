package cli

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"

	"github.com/IMisbahk/plug-and-play/internal/bench"
	"github.com/IMisbahk/plug-and-play/internal/doctor"
	"github.com/IMisbahk/plug-and-play/internal/hw"
	"github.com/spf13/cobra"
)

func (a *app) registerObserve(root *cobra.Command) {
	root.AddCommand(&cobra.Command{Use: "hardware", Short: "Probe host hardware", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		v, e := hw.Probe(c.Context())
		if e != nil {
			return e
		}
		return a.output(c, v)
	}})
	var window string
	stats := &cobra.Command{Use: "stats", Short: "Read proxy telemetry", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		r, e := a.control(c.Context(), http.MethodGet, "/v1/telemetry?window="+url.QueryEscape(window))
		if e != nil {
			return e
		}
		defer r.Body.Close()
		if r.StatusCode != 200 {
			return fmt.Errorf("telemetry: %s", r.Status)
		}
		var v any
		if e = json.NewDecoder(r.Body).Decode(&v); e != nil {
			return e
		}
		return a.output(c, v)
	}}
	stats.Flags().StringVar(&window, "window", "5m", "5m, 1h, or all")
	root.AddCommand(stats)
	var requests, concurrency int
	var model string
	b := &cobra.Command{Use: "bench", Short: "Benchmark streaming inference", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		v, e := bench.RunLoad(c.Context(), bench.Config{BaseURL: a.endpoint, APIKey: a.key, Model: model, Requests: requests, Concurrency: concurrency})
		if e != nil {
			return e
		}
		if a.json {
			return a.output(c, v)
		}
		_, e = fmt.Fprint(c.OutOrStdout(), v.Text())
		return e
	}}
	b.Flags().IntVar(&requests, "requests", 4, "request count")
	b.Flags().IntVar(&concurrency, "concurrency", 2, "parallel requests")
	b.Flags().StringVar(&model, "model", "", "model name")
	root.AddCommand(b)
	root.AddCommand(&cobra.Command{Use: "doctor", Short: "Run readiness checks", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		mem, e := doctor.DefaultMemoryProbe()
		if e != nil {
			return e
		}
		d, e := a.dir()
		if e != nil {
			return e
		}
		checks := doctor.DefaultChecks(doctor.Options{MemoryProbe: mem, DiskProbe: doctor.DefaultDiskProbe(), DiskPath: d, SkipDNS: true, SkipTLS: true, ProxyURL: a.endpoint, APIKey: a.key})
		v := (&doctor.Doctor{Checks: checks, Redactor: doctor.NewRedactor(a.key)}).Run(c.Context())
		if a.json {
			return a.output(c, v)
		}
		_, e = fmt.Fprint(c.OutOrStdout(), v.Text(nil))
		return e
	}})
}
