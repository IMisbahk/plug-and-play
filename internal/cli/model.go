package cli

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/IMisbahk/plug-and-play/internal/catalog"
	"github.com/IMisbahk/plug-and-play/internal/download"
	"github.com/spf13/cobra"
)

func (a *app) registerModels(root *cobra.Command) {
	m := &cobra.Command{Use: "model", Short: "Discover and download models"}
	root.AddCommand(m)
	m.AddCommand(&cobra.Command{Use: "list", Short: "List curated models", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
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
		return a.output(c, v.Catalog)
	}})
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
