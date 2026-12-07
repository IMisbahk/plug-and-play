package cli

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/IMisbahk/plug-and-play/internal/keys"
	"github.com/spf13/cobra"
)

func (a *app) store() (*keys.Store, error) {
	d, e := a.dir()
	if e != nil {
		return nil, e
	}
	return keys.Open(filepath.Join(d, "keys.db"))
}
func (a *app) reload(ctx context.Context) error {
	resp, e := a.control(ctx, http.MethodPost, "/v1/keys/reload")
	if e != nil {
		return fmt.Errorf("key saved, but proxy reload failed: %w", e)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("key saved, but proxy reload returned %s", resp.Status)
	}
	return nil
}
func (a *app) registerKeys(root *cobra.Command) {
	k := &cobra.Command{Use: "key", Short: "Manage API keys"}
	root.AddCommand(k)
	var name, role string
	var rpm, tpm int
	var budget int64
	create := &cobra.Command{Use: "create", Short: "Create a key", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		s, e := a.store()
		if e != nil {
			return e
		}
		defer s.Close()
		m, e := keys.NewManager(c.Context(), s)
		if e != nil {
			return e
		}
		cred, e := m.CreateKey(c.Context(), keys.CreateRequest{Name: name, Role: role, RPM: rpm, TPM: tpm, MonthlyTokenBudget: budget})
		if e != nil {
			return e
		}
		if e = a.output(c, cred); e != nil {
			return e
		}
		return a.tryReload(c)
	}}
	create.Flags().StringVar(&name, "name", "default", "key name")
	create.Flags().StringVar(&role, "role", "tenant", "scope")
	create.Flags().IntVar(&rpm, "rpm", 0, "requests per minute")
	create.Flags().IntVar(&tpm, "tpm", 0, "tokens per minute")
	create.Flags().Int64Var(&budget, "monthly-tokens", 0, "monthly token budget")
	k.AddCommand(create)
	k.AddCommand(&cobra.Command{Use: "list", Short: "List keys", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		s, e := a.store()
		if e != nil {
			return e
		}
		defer s.Close()
		v, e := s.ListKeys(c.Context())
		if e != nil {
			return e
		}
		return a.output(c, v)
	}})
	k.AddCommand(&cobra.Command{Use: "usage ID", Short: "Show current month usage", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		s, e := a.store()
		if e != nil {
			return e
		}
		defer s.Close()
		v, e := s.UsageForMonth(c.Context(), args[0], time.Now())
		if e != nil {
			return e
		}
		return a.output(c, v)
	}})
	k.AddCommand(&cobra.Command{Use: "revoke ID", Short: "Revoke a key", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		s, e := a.store()
		if e != nil {
			return e
		}
		defer s.Close()
		e = s.RevokeKey(c.Context(), args[0])
		if e != nil {
			return e
		}
		if e = a.tryReload(c); e != nil {
			return e
		}
		return a.output(c, map[string]string{"revoked": args[0]})
	}})
	k.AddCommand(&cobra.Command{Use: "rotate ID", Short: "Rotate a key", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		s, e := a.store()
		if e != nil {
			return e
		}
		defer s.Close()
		v, e := s.RotateKey(c.Context(), args[0])
		if e != nil {
			return e
		}
		if e = a.output(c, v); e != nil {
			return e
		}
		return a.tryReload(c)
	}})
}
func (a *app) tryReload(c *cobra.Command) error {
	path, e := a.sock()
	if e != nil {
		return e
	}
	resp, e := a.control(c.Context(), http.MethodPost, "/v1/keys/reload")
	if e != nil {
		if _, stat := os.Stat(path); stat != nil {
			return nil
		}
		return fmt.Errorf("key changed; proxy reload: %w", e)
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("key changed; proxy reload: %s", resp.Status)
	}
	return nil
}
