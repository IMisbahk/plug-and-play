package cli

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/IMisbahk/plug-and-play/internal/connect"
	"github.com/IMisbahk/plug-and-play/internal/tui"
	"github.com/spf13/cobra"
)

func (a *app) request(c *cobra.Command, path string, body any) error {
	b, e := json.Marshal(body)
	if e != nil {
		return e
	}
	req, e := http.NewRequestWithContext(c.Context(), http.MethodPost, strings.TrimRight(a.endpoint, "/")+path, bytes.NewReader(b))
	if e != nil {
		return e
	}
	req.Header.Set("Content-Type", "application/json")
	if a.key != "" {
		req.Header.Set("Authorization", "Bearer "+a.key)
	}
	resp, e := http.DefaultClient.Do(req)
	if e != nil {
		return fmt.Errorf("request failed")
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("request returned %s", resp.Status)
	}
	_, e = io.Copy(c.OutOrStdout(), resp.Body)
	return e
}
func (a *app) registerInteract(root *cobra.Command) {
	var model string
	chat := &cobra.Command{Use: "chat", Short: "Stream interactive chat", Args: cobra.NoArgs, RunE: func(c *cobra.Command, _ []string) error {
		if a.json {
			return fmt.Errorf("chat requires an interactive terminal")
		}
		return tui.RunChat(c.Context(), tui.ChatConfig{Endpoint: a.endpoint, APIKey: a.key, Model: model})
	}}
	chat.Flags().StringVar(&model, "model", "", "model name")
	root.AddCommand(chat)
	var askModel string
	ask := &cobra.Command{Use: "ask PROMPT", Short: "Ask a model", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		return a.request(c, "/v1/chat/completions", map[string]any{"model": askModel, "messages": []map[string]string{{"role": "user", "content": args[0]}}, "stream": false})
	}}
	ask.Flags().StringVar(&askModel, "model", "", "model name")
	root.AddCommand(ask)
	var embedModel string
	embed := &cobra.Command{Use: "embed TEXT", Short: "Create an embedding", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		return a.request(c, "/v1/embeddings", map[string]any{"model": embedModel, "input": args[0]})
	}}
	embed.Flags().StringVar(&embedModel, "model", "", "model name")
	root.AddCommand(embed)
	var dir, connectModel string
	var inline bool
	cn := &cobra.Command{Use: "connect TARGET", Short: "Generate client configuration", Args: cobra.ExactArgs(1), RunE: func(c *cobra.Command, args []string) error {
		v, e := connect.Render(connect.Request{Target: args[0], BaseURL: a.endpoint, APIKey: a.key, InlineKey: inline, Model: connectModel})
		if e != nil {
			return e
		}
		paths, e := connect.Write(dir, v)
		if e != nil {
			return e
		}
		return a.output(c, map[string]any{"target": args[0], "files": paths})
	}}
	cn.Flags().StringVar(&dir, "dir", ".", "output directory")
	cn.Flags().StringVar(&connectModel, "model", "", "model name")
	cn.Flags().BoolVar(&inline, "inline-key", false, "write key into private configuration")
	root.AddCommand(cn)
}
