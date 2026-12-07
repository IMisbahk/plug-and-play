// Package connect renders private client setup files for the local pnp proxy.
//
// Generated JSON and shell snippets never embed a key unless InlineKey is set,
// and summaries never repeat a key. Secret files are written with mode 0600
// through a synced temporary file and an atomic rename.
package connect

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	TargetClaudeCode = "claude-code"
	TargetCodex      = "codex"
	TargetCursor     = "cursor"
	TargetCline      = "cline"
	TargetOpenAI     = "openai"
	TargetCurl       = "curl"

	defaultBaseURL = "http://127.0.0.1:8081"
	envKeyName     = "PNP_API_KEY"
)

// Targets returns the supported client generators in a stable order.
func Targets() []string {
	return []string{TargetClaudeCode, TargetCodex, TargetCursor, TargetCline, TargetOpenAI, TargetCurl}
}

// Request describes one client setup. An empty BaseURL selects the loopback proxy.
// APIKey is written only when InlineKey is set, and only into secret files.
type Request struct {
	Target    string
	BaseURL   string
	Model     string
	APIKey    string
	InlineKey bool
}

// Artifact is one file. Body may contain a secret; summaries must not print it.
type Artifact struct {
	Filename       string
	Mode           os.FileMode
	Body           string
	ContainsSecret bool
}

// Bundle is the rendered setup for one client.
type Bundle struct {
	Target    string
	Artifacts []Artifact
	Notes     []string
}

type prepared struct {
	origin string
	v1     string
	model  string
	key    string
	inline bool
}

// Render builds one client bundle.
func Render(req Request) (Bundle, error) {
	prep, err := prepare(req)
	if err != nil {
		return Bundle{}, err
	}
	switch req.Target {
	case TargetClaudeCode:
		return renderClaude(prep)
	case TargetCodex:
		return renderCodex(prep)
	case TargetCursor:
		return renderCursor(prep)
	case TargetCline:
		return renderCline(prep)
	case TargetOpenAI:
		return renderOpenAI(prep), nil
	case TargetCurl:
		return renderCurl(prep)
	default:
		return Bundle{}, fmt.Errorf("connect: unknown target %q", req.Target)
	}
}

// RenderAll builds every supported client from the same endpoint and model.
func RenderAll(req Request) ([]Bundle, error) {
	out := make([]Bundle, 0, len(Targets()))
	for _, target := range Targets() {
		req.Target = target
		bundle, err := Render(req)
		if err != nil {
			return nil, err
		}
		out = append(out, bundle)
	}
	return out, nil
}

// Write atomically stores every artifact in dir. Secret files are mode 0600.
func Write(dir string, bundle Bundle) ([]string, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("connect: output directory is required")
	}
	paths := make([]string, 0, len(bundle.Artifacts))
	for _, art := range bundle.Artifacts {
		name, err := safeName(art.Filename)
		if err != nil {
			return nil, err
		}
		mode := art.Mode
		if art.ContainsSecret {
			mode = 0600
		}
		if mode == 0 {
			mode = 0644
		}
		path := filepath.Join(dir, name)
		if err := writeAtomic(path, []byte(art.Body), mode); err != nil {
			return nil, err
		}
		paths = append(paths, path)
	}
	return paths, nil
}

func prepare(req Request) (prepared, error) {
	model := strings.TrimSpace(req.Model)
	if model == "" || len(model) > 256 {
		return prepared{}, fmt.Errorf("connect: model is required")
	}
	for _, r := range model {
		if r < 0x20 || r == 0x7f || r == '$' || r == '`' || r == '\'' {
			return prepared{}, fmt.Errorf("connect: invalid model")
		}
	}
	if err := validateKey(req.APIKey, req.InlineKey); err != nil {
		return prepared{}, err
	}
	raw := strings.TrimSpace(req.BaseURL)
	if raw == "" {
		raw = defaultBaseURL
	}
	base, err := normalizeBase(raw)
	if err != nil {
		return prepared{}, err
	}
	origin, v1 := splitAPI(base)
	return prepared{origin: origin, v1: v1, model: model, key: req.APIKey, inline: req.InlineKey}, nil
}

func validateKey(key string, required bool) error {
	if key == "" {
		if required {
			return fmt.Errorf("connect: api key is required to inline credentials")
		}
		return nil
	}
	if len(key) < 8 || len(key) > 512 {
		return fmt.Errorf("connect: invalid API key")
	}
	for _, r := range key {
		if r <= 0x20 || r >= 0x7f {
			return fmt.Errorf("connect: invalid API key")
		}
		switch r {
		case '"', '\'', '\\', '$', '`', '#', ' ':
			return fmt.Errorf("connect: invalid API key")
		}
	}
	return nil
}

func normalizeBase(raw string) (string, error) {
	if strings.ContainsAny(raw, " \t\r\n\"'`$\\") {
		return "", fmt.Errorf("connect: invalid base URL")
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return "", fmt.Errorf("connect: invalid base URL")
	}
	u.Path = strings.TrimRight(u.Path, "/")
	return u.String(), nil
}

func splitAPI(base string) (origin, v1 string) {
	if strings.HasSuffix(base, "/v1") {
		return strings.TrimSuffix(base, "/v1"), base
	}
	return base, base + "/v1"
}

func renderClaude(p prepared) (Bundle, error) {
	env := map[string]string{
		"ANTHROPIC_BASE_URL": p.origin,
		"ANTHROPIC_MODEL":    p.model,
	}
	mode := os.FileMode(0644)
	secret := false
	notes := []string{"Claude Code appends /v1/messages to ANTHROPIC_BASE_URL."}
	if p.inline {
		env["ANTHROPIC_API_KEY"] = p.key
		env["ANTHROPIC_AUTH_TOKEN"] = p.key
		mode = 0600
		secret = true
		notes = append(notes, "The API key is stored in this private settings file.")
	} else {
		notes = append(notes, "Export ANTHROPIC_AUTH_TOKEN from "+envKeyName+" before launching Claude Code.")
	}
	body, err := encodeJSON(map[string]any{"env": env})
	if err != nil {
		return Bundle{}, err
	}
	return Bundle{
		Target: TargetClaudeCode,
		Artifacts: []Artifact{{
			Filename: "claude-code.settings.json", Mode: mode, Body: body, ContainsSecret: secret,
		}},
		Notes: notes,
	}, nil
}

func renderCodex(p prepared) (Bundle, error) {
	model, err := tomlString(p.model)
	if err != nil {
		return Bundle{}, err
	}
	base, err := tomlString(p.v1)
	if err != nil {
		return Bundle{}, err
	}
	body := "model = " + model + "\n" +
		"model_provider = \"pnp\"\n\n" +
		"[model_providers.pnp]\n" +
		"name = \"Plug and Play\"\n" +
		"base_url = " + base + "\n" +
		"env_key = \"" + envKeyName + "\"\n" +
		"wire_api = \"chat\"\n"
	arts := []Artifact{{
		Filename: "codex.config.toml", Mode: 0644, Body: body,
	}}
	notes := []string{
		"Codex wire_api is chat because llama-server exposes /v1/chat/completions.",
		"Set " + envKeyName + " in the environment named by env_key.",
	}
	if p.inline {
		arts = append(arts, Artifact{
			Filename: "codex.env", Mode: 0600, ContainsSecret: true,
			Body: envKeyName + "=" + strconv.Quote(p.key) + "\n",
		})
		notes = append(notes, "Source codex.env before launching Codex. The toml file does not contain the key.")
	}
	return Bundle{Target: TargetCodex, Artifacts: arts, Notes: notes}, nil
}

func renderCursor(p prepared) (Bundle, error) {
	doc := map[string]string{
		"provider": "openai",
		"baseUrl":  p.v1,
		"model":    p.model,
	}
	mode := os.FileMode(0644)
	secret := false
	notes := []string{"Point Cursor's OpenAI-compatible override at baseUrl."}
	if p.inline {
		doc["apiKey"] = p.key
		mode = 0600
		secret = true
		notes = append(notes, "The API key is stored in this private Cursor snippet.")
	} else {
		doc["apiKeyEnv"] = envKeyName
		notes = append(notes, "Read the key from "+envKeyName+".")
	}
	body, err := encodeJSON(doc)
	if err != nil {
		return Bundle{}, err
	}
	return Bundle{
		Target: TargetCursor,
		Artifacts: []Artifact{{
			Filename: "cursor.model.json", Mode: mode, Body: body, ContainsSecret: secret,
		}},
		Notes: notes,
	}, nil
}

func renderCline(p prepared) (Bundle, error) {
	doc := map[string]string{
		"cline.apiProvider":   "openai",
		"cline.openAiBaseUrl": p.v1,
		"cline.openAiModelId": p.model,
	}
	mode := os.FileMode(0644)
	secret := false
	notes := []string{"Merge this snippet into VS Code settings for Cline."}
	if p.inline {
		doc["cline.openAiApiKey"] = p.key
		mode = 0600
		secret = true
	} else {
		notes = append(notes, "Set cline.openAiApiKey from "+envKeyName+" locally.")
	}
	body, err := encodeJSON(doc)
	if err != nil {
		return Bundle{}, err
	}
	return Bundle{
		Target: TargetCline,
		Artifacts: []Artifact{{
			Filename: "cline.settings.json", Mode: mode, Body: body, ContainsSecret: secret,
		}},
		Notes: notes,
	}, nil
}

func renderOpenAI(p prepared) Bundle {
	var b strings.Builder
	fmt.Fprintf(&b, "OPENAI_BASE_URL=%s\n", strconv.Quote(p.v1))
	fmt.Fprintf(&b, "OPENAI_MODEL=%s\n", strconv.Quote(p.model))
	mode := os.FileMode(0644)
	secret := false
	notes := []string{"The OpenAI SDK reads OPENAI_BASE_URL and OPENAI_API_KEY."}
	if p.inline {
		fmt.Fprintf(&b, "OPENAI_API_KEY=%s\n", strconv.Quote(p.key))
		mode = 0600
		secret = true
	} else {
		notes = append(notes, "Export OPENAI_API_KEY from "+envKeyName+".")
	}
	return Bundle{
		Target: TargetOpenAI,
		Artifacts: []Artifact{{
			Filename: "openai.env", Mode: mode, Body: b.String(), ContainsSecret: secret,
		}},
		Notes: notes,
	}
}

func renderCurl(p prepared) (Bundle, error) {
	chat, err := json.Marshal(map[string]any{
		"model":  p.model,
		"stream": true,
		"messages": []map[string]string{{
			"role": "user", "content": "Hello",
		}},
	})
	if err != nil {
		return Bundle{}, fmt.Errorf("connect: encode curl payload: %w", err)
	}
	embed, err := json.Marshal(map[string]any{
		"model": p.model,
		"input": "hello",
	})
	if err != nil {
		return Bundle{}, fmt.Errorf("connect: encode curl payload: %w", err)
	}
	script := "#!/bin/sh\n" +
		"set -eu\n" +
		": \"${" + envKeyName + ":?set " + envKeyName + "}\"\n" +
		"base=" + strconv.Quote(p.v1) + "\n" +
		"curl -sS --no-buffer \"${base}/chat/completions\" \\\n" +
		"  -H \"Authorization: Bearer ${" + envKeyName + "}\" \\\n" +
		"  -H \"Content-Type: application/json\" \\\n" +
		"  -H \"Accept: text/event-stream\" \\\n" +
		"  -d @- <<'JSON'\n" +
		string(chat) + "\nJSON\n" +
		"curl -sS \"${base}/embeddings\" \\\n" +
		"  -H \"Authorization: Bearer ${" + envKeyName + "}\" \\\n" +
		"  -H \"Content-Type: application/json\" \\\n" +
		"  -d @- <<'JSON'\n" +
		string(embed) + "\nJSON\n"
	arts := []Artifact{{
		Filename: "curl.sh", Mode: 0755, Body: script,
	}}
	notes := []string{"curl.sh reads " + envKeyName + " and never stores the key."}
	if p.inline {
		arts = append(arts, Artifact{
			Filename: "curl.env", Mode: 0600, ContainsSecret: true,
			Body: envKeyName + "=" + strconv.Quote(p.key) + "\n",
		})
		notes = append(notes, "Source curl.env, then run curl.sh.")
	}
	return Bundle{Target: TargetCurl, Artifacts: arts, Notes: notes}, nil
}

func tomlString(s string) (string, error) {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		if r < 0x20 || r == 0x7f {
			return "", fmt.Errorf("connect: invalid model")
		}
		if r == '\\' || r == '"' {
			b.WriteByte('\\')
		}
		b.WriteRune(r)
	}
	b.WriteByte('"')
	return b.String(), nil
}

func encodeJSON(v any) (string, error) {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return "", fmt.Errorf("connect: encode json: %w", err)
	}
	return string(b) + "\n", nil
}

func safeName(name string) (string, error) {
	if name == "" || name != filepath.Base(name) || strings.ContainsAny(name, `/\`) {
		return "", fmt.Errorf("connect: unsafe filename")
	}
	return name, nil
}
