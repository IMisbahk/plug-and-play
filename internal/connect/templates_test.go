package connect

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testKey = "sk-pnp-connect-test-key"

func TestRenderAllOmitsSecretsUntilInline(t *testing.T) {
	bundles, err := RenderAll(Request{BaseURL: "http://127.0.0.1:8081/v1", Model: "qwen-IQ4_XS"})
	if err != nil {
		t.Fatal(err)
	}
	if len(bundles) != len(Targets()) {
		t.Fatalf("bundles = %d", len(bundles))
	}
	for _, bundle := range bundles {
		for _, art := range bundle.Artifacts {
			if strings.Contains(art.Body, "sk-pnp-") || art.ContainsSecret {
				t.Fatalf("%s leaked a secret into %s", bundle.Target, art.Filename)
			}
			if strings.Contains(art.Body, "\x1b") {
				t.Fatalf("%s contains ANSI", art.Filename)
			}
		}
		text, err := bundle.Render(false, nil, nil)
		if err != nil || strings.Contains(text, "\x1b") {
			t.Fatalf("text %s: %q (%v)", bundle.Target, text, err)
		}
	}

	inline, err := Render(Request{
		Target: TargetClaudeCode, BaseURL: "https://api.example.com", Model: `qwen"x`, APIKey: testKey, InlineKey: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	body := inline.Artifacts[0].Body
	if !strings.Contains(body, testKey) || !strings.Contains(body, "https://api.example.com") || strings.Contains(body, "/v1/v1") {
		t.Fatalf("claude body = %s", body)
	}
	var parsed map[string]map[string]string
	if err := json.Unmarshal([]byte(body), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["env"]["ANTHROPIC_BASE_URL"] != "https://api.example.com" {
		t.Fatalf("base = %q", parsed["env"]["ANTHROPIC_BASE_URL"])
	}
	sum, err := inline.Render(true, nil, nil)
	if err != nil || strings.Contains(sum, testKey) || !strings.Contains(sum, "0600") {
		t.Fatalf("summary = %s (%v)", sum, err)
	}
	plain := inline.Text()
	if strings.Contains(plain, testKey) {
		t.Fatalf("text leaked key: %s", plain)
	}
}

func TestClientSnippets(t *testing.T) {
	codex, err := Render(Request{Target: TargetCodex, Model: `qwen"x`, APIKey: testKey, InlineKey: true})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(codex.Artifacts[0].Body, testKey) || !strings.Contains(codex.Artifacts[0].Body, `model = "qwen\"x"`) {
		t.Fatalf("toml = %s", codex.Artifacts[0].Body)
	}
	if !strings.Contains(codex.Artifacts[0].Body, `wire_api = "chat"`) || !strings.Contains(codex.Artifacts[0].Body, "http://127.0.0.1:8081/v1") {
		t.Fatalf("toml = %s", codex.Artifacts[0].Body)
	}
	if !codex.Artifacts[1].ContainsSecret || !strings.Contains(codex.Artifacts[1].Body, testKey) {
		t.Fatalf("codex env = %+v", codex.Artifacts[1])
	}

	curlBundle, err := Render(Request{Target: TargetCurl, BaseURL: "http://127.0.0.1:8081", Model: "qwen", APIKey: testKey, InlineKey: true})
	if err != nil {
		t.Fatal(err)
	}
	script := curlBundle.Artifacts[0].Body
	if strings.Contains(script, testKey) || !strings.Contains(script, "/chat/completions") || !strings.Contains(script, "/embeddings") || !strings.Contains(script, "--no-buffer") {
		t.Fatalf("script = %s", script)
	}
	if curlBundle.Artifacts[0].Mode != 0755 || !curlBundle.Artifacts[1].ContainsSecret {
		t.Fatalf("curl artifacts = %+v", curlBundle.Artifacts)
	}

	openai, err := Render(Request{Target: TargetOpenAI, Model: "qwen", BaseURL: "http://127.0.0.1:8081"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(openai.Artifacts[0].Body, "OPENAI_BASE_URL=") || strings.Contains(openai.Artifacts[0].Body, "OPENAI_API_KEY") {
		t.Fatalf("openai = %s", openai.Artifacts[0].Body)
	}

	cline, err := Render(Request{Target: TargetCline, Model: "qwen", APIKey: testKey, InlineKey: true})
	if err != nil {
		t.Fatal(err)
	}
	var clineDoc map[string]string
	if err := json.Unmarshal([]byte(cline.Artifacts[0].Body), &clineDoc); err != nil {
		t.Fatal(err)
	}
	if clineDoc["cline.openAiBaseUrl"] != "http://127.0.0.1:8081/v1" || clineDoc["cline.openAiApiKey"] != testKey {
		t.Fatalf("cline = %+v", clineDoc)
	}

	cursor, err := Render(Request{Target: TargetCursor, Model: "qwen"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(cursor.Artifacts[0].Body, `"apiKeyEnv": "PNP_API_KEY"`) {
		t.Fatalf("cursor = %s", cursor.Artifacts[0].Body)
	}
}

func TestWriteIsPrivateAndAtomic(t *testing.T) {
	bundle, err := Render(Request{Target: TargetCurl, Model: "qwen", APIKey: testKey, InlineKey: true})
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	paths, err := Write(dir, bundle)
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) != 2 {
		t.Fatalf("paths = %v", paths)
	}
	script, err := os.Stat(filepath.Join(dir, "curl.sh"))
	if err != nil {
		t.Fatal(err)
	}
	if script.Mode().Perm() != 0755 {
		t.Fatalf("script mode = %o", script.Mode().Perm())
	}
	env, err := os.Stat(filepath.Join(dir, "curl.env"))
	if err != nil {
		t.Fatal(err)
	}
	if env.Mode().Perm() != 0600 {
		t.Fatalf("env mode = %o", env.Mode().Perm())
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 2 {
		t.Fatalf("files = %v", entries)
	}
	if _, err := Write(dir, Bundle{Artifacts: []Artifact{{Filename: "../escape", Body: "x"}}}); err == nil {
		t.Fatal("accepted unsafe filename")
	}
}

func TestRenderRejectsBadInput(t *testing.T) {
	cases := []Request{
		{Target: TargetCurl},
		{Target: TargetCurl, Model: "qwen", BaseURL: "ftp://example.com"},
		{Target: TargetCurl, Model: "qwen", BaseURL: "http://user:pass@example.com"},
		{Target: "notepad", Model: "qwen"},
		{Target: TargetCurl, Model: "qwen", InlineKey: true},
		{Target: TargetCurl, Model: "bad\nmodel"},
	}
	for _, req := range cases {
		if _, err := Render(req); err == nil {
			t.Fatalf("accepted %+v", req)
		} else if strings.Contains(err.Error(), testKey) {
			t.Fatalf("error leaked key: %v", err)
		}
	}
	if Interactive(true, os.Stdin, os.Stdout) || Interactive(false, nil, nil) {
		t.Fatal("interactive contract failed")
	}
}
