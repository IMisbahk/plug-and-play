package catalog

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestGroupAndSelectGGUF(t *testing.T) {
	sha := strings.Repeat("ab", 32)
	entries := []TreeEntry{
		{Type: "file", Path: "model-Q4_K_M-00001-of-00002.gguf", LFS: &HFLFS{OID: "sha256:" + sha, Size: 100}},
		{Type: "file", Path: "model-Q4_K_M-00002-of-00002.gguf", LFS: &HFLFS{OID: strings.ToUpper(sha), Size: 120}},
		{Type: "file", Path: "model-Q4_K_M.gguf", Size: 50},
		{Type: "file", Path: "model-Q2_K.gguf", Size: 5},
		{Type: "file", Path: "mmproj-vision-F16.gguf", Size: 9},
		{Type: "file", Path: "mtp-draft-Q8_0.gguf", Size: 8},
		{Type: "directory", Path: "ignored-Q8_0.gguf"},
		{Type: "file", Path: "../escape-Q8_0.gguf"},
	}
	groups := GroupGGUF(entries)
	if len(groups) != 3 {
		t.Fatalf("groups = %d, want split + single + Q2_K: %#v", len(groups), groups)
	}
	got, err := SelectGGUF(entries)
	if err != nil {
		t.Fatal(err)
	}
	if got.Quant != QuantQ4_K_M || !got.Complete || len(got.Files) != 1 || got.Files[0].Path != "model-Q4_K_M.gguf" {
		t.Fatalf("selected %#v", got)
	}
	files := got.ModelFiles()
	if files[0].ShardIndex != 0 || files[0].ShardTotal != 0 {
		t.Fatalf("single file should not be marked sharded: %#v", files)
	}

	splitOnly := []TreeEntry{
		{Type: "file", Path: "weights-Q4_K_M-00001-of-00002.gguf", LFS: &HFLFS{OID: "sha256:" + sha, Size: 10}},
		{Type: "file", Path: "weights-Q4_K_M-00002-of-00002.gguf", LFS: &HFLFS{OID: sha, Size: 11}},
		{Type: "file", Path: "weights-Q3_K_M.gguf", Size: 4},
		{Type: "file", Path: "mmproj-F16.gguf", Size: 1},
	}
	got, err = SelectGGUF(splitOnly)
	if err != nil {
		t.Fatal(err)
	}
	if got.Quant != QuantQ4_K_M || !got.Complete || len(got.Files) != 2 || got.SizeBytes != 21 {
		t.Fatalf("split selection %#v", got)
	}
	if got.Files[0].Index != 1 || got.Files[1].Index != 2 || got.Files[0].SHA256 != sha {
		t.Fatalf("shards %#v", got.Files)
	}
	sharded := got.ModelFiles()
	if sharded[0].ShardIndex != 1 || sharded[0].ShardTotal != 2 {
		t.Fatalf("shard metadata %#v", sharded)
	}

	_, err = SelectGGUF([]TreeEntry{{Type: "file", Path: "only-Q4_K_M-00001-of-00002.gguf"}})
	if !errors.Is(err, ErrIncompleteShards) {
		t.Fatalf("incomplete: %v", err)
	}
	_, err = SelectGGUF([]TreeEntry{{Type: "file", Path: "only-Q3_K_M.gguf"}})
	if !errors.Is(err, ErrQuantBelowFloor) {
		t.Fatalf("floor: %v", err)
	}
	_, err = SelectGGUF(nil)
	if !errors.Is(err, ErrNoGGUF) {
		t.Fatalf("empty: %v", err)
	}
	embed, err := selectGroups(GroupGGUF([]TreeEntry{{Type: "file", Path: "embed-Q4_0.gguf", Size: 4}}), RoleEmbedding)
	if err != nil || embed.Quant != QuantQ4_0 {
		t.Fatalf("embedding below floor should be allowed: %#v %v", embed, err)
	}

	plain := TreeEntry{OID: strings.Repeat("a", 40)}
	if plain.SHA256() != "" {
		t.Fatal("git oid must not be treated as SHA-256")
	}
	plain.LFS = &HFLFS{OID: "sha256:" + sha}
	if plain.SHA256() != sha {
		t.Fatalf("sha = %q", plain.SHA256())
	}
}

func TestHFTreeSearchAndProbe(t *testing.T) {
	token := "hf_testtokenvalue"
	sha := strings.Repeat("cd", 32)
	var searches atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.RequestURI(), token) {
			t.Errorf("token leaked into %s", r.URL.RequestURI())
		}
		switch {
		case strings.Contains(r.URL.Path, "/tree/"):
			if r.Header.Get("Authorization") != "Bearer "+token {
				t.Errorf("tree auth = %q", r.Header.Get("Authorization"))
			}
			if r.URL.Query().Get("cursor") == "2" {
				fmt.Fprintf(w, `[{"type":"file","path":"model-Q4_K_M-00002-of-00002.gguf","lfs":{"oid":"%s","size":11}}]`, sha)
				return
			}
			w.Header().Set("Link", `</api/models/acme/repo/tree/main?cursor=2>; rel="next"`)
			fmt.Fprintf(w, `[{"type":"file","path":"model-Q4_K_M-00001-of-00002.gguf","lfs":{"oid":"sha256:%s","size":10}}]`, sha)
		case r.URL.Path == "/api/models":
			searches.Add(1)
			if r.URL.Query().Get("filter") != "gguf" || r.URL.Query().Get("sort") != "downloads" {
				t.Errorf("search query = %s", r.URL.RawQuery)
			}
			limit := r.URL.Query().Get("limit")
			if searches.Load() == 1 && limit != "100" {
				t.Errorf("capped limit = %s", limit)
			}
			if searches.Load() == 2 && limit != "20" {
				t.Errorf("default limit = %s", limit)
			}
			_, _ = w.Write([]byte(`[{"modelId":"acme/hidden","gated":"auto","pipelineTag":"text-generation","downloads":9,"private":false}]`))
		case strings.Contains(r.URL.Path, "/resolve/"):
			if got := r.Header.Get("Range"); got != fmt.Sprintf("bytes=0-%d", GGUFProbeBytes-1) {
				t.Errorf("range = %q", got)
			}
			w.Header().Set("Content-Range", "bytes 0-1023/42")
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(testGGUF())
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	c, err := NewHFClient("Bearer "+token, WithHFBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	entries, err := c.Tree(context.Background(), "acme/repo", "")
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 2 {
		t.Fatalf("pages = %#v", entries)
	}
	group, err := SelectGGUF(entries)
	if err != nil || !group.Complete || group.Files[0].SHA256 != sha {
		t.Fatalf("grouped %#v %v", group, err)
	}

	found, err := c.SearchGGUF(context.Background(), "qwen", 500)
	if err != nil {
		t.Fatal(err)
	}
	if len(found) != 1 || found[0].ID != "acme/hidden" || !found[0].Gated || found[0].PipelineTag != "text-generation" {
		t.Fatalf("search %#v", found)
	}
	if _, err := c.SearchGGUF(context.Background(), "qwen", 0); err != nil {
		t.Fatal(err)
	}

	header, err := c.ProbeGGUF(context.Background(), "acme/repo", "main", "model-Q4_K_M.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if header.Quant != QuantQ4_K_M || header.TotalSize != 42 || header.Architecture != "qwen3moe" {
		t.Fatalf("header %#v", header)
	}
}

func TestHFResolveAndFloor(t *testing.T) {
	token := "hf_testtokenvalue"
	sha := strings.Repeat("ef", 32)
	mode := "ok"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.RequestURI(), token) {
			t.Errorf("token leaked into %s", r.URL.RequestURI())
		}
		if mode == "denied" {
			http.Error(w, "denied "+token, http.StatusForbidden)
			return
		}
		if strings.Contains(r.URL.Path, "/tree/") {
			switch mode {
			case "unnamed":
				_, _ = w.Write([]byte(`[{"type":"file","path":"model.gguf","size":0}]`))
			case "low":
				_, _ = w.Write([]byte(`[{"type":"file","path":"model-Q4_K_M.gguf","size":4}]`))
			default:
				fmt.Fprintf(w, `[{"type":"file","path":"model-Q4_K_M.gguf","size":4,"lfs":{"oid":"sha256:%s","size":42}},{"type":"file","path":"model-Q2_K.gguf","size":3},{"type":"file","path":"mmproj-vision-F16.gguf","size":9}]`, sha)
			}
			return
		}
		if strings.Contains(r.URL.Path, "/resolve/") {
			w.Header().Set("Content-Range", "bytes 0-65535/42")
			w.WriteHeader(http.StatusPartialContent)
			if mode == "low" {
				_, _ = w.Write(ggufFileType(2))
				return
			}
			_, _ = w.Write(testGGUF())
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()
	c, err := NewHFClient(token, WithHFBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	res, err := c.Resolve(context.Background(), "acme/repo", "", RoleChat)
	if err != nil {
		t.Fatal(err)
	}
	if res.Quant != QuantQ4_K_M || res.Revision != "main" || res.Model.Name != "Test Model" || res.Model.ContextLength != 32768 {
		t.Fatalf("resolved %#v", res)
	}
	if len(res.Files) != 1 || res.Files[0].SHA256 != sha || res.Files[0].Size != 42 || strings.Contains(res.Files[0].URL, token) {
		t.Fatalf("files %#v", res.Files)
	}
	if err := (Catalog{SchemaVersion: SchemaVersion, Models: []Model{res.Model}}).Validate(); err != nil {
		t.Fatal(err)
	}

	mode = "low"
	if _, err := c.Resolve(context.Background(), "acme/repo", "main", RoleChat); !errors.Is(err, ErrQuantBelowFloor) {
		t.Fatalf("mislabeled Q4_0 file: %v", err)
	}

	mode = "unnamed"
	res, err = c.Resolve(context.Background(), "acme/repo", "main", RoleChat)
	if err != nil || res.Quant != QuantQ4_K_M || res.Model.ID != "acme/repo" {
		t.Fatalf("unnamed resolve %#v %v", res, err)
	}

	mode = "denied"
	_, err = c.Tree(context.Background(), "acme/repo", "main")
	if err == nil || strings.Contains(err.Error(), token) {
		t.Fatalf("error leaked token or was empty: %v", err)
	}
}

func TestProbeIgnoresBodyBeyondWindow(t *testing.T) {
	payload := append(testGGUF(), make([]byte, GGUFProbeBytes)...)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", fmt.Sprintf("%d", len(payload)))
		_, _ = w.Write(payload)
	}))
	defer srv.Close()
	c, err := NewHFClient("", WithHFBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	h, err := c.ProbeGGUF(context.Background(), "acme/repo", "main", "model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if h.Quant != QuantQ4_K_M || h.TotalSize != int64(len(payload)) {
		t.Fatalf("header %#v", h)
	}
}

func TestHFRejectsCrossOriginPage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Link", `<https://evil.example/next>; rel="next"`)
		_, _ = w.Write([]byte(`[]`))
	}))
	defer srv.Close()
	c, err := NewHFClient("", WithHFBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Tree(context.Background(), "acme/repo", "main")
	if err == nil || !strings.Contains(err.Error(), "cross-origin") {
		t.Fatalf("err = %v", err)
	}
}

func TestNewHFClientValidation(t *testing.T) {
	if _, err := NewHFClient("bad\ntoken"); err == nil {
		t.Fatal("expected token error")
	}
	if _, err := NewHFClient("ok", WithHFBaseURL("ftp://example.test")); err == nil {
		t.Fatal("expected base URL error")
	}
	if _, err := NewHFClient("", WithHFBaseURL("https://user:pass@example.test")); err == nil {
		t.Fatal("expected userinfo rejection")
	}
	c, err := NewHFClient("", WithHFBaseURL("https://example.test/"))
	if err != nil {
		t.Fatal(err)
	}
	rawURL, err := c.ResolveURL("acme/repo", "main", "dir/model-Q4_K_M.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if rawURL != "https://example.test/acme/repo/resolve/main/dir/model-Q4_K_M.gguf" {
		t.Fatalf("url = %s", rawURL)
	}
	if _, err := c.ResolveURL("a/b/c", "main", "model.gguf"); err == nil {
		t.Fatal("expected repo error")
	}
	if _, err := c.ResolveURL("acme/repo", "../main", "model.gguf"); err == nil {
		t.Fatal("expected revision error")
	}
}

func ggufFileType(ft uint32) []byte {
	var b ggufBuilder
	b.WriteString("GGUF")
	b.u32(3)
	b.u64(0)
	b.u64(1)
	b.kvU32("general.file_type", ft)
	return b.Bytes()
}
