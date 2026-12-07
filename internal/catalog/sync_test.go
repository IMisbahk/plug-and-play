package catalog

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func catalogBody(id string) []byte {
	return []byte(`{"schema_version":1,"models":[{"id":"` + id + `","role":"chat"}]}`)
}

func newTestSyncer(t *testing.T, url, cachePath string) *Syncer {
	t.Helper()
	s, err := NewSyncer(SyncOptions{URL: url, CachePath: cachePath, Timeout: time.Second})
	if err != nil {
		t.Fatalf("NewSyncer: %v", err)
	}
	return s
}

func TestSyncETagUpdatedAndNotModified(t *testing.T) {
	var requests atomic.Int32
	var conditional atomic.Value
	conditional.Store("")
	body := catalogBody("acme/chat")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		conditional.Store(r.Header.Get("If-None-Match"))
		if r.Header.Get("If-None-Match") == `"v1"` {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.Header().Set("ETag", `"v1"`)
		_, _ = w.Write(body)
	}))
	defer srv.Close()

	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	s := newTestSyncer(t, srv.URL, cachePath)

	first, err := s.Sync(context.Background())
	if err != nil {
		t.Fatalf("first sync: %v", err)
	}
	if first.Status != StatusUpdated || first.Source != SourceNetwork || first.ETag != `"v1"` || first.Cause != nil {
		t.Fatalf("first result: %#v", first)
	}
	if m, ok := first.Catalog.Model("acme/chat"); !ok || m.Role != RoleChat {
		t.Fatalf("first catalog: %#v", first.Catalog)
	}
	if got, err := os.ReadFile(cachePath); err != nil || string(got) != string(body) {
		t.Fatalf("cache = %q, %v", got, err)
	}
	if st, err := os.Stat(cachePath); err != nil || st.Mode().Perm() != 0o644 {
		t.Fatalf("cache mode: %v %v", st, err)
	}
	if etag, err := os.ReadFile(cachePath + DefaultETagSuffix); err != nil || string(etag) != `"v1"` {
		t.Fatalf("etag = %q, %v", etag, err)
	}

	second, err := s.Sync(context.Background())
	if err != nil {
		t.Fatalf("second sync: %v", err)
	}
	if second.Status != StatusNotModified || second.Source != SourceCache || second.ETag != `"v1"` || second.Cause != nil {
		t.Fatalf("second result: %#v", second)
	}
	if got := conditional.Load().(string); got != `"v1"` {
		t.Fatalf("If-None-Match = %q", got)
	}
	if requests.Load() != 2 {
		t.Fatalf("requests = %d", requests.Load())
	}
}

func TestSyncFallsBackToEmbedded(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer srv.Close()
	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	s := newTestSyncer(t, srv.URL, cachePath)

	res, err := s.Sync(context.Background())
	if err != nil {
		t.Fatalf("sync: %v", err)
	}
	if res.Status != StatusFallback || res.Source != SourceEmbedded {
		t.Fatalf("result: %#v", res)
	}
	if res.Cause == nil {
		t.Fatal("fallback must retain the network cause")
	}
	if _, err := os.Stat(cachePath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("fallback must not create a cache: %v", err)
	}
}

func TestSyncFallsBackToExistingCache(t *testing.T) {
	var fail atomic.Bool
	body := catalogBody("acme/cached")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if fail.Load() {
			http.Error(w, "down", http.StatusBadGateway)
			return
		}
		w.Header().Set("ETag", `"one"`)
		_, _ = w.Write(body)
	}))
	defer srv.Close()
	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	s := newTestSyncer(t, srv.URL, cachePath)

	if _, err := s.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	fail.Store(true)
	res, err := s.Sync(context.Background())
	if err != nil {
		t.Fatalf("fallback sync: %v", err)
	}
	if res.Status != StatusFallback || res.Source != SourceCache || res.Cause == nil {
		t.Fatalf("result: %#v", res)
	}
	if _, ok := res.Catalog.Model("acme/cached"); !ok {
		t.Fatalf("cached catalog missing: %#v", res.Catalog)
	}
}

func TestSyncTimeoutFallsBack(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
		_, _ = w.Write(catalogBody("late"))
	}))
	defer srv.Close()
	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	s, err := NewSyncer(SyncOptions{URL: srv.URL, CachePath: cachePath, Timeout: 20 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	res, err := s.Sync(context.Background())
	if err != nil {
		t.Fatalf("sync: %v", err)
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("timeout not enforced, elapsed %v", elapsed)
	}
	if res.Status != StatusFallback || res.Source != SourceEmbedded || res.Cause == nil {
		t.Fatalf("result: %#v", res)
	}
	if !errors.Is(res.Cause, context.DeadlineExceeded) {
		t.Fatalf("cause = %v, want deadline exceeded", res.Cause)
	}
}

func TestSyncInvalidPayloadDoesNotClobberCache(t *testing.T) {
	var invalid atomic.Bool
	good := catalogBody("acme/good")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if invalid.Load() {
			w.Header().Set("ETag", `"bad"`)
			_, _ = w.Write([]byte(`{"schema_version":1,"models":[]}`))
			return
		}
		w.Header().Set("ETag", `"good"`)
		_, _ = w.Write(good)
	}))
	defer srv.Close()
	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	s := newTestSyncer(t, srv.URL, cachePath)

	if _, err := s.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}
	invalid.Store(true)
	res, err := s.Sync(context.Background())
	if err != nil {
		t.Fatalf("sync: %v", err)
	}
	if res.Status != StatusFallback || res.Source != SourceCache || res.Cause == nil {
		t.Fatalf("result: %#v", res)
	}
	if _, ok := res.Catalog.Model("acme/good"); !ok {
		t.Fatalf("cache was clobbered: %#v", res.Catalog)
	}
	if got, err := os.ReadFile(cachePath); err != nil || string(got) != string(good) {
		t.Fatalf("cache = %q, %v", got, err)
	}
	if etag, err := os.ReadFile(cachePath + DefaultETagSuffix); err != nil || string(etag) != `"good"` {
		t.Fatalf("etag = %q, %v", etag, err)
	}
}

func TestSyncNotModifiedWithoutCacheFallsBack(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotModified)
	}))
	defer srv.Close()
	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	s := newTestSyncer(t, srv.URL, cachePath)

	res, err := s.Sync(context.Background())
	if err != nil {
		t.Fatalf("sync: %v", err)
	}
	if res.Status != StatusFallback || res.Source != SourceEmbedded || res.Cause == nil {
		t.Fatalf("result: %#v", res)
	}
}

func TestLoadOfflinePrefersCache(t *testing.T) {
	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	if err := writeFileAtomic(cachePath, catalogBody("acme/offline"), 0o644); err != nil {
		t.Fatal(err)
	}
	res, err := LoadOffline(cachePath)
	if err != nil {
		t.Fatal(err)
	}
	if res.Status != StatusOffline || res.Source != SourceCache || res.Cause != nil {
		t.Fatalf("result: %#v", res)
	}
	if _, ok := res.Catalog.Model("acme/offline"); !ok {
		t.Fatalf("catalog: %#v", res.Catalog)
	}
}

func TestLoadOfflineUsesEmbedded(t *testing.T) {
	res, err := LoadOffline(filepath.Join(t.TempDir(), "missing.json"))
	if err != nil {
		t.Fatal(err)
	}
	if res.Status != StatusOffline || res.Source != SourceEmbedded {
		t.Fatalf("result: %#v", res)
	}
}

func TestSyncConcurrentReaders(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("ETag", `"race"`)
		_, _ = w.Write(catalogBody("acme/race"))
	}))
	defer srv.Close()
	cachePath := filepath.Join(t.TempDir(), "catalog.json")
	s := newTestSyncer(t, srv.URL, cachePath)
	if _, err := s.Sync(context.Background()); err != nil {
		t.Fatal(err)
	}

	done := make(chan struct{})
	for i := 0; i < 8; i++ {
		go func() {
			defer func() { done <- struct{}{} }()
			res, err := LoadOffline(cachePath)
			if err != nil {
				t.Errorf("LoadOffline: %v", err)
				return
			}
			if _, ok := res.Catalog.Model("acme/race"); !ok {
				t.Errorf("missing model")
			}
		}()
	}
	for i := 0; i < 8; i++ {
		<-done
	}
}

func TestNewSyncerValidation(t *testing.T) {
	bad := []SyncOptions{
		{URL: "ftp://example.test/catalog.json"},
		{URL: "https://user:pass@example.test/catalog.json"},
		{URL: "https://example.test/catalog.json", Embedded: []byte(`{}`)},
	}
	for _, opts := range bad {
		if _, err := NewSyncer(opts); err == nil {
			t.Errorf("NewSyncer(%#v) unexpectedly succeeded", opts)
		}
	}
	if _, err := NewSyncer(SyncOptions{URL: "https://example.test/catalog.json"}); err != nil {
		t.Fatalf("valid options: %v", err)
	}
}

func TestWriteFileAtomic(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "nested")
	path := filepath.Join(dir, "catalog.json")
	if err := writeFileAtomic(path, []byte("one"), 0o644); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(path); err != nil || string(b) != "one" {
		t.Fatalf("read = %q, %v", b, err)
	}
	if st, err := os.Stat(path); err != nil || st.Mode().Perm() != 0o644 {
		t.Fatalf("mode = %v, %v", st, err)
	}
	if err := writeFileAtomic(path, []byte("two"), 0o600); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(path); err != nil || string(b) != "two" {
		t.Fatalf("replace = %q, %v", b, err)
	}
	if st, err := os.Stat(path); err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("replace mode = %v, %v", st, err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Fatalf("temporary file left behind: %s", e.Name())
		}
	}
}

func TestSyncDropsInjectedETag(t *testing.T) {
	var got atomic.Value
	got.Store("")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got.Store(r.Header.Get("If-None-Match"))
		w.Header().Set("ETag", "\"clean\"")
		_, _ = w.Write(catalogBody("acme/etag"))
	}))
	defer srv.Close()
	dir := t.TempDir()
	cachePath := filepath.Join(dir, "catalog.json")
	if err := os.WriteFile(cachePath, catalogBody("acme/old"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cachePath+DefaultETagSuffix, []byte("\"v1\"\r\nX-Injected: yes"), 0o644); err != nil {
		t.Fatal(err)
	}
	s := newTestSyncer(t, srv.URL, cachePath)
	res, err := s.Sync(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if got.Load().(string) != "" {
		t.Fatalf("injected etag was replayed: %q", got.Load())
	}
	if res.ETag != `"clean"` {
		t.Fatalf("etag = %q", res.ETag)
	}
}

func TestReadLimited(t *testing.T) {
	got, err := readLimited(strings.NewReader("abc"), 3)
	if err != nil || string(got) != "abc" {
		t.Fatalf("readLimited = %q, %v", got, err)
	}
	if _, err := readLimited(io.LimitReader(strings.NewReader("abcd"), 10), 3); err == nil {
		t.Fatal("expected size error")
	}
}
