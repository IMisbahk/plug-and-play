package catalog

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	// DefaultCatalogURL points at the canonical GitHub-hosted catalog.
	DefaultCatalogURL = "https://raw.githubusercontent.com/IMisbahk/plug-and-play/main/catalog/catalog.json"
	// DefaultSyncTimeout is the hard budget for a catalog refresh.
	DefaultSyncTimeout = 2500 * time.Millisecond
	// MaxCatalogBytes bounds untrusted catalog responses.
	MaxCatalogBytes = 4 << 20
	// DefaultETagSuffix is appended to the cache path when no ETag path is set.
	DefaultETagSuffix = ".etag"
	catalogUserAgent  = "pnp-catalog/1"
)

// Source identifies where the returned catalog came from.
type Source string

const (
	SourceNetwork  Source = "network"
	SourceCache    Source = "cache"
	SourceEmbedded Source = "embedded"
)

// SyncStatus describes the outcome of a refresh attempt.
type SyncStatus string

const (
	StatusUpdated     SyncStatus = "updated"
	StatusNotModified SyncStatus = "not-modified"
	StatusFallback    SyncStatus = "fallback"
	StatusOffline     SyncStatus = "offline"
)

// SyncResult is the usable catalog plus provenance. Cause carries a degraded
// network/cache error without preventing callers from using Catalog.
type SyncResult struct {
	Status  SyncStatus
	Source  Source
	Catalog Catalog
	ETag    string
	Cause   error
}

// SyncOptions configures a Syncer. CachePath enables atomic disk caching;
// leave it empty for memory-only refreshes. Embedded overrides the built-in
// offline fallback and is primarily useful to tests and integrators.
type SyncOptions struct {
	URL        string
	CachePath  string
	ETagPath   string
	HTTPClient *http.Client
	Timeout    time.Duration
	Offline    bool
	Embedded   []byte
}

// Syncer fetches, validates, and atomically caches the catalog.
type Syncer struct {
	opts     SyncOptions
	fallback []byte
}

// NewSyncer validates options and prepares an offline fallback.
func NewSyncer(opts SyncOptions) (*Syncer, error) {
	if opts.URL == "" {
		opts.URL = DefaultCatalogURL
	}
	u, err := url.Parse(opts.URL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil {
		return nil, fmt.Errorf("catalog: sync: invalid URL")
	}
	if opts.Timeout <= 0 {
		opts.Timeout = DefaultSyncTimeout
	}
	if opts.HTTPClient == nil {
		opts.HTTPClient = &http.Client{Timeout: opts.Timeout}
	}
	if opts.ETagPath == "" && opts.CachePath != "" {
		opts.ETagPath = opts.CachePath + DefaultETagSuffix
	}
	fallback := opts.Embedded
	if len(fallback) == 0 {
		fallback = embeddedCatalog
	}
	if _, err := Parse(fallback); err != nil {
		return nil, fmt.Errorf("catalog: sync: invalid embedded fallback: %w", err)
	}
	return &Syncer{opts: opts, fallback: append([]byte(nil), fallback...)}, nil
}

// Sync refreshes the catalog. Network failures intentionally degrade to the
// disk cache and then the embedded copy; Cause records the original failure.
func (s *Syncer) Sync(ctx context.Context) (SyncResult, error) {
	if s == nil {
		return SyncResult{}, fmt.Errorf("catalog: sync: nil syncer")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if s.opts.Offline {
		return s.fallbackResult(StatusOffline, nil)
	}

	etag := cleanETag(s.cachedETag())
	reqCtx, cancel := context.WithTimeout(ctx, s.opts.Timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, s.opts.URL, nil)
	if err != nil {
		return SyncResult{}, fmt.Errorf("catalog: sync: build request: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", catalogUserAgent)
	if etag != "" {
		req.Header.Set("If-None-Match", etag)
	}

	resp, err := s.opts.HTTPClient.Do(req)
	if err != nil {
		return s.fallbackResult(StatusFallback, fmt.Errorf("catalog: sync: fetch: %w", err))
	}
	defer func() { _ = resp.Body.Close() }()

	switch resp.StatusCode {
	case http.StatusNotModified:
		if s.opts.CachePath == "" {
			return s.fallbackResult(StatusFallback, fmt.Errorf("catalog: sync: server returned 304 without a cache"))
		}
		c, cachedETag, err := loadCached(s.opts.CachePath, s.opts.ETagPath)
		if err != nil {
			return s.fallbackResult(StatusFallback, fmt.Errorf("catalog: sync: cached catalog unavailable: %w", err))
		}
		return SyncResult{Status: StatusNotModified, Source: SourceCache, Catalog: c, ETag: cachedETag}, nil
	case http.StatusOK:
		// Handled below.
	default:
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
		return s.fallbackResult(StatusFallback, fmt.Errorf("catalog: sync: unexpected HTTP status %s", resp.Status))
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, MaxCatalogBytes+1))
	if err != nil {
		return s.fallbackResult(StatusFallback, fmt.Errorf("catalog: sync: read body: %w", err))
	}
	if len(body) > MaxCatalogBytes {
		return s.fallbackResult(StatusFallback, fmt.Errorf("catalog: sync: response exceeds %d bytes", MaxCatalogBytes))
	}
	cat, err := Parse(body)
	if err != nil {
		// Never let a malformed upstream response clobber a good cache.
		return s.fallbackResult(StatusFallback, fmt.Errorf("catalog: sync: invalid upstream catalog: %w", err))
	}
	newETag := cleanETag(resp.Header.Get("ETag"))
	result := SyncResult{Status: StatusUpdated, Source: SourceNetwork, Catalog: cat, ETag: newETag}
	if s.opts.CachePath == "" {
		return result, nil
	}
	if err := writeFileAtomic(s.opts.CachePath, body, 0o644); err != nil {
		return result, fmt.Errorf("catalog: sync: persist catalog: %w", err)
	}
	if s.opts.ETagPath != "" {
		if err := writeFileAtomic(s.opts.ETagPath, []byte(newETag), 0o644); err != nil {
			return result, fmt.Errorf("catalog: sync: persist etag: %w", err)
		}
	}
	return result, nil
}

func (s *Syncer) cachedETag() string {
	if s.opts.CachePath == "" || s.opts.ETagPath == "" {
		return ""
	}
	b, err := os.ReadFile(s.opts.ETagPath)
	if err != nil {
		return ""
	}
	return cleanETag(string(b))
}

// cleanETag keeps a single header-safe ETag token. Newlines and NUL bytes are
// dropped so a cached value cannot inject headers on the next request.
func cleanETag(s string) string {
	s = strings.TrimSpace(s)
	if s == "" || strings.ContainsAny(s, "\r\n\x00") {
		return ""
	}
	return s
}

func (s *Syncer) fallbackResult(status SyncStatus, cause error) (SyncResult, error) {
	if s.opts.CachePath != "" {
		c, etag, err := loadCached(s.opts.CachePath, s.opts.ETagPath)
		if err == nil {
			return SyncResult{Status: status, Source: SourceCache, Catalog: c, ETag: etag, Cause: cause}, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			cause = errors.Join(cause, fmt.Errorf("catalog: sync: cache: %w", err))
		}
	}
	c, err := Parse(s.fallback)
	if err != nil {
		return SyncResult{}, fmt.Errorf("catalog: sync: parse embedded fallback: %w", err)
	}
	return SyncResult{Status: status, Source: SourceEmbedded, Catalog: c, Cause: cause}, nil
}

// LoadOffline prefers a valid disk cache and otherwise uses the embedded copy.
func LoadOffline(cachePath string) (SyncResult, error) {
	s, err := NewSyncer(SyncOptions{CachePath: cachePath, Offline: true})
	if err != nil {
		return SyncResult{}, err
	}
	return s.Sync(context.Background())
}

func loadCached(cachePath, etagPath string) (Catalog, string, error) {
	b, err := os.ReadFile(cachePath)
	if err != nil {
		return Catalog{}, "", err
	}
	c, err := Parse(b)
	if err != nil {
		return Catalog{}, "", err
	}
	etag := ""
	if etagPath != "" {
		if e, err := os.ReadFile(etagPath); err == nil {
			etag = cleanETag(string(e))
		}
	}
	return c, etag, nil
}

// writeFileAtomic writes a sibling temporary file, syncs it, closes it, and
// renames it over path. The containing directory is synced best-effort.
func writeFileAtomic(path string, data []byte, perm os.FileMode) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create directory: %w", err)
	}
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+"-*.tmp")
	if err != nil {
		return fmt.Errorf("create temporary file: %w", err)
	}
	name := f.Name()
	defer func() {
		if name != "" {
			_ = os.Remove(name)
		}
	}()
	if err = f.Chmod(perm); err == nil {
		_, err = f.Write(data)
	}
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return fmt.Errorf("write: %w", err)
	}
	if err = os.Rename(name, path); err != nil {
		return fmt.Errorf("replace: %w", err)
	}
	name = ""
	if d, openErr := os.Open(dir); openErr == nil {
		_ = d.Sync()
		_ = d.Close()
	}
	return nil
}
