// Package download implements a resumable, concurrent HTTP downloader for
// GGUF model shards.
//
// A transfer downloads fixed-size byte ranges from a Hugging Face resolve URL
// into a sibling ".part" file while persisting completed chunk indices to a
// private ".state.json" sidecar. Interrupted runs resume from the last stored
// chunk instead of starting over. Chunk bytes are synced before the state file
// claims they are durable. Once every chunk is present the partial file is
// streamed through SHA-256 and compared with the expected LFS oid before an
// atomic rename into its final path. Chat quantization tokens below IQ4_XS,
// and any unknown quantization, are refused before the network is used.
// An explicit embedding role may use a known quantization below that floor.
// Disk pre-flight counts allocated blocks, so a sparse partial file still
// requires free space for the bytes that remain.
//
// DownloadAll fetches separate shard files in index order, bounded by
// Options.ShardConcurrency. Each file keeps its own partial, state sidecar,
// and progress snapshots. Results stay in source order.
//
// CLI wiring (Wave 4): pass every shard of one model in catalog order and
// read Results[i] as Sources[i]. Set Source.Role to RoleEmbedding only for an
// explicit embedding selection; the default is chat and fails closed. Repeat
// Quant and Role on resume. OnProgress may run concurrently; key snapshots by
// Snapshot.Path, which is the local destination and never a URL or token.
// Options.Concurrency is the Range worker count inside one file.
// Options.ShardConcurrency is the number of files in flight (default
// DefaultShardConcurrency).
//
// Secrets are never persisted or logged. HF_TOKEN is only sent to Hugging Face
// hosts (and explicitly allow-listed hosts used by tests), and errors redact URL
// query strings and userinfo.
package download

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultConcurrency = 4
	// DefaultShardConcurrency is how many files DownloadAll fetches at once
	// when Options.ShardConcurrency is not positive. The CLI can surface a
	// higher value, but New clamps both knobs to maxConcurrency.
	DefaultShardConcurrency = 4
	maxConcurrency          = 32
	defaultChunkSize        = 8 << 20
	defaultMaxRetries       = 3
	defaultRetryBackoff     = 500 * time.Millisecond
	defaultProbeTimeout     = 20 * time.Second
	defaultUserAgent        = "pnp-downloader/1"
	stateVersion            = 1
	maxChunks               = 1 << 16
	readBufferSize          = 128 << 10
)

// ErrUnauthorized indicates an HTTP 401 or 403 response.
var ErrUnauthorized = errors.New("download: unauthorized")

// ErrNotFound indicates an HTTP 404 or 410 response.
var ErrNotFound = errors.New("download: not found")

// ErrSizeMismatch indicates that the server advertised a different size than
// the catalog supplied.
var ErrSizeMismatch = errors.New("download: size mismatch")

// ErrUnknownSize indicates that neither the caller nor the server supplied a
// usable content length.
var ErrUnknownSize = errors.New("download: unknown file size")

// ErrRangeUnsupported indicates a server that ignores Range headers.
var ErrRangeUnsupported = errors.New("download: server does not support range requests")

// ErrDestinationNotRegular indicates an existing destination that is not a
// regular file (for example, a directory or device).
var ErrDestinationNotRegular = errors.New("download: destination is not a regular file")

// ErrDuplicateDestination indicates DownloadAll was given two sources that
// resolve to the same local path. They are refused before any transfer so
// concurrent shards cannot share a partial file.
var ErrDuplicateDestination = errors.New("download: duplicate destination")

// Source describes one file to download. Size and SHA256 are optional: Size is
// discovered with a HEAD/Range probe when zero, and SHA256 verification is
// skipped when empty.
type Source struct {
	URL    string `json:"url"`
	Path   string `json:"path"`
	Size   int64  `json:"size,omitempty"`
	SHA256 string `json:"sha256,omitempty"`
	// Quant is the catalog quantization name, such as IQ4_XS. Shard file names
	// that omit the token must set it. An unknown name is refused for every
	// role. Chat names below IQ4_XS are refused. RoleEmbedding may name a
	// known quantization below the floor.
	Quant string `json:"quant,omitempty"`
	// Role is RoleChat, RoleEmbedding, or empty (chat). The CLI must set
	// RoleEmbedding only when the user or the catalog explicitly selects an
	// embedding model, and must send the same value on every resume.
	Role string `json:"role,omitempty"`
}

// RemoteFile is the metadata Download needs from a catalog entry or a
// Hugging Face tree row. Adapters live in the lead-owned wiring layer so this
// package does not import those packages while they are written concurrently.
type RemoteFile interface {
	DownloadURL() string
	LocalPath() string
	SizeBytes() int64
	ContentSHA256() string
	Quantization() string
}

// fileWithRole is optional. Adapters that know the catalog role can expose
// Role() without a new required method on RemoteFile. The CLI should
// implement it for embedding models; chat adapters can omit it.
type fileWithRole interface {
	Role() string
}

// SourceFrom builds a Source from a RemoteFile. A nil interface is rejected.
// A typed nil pointer still panics; callers must pass a real value. When file
// also implements Role() string, that role is copied onto Source.
func SourceFrom(file RemoteFile) (Source, error) {
	if file == nil {
		return Source{}, errors.New("download: missing remote file")
	}
	src := Source{
		URL:    file.DownloadURL(),
		Path:   file.LocalPath(),
		Size:   file.SizeBytes(),
		SHA256: file.ContentSHA256(),
		Quant:  file.Quantization(),
	}
	if withRole, ok := file.(fileWithRole); ok {
		src.Role = withRole.Role()
	}
	return src, nil
}

// Options configures a Downloader. Zero values select safe defaults.
type Options struct {
	// Client performs HTTP requests. A plain client is used when nil.
	Client *http.Client
	// Token is sent as a Bearer token to Hugging Face hosts. When empty the
	// downloader falls back to the HF_TOKEN environment variable.
	Token string
	// TokenHosts adds explicit hosts (exact match or dot-suffixed subdomains)
	// that are allowed to receive Token. Loopback hosts are always allowed.
	TokenHosts []string
	// Concurrency is the number of parallel Range workers inside one file
	// (default 4, clamped to 32).
	Concurrency int
	// ShardConcurrency is how many files DownloadAll fetches at once
	// (default DefaultShardConcurrency, clamped to 32). Files start in index
	// order. A failure cancels in-flight files and files that have not
	// started. The CLI should leave this at the default unless an operator
	// flag overrides it.
	ShardConcurrency int
	// ChunkSize is the byte range per worker (default 8 MiB).
	ChunkSize int64
	// MaxRetries is the retry count per chunk for transient failures. Zero
	// selects the default (3); a negative value disables retries.
	MaxRetries int
	// RetryBackoff is the initial exponential backoff (default 500ms).
	RetryBackoff time.Duration
	// ProbeTimeout bounds metadata discovery (default 20s).
	ProbeTimeout time.Duration
	// UserAgent identifies pnp to model hosts.
	UserAgent string
	// OnProgress receives throttled snapshots. Download and DownloadAll may
	// call it concurrently, including once per in-flight shard. Snapshot.Path
	// is the local destination. The callback must return quickly.
	OnProgress func(Snapshot)
	// Now is injectable for deterministic tests (default time.Now).
	Now func() time.Time
	// Statfs is injectable for disk pre-flight tests (default platform probe).
	Statfs StatfsFunc
	// AllocatedBytes reports bytes already reserved on disk for a path.
	// Missing files report 0. When nil, the platform probe is used. Tests
	// inject this so sparse-file accounting does not depend on the host FS.
	AllocatedBytes func(path string) int64
	// DiskReserve is extra free space required beyond the transfer size.
	DiskReserve int64
	// FileMode is the final model file mode (default 0644).
	FileMode os.FileMode
}

// Result summarizes one completed or skipped download.
type Result struct {
	Path         string        `json:"path"`
	Size         int64         `json:"size"`
	SHA256       string        `json:"sha256,omitempty"`
	Downloaded   int64         `json:"downloaded"`
	ResumedBytes int64         `json:"resumed_bytes"`
	Chunks       int           `json:"chunks"`
	Workers      int           `json:"workers"`
	Duration     time.Duration `json:"duration_ns"`
	Skipped      bool          `json:"skipped"`
}

// Downloader performs resumable ranged downloads. It is safe for concurrent
// use across different Source values; two downloads must not target the same
// destination path at the same time.
type Downloader struct {
	opts Options
}

// New returns a Downloader with defaults applied.
func New(opts Options) *Downloader {
	if opts.Client == nil {
		opts.Client = &http.Client{}
	}
	if opts.Concurrency <= 0 {
		opts.Concurrency = defaultConcurrency
	}
	if opts.Concurrency > maxConcurrency {
		opts.Concurrency = maxConcurrency
	}
	if opts.ShardConcurrency <= 0 {
		opts.ShardConcurrency = DefaultShardConcurrency
	}
	if opts.ShardConcurrency > maxConcurrency {
		opts.ShardConcurrency = maxConcurrency
	}
	if opts.ChunkSize <= 0 {
		opts.ChunkSize = defaultChunkSize
	}
	if opts.MaxRetries < 0 {
		opts.MaxRetries = 0
	} else if opts.MaxRetries == 0 {
		opts.MaxRetries = defaultMaxRetries
	}
	if opts.RetryBackoff <= 0 {
		opts.RetryBackoff = defaultRetryBackoff
	}
	if opts.ProbeTimeout <= 0 {
		opts.ProbeTimeout = defaultProbeTimeout
	}
	if opts.UserAgent == "" {
		opts.UserAgent = defaultUserAgent
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	if opts.Statfs == nil {
		opts.Statfs = diskFree
	}
	if opts.AllocatedBytes == nil {
		opts.AllocatedBytes = allocatedBytes
	}
	if opts.DiskReserve < 0 {
		opts.DiskReserve = 0
	}
	if opts.FileMode == 0 {
		opts.FileMode = 0o644
	}
	if opts.Token == "" {
		opts.Token = strings.TrimSpace(os.Getenv("HF_TOKEN"))
	}
	opts.TokenHosts = append([]string(nil), opts.TokenHosts...)
	return &Downloader{opts: opts}
}

// Download fetches one Source, resuming from a compatible partial transfer.
func (d *Downloader) Download(ctx context.Context, src Source) (Result, error) {
	started := d.opts.Now()
	if err := validateSource(src); err != nil {
		return Result{}, err
	}
	if err := os.MkdirAll(filepath.Dir(src.Path), 0o755); err != nil {
		return Result{}, fmt.Errorf("download: create destination directory: %w", err)
	}

	checked := false
	if src.Size > 0 || normalizeSHA256(src.SHA256) != "" {
		checked = true
		skipped, size, err := d.skipExisting(src, src.Size)
		if err != nil {
			return Result{}, err
		}
		if skipped {
			return Result{Path: src.Path, Size: size, SHA256: normalizeSHA256(src.SHA256), Skipped: true, Duration: d.opts.Now().Sub(started)}, nil
		}
	}

	if src.Size > 0 {
		if err := checkDisk(d.opts.Statfs, filepath.Dir(src.Path), d.needBytes(partPath(src.Path), src.Size)); err != nil {
			return Result{}, err
		}
	}

	probe, err := d.probe(ctx, src)
	if err != nil {
		return Result{}, err
	}
	size := probe.size
	if src.Size > 0 {
		if size > 0 && size != src.Size {
			return Result{}, fmt.Errorf("download: %s: server size %d != expected %d: %w", filepath.Base(src.Path), size, src.Size, ErrSizeMismatch)
		}
		size = src.Size
	}
	if size <= 0 {
		return Result{}, fmt.Errorf("download: %s: %w", filepath.Base(src.Path), ErrUnknownSize)
	}
	if !checked {
		skipped, existingSize, err := d.skipExisting(src, size)
		if err != nil {
			return Result{}, err
		}
		if skipped {
			return Result{Path: src.Path, Size: existingSize, SHA256: normalizeSHA256(src.SHA256), Skipped: true, Duration: d.opts.Now().Sub(started)}, nil
		}
	}
	if src.Size == 0 {
		if err := checkDisk(d.opts.Statfs, filepath.Dir(src.Path), d.needBytes(partPath(src.Path), size)); err != nil {
			return Result{}, err
		}
	}

	chunkSize := chunkSizeFor(size, d.opts.ChunkSize)
	var stats transferStats
	if probe.ranges {
		stats, err = d.downloadRanged(ctx, src, size, chunkSize, probe.etag)
		if errors.Is(err, ErrRangeUnsupported) {
			// A server can advertise ranges and still ignore them. Fall back
			// to a single sequential stream from scratch.
			_ = os.Remove(partPath(src.Path))
			_ = os.Remove(statePath(src.Path))
			stats, err = d.downloadSingle(ctx, src, size)
		}
	} else {
		stats, err = d.downloadSingle(ctx, src, size)
	}
	if err != nil {
		return Result{}, err
	}
	return Result{
		Path:         src.Path,
		Size:         size,
		SHA256:       normalizeSHA256(src.SHA256),
		Downloaded:   stats.downloaded,
		ResumedBytes: stats.resumed,
		Chunks:       stats.chunks,
		Workers:      stats.workers,
		Duration:     d.opts.Now().Sub(started),
	}, nil
}

// DownloadAll downloads every source with bounded concurrency. Files start in
// index order, and at most Options.ShardConcurrency run at once. results[i]
// always corresponds to sources[i], including when a later shard finishes
// first. A failure cancels in-flight siblings and does not start later files.
//
// The returned error is the lowest-index real failure among the errors those
// transfers actually returned. Context cancellation and deadlines are used
// only when every failure is a context stop, in which case the lowest-index
// stop is returned. A lower-index transfer that is cancelled before it
// returns its own error leaves the higher-index real failure as the result.
// A cancelled parent context is returned when it is the only failure.
// Duplicate destination paths return ErrDuplicateDestination and a nil result
// slice before any transfer starts.
func (d *Downloader) DownloadAll(ctx context.Context, sources []Source) ([]Result, error) {
	if len(sources) == 0 {
		return []Result{}, nil
	}
	sources = append([]Source(nil), sources...)
	if err := duplicateDestinations(sources); err != nil {
		return nil, err
	}
	results := make([]Result, len(sources))
	errs := make([]error, len(sources))
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	limit := d.opts.ShardConcurrency
	if limit > len(sources) {
		limit = len(sources)
	}
	if limit < 1 {
		limit = 1
	}
	jobs := make(chan int)
	var wg sync.WaitGroup
	for range limit {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for index := range jobs {
				if err := ctx.Err(); err != nil {
					results[index].Path = sources[index].Path
					errs[index] = err
					continue
				}
				res, err := d.Download(ctx, sources[index])
				if res.Path == "" {
					res.Path = sources[index].Path
				}
				results[index] = res
				if err != nil {
					errs[index] = err
					cancel()
				}
			}
		}()
	}

	nextIndex := 0
feed:
	for nextIndex < len(sources) {
		select {
		case jobs <- nextIndex:
			nextIndex++
		case <-ctx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()
	if nextIndex < len(sources) {
		stopErr := ctx.Err()
		if stopErr == nil {
			stopErr = context.Canceled
		}
		for ; nextIndex < len(sources); nextIndex++ {
			results[nextIndex].Path = sources[nextIndex].Path
			errs[nextIndex] = stopErr
		}
	}
	if err := firstSourceError(sources, errs); err != nil {
		return results, err
	}
	return results, nil
}

func duplicateDestinations(sources []Source) error {
	seen := make(map[string]struct{}, len(sources))
	for _, src := range sources {
		key := filepath.Clean(src.Path)
		if key == "" || key == "." {
			continue
		}
		if _, ok := seen[key]; ok {
			return fmt.Errorf("download: duplicate destination %s: %w", filepath.Base(src.Path), ErrDuplicateDestination)
		}
		seen[key] = struct{}{}
	}
	return nil
}

func firstSourceError(sources []Source, errs []error) error {
	fallback := -1
	for i, err := range errs {
		if err == nil {
			continue
		}
		if isContextStop(err) {
			if fallback < 0 {
				fallback = i
			}
			continue
		}
		return sourceError(i, sources[i], err, len(sources))
	}
	if fallback >= 0 {
		return sourceError(fallback, sources[fallback], errs[fallback], len(sources))
	}
	return nil
}

func isContextStop(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

func sourceError(i int, src Source, err error, n int) error {
	return fmt.Errorf("download: file %d of %d (%s): %w", i+1, n, filepath.Base(src.Path), err)
}

func validateSource(src Source) error {
	if strings.TrimSpace(src.Path) == "" {
		return errors.New("download: source path is required")
	}
	u, err := url.Parse(src.URL)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return fmt.Errorf("download: invalid source URL for %s", filepath.Base(src.Path))
	}
	if src.Size < 0 {
		return fmt.Errorf("download: negative size for %s", filepath.Base(src.Path))
	}
	if want := normalizeSHA256(src.SHA256); want != "" && !isSHA256Hex(want) {
		return fmt.Errorf("download: %s: %w", filepath.Base(src.Path), ErrInvalidChecksum)
	}
	if err := enforceQuantFloor(src.Quant, src.Path, src.URL, src.Role); err != nil {
		return err
	}
	return nil
}

func partPath(dest string) string  { return dest + ".part" }
func statePath(dest string) string { return dest + ".state.json" }

// skipExisting reports whether dest is already complete. A checksum is
// preferred when supplied; otherwise an exact size match is trusted.
func (d *Downloader) skipExisting(src Source, size int64) (bool, int64, error) {
	fi, err := os.Stat(src.Path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, 0, nil
		}
		return false, 0, fmt.Errorf("download: stat destination: %w", err)
	}
	if !fi.Mode().IsRegular() {
		return false, 0, fmt.Errorf("download: %s: %w", src.Path, ErrDestinationNotRegular)
	}
	want := normalizeSHA256(src.SHA256)
	if want != "" {
		if size > 0 && fi.Size() != size {
			return false, fi.Size(), nil
		}
		if err := VerifyFile(src.Path, want); err != nil {
			if errors.Is(err, ErrChecksumMismatch) {
				return false, fi.Size(), nil
			}
			return false, fi.Size(), err
		}
		d.removeStale(src.Path)
		return true, fi.Size(), nil
	}
	if size > 0 && fi.Size() == size {
		d.removeStale(src.Path)
		return true, fi.Size(), nil
	}
	return false, fi.Size(), nil
}

func (d *Downloader) removeStale(dest string) {
	_ = os.Remove(partPath(dest))
	_ = os.Remove(statePath(dest))
}

// needBytes is the incremental free space required for size bytes at part.
// Credit is the allocated size of an existing partial file, not its logical
// length, because a sparse truncate does not reserve the unread holes.
func (d *Downloader) needBytes(part string, size int64) uint64 {
	if size <= 0 {
		return 0
	}
	var credit int64
	if d.opts.AllocatedBytes != nil {
		credit = d.opts.AllocatedBytes(part)
	}
	if credit < 0 {
		credit = 0
	}
	if credit > size {
		credit = size
	}
	remain := uint64(size - credit)
	var reserve uint64
	if d.opts.DiskReserve > 0 {
		reserve = uint64(d.opts.DiskReserve)
	}
	const maxUint64 = ^uint64(0)
	if remain > maxUint64-reserve {
		return maxUint64
	}
	return remain + reserve
}

func chunkSizeFor(size, requested int64) int64 {
	if requested <= 0 {
		requested = defaultChunkSize
	}
	if requested > size {
		requested = size
	}
	if n := chunkCount(size, requested); n > maxChunks {
		requested = (size + maxChunks - 1) / maxChunks
		if requested < 1 {
			requested = 1
		}
	}
	return requested
}

func chunkCount(size, chunkSize int64) int {
	if chunkSize <= 0 || size <= 0 {
		return 0
	}
	n := size / chunkSize
	if size%chunkSize != 0 {
		n++
	}
	return int(n)
}

func chunkBounds(index int, chunkSize, size int64) (start, end int64) {
	start = int64(index) * chunkSize
	end = start + chunkSize - 1
	if end >= size {
		end = size - 1
	}
	return start, end
}

type probeResult struct {
	size   int64
	ranges bool
	etag   string
}

func (d *Downloader) probe(ctx context.Context, src Source) (probeResult, error) {
	pctx, cancel := context.WithTimeout(ctx, d.opts.ProbeTimeout)
	defer cancel()

	head, decided, err := d.probeHead(pctx, src)
	if err != nil || decided {
		return head, err
	}

	// Confirm range support with a one-byte ranged GET. Some CDNs omit
	// Accept-Ranges on HEAD, and some hosts reject HEAD entirely. The body is
	// closed without being read so a server that ignores Range cannot push the
	// whole object through this probe.
	req, err := d.newRequest(pctx, http.MethodGet, src.URL)
	if err != nil {
		return head, err
	}
	req.Header.Set("Range", "bytes=0-0")
	resp, err := d.do(req, src.URL)
	if err != nil {
		return head, fmt.Errorf("download: probe %s: %w", filepath.Base(src.Path), err)
	}
	defer func() { _ = resp.Body.Close() }()
	if etag := resp.Header.Get("ETag"); etag != "" {
		head.etag = etag
	}
	switch resp.StatusCode {
	case http.StatusPartialContent:
		start, _, total, ok := parseContentRange(resp.Header.Get("Content-Range"))
		if !ok || start != 0 {
			return head, fmt.Errorf("download: probe %s: malformed Content-Range", filepath.Base(src.Path))
		}
		if total > 0 {
			head.size = total
		}
		head.ranges = true
		if head.size <= 0 {
			return head, fmt.Errorf("download: %s: %w", filepath.Base(src.Path), ErrUnknownSize)
		}
		return head, nil
	case http.StatusOK:
		head.ranges = false
		if resp.ContentLength > 0 {
			head.size = resp.ContentLength
		}
		return head, nil
	default:
		return head, statusErrorOf(http.MethodGet, src.URL, resp.StatusCode)
	}
}

// probeHead reports decided when HEAD answered the probe. A transport error is
// not fatal: the caller falls through to a one-byte ranged GET.
func (d *Downloader) probeHead(ctx context.Context, src Source) (probeResult, bool, error) {
	p := probeResult{size: -1}
	req, err := d.newRequest(ctx, http.MethodHead, src.URL)
	if err != nil {
		return p, true, err
	}
	resp, err := d.do(req, src.URL)
	if err != nil {
		return p, false, nil
	}
	defer func() { _ = resp.Body.Close() }()
	if etag := resp.Header.Get("ETag"); etag != "" {
		p.etag = etag
	}
	if resp.ContentLength > 0 {
		p.size = resp.ContentLength
	}
	switch resp.StatusCode {
	case http.StatusUnauthorized, http.StatusForbidden, http.StatusNotFound, http.StatusGone:
		return p, true, statusErrorOf(http.MethodHead, src.URL, resp.StatusCode)
	}
	if resp.StatusCode >= 200 && resp.StatusCode < 300 && acceptsRanges(resp.Header) && p.size > 0 {
		p.ranges = true
		return p, true, nil
	}
	return p, false, nil
}

func acceptsRanges(h http.Header) bool {
	return strings.Contains(strings.ToLower(h.Get("Accept-Ranges")), "bytes")
}

func parseContentRange(v string) (start, end, total int64, ok bool) {
	v = strings.TrimSpace(v)
	if !strings.HasPrefix(strings.ToLower(v), "bytes ") {
		return 0, 0, -1, false
	}
	v = strings.TrimSpace(v[len("bytes "):])
	slash := strings.IndexByte(v, '/')
	if slash < 0 {
		return 0, 0, -1, false
	}
	rangePart, totalPart := v[:slash], v[slash+1:]
	dash := strings.IndexByte(rangePart, '-')
	if dash < 0 {
		return 0, 0, -1, false
	}
	start, err := strconv.ParseInt(strings.TrimSpace(rangePart[:dash]), 10, 64)
	if err != nil || start < 0 {
		return 0, 0, -1, false
	}
	end, err = strconv.ParseInt(strings.TrimSpace(rangePart[dash+1:]), 10, 64)
	if err != nil || end < start {
		return 0, 0, -1, false
	}
	total = -1
	if totalPart != "*" {
		total, err = strconv.ParseInt(strings.TrimSpace(totalPart), 10, 64)
		if err != nil || total < 0 {
			total = -1
		}
	}
	return start, end, total, true
}

func (d *Downloader) newRequest(ctx context.Context, method, rawURL string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, method, rawURL, nil)
	if err != nil {
		return nil, fmt.Errorf("download: build request: %w", sanitizeNetError(err, rawURL))
	}
	req.Header.Set("User-Agent", d.opts.UserAgent)
	req.Header.Set("Accept-Encoding", "identity")
	if d.tokenAllowed(rawURL) {
		req.Header.Set("Authorization", "Bearer "+d.opts.Token)
	}
	return req, nil
}

func (d *Downloader) do(req *http.Request, rawURL string) (*http.Response, error) {
	resp, err := d.opts.Client.Do(req)
	if err != nil {
		return nil, sanitizeNetError(err, rawURL)
	}
	return resp, nil
}

func (d *Downloader) tokenAllowed(rawURL string) bool {
	if d.opts.Token == "" {
		return false
	}
	u, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	if u.Scheme != "https" && !isLoopback(host) {
		return false
	}
	if host == "huggingface.co" || strings.HasSuffix(host, ".huggingface.co") || host == "hf.co" || strings.HasSuffix(host, ".hf.co") || isLoopback(host) {
		return true
	}
	for _, allowed := range d.opts.TokenHosts {
		allowed = strings.ToLower(strings.TrimSpace(allowed))
		if allowed != "" && (host == allowed || strings.HasSuffix(host, "."+allowed)) {
			return true
		}
	}
	return false
}

func isLoopback(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func safeURL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return "<invalid-url>"
	}
	u.User = nil
	u.RawQuery = ""
	u.Fragment = ""
	return u.String()
}

func hostOf(raw string) string {
	u, err := url.Parse(raw)
	if err != nil || u.Hostname() == "" {
		return "remote"
	}
	return u.Hostname()
}

func sanitizeNetError(err error, rawURL string) error {
	var ue *url.Error
	if errors.As(err, &ue) {
		return &url.Error{Op: ue.Op, URL: safeURL(rawURL), Err: ue.Err}
	}
	return err
}

type statusError struct {
	method string
	host   string
	code   int
}

func statusErrorOf(method, rawURL string, code int) error {
	return &statusError{method: method, host: hostOf(rawURL), code: code}
}

func (e *statusError) Error() string {
	msg := fmt.Sprintf("download: %s %s: unexpected HTTP %d", e.method, e.host, e.code)
	if e.code == http.StatusUnauthorized || e.code == http.StatusForbidden {
		msg += " (check HF_TOKEN)"
	}
	return msg
}

func (e *statusError) Unwrap() error {
	switch e.code {
	case http.StatusUnauthorized, http.StatusForbidden:
		return ErrUnauthorized
	case http.StatusNotFound, http.StatusGone:
		return ErrNotFound
	}
	return nil
}

type retryableError struct{ err error }

func (e *retryableError) Error() string { return e.err.Error() }
func (e *retryableError) Unwrap() error { return e.err }

func retryableStatus(code int) bool {
	return code == http.StatusRequestTimeout || code == http.StatusTooManyRequests || code >= 500
}

func isRetryable(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var re *retryableError
	if errors.As(err, &re) {
		return true
	}
	var ne net.Error
	if errors.As(err, &ne) {
		return true
	}
	return errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, io.EOF)
}

func (d *Downloader) backoff(attempt int) time.Duration {
	if attempt < 0 {
		attempt = 0
	}
	if attempt > 6 {
		attempt = 6
	}
	delay := d.opts.RetryBackoff << attempt
	if delay > 30*time.Second {
		delay = 30 * time.Second
	}
	return delay
}

func sleepContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func writeFileAtomic(path string, data []byte, perm os.FileMode) (err error) {
	dir := filepath.Dir(path)
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+"-*.tmp")
	if err != nil {
		return fmt.Errorf("download: create temporary file: %w", err)
	}
	name := f.Name()
	defer func() { _ = os.Remove(name) }()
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
		return fmt.Errorf("download: write %s: %w", filepath.Base(path), err)
	}
	if err = os.Rename(name, path); err != nil {
		return fmt.Errorf("download: replace %s: %w", filepath.Base(path), err)
	}
	syncDir(dir)
	return nil
}

func syncDir(dir string) {
	f, err := os.Open(dir)
	if err != nil {
		return
	}
	_ = f.Sync()
	_ = f.Close()
}

type transferStats struct {
	downloaded int64
	resumed    int64
	chunks     int
	workers    int
}

const progressInterval = 100 * time.Millisecond

type state struct {
	Version   int    `json:"version"`
	URL       string `json:"url"`
	Size      int64  `json:"size"`
	SHA256    string `json:"sha256,omitempty"`
	ETag      string `json:"etag,omitempty"`
	ChunkSize int64  `json:"chunk_size"`
	Chunks    []bool `json:"chunks"`
}

type stateStore struct {
	mu   sync.Mutex
	path string
	st   *state
}

func loadState(path string) (*state, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var st state
	if err := json.Unmarshal(b, &st); err != nil {
		return nil, fmt.Errorf("download: decode state: %w", err)
	}
	return &st, nil
}

func (s *stateStore) persist() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.persistLocked()
}

func (s *stateStore) persistLocked() error {
	b, err := json.MarshalIndent(s.st, "", "  ")
	if err != nil {
		return fmt.Errorf("download: encode state: %w", err)
	}
	b = append(b, '\n')
	if err := writeFileAtomic(s.path, b, 0o600); err != nil {
		return err
	}
	return nil
}

func (s *stateStore) markDone(index int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if index < 0 || index >= len(s.st.Chunks) {
		return fmt.Errorf("download: state chunk index %d out of range", index)
	}
	if s.st.Chunks[index] {
		return nil
	}
	s.st.Chunks[index] = true
	return s.persistLocked()
}

func (s *stateStore) completedCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, done := range s.st.Chunks {
		if done {
			n++
		}
	}
	return n
}

func (s *stateStore) isDone(index int) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return index >= 0 && index < len(s.st.Chunks) && s.st.Chunks[index]
}

func stateMatches(st *state, src Source, size, chunkSize int64, etag, part string) bool {
	if st == nil || st.Version != stateVersion {
		return false
	}
	if st.URL != safeURL(src.URL) || st.Size != size || st.ChunkSize != chunkSize {
		return false
	}
	if st.SHA256 != normalizeSHA256(src.SHA256) {
		return false
	}
	if len(st.Chunks) != chunkCount(size, chunkSize) {
		return false
	}
	if st.ETag != "" && etag != "" && st.ETag != etag {
		return false
	}
	fi, err := os.Stat(part)
	if err != nil || !fi.Mode().IsRegular() || fi.Size() != size {
		return false
	}
	return true
}

func sumCompletedBytes(st *state, chunkSize, size int64) int64 {
	var n int64
	for i, done := range st.Chunks {
		if !done {
			continue
		}
		start, end := chunkBounds(i, chunkSize, size)
		n += end - start + 1
	}
	return n
}

func (d *Downloader) downloadRanged(ctx context.Context, src Source, size, chunkSize int64, etag string) (transferStats, error) {
	part, stateFile := partPath(src.Path), statePath(src.Path)
	st, err := loadState(stateFile)
	if err != nil {
		st = nil
	}
	f, err := os.OpenFile(part, os.O_RDWR|os.O_CREATE, d.opts.FileMode)
	if err != nil {
		return transferStats{}, fmt.Errorf("download: open partial file: %w", err)
	}
	valid := stateMatches(st, src, size, chunkSize, etag, part)
	if !valid {
		st = &state{
			Version:   stateVersion,
			URL:       safeURL(src.URL),
			Size:      size,
			SHA256:    normalizeSHA256(src.SHA256),
			ETag:      etag,
			ChunkSize: chunkSize,
			Chunks:    make([]bool, chunkCount(size, chunkSize)),
		}
		if err := f.Truncate(size); err != nil {
			_ = f.Close()
			return transferStats{}, fmt.Errorf("download: size partial file: %w", err)
		}
	}
	if err := f.Chmod(d.opts.FileMode); err != nil {
		_ = f.Close()
		return transferStats{}, fmt.Errorf("download: set partial file mode: %w", err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return transferStats{}, fmt.Errorf("download: sync partial file: %w", err)
	}
	store := &stateStore{path: stateFile, st: st}
	if !valid {
		if err := store.persist(); err != nil {
			_ = f.Close()
			return transferStats{}, err
		}
	}
	var resumed int64
	if valid {
		resumed = sumCompletedBytes(st, chunkSize, size)
	}

	chunks := len(st.Chunks)
	tracker := NewTracker(size, resumed, d.opts.Now())
	completed := store.completedCount()
	tracker.SetChunks(int64(completed), int64(chunks))
	run := &run{
		d:         d,
		src:       src,
		file:      f,
		store:     store,
		tracker:   tracker,
		size:      size,
		chunkSize: chunkSize,
	}
	closed := false
	defer func() {
		if !closed {
			_ = f.Close()
		}
	}()
	run.report(true)

	workers := d.opts.Concurrency
	if pending := chunks - completed; workers > pending {
		workers = pending
	}
	if workers < 0 {
		workers = 0
	}

	wctx, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	var wg sync.WaitGroup
	var firstErr error
	var errOnce sync.Once
	fail := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for index := range jobs {
				if err := run.fetchChunk(wctx, index); err != nil {
					fail(err)
					return
				}
			}
		}()
	}
feed:
	for index := 0; index < chunks; index++ {
		if store.isDone(index) {
			continue
		}
		select {
		case jobs <- index:
		case <-wctx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()
	run.report(true)

	if firstErr != nil {
		return transferStats{}, firstErr
	}
	if err := wctx.Err(); err != nil {
		return transferStats{}, fmt.Errorf("download: %w", err)
	}
	if store.completedCount() != chunks {
		return transferStats{}, errors.New("download: internal error: chunks remain incomplete")
	}

	stats := transferStats{downloaded: tracker.Transferred(), resumed: resumed, chunks: chunks, workers: workers}
	if err := d.finalize(f, src, part, stateFile); err != nil {
		closed = true
		return transferStats{}, err
	}
	closed = true
	return stats, nil
}

func (d *Downloader) downloadSingle(ctx context.Context, src Source, size int64) (transferStats, error) {
	part, stateFile := partPath(src.Path), statePath(src.Path)
	_ = os.Remove(stateFile)
	f, err := os.OpenFile(part, os.O_RDWR|os.O_CREATE|os.O_TRUNC, d.opts.FileMode)
	if err != nil {
		return transferStats{}, fmt.Errorf("download: open partial file: %w", err)
	}
	ok := false
	defer func() {
		if ok {
			return
		}
		_ = f.Close()
		_ = os.Remove(part)
		_ = os.Remove(stateFile)
	}()

	attempts := d.opts.MaxRetries + 1
	var tracker *Tracker
	var last error
	for attempt := 0; attempt < attempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return transferStats{}, fmt.Errorf("download: %w", err)
		}
		if err := f.Truncate(0); err != nil {
			return transferStats{}, fmt.Errorf("download: truncate partial file: %w", err)
		}
		if err := f.Chmod(d.opts.FileMode); err != nil {
			return transferStats{}, fmt.Errorf("download: set partial file mode: %w", err)
		}
		tracker = NewTracker(size, 0, d.opts.Now())
		tracker.SetChunks(0, 1)
		run := &run{
			d:       d,
			src:     src,
			file:    f,
			tracker: tracker,
			size:    size,
		}
		run.report(true)
		err := run.fetchWhole(ctx)
		if err == nil {
			ok = true
			break
		}
		last = err
		if !isRetryable(err) {
			return transferStats{}, err
		}
		if attempt+1 < attempts {
			if err := sleepContext(ctx, d.backoff(attempt)); err != nil {
				return transferStats{}, fmt.Errorf("download: %w", err)
			}
		}
	}
	if !ok {
		return transferStats{}, fmt.Errorf("download: %s after %d attempts: %w", filepath.Base(src.Path), attempts, last)
	}

	stats := transferStats{downloaded: tracker.Transferred(), chunks: 1, workers: 1}
	if err := d.finalize(f, src, part, stateFile); err != nil {
		return transferStats{}, err
	}
	return stats, nil
}

// finalize syncs, verifies, and atomically publishes a completed partial file.
func (d *Downloader) finalize(f *os.File, src Source, part, stateFile string) error {
	var firstErr error
	if err := f.Chmod(d.opts.FileMode); err != nil && firstErr == nil {
		firstErr = fmt.Errorf("download: set file mode: %w", err)
	}
	if err := f.Sync(); err != nil && firstErr == nil {
		firstErr = fmt.Errorf("download: sync downloaded file: %w", err)
	}
	if err := f.Close(); err != nil && firstErr == nil {
		firstErr = fmt.Errorf("download: close downloaded file: %w", err)
	}
	if firstErr != nil {
		return firstErr
	}
	if want := normalizeSHA256(src.SHA256); want != "" {
		if err := VerifyFile(part, want); err != nil {
			if errors.Is(err, ErrChecksumMismatch) {
				_ = os.Remove(part)
				_ = os.Remove(stateFile)
			}
			return err
		}
	}
	if err := os.Rename(part, src.Path); err != nil {
		return fmt.Errorf("download: publish %s: %w", filepath.Base(src.Path), err)
	}
	syncDir(filepath.Dir(src.Path))
	if err := os.Remove(stateFile); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("download: remove state file: %w", err)
	}
	return nil
}

type run struct {
	d         *Downloader
	src       Source
	file      *os.File
	store     *stateStore
	tracker   *Tracker
	size      int64
	chunkSize int64

	progressMu sync.Mutex
	lastReport time.Time
}

func (r *run) report(force bool) {
	if r.d.opts.OnProgress == nil {
		return
	}
	now := r.d.opts.Now()
	r.progressMu.Lock()
	if !force && !r.lastReport.IsZero() && now.Sub(r.lastReport) < progressInterval {
		r.progressMu.Unlock()
		return
	}
	r.lastReport = now
	snap := r.tracker.SnapshotAt(now)
	snap.Path = r.src.Path
	r.progressMu.Unlock()
	r.d.opts.OnProgress(snap)
}

func (r *run) fetchChunk(ctx context.Context, index int) error {
	start, end := chunkBounds(index, r.chunkSize, r.size)
	attempts := r.d.opts.MaxRetries + 1
	if attempts < 1 {
		attempts = 1
	}
	var last error
	for attempt := 0; attempt < attempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("download: %w", err)
		}
		err := r.fetchOnce(ctx, index, start, end)
		if err == nil {
			// The state file is the resume source of truth. Sync the partial
			// file first so a crash cannot skip a chunk whose bytes never hit
			// disk.
			if err := r.file.Sync(); err != nil {
				return fmt.Errorf("download: sync chunk %d: %w", index, err)
			}
			if err := r.store.markDone(index); err != nil {
				return err
			}
			r.tracker.ChunkDone()
			r.report(false)
			return nil
		}
		last = err
		if !isRetryable(err) {
			return fmt.Errorf("download: chunk %d: %w", index, err)
		}
		if attempt+1 < attempts {
			if err := sleepContext(ctx, r.d.backoff(attempt)); err != nil {
				return fmt.Errorf("download: %w", err)
			}
		}
	}
	return fmt.Errorf("download: chunk %d after %d attempts: %w", index, attempts, last)
}

func (r *run) fetchOnce(ctx context.Context, index int, start, end int64) error {
	expected := end - start + 1
	req, err := r.d.newRequest(ctx, http.MethodGet, r.src.URL)
	if err != nil {
		return err
	}
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", start, end))
	resp, err := r.d.do(req, r.src.URL)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()

	switch code := resp.StatusCode; {
	case code == http.StatusPartialContent:
		gotStart, gotEnd, total, ok := parseContentRange(resp.Header.Get("Content-Range"))
		if !ok || gotStart != start || gotEnd != end {
			return fmt.Errorf("download: chunk %d: malformed Content-Range %q", index, resp.Header.Get("Content-Range"))
		}
		if total >= 0 && total != r.size {
			return fmt.Errorf("download: chunk %d: server size changed to %d: %w", index, total, ErrSizeMismatch)
		}
		if resp.ContentLength >= 0 && resp.ContentLength != expected {
			return &retryableError{fmt.Errorf("download: chunk %d: Content-Length %d != %d", index, resp.ContentLength, expected)}
		}
	case code == http.StatusOK:
		return fmt.Errorf("download: chunk %d: %w", index, ErrRangeUnsupported)
	case code == http.StatusUnauthorized || code == http.StatusForbidden || code == http.StatusNotFound || code == http.StatusGone:
		return statusErrorOf(http.MethodGet, r.src.URL, code)
	default:
		err := statusErrorOf(http.MethodGet, r.src.URL, code)
		if retryableStatus(code) {
			return &retryableError{err}
		}
		return err
	}

	buf := make([]byte, readBufferSize)
	var written int64
	committed := false
	defer func() {
		if !committed {
			r.tracker.Rollback(written)
		}
	}()
	for written < expected {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("download: %w", err)
		}
		chunk := buf
		if remaining := expected - written; remaining < int64(len(chunk)) {
			chunk = chunk[:remaining]
		}
		n, readErr := io.ReadFull(resp.Body, chunk)
		if n > 0 {
			if err := writeAtFull(r.file, chunk[:n], start+written); err != nil {
				return fmt.Errorf("download: write chunk %d: %w", index, err)
			}
			written += int64(n)
			r.tracker.Add(int64(n))
			r.report(false)
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) || errors.Is(readErr, io.ErrUnexpectedEOF) {
				break
			}
			return &retryableError{fmt.Errorf("download: read chunk %d: %w", index, readErr)}
		}
	}
	if written != expected {
		return &retryableError{fmt.Errorf("download: chunk %d: short read: got %d of %d bytes", index, written, expected)}
	}
	committed = true
	return nil
}

func (r *run) fetchWhole(ctx context.Context) error {
	req, err := r.d.newRequest(ctx, http.MethodGet, r.src.URL)
	if err != nil {
		return err
	}
	resp, err := r.d.do(req, r.src.URL)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		err := statusErrorOf(http.MethodGet, r.src.URL, resp.StatusCode)
		if retryableStatus(resp.StatusCode) {
			return &retryableError{err}
		}
		return err
	}
	if resp.ContentLength >= 0 && resp.ContentLength != r.size {
		return fmt.Errorf("download: %s: HTTP size %d != expected %d: %w", filepath.Base(r.src.Path), resp.ContentLength, r.size, ErrSizeMismatch)
	}
	buf := make([]byte, readBufferSize)
	var written int64
	for {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("download: %w", err)
		}
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			if err := writeAtFull(r.file, buf[:n], written); err != nil {
				return fmt.Errorf("download: write: %w", err)
			}
			written += int64(n)
			r.tracker.Add(int64(n))
			r.report(false)
			if written > r.size {
				return &retryableError{fmt.Errorf("download: response exceeded expected size %d", r.size)}
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			return &retryableError{fmt.Errorf("download: read: %w", readErr)}
		}
	}
	if written != r.size {
		return &retryableError{fmt.Errorf("download: short read: got %d of %d bytes", written, r.size)}
	}
	return nil
}

func writeAtFull(f *os.File, p []byte, off int64) error {
	n, err := f.WriteAt(p, off)
	if err != nil {
		return err
	}
	if n != len(p) {
		return io.ErrShortWrite
	}
	return nil
}
