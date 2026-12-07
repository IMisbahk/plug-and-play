package download

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const testToken = "hf_test_token_do_not_leak"

func TestMain(m *testing.M) {
	_ = os.Setenv("HF_TOKEN", "")
	os.Exit(m.Run())
}

type origin struct {
	mu          sync.Mutex
	base        string
	client      *http.Client
	bodies      map[string][]byte
	etag        string
	mode        string
	status      int
	pathStatus  map[string]int
	failOn      bool
	failAt      int64
	failOnce    bool
	cutOnce     bool
	hold        chan struct{}
	holdLimited bool
	holdAt      int64
	active      map[string]int
	maxActive   int
	ranges      []int64
	auths       []string
	hits        map[string]int
}

func newOrigin(t *testing.T, bodies map[string][]byte) *origin {
	t.Helper()
	copied := make(map[string][]byte, len(bodies))
	for path, body := range bodies {
		copied[path] = append([]byte(nil), body...)
	}
	o := &origin{
		bodies: copied,
		etag:   `"v1"`,
		mode:   "range",
		hits:   map[string]int{},
	}
	srv := httptest.NewServer(o)
	o.base = srv.URL
	o.client = srv.Client()
	t.Cleanup(srv.Close)
	return o
}

func (o *origin) configure(fn func(*origin)) {
	o.mu.Lock()
	defer o.mu.Unlock()
	fn(o)
}

func (o *origin) setBody(path, etag string, body []byte) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.bodies[path] = append([]byte(nil), body...)
	o.etag = etag
	o.failOn = false
	o.failOnce = false
	o.cutOnce = false
}

func (o *origin) resetLog() {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.ranges = nil
	o.auths = nil
	o.hits = map[string]int{}
	o.active = map[string]int{}
	o.maxActive = 0
}

func (o *origin) snapshot() (ranges []int64, hits map[string]int, auths []string) {
	o.mu.Lock()
	defer o.mu.Unlock()
	ranges = append([]int64(nil), o.ranges...)
	hits = make(map[string]int, len(o.hits))
	for path, n := range o.hits {
		hits[path] = n
	}
	auths = append([]string(nil), o.auths...)
	return ranges, hits, auths
}

func (o *origin) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	o.mu.Lock()
	status := o.status
	if code, ok := o.pathStatus[r.URL.Path]; ok {
		status = code
	}
	raw, known := o.bodies[r.URL.Path]
	body := append([]byte(nil), raw...)
	etag := o.etag
	mode := o.mode
	o.hits[r.URL.Path]++
	if auth := r.Header.Get("Authorization"); auth != "" {
		o.auths = append(o.auths, auth)
	}
	failOnce := false
	cutOnce := false
	fail := false
	var start, end int64
	rangeHeader := r.Header.Get("Range")
	if status == 0 && known && r.Method != http.MethodHead && mode == "range" && rangeHeader != "" {
		var err error
		start, end, err = parseTestRange(rangeHeader, int64(len(body)))
		if err != nil {
			o.mu.Unlock()
			http.Error(w, "bad range", http.StatusRequestedRangeNotSatisfiable)
			return
		}
		o.ranges = append(o.ranges, start)
		switch {
		case o.failOnce:
			o.failOnce = false
			failOnce = true
		case o.failOn && start >= o.failAt:
			fail = true
		case o.cutOnce:
			o.cutOnce = false
			cutOnce = true
		}
	}
	o.mu.Unlock()

	if status != 0 {
		http.Error(w, http.StatusText(status), status)
		return
	}
	if !known {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("ETag", etag)
	if r.Method == http.MethodHead {
		if mode != "stream" {
			w.Header().Set("Accept-Ranges", "bytes")
		}
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		w.WriteHeader(http.StatusOK)
		return
	}
	if mode != "range" || rangeHeader == "" {
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(body)
		return
	}
	if failOnce || fail {
		http.Error(w, "temporary", http.StatusInternalServerError)
		return
	}
	chunk := body[start : end+1]
	if release := o.beginRange(r.URL.Path, start); release != nil {
		select {
		case <-release:
		case <-r.Context().Done():
			o.endRange(r.URL.Path)
			return
		}
		defer o.endRange(r.URL.Path)
	}
	if cutOnce && len(chunk) > 1 {
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(body)))
		w.Header().Set("Content-Length", strconv.Itoa(len(chunk)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(chunk[:len(chunk)/2])
		return
	}
	w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(body)))
	w.Header().Set("Content-Length", strconv.Itoa(len(chunk)))
	w.WriteHeader(http.StatusPartialContent)
	_, _ = w.Write(chunk)
}

func (o *origin) beginRange(path string, start int64) <-chan struct{} {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.hold == nil {
		return nil
	}
	if o.holdLimited && start < o.holdAt {
		return nil
	}
	if o.active == nil {
		o.active = map[string]int{}
	}
	o.active[path]++
	if distinct := len(o.active); distinct > o.maxActive {
		o.maxActive = distinct
	}
	return o.hold
}

func (o *origin) endRange(path string) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.active == nil {
		return
	}
	n := o.active[path]
	if n <= 1 {
		delete(o.active, path)
		return
	}
	o.active[path] = n - 1
}

func (o *origin) peakActive() int {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.maxActive
}

func parseTestRange(h string, size int64) (int64, int64, error) {
	if !strings.HasPrefix(h, "bytes=") {
		return 0, 0, errors.New("bad range")
	}
	spec := strings.TrimPrefix(h, "bytes=")
	dash := strings.IndexByte(spec, '-')
	if dash < 0 {
		return 0, 0, errors.New("bad range")
	}
	start, err := strconv.ParseInt(spec[:dash], 10, 64)
	if err != nil {
		return 0, 0, err
	}
	end, err := strconv.ParseInt(spec[dash+1:], 10, 64)
	if err != nil || start < 0 || end < start || end >= size {
		return 0, 0, errors.New("bad range")
	}
	return start, end, nil
}

func (o *origin) downloader(t *testing.T, opts Options) *Downloader {
	t.Helper()
	if opts.Client == nil {
		opts.Client = o.client
	}
	if opts.RetryBackoff == 0 {
		opts.RetryBackoff = time.Millisecond
	}
	if opts.ChunkSize == 0 {
		opts.ChunkSize = 8
	}
	if opts.Concurrency == 0 {
		opts.Concurrency = 4
	}
	if opts.ProbeTimeout == 0 {
		opts.ProbeTimeout = 5 * time.Second
	}
	return New(opts)
}

func testContext(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	t.Cleanup(cancel)
	return ctx
}

func shaHex(body []byte) string {
	sum := sha256.Sum256(body)
	return hex.EncodeToString(sum[:])
}

func patterned(n int) []byte {
	body := make([]byte, n)
	for i := range body {
		body[i] = byte(i)
	}
	return body
}

func countStart(starts []int64, want int64) int {
	n := 0
	for _, start := range starts {
		if start == want {
			n++
		}
	}
	return n
}

func assertNoToken(t *testing.T, text string) {
	t.Helper()
	if strings.Contains(text, testToken) {
		t.Fatalf("secret leaked in %q", text)
	}
}

func assertNoTemps(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.Contains(entry.Name(), ".tmp") {
			t.Errorf("leftover temp file %s", entry.Name())
		}
	}
}

func TestDownloadParallelRanges(t *testing.T) {
	body := patterned(128 << 10)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	var mu sync.Mutex
	var snaps []Snapshot
	dl := o.downloader(t, Options{
		ChunkSize:   16 << 10,
		Concurrency: 8,
		OnProgress: func(snap Snapshot) {
			mu.Lock()
			snaps = append(snaps, snap)
			mu.Unlock()
		},
	})
	res, err := dl.Download(testContext(t), Source{
		URL:    o.base + file + "?token=" + testToken,
		Path:   dest,
		Size:   int64(len(body)),
		SHA256: "sha256:" + strings.ToUpper(shaHex(body)),
		Quant:  "Q8_0",
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, body) {
		t.Fatal("downloaded bytes differ")
	}
	if res.Skipped || res.SHA256 != shaHex(body) || res.Size != int64(len(body)) || res.Downloaded != int64(len(body)) {
		t.Fatalf("result = %+v", res)
	}
	if res.Workers < 2 || res.Chunks != 8 {
		t.Fatalf("workers=%d chunks=%d", res.Workers, res.Chunks)
	}
	if _, err := os.Stat(partPath(dest)); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("partial file remains")
	}
	if _, err := os.Stat(statePath(dest)); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("state file remains")
	}
	mu.Lock()
	defer mu.Unlock()
	if len(snaps) == 0 {
		t.Fatal("expected progress snapshots")
	}
	for _, snap := range snaps {
		text := snap.String()
		if strings.Contains(text, "\x1b") {
			t.Fatalf("progress contains ANSI: %q", text)
		}
		assertNoToken(t, text)
		encoded, err := json.Marshal(snap)
		if err != nil {
			t.Fatal(err)
		}
		assertNoToken(t, string(encoded))
	}
	ranges, _, auths := o.snapshot()
	if len(ranges) != 8 {
		t.Fatalf("range requests = %v", ranges)
	}
	if len(auths) != 0 {
		t.Fatalf("unexpected authorization %+v", auths)
	}
	assertNoTemps(t, dir)
	info, err := os.Stat(dest)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o644 {
		t.Fatalf("mode = %o", info.Mode().Perm())
	}
}

func TestDownloadResumeAndStateRedaction(t *testing.T) {
	body := patterned(32)
	const file = "/model-IQ4_XS.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	o.configure(func(o *origin) {
		o.failOn = true
		o.failAt = 8
	})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-IQ4_XS.gguf")
	src := Source{
		URL:    o.base + file + "?token=" + testToken,
		Path:   dest,
		Size:   int64(len(body)),
		SHA256: shaHex(body),
		Quant:  "IQ4_XS",
	}
	dl := o.downloader(t, Options{ChunkSize: 8, Concurrency: 1, MaxRetries: -1})
	_, err := dl.Download(testContext(t), src)
	if err == nil {
		t.Fatal("expected interrupted download")
	}
	assertNoToken(t, err.Error())
	stateBytes, err := os.ReadFile(statePath(dest))
	if err != nil {
		t.Fatal(err)
	}
	assertNoToken(t, string(stateBytes))
	info, err := os.Stat(statePath(dest))
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("state mode = %o", info.Mode().Perm())
	}
	var st state
	if err := json.Unmarshal(stateBytes, &st); err != nil {
		t.Fatal(err)
	}
	if !st.Chunks[0] || st.Chunks[1] || st.URL != o.base+file {
		t.Fatalf("state = %+v", st)
	}
	partInfo, err := os.Stat(partPath(dest))
	if err != nil {
		t.Fatal(err)
	}
	if partInfo.Size() != int64(len(body)) {
		t.Fatalf("partial size = %d", partInfo.Size())
	}

	o.configure(func(o *origin) { o.failOn = false })
	o.resetLog()
	res, err := dl.Download(testContext(t), src)
	if err != nil {
		t.Fatal(err)
	}
	if res.ResumedBytes != 8 || res.Downloaded != int64(len(body))-8 {
		t.Fatalf("resume result = %+v", res)
	}
	ranges, _, _ := o.snapshot()
	if countStart(ranges, 0) != 0 || countStart(ranges, 8) != 1 || countStart(ranges, 16) != 1 || countStart(ranges, 24) != 1 {
		t.Fatalf("resumed ranges = %v", ranges)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatalf("resume bytes err=%v", err)
	}
	if _, err := os.Stat(statePath(dest)); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("state file remains after success")
	}
}

func TestDownloadETagChangeRestartsChunks(t *testing.T) {
	const file = "/model-Q8_0.gguf"
	first := patterned(32)
	second := patterned(32)
	for i := range second {
		second[i] = byte(255 - i)
	}
	o := newOrigin(t, map[string][]byte{file: first})
	o.configure(func(o *origin) {
		o.failOn = true
		o.failAt = 8
	})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	src := Source{URL: o.base + file, Path: dest, Size: 32, SHA256: shaHex(second), Quant: "Q8_0"}
	dl := o.downloader(t, Options{ChunkSize: 8, Concurrency: 1, MaxRetries: -1})
	if _, err := dl.Download(testContext(t), src); err == nil {
		t.Fatal("expected first attempt to stop")
	}
	o.setBody(file, `"v2"`, second)
	o.resetLog()
	if _, err := dl.Download(testContext(t), src); err != nil {
		t.Fatal(err)
	}
	ranges, _, _ := o.snapshot()
	if countStart(ranges, 0) != 1 || len(ranges) != 4 {
		t.Fatalf("etag restart ranges = %v", ranges)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, second) {
		t.Fatal("etag restart kept stale bytes")
	}
}

func TestDownloadCompletePartSkipsRanges(t *testing.T) {
	body := patterned(32)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	if err := os.WriteFile(partPath(dest), body, 0o644); err != nil {
		t.Fatal(err)
	}
	st := state{
		Version:   stateVersion,
		URL:       o.base + file,
		Size:      32,
		SHA256:    shaHex(body),
		ETag:      `"v1"`,
		ChunkSize: 8,
		Chunks:    []bool{true, true, true, true},
	}
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(statePath(dest), append(raw, '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
	res, err := o.downloader(t, Options{ChunkSize: 8, Concurrency: 4}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, Size: 32, SHA256: shaHex(body), Quant: "Q8_0",
	})
	if err != nil {
		t.Fatal(err)
	}
	ranges, hits, _ := o.snapshot()
	if len(ranges) != 0 {
		t.Fatalf("complete partial issued ranges %v", ranges)
	}
	if hits[file] == 0 {
		t.Fatal("expected a metadata probe")
	}
	if res.ResumedBytes != 32 || res.Downloaded != 0 || res.Chunks != 4 {
		t.Fatalf("result = %+v", res)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatal("published bytes differ")
	}
}

func TestDownloadChecksumMismatchRemovesPartial(t *testing.T) {
	body := []byte("correct-model-bytes")
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "nested", "model-Q8_0.gguf")
	_, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL:    o.base + file + "?token=" + testToken,
		Path:   dest,
		Size:   int64(len(body)),
		SHA256: strings.Repeat("ab", 32),
		Quant:  "Q8_0",
	})
	if !errors.Is(err, ErrChecksumMismatch) {
		t.Fatalf("error = %v", err)
	}
	assertNoToken(t, err.Error())
	for _, path := range []string{dest, partPath(dest), statePath(dest)} {
		if _, statErr := os.Stat(path); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("%s still exists (%v)", path, statErr)
		}
	}
}

func TestDownloadSkipExisting(t *testing.T) {
	body := patterned(24)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	if err := os.WriteFile(dest, body, 0o644); err != nil {
		t.Fatal(err)
	}
	res, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, Size: int64(len(body)), SHA256: shaHex(body),
	})
	if err != nil {
		t.Fatal(err)
	}
	if !res.Skipped || res.Downloaded != 0 {
		t.Fatalf("result = %+v", res)
	}
	if _, hits, _ := o.snapshot(); len(hits) != 0 {
		t.Fatalf("skip contacted origin: %+v", hits)
	}

	wrong := bytesRepeat('x', len(body))
	if err := os.WriteFile(dest, wrong, 0o644); err != nil {
		t.Fatal(err)
	}
	res, err = o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, Size: int64(len(body)), SHA256: shaHex(body),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Skipped {
		t.Fatal("corrupt file was skipped")
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatal("corrupt file was not replaced")
	}
}

func TestDownloadDiskPreflight(t *testing.T) {
	body := patterned(32)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	_, err := o.downloader(t, Options{
		Statfs:         func(string) (uint64, error) { return 10, nil },
		AllocatedBytes: func(string) int64 { return 0 },
		DiskReserve:    1,
	}).Download(testContext(t), Source{URL: o.base + file, Path: dest, Size: 32, Quant: "Q8_0"})
	if !errors.Is(err, ErrInsufficientSpace) {
		t.Fatalf("error = %v", err)
	}
	if _, hits, _ := o.snapshot(); len(hits) != 0 {
		t.Fatalf("disk failure contacted origin: %+v", hits)
	}

	res, err := o.downloader(t, Options{
		Statfs:         func(string) (uint64, error) { return 0, nil },
		AllocatedBytes: func(string) int64 { return 32 },
	}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, Size: 32, SHA256: shaHex(body), Quant: "Q8_0",
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Size != 32 {
		t.Fatalf("result = %+v", res)
	}

	other := filepath.Join(dir, "discovered-Q8_0.gguf")
	_, err = o.downloader(t, Options{
		Statfs:         func(string) (uint64, error) { return 4, nil },
		AllocatedBytes: func(string) int64 { return 0 },
	}).Download(testContext(t), Source{URL: o.base + file, Path: other, Quant: "Q8_0"})
	if !errors.Is(err, ErrInsufficientSpace) {
		t.Fatalf("discovered size was not checked: %v", err)
	}
}

func TestDownloadQuantFloorDoesNotUseNetwork(t *testing.T) {
	const file = "/model-Q2_K.gguf"
	o := newOrigin(t, map[string][]byte{file: []byte("nope")})
	dir := t.TempDir()
	dest := filepath.Join(dir, "nested", "model-Q2_K.gguf")
	_, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, Size: 4,
	})
	if !errors.Is(err, ErrQuantBelowFloor) {
		t.Fatalf("error = %v", err)
	}
	if _, hits, _ := o.snapshot(); len(hits) != 0 {
		t.Fatal("below-floor quant contacted origin")
	}
	if _, statErr := os.Stat(filepath.Join(dir, "nested")); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatal("rejected quant created a directory")
	}

	_, err = o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + "/model.gguf", Path: filepath.Join(dir, "model.gguf"), Quant: "not-a-quant", Size: 4,
	})
	if !errors.Is(err, ErrUnknownQuant) {
		t.Fatalf("unknown quant error = %v", err)
	}
}

func TestDownloadQ4KMAndPlainName(t *testing.T) {
	body := []byte("q4km-ok")
	const file = "/weights-Q4_K_M.gguf"
	o := newOrigin(t, map[string][]byte{file: body, "/model.gguf": body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "weights-Q4_K_M.gguf")
	if _, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, SHA256: shaHex(body),
	}); err != nil {
		t.Fatal(err)
	}
	plain := filepath.Join(dir, "model.gguf")
	if _, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + "/model.gguf", Path: plain, Quant: "Q4_K_M", SHA256: shaHex(body),
	}); err != nil {
		t.Fatal(err)
	}
}

func TestDownloadAllOverlappingShards(t *testing.T) {
	body := patterned(32)
	files := []string{"/one-Q8_0.gguf", "/two-Q8_0.gguf", "/three-Q8_0.gguf"}
	bodies := map[string][]byte{}
	for _, file := range files {
		bodies[file] = body
	}
	o := newOrigin(t, bodies)
	hold := make(chan struct{})
	o.configure(func(o *origin) { o.hold = hold })
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(hold) }) }
	defer release()
	go func() {
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if o.peakActive() >= len(files) {
				release()
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()
	dir := t.TempDir()
	sources := make([]Source, len(files))
	var mu sync.Mutex
	var snaps []Snapshot
	for i, file := range files {
		sources[i] = Source{
			URL:    o.base + file + "?token=" + testToken,
			Path:   filepath.Join(dir, filepath.Base(file)),
			SHA256: shaHex(body),
		}
	}
	results, err := o.downloader(t, Options{
		ChunkSize:        8,
		Concurrency:      2,
		ShardConcurrency: len(files),
		OnProgress: func(snap Snapshot) {
			mu.Lock()
			snaps = append(snaps, snap)
			mu.Unlock()
		},
	}).DownloadAll(testContext(t), sources)
	if err != nil {
		t.Fatal(err)
	}
	if o.peakActive() != len(files) {
		t.Fatalf("overlapping shard paths = %d, want %d", o.peakActive(), len(files))
	}
	if len(results) != len(sources) {
		t.Fatalf("results = %+v", results)
	}
	mu.Lock()
	defer mu.Unlock()
	seenPaths := map[string]int{}
	for _, snap := range snaps {
		seenPaths[snap.Path]++
		encoded, encErr := json.Marshal(snap)
		if encErr != nil {
			t.Fatal(encErr)
		}
		assertNoToken(t, string(encoded))
		assertNoToken(t, snap.String())
		if snap.Path != "" && !strings.Contains(snap.String(), filepath.Base(snap.Path)) {
			t.Fatalf("progress %q missing %s", snap.String(), snap.Path)
		}
	}
	for i, src := range sources {
		if results[i].Path != src.Path || results[i].Skipped || results[i].Size != int64(len(body)) {
			t.Fatalf("result[%d] = %+v", i, results[i])
		}
		got, readErr := os.ReadFile(src.Path)
		if readErr != nil || !bytes.Equal(got, body) {
			t.Fatalf("shard %s bytes err=%v", src.Path, readErr)
		}
		if seenPaths[src.Path] == 0 {
			t.Fatalf("no progress for %s", src.Path)
		}
		if _, statErr := os.Stat(statePath(src.Path)); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("state remains for %s", src.Path)
		}
	}
}

func TestDownloadAllBoundsShardConcurrency(t *testing.T) {
	body := patterned(32)
	files := []string{"/a-Q8_0.gguf", "/b-Q8_0.gguf", "/c-Q8_0.gguf", "/d-Q8_0.gguf"}
	bodies := map[string][]byte{}
	for _, file := range files {
		bodies[file] = body
	}
	o := newOrigin(t, bodies)
	hold := make(chan struct{})
	o.configure(func(o *origin) { o.hold = hold })
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(hold) }) }
	defer release()
	go func() {
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if o.peakActive() >= 2 {
				time.Sleep(100 * time.Millisecond)
				release()
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	}()
	dir := t.TempDir()
	sources := make([]Source, len(files))
	for i, file := range files {
		sources[i] = Source{URL: o.base + file, Path: filepath.Join(dir, filepath.Base(file)), SHA256: shaHex(body)}
	}
	results, err := o.downloader(t, Options{
		ChunkSize:        8,
		Concurrency:      2,
		ShardConcurrency: 2,
	}).DownloadAll(testContext(t), sources)
	if err != nil {
		t.Fatal(err)
	}
	if o.peakActive() != 2 {
		t.Fatalf("peak shard overlap = %d, want 2", o.peakActive())
	}
	if len(results) != len(sources) {
		t.Fatalf("len(results) = %d", len(results))
	}
	for i, src := range sources {
		if results[i].Path != src.Path {
			t.Fatalf("result order[%d] = %s, want %s", i, results[i].Path, src.Path)
		}
	}
}

func TestDownloadAllCancelsSiblingsAndKeepsErrorOrder(t *testing.T) {
	body := patterned(32)
	o := newOrigin(t, map[string][]byte{
		"/one-Q8_0.gguf":   body,
		"/two-Q8_0.gguf":   body,
		"/three-Q8_0.gguf": body,
	})
	hold := make(chan struct{})
	o.configure(func(o *origin) {
		o.hold = hold
		o.pathStatus = map[string]int{"/two-Q8_0.gguf": http.StatusNotFound}
	})
	dir := t.TempDir()
	results, err := o.downloader(t, Options{
		ChunkSize:        8,
		Concurrency:      1,
		ShardConcurrency: 3,
		MaxRetries:       -1,
	}).DownloadAll(testContext(t), []Source{
		{URL: o.base + "/one-Q8_0.gguf?token=" + testToken, Path: filepath.Join(dir, "one-Q8_0.gguf"), SHA256: shaHex(body)},
		{URL: o.base + "/two-Q8_0.gguf?token=" + testToken, Path: filepath.Join(dir, "two-Q8_0.gguf"), SHA256: shaHex(body)},
		{URL: o.base + "/three-Q8_0.gguf?token=" + testToken, Path: filepath.Join(dir, "three-Q8_0.gguf"), SHA256: shaHex(body)},
	})
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("error = %v", err)
	}
	assertNoToken(t, err.Error())
	if !strings.Contains(err.Error(), "file 2 of 3 (two-Q8_0.gguf)") {
		t.Fatalf("error = %v", err)
	}
	if len(results) != 3 {
		t.Fatalf("results = %+v", results)
	}
	if results[0].Path != filepath.Join(dir, "one-Q8_0.gguf") || results[1].Path != filepath.Join(dir, "two-Q8_0.gguf") || results[2].Path != filepath.Join(dir, "three-Q8_0.gguf") {
		t.Fatalf("result paths = %+v", results)
	}
	if _, statErr := os.Stat(results[1].Path); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatal("missing shard was published")
	}
}

func TestDownloadAllLowestIndexErrorWins(t *testing.T) {
	// One file at a time so the earlier 500 is observed before the later file
	// starts. A later 404 must not replace that discovered failure.
	body := patterned(8)
	o := newOrigin(t, map[string][]byte{
		"/one-Q8_0.gguf": body,
		"/two-Q8_0.gguf": body,
	})
	o.configure(func(o *origin) {
		o.pathStatus = map[string]int{
			"/one-Q8_0.gguf": http.StatusInternalServerError,
			"/two-Q8_0.gguf": http.StatusNotFound,
		}
	})
	dir := t.TempDir()
	results, err := o.downloader(t, Options{ShardConcurrency: 1, MaxRetries: -1}).DownloadAll(testContext(t), []Source{
		{URL: o.base + "/one-Q8_0.gguf", Path: filepath.Join(dir, "one-Q8_0.gguf"), Quant: "Q8_0"},
		{URL: o.base + "/two-Q8_0.gguf", Path: filepath.Join(dir, "two-Q8_0.gguf"), Quant: "Q8_0"},
	})
	if err == nil || errors.Is(err, ErrNotFound) {
		t.Fatalf("error = %v", err)
	}
	if !strings.Contains(err.Error(), "file 1 of 2 (one-Q8_0.gguf)") || !strings.Contains(err.Error(), "500") {
		t.Fatalf("error = %v", err)
	}
	if strings.Contains(err.Error(), "file 2 of 2") {
		t.Fatalf("higher index replaced the first error: %v", err)
	}
	if len(results) != 2 || results[0].Path == "" || results[1].Path == "" {
		t.Fatalf("results = %+v", results)
	}
	_, hits, _ := o.snapshot()
	if hits["/one-Q8_0.gguf"] == 0 || hits["/two-Q8_0.gguf"] != 0 {
		t.Fatalf("hits = %+v", hits)
	}
}

func TestFirstSourceErrorPrefersLowestDiscoveredFailure(t *testing.T) {
	sources := []Source{
		{Path: "one-Q8_0.gguf"},
		{Path: "two-Q8_0.gguf"},
		{Path: "three-Q8_0.gguf"},
	}
	err500 := statusErrorOf(http.MethodGet, "http://127.0.0.1/one-Q8_0.gguf", http.StatusInternalServerError)
	err404 := statusErrorOf(http.MethodHead, "http://127.0.0.1/two-Q8_0.gguf", http.StatusNotFound)
	canceled := &url.Error{Op: "HEAD", URL: "http://127.0.0.1/one-Q8_0.gguf", Err: context.Canceled}
	cases := []struct {
		name    string
		errs    []error
		want    string
		wantIs  error
		wantNot string
	}{
		{
			name:    "lowest real error",
			errs:    []error{err500, err404, context.Canceled},
			want:    "file 1 of 3 (one-Q8_0.gguf)",
			wantNot: "file 2 of 3",
		},
		{
			name:   "cancelled lower index keeps the discovered higher error",
			errs:   []error{canceled, err404, err500},
			want:   "file 2 of 3 (two-Q8_0.gguf)",
			wantIs: ErrNotFound,
		},
		{
			name:   "success then cancellation then real error",
			errs:   []error{nil, fmt.Errorf("download: %w", context.Canceled), err500},
			want:   "file 3 of 3 (three-Q8_0.gguf)",
			wantIs: err500,
		},
		{
			name:   "only context stops use the lowest index",
			errs:   []error{nil, context.DeadlineExceeded, context.Canceled},
			want:   "file 2 of 3 (two-Q8_0.gguf)",
			wantIs: context.DeadlineExceeded,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := firstSourceError(sources, tc.errs)
			if err == nil {
				t.Fatal("error = nil")
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v", err)
			}
			if tc.wantNot != "" && strings.Contains(err.Error(), tc.wantNot) {
				t.Fatalf("error = %v", err)
			}
			if tc.wantIs != nil && !errors.Is(err, tc.wantIs) {
				t.Fatalf("error = %v", err)
			}
		})
	}
	if err := firstSourceError(sources, []error{nil, nil, nil}); err != nil {
		t.Fatalf("error = %v", err)
	}
}

func TestDownloadAllResumesEachShard(t *testing.T) {
	body := patterned(32)
	o := newOrigin(t, map[string][]byte{
		"/one-IQ4_XS.gguf": body,
		"/two-IQ4_XS.gguf": body,
	})
	hold := make(chan struct{})
	o.configure(func(o *origin) {
		o.hold = hold
		o.holdLimited = true
		o.holdAt = 8
	})
	dir := t.TempDir()
	sources := []Source{
		{URL: o.base + "/one-IQ4_XS.gguf?token=" + testToken, Path: filepath.Join(dir, "one-IQ4_XS.gguf"), Size: int64(len(body)), SHA256: shaHex(body), Quant: "IQ4_XS"},
		{URL: o.base + "/two-IQ4_XS.gguf?token=" + testToken, Path: filepath.Join(dir, "two-IQ4_XS.gguf"), Size: int64(len(body)), SHA256: shaHex(body), Quant: "IQ4_XS"},
	}
	ctx, cancel := context.WithCancel(testContext(t))
	defer cancel()
	go func() {
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if o.peakActive() >= 2 {
				cancel()
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
		cancel()
	}()
	dl := o.downloader(t, Options{ChunkSize: 8, Concurrency: 1, ShardConcurrency: 2, MaxRetries: -1})
	_, err := dl.DownloadAll(ctx, sources)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v", err)
	}
	assertNoToken(t, err.Error())
	for _, src := range sources {
		stateBytes, readErr := os.ReadFile(statePath(src.Path))
		if readErr != nil {
			t.Fatal(readErr)
		}
		assertNoToken(t, string(stateBytes))
		info, statErr := os.Stat(statePath(src.Path))
		if statErr != nil {
			t.Fatal(statErr)
		}
		if info.Mode().Perm() != 0o600 {
			t.Fatalf("state mode = %o", info.Mode().Perm())
		}
		var st state
		if unmarshalErr := json.Unmarshal(stateBytes, &st); unmarshalErr != nil {
			t.Fatal(unmarshalErr)
		}
		if len(st.Chunks) != 4 || !st.Chunks[0] || st.Chunks[1] || strings.Contains(st.URL, testToken) {
			t.Fatalf("state = %+v", st)
		}
	}
	o.configure(func(o *origin) {
		o.hold = nil
		o.holdLimited = false
	})
	o.resetLog()
	results, err := dl.DownloadAll(testContext(t), sources)
	if err != nil {
		t.Fatal(err)
	}
	var resumed int64
	for i, src := range sources {
		resumed += results[i].ResumedBytes
		got, readErr := os.ReadFile(src.Path)
		if readErr != nil || !bytes.Equal(got, body) {
			t.Fatalf("resumed %s err=%v", src.Path, readErr)
		}
		if _, statErr := os.Stat(statePath(src.Path)); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("state remains for %s", src.Path)
		}
	}
	if resumed < 8 {
		t.Fatalf("resumed bytes = %d", resumed)
	}
	ranges, _, _ := o.snapshot()
	if countStart(ranges, 0) != 0 || countStart(ranges, 8) < 2 {
		t.Fatalf("resume ranges = %v", ranges)
	}
}

func TestDownloadAllRejectsDuplicatePaths(t *testing.T) {
	empty, err := New(Options{ShardConcurrency: 100}).DownloadAll(testContext(t), nil)
	if err != nil || len(empty) != 0 {
		t.Fatalf("empty = %#v %v", empty, err)
	}
	if got := New(Options{}).opts.ShardConcurrency; got != DefaultShardConcurrency {
		t.Fatalf("default shard concurrency = %d", got)
	}
	if got := New(Options{ShardConcurrency: 100, Concurrency: 100}).opts.ShardConcurrency; got != maxConcurrency {
		t.Fatalf("clamped shard concurrency = %d", got)
	}
	body := patterned(8)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	_, err = o.downloader(t, Options{}).DownloadAll(testContext(t), []Source{
		{URL: o.base + file, Path: dest, Quant: "Q8_0"},
		{URL: o.base + file, Path: filepath.Join(dir, "..", filepath.Base(dir), "model-Q8_0.gguf"), Quant: "Q8_0"},
	})
	if !errors.Is(err, ErrDuplicateDestination) {
		t.Fatalf("error = %v", err)
	}
	if _, hits, _ := o.snapshot(); len(hits) != 0 {
		t.Fatalf("duplicate destination contacted origin: %+v", hits)
	}
}

func TestDownloadEmbeddingBelowFloorAndUnknownChat(t *testing.T) {
	body := []byte("embed")
	o := newOrigin(t, map[string][]byte{
		"/embed-Q4_0.gguf": body,
		"/model.gguf":      body,
	})
	dir := t.TempDir()
	_, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + "/model.gguf", Path: filepath.Join(dir, "model.gguf"), Size: int64(len(body)),
	})
	if !errors.Is(err, ErrUnknownQuant) {
		t.Fatalf("unknown chat error = %v", err)
	}
	if _, hits, _ := o.snapshot(); len(hits) != 0 {
		t.Fatal("unknown chat contacted origin")
	}
	res, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL:    o.base + "/embed-Q4_0.gguf",
		Path:   filepath.Join(dir, "embed-Q4_0.gguf"),
		Role:   RoleEmbedding,
		Quant:  "Q4_0",
		SHA256: shaHex(body),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Size != int64(len(body)) {
		t.Fatalf("embedding result = %+v", res)
	}
	_, err = o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + "/embed-Q4_0.gguf", Path: filepath.Join(dir, "chat-Q4_0.gguf"), Quant: "Q4_0",
	})
	if !errors.Is(err, ErrQuantBelowFloor) {
		t.Fatalf("chat below floor = %v", err)
	}
}

func TestDownloadIgnoresAdvertisedRanges(t *testing.T) {
	body := patterned(40)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	o.configure(func(o *origin) { o.mode = "ignore" })
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	res, err := o.downloader(t, Options{ChunkSize: 8, Concurrency: 4, MaxRetries: -1}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, SHA256: shaHex(body), Quant: "Q8_0",
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Chunks != 1 || res.Workers != 1 {
		t.Fatalf("fallback result = %+v", res)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatal("fallback bytes differ")
	}
}

func TestDownloadStreamWithoutRanges(t *testing.T) {
	body := patterned(20)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	o.configure(func(o *origin) { o.mode = "stream" })
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	res, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, Size: int64(len(body)), SHA256: shaHex(body),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Chunks != 1 {
		t.Fatalf("result = %+v", res)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatal("stream bytes differ")
	}
}

func TestDownloadRetriesTransientFailureAndShortRead(t *testing.T) {
	body := patterned(32)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	o.configure(func(o *origin) { o.failOnce = true })
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	dl := o.downloader(t, Options{ChunkSize: 8, Concurrency: 2, MaxRetries: 2})
	if _, err := dl.Download(testContext(t), Source{
		URL: o.base + file, Path: dest, SHA256: shaHex(body), Quant: "Q8_0",
	}); err != nil {
		t.Fatal(err)
	}

	o.configure(func(o *origin) { o.cutOnce = true })
	dest = filepath.Join(dir, "short-Q8_0.gguf")
	if _, err := dl.Download(testContext(t), Source{
		URL: o.base + file, Path: dest, SHA256: shaHex(body), Quant: "Q8_0",
	}); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatal("short read was not repaired")
	}
}

func TestDownloadUnauthorizedDoesNotLeakToken(t *testing.T) {
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: []byte("secret")})
	o.configure(func(o *origin) { o.status = http.StatusUnauthorized })
	dir := t.TempDir()
	_, err := o.downloader(t, Options{Token: testToken, MaxRetries: -1}).Download(testContext(t), Source{
		URL: o.base + file + "?token=" + testToken, Path: filepath.Join(dir, "model-Q8_0.gguf"), Quant: "Q8_0",
	})
	if !errors.Is(err, ErrUnauthorized) {
		t.Fatalf("error = %v", err)
	}
	assertNoToken(t, err.Error())
	_, _, auths := o.snapshot()
	if len(auths) == 0 || auths[0] != "Bearer "+testToken {
		t.Fatalf("authorization = %+v", auths)
	}
}

func TestDownloadTokenIsHostScoped(t *testing.T) {
	body := []byte("scoped")
	seen := make([]string, 0)
	var mu sync.Mutex
	client := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		auth := req.Header.Get("Authorization")
		mu.Lock()
		seen = append(seen, req.URL.Scheme+" "+req.URL.Host+" "+auth)
		mu.Unlock()
		header := make(http.Header)
		header.Set("Content-Length", strconv.Itoa(len(body)))
		if req.Method == http.MethodHead {
			return &http.Response{
				StatusCode:    http.StatusOK,
				Status:        "200 OK",
				Proto:         "HTTP/1.1",
				ProtoMajor:    1,
				ProtoMinor:    1,
				Header:        header,
				Body:          io.NopCloser(bytes.NewReader(nil)),
				ContentLength: int64(len(body)),
				Request:       req,
			}, nil
		}
		return &http.Response{
			StatusCode:    http.StatusOK,
			Status:        "200 OK",
			Proto:         "HTTP/1.1",
			ProtoMajor:    1,
			ProtoMinor:    1,
			Header:        header,
			Body:          io.NopCloser(bytes.NewReader(body)),
			ContentLength: int64(len(body)),
			Request:       req,
		}, nil
	})}
	dir := t.TempDir()
	cases := []struct {
		url  string
		want bool
	}{
		{"https://huggingface.co/org/repo/resolve/main/model-Q8_0.gguf", true},
		{"https://cdn-lfs.huggingface.co/org/repo/model-Q8_0.gguf", true},
		{"https://HuggingFace.CO/org/repo/model-Q8_0.gguf", true},
		{"http://huggingface.co/org/repo/model-Q8_0.gguf", false},
		{"https://evilhuggingface.co/model-Q8_0.gguf", false},
		{"https://huggingface.co.evil.test/model-Q8_0.gguf", false},
		{"https://models.internal/model-Q8_0.gguf", true},
	}
	for _, tt := range cases {
		name := strings.TrimPrefix(strings.TrimPrefix(tt.url, "https://"), "http://")
		name = strings.ReplaceAll(name, "/", "_")
		_, err := New(Options{
			Client:       client,
			Token:        testToken,
			TokenHosts:   []string{"models.internal"},
			RetryBackoff: time.Millisecond,
			MaxRetries:   -1,
			ChunkSize:    8,
		}).Download(testContext(t), Source{
			URL: tt.url, Path: filepath.Join(dir, name), Quant: "Q8_0", SHA256: shaHex(body),
		})
		if err != nil {
			t.Fatalf("%s: %v", tt.url, err)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	got := map[string]bool{}
	for _, line := range seen {
		scheme, rest, _ := strings.Cut(line, " ")
		host, auth, _ := strings.Cut(rest, " ")
		key := scheme + "://" + host
		switch {
		case auth == "Bearer "+testToken:
			got[key] = true
		case auth == "":
			if _, ok := got[key]; !ok {
				got[key] = false
			}
		default:
			t.Fatalf("unexpected auth %q", line)
		}
	}
	for _, tt := range cases {
		key := schemeHost(tt.url)
		if got[key] != tt.want {
			t.Fatalf("%s token sent = %v, want %v; seen %v", key, got[key], tt.want, seen)
		}
	}
}

func schemeHost(raw string) string {
	req, err := http.NewRequest(http.MethodGet, raw, nil)
	if err != nil {
		return ""
	}
	return req.URL.Scheme + "://" + req.URL.Host
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestDownloadHFTokenEnvAndUserinfoRedaction(t *testing.T) {
	body := []byte("env-token")
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	t.Setenv("HF_TOKEN", testToken)
	dir := t.TempDir()
	if _, err := o.downloader(t, Options{}).Download(testContext(t), Source{
		URL: o.base + file, Path: filepath.Join(dir, "model-Q8_0.gguf"), SHA256: shaHex(body), Quant: "Q8_0",
	}); err != nil {
		t.Fatal(err)
	}
	_, _, auths := o.snapshot()
	if len(auths) == 0 || auths[0] != "Bearer "+testToken {
		t.Fatalf("env token was not sent: %+v", auths)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}
	_, err = New(Options{
		Token:        testToken,
		ProbeTimeout: 200 * time.Millisecond,
		MaxRetries:   -1,
		Client:       &http.Client{Timeout: 200 * time.Millisecond},
	}).Download(testContext(t), Source{
		URL:   "http://user:" + testToken + "@" + addr + "/model-Q8_0.gguf?token=" + testToken,
		Path:  filepath.Join(dir, "closed-Q8_0.gguf"),
		Size:  4,
		Quant: "Q8_0",
	})
	if err == nil {
		t.Fatal("expected dial failure")
	}
	assertNoToken(t, err.Error())
}

func TestDownloadGarbageStateIsReplaced(t *testing.T) {
	body := patterned(16)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dest := filepath.Join(dir, "model-Q8_0.gguf")
	if err := os.WriteFile(partPath(dest), bytesRepeat('0', len(body)), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(statePath(dest), []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := o.downloader(t, Options{ChunkSize: 8}).Download(testContext(t), Source{
		URL: o.base + file, Path: dest, SHA256: shaHex(body), Quant: "Q8_0",
	}); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, body) {
		t.Fatal("garbage state was trusted")
	}
}

func TestDownloadWorkerCapAndChunkMath(t *testing.T) {
	body := patterned(40)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	res, err := o.downloader(t, Options{ChunkSize: 1, Concurrency: 100}).Download(testContext(t), Source{
		URL: o.base + file, Path: filepath.Join(dir, "model-Q8_0.gguf"), SHA256: shaHex(body),
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Workers != maxConcurrency || res.Chunks != 40 {
		t.Fatalf("result = %+v", res)
	}
	if chunkCount(100, 30) != 4 {
		t.Fatal(chunkCount(100, 30))
	}
	start, end := chunkBounds(3, 30, 100)
	if start != 90 || end != 99 {
		t.Fatalf("last chunk = %d-%d", start, end)
	}
	size := int64(maxChunks + 10)
	got := chunkSizeFor(size, 1)
	if chunkCount(size, got) > maxChunks {
		t.Fatalf("chunk size %d produced %d chunks", got, chunkCount(size, got))
	}
	s, e, total, ok := parseContentRange("bytes 0-0/10")
	if !ok || s != 0 || e != 0 || total != 10 {
		t.Fatalf("content range = %d %d %d %v", s, e, total, ok)
	}
	if _, _, _, ok := parseContentRange("bits 0-1/2"); ok {
		t.Fatal("accepted a non-byte content range")
	}
}

func TestNeedBytesAndSourceFrom(t *testing.T) {
	dl := New(Options{
		AllocatedBytes: func(string) int64 { return 100 },
		DiskReserve:    5,
		Token:          "x",
	})
	if got := dl.needBytes("file.part", 130); got != 35 {
		t.Fatalf("need = %d", got)
	}
	dl.opts.AllocatedBytes = func(string) int64 { return 1000 }
	if got := dl.needBytes("file.part", 130); got != 5 {
		t.Fatalf("capped need = %d", got)
	}
	dl.opts.DiskReserve = 0
	dl.opts.AllocatedBytes = func(string) int64 { return -4 }
	if got := dl.needBytes("file.part", 10); got != 10 {
		t.Fatalf("negative credit need = %d", got)
	}

	if _, err := SourceFrom(nil); err == nil {
		t.Fatal("nil remote file was accepted")
	}
	src, err := SourceFrom(remoteStub{
		url:   "https://huggingface.co/org/repo/resolve/main/model-Q8_0.gguf",
		path:  filepath.Join(t.TempDir(), "model-Q8_0.gguf"),
		size:  9,
		sha:   strings.Repeat("ab", 32),
		quant: "Q8_0",
		role:  RoleEmbedding,
	})
	if err != nil {
		t.Fatal(err)
	}
	if src.Size != 9 || src.Quant != "Q8_0" || src.SHA256 == "" || src.Role != RoleEmbedding {
		t.Fatalf("source = %+v", src)
	}
	plain, err := SourceFrom(remoteStub{
		url:   "https://huggingface.co/org/repo/resolve/main/model-Q8_0.gguf",
		path:  filepath.Join(t.TempDir(), "model-Q8_0.gguf"),
		quant: "Q8_0",
	})
	if err != nil || plain.Role != "" {
		t.Fatalf("chat source = %+v %v", plain, err)
	}
}

type remoteStub struct {
	url, path, sha, quant, role string
	size                        int64
}

func (r remoteStub) DownloadURL() string   { return r.url }
func (r remoteStub) LocalPath() string     { return r.path }
func (r remoteStub) SizeBytes() int64      { return r.size }
func (r remoteStub) ContentSHA256() string { return r.sha }
func (r remoteStub) Quantization() string  { return r.quant }
func (r remoteStub) Role() string          { return r.role }

func TestTokenAllowed(t *testing.T) {
	d := New(Options{Token: "t", TokenHosts: []string{"Models.Internal"}})
	cases := []struct {
		raw  string
		want bool
	}{
		{"https://huggingface.co/a/b/resolve/main/m.gguf", true},
		{"https://cdn-lfs.huggingface.co/foo", true},
		{"https://hf.co/a/b", true},
		{"https://evilhuggingface.co/a", false},
		{"https://huggingface.co.evil.test/a", false},
		{"http://huggingface.co/a/b", false},
		{"http://127.0.0.1:9/a", true},
		{"https://example.com/a", false},
		{"https://a.models.internal/x", true},
		{"https://models.internal/x", true},
		{"https://notmodels.internal/x", false},
	}
	for _, tt := range cases {
		if got := d.tokenAllowed(tt.raw); got != tt.want {
			t.Errorf("%s allowed = %v", tt.raw, got)
		}
	}
	plain := New(Options{})
	if plain.tokenAllowed("https://huggingface.co/a") {
		t.Fatal("empty token was treated as allowed")
	}
}

func TestDownloadRejectsBadInputAndSizeMismatch(t *testing.T) {
	body := patterned(12)
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: body})
	dir := t.TempDir()
	dl := o.downloader(t, Options{MaxRetries: -1})
	ctx := testContext(t)
	cases := []Source{
		{Path: filepath.Join(dir, "model-Q8_0.gguf")},
		{URL: "ftp://example.com/model-Q8_0.gguf", Path: filepath.Join(dir, "model-Q8_0.gguf")},
		{URL: o.base + file, Path: filepath.Join(dir, "model-Q8_0.gguf"), Size: -1},
		{URL: o.base + file, Path: filepath.Join(dir, "model-Q8_0.gguf"), SHA256: "zzzz"},
	}
	for _, src := range cases {
		if _, err := dl.Download(ctx, src); err == nil {
			t.Fatalf("accepted %+v", src)
		}
	}
	if _, hits, _ := o.snapshot(); len(hits) != 0 {
		t.Fatalf("bad input contacted origin: %+v", hits)
	}
	_, err := dl.Download(ctx, Source{
		URL: o.base + file, Path: filepath.Join(dir, "sized-Q8_0.gguf"), Size: 3, Quant: "Q8_0",
	})
	if !errors.Is(err, ErrSizeMismatch) {
		t.Fatalf("size error = %v", err)
	}
	if err := os.Mkdir(filepath.Join(dir, "dir-dest"), 0o755); err != nil {
		t.Fatal(err)
	}
	_, err = dl.Download(ctx, Source{
		URL: o.base + file, Path: filepath.Join(dir, "dir-dest"), Size: int64(len(body)), SHA256: shaHex(body),
	})
	if !errors.Is(err, ErrDestinationNotRegular) {
		t.Fatalf("directory dest error = %v", err)
	}
}

func TestDownloadContextCancel(t *testing.T) {
	const file = "/model-Q8_0.gguf"
	o := newOrigin(t, map[string][]byte{file: patterned(8)})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := o.downloader(t, Options{MaxRetries: -1}).Download(ctx, Source{
		URL: o.base + file, Path: filepath.Join(t.TempDir(), "model-Q8_0.gguf"), Quant: "Q8_0",
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v", err)
	}
}
