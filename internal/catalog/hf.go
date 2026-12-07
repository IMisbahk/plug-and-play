package catalog

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	pathpkg "path"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	// DefaultHFBaseURL is the Hugging Face endpoint.
	DefaultHFBaseURL = "https://huggingface.co"
	// MaxHFResponseBytes bounds untrusted Hugging Face responses.
	MaxHFResponseBytes = 8 << 20
	// MaxTreePages bounds pagination walks.
	MaxTreePages = 50
	// DefaultSearchLimit is used when a caller passes a non-positive limit.
	DefaultSearchLimit = 20
	// MaxSearchLimit caps caller-supplied result counts.
	MaxSearchLimit = 100
	// MaxUnknownProbes bounds header reads used to classify unnamed GGUF files.
	MaxUnknownProbes = 8
	hfUserAgent      = "pnp-catalog/1"
)

var (
	// ErrNoGGUF means no usable GGUF files were present.
	ErrNoGGUF = errors.New("catalog: no GGUF files found")
	// ErrIncompleteShards means a split GGUF set is missing shards.
	ErrIncompleteShards = errors.New("catalog: incomplete GGUF shard set")
	// ErrQuantBelowFloor means every candidate is below IQ4_XS.
	ErrQuantBelowFloor = errors.New("catalog: quantization below IQ4_XS floor")
	// ErrUnknownQuant means the quantization could not be verified.
	ErrUnknownQuant = errors.New("catalog: unrecognized GGUF quantization")
)

// HFClient talks to the Hugging Face model API. The token is deliberately
// unexported so it cannot be serialized or logged accidentally.
type HFClient struct {
	BaseURL    string
	HTTPClient *http.Client
	token      string
}

// HFOption customises an HFClient.
type HFOption func(*HFClient)

// WithHFBaseURL overrides the Hugging Face base URL.
func WithHFBaseURL(base string) HFOption { return func(c *HFClient) { c.BaseURL = base } }

// WithHFHTTPClient injects an HTTP client, for example one with a custom timeout.
func WithHFHTTPClient(h *http.Client) HFOption {
	return func(c *HFClient) {
		if h != nil {
			c.HTTPClient = h
		}
	}
}

// NewHFClient constructs a client. token may be empty for anonymous access.
func NewHFClient(token string, opts ...HFOption) (*HFClient, error) {
	token = strings.TrimSpace(token)
	token = strings.TrimPrefix(token, "Bearer ")
	if strings.ContainsAny(token, " \r\n\x00") || len(token) > 4096 {
		return nil, fmt.Errorf("catalog: hf: invalid token")
	}
	c := &HFClient{
		BaseURL:    DefaultHFBaseURL,
		HTTPClient: &http.Client{Timeout: 30 * time.Second},
		token:      token,
	}
	for _, opt := range opts {
		opt(c)
	}
	if c.BaseURL == "" {
		c.BaseURL = DefaultHFBaseURL
	}
	u, err := url.Parse(c.BaseURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil {
		return nil, fmt.Errorf("catalog: hf: invalid base URL")
	}
	c.BaseURL = strings.TrimRight(c.BaseURL, "/")
	return c, nil
}

func (c *HFClient) base() string {
	if c == nil || c.BaseURL == "" {
		return DefaultHFBaseURL
	}
	return strings.TrimRight(c.BaseURL, "/")
}

func (c *HFClient) client() *http.Client {
	if c == nil || c.HTTPClient == nil {
		return &http.Client{Timeout: 30 * time.Second}
	}
	return c.HTTPClient
}

func (c *HFClient) do(ctx context.Context, rawURL string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, fmt.Errorf("catalog: hf: build request: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", hfUserAgent)
	if c != nil && c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	resp, err := c.client().Do(req)
	if err != nil {
		return nil, fmt.Errorf("catalog: hf: request: %w", err)
	}
	return resp, nil
}

// TreeEntry is one file or directory from the HF repository tree API.
type TreeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	OID  string `json:"oid"`
	LFS  *HFLFS `json:"lfs,omitempty"`
}

// HFLFS carries large-file-storage metadata.
type HFLFS struct {
	OID         string `json:"oid"`
	Size        int64  `json:"size"`
	PointerSize int64  `json:"pointerSize"`
}

// IsGGUF reports whether e is a GGUF file.
func (e TreeEntry) IsGGUF() bool {
	return strings.EqualFold(pathpkg.Ext(e.Path), ".gguf")
}

// EffectiveSize returns the LFS size when available.
func (e TreeEntry) EffectiveSize() int64 {
	if e.LFS != nil && e.LFS.Size > 0 {
		return e.LFS.Size
	}
	return e.Size
}

// SHA256 returns the normalised LFS content digest. Git blob ids and other
// non-SHA-256 values are discarded so downloaders do not treat them as digests.
func (e TreeEntry) SHA256() string {
	oid := e.OID
	if e.LFS != nil && e.LFS.OID != "" {
		oid = e.LFS.OID
	}
	oid = strings.TrimSpace(oid)
	if i := strings.IndexByte(oid, ':'); i >= 0 {
		oid = oid[i+1:]
	}
	oid = strings.ToLower(oid)
	if !isSHA256Hex(oid) {
		return ""
	}
	return oid
}

// Tree fetches every page of a repository tree.
func (c *HFClient) Tree(ctx context.Context, repo, revision string) ([]TreeEntry, error) {
	if c == nil {
		return nil, fmt.Errorf("catalog: hf: nil client")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := validateRepo(repo); err != nil {
		return nil, err
	}
	if revision == "" {
		revision = "main"
	}
	if err := validateRelPath(revision); err != nil {
		return nil, fmt.Errorf("catalog: hf: revision: %w", err)
	}
	base, err := url.Parse(c.base())
	if err != nil {
		return nil, fmt.Errorf("catalog: hf: invalid base URL: %w", err)
	}
	next := c.base() + "/api/models/" + escapeRepo(repo) + "/tree/" + escapePath(revision) + "?recursive=true&expand=true"
	out := make([]TreeEntry, 0, 64)
	for page := 0; next != ""; page++ {
		if page >= MaxTreePages {
			return nil, fmt.Errorf("catalog: hf: tree pagination exceeded %d pages", MaxTreePages)
		}
		entries, link, err := c.fetchTreePage(ctx, next)
		if err != nil {
			return nil, err
		}
		out = append(out, entries...)
		next, err = nextPageURL(link, base)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (c *HFClient) fetchTreePage(ctx context.Context, rawURL string) ([]TreeEntry, string, error) {
	resp, err := c.do(ctx, rawURL)
	if err != nil {
		return nil, "", err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return nil, "", fmt.Errorf("catalog: hf: tree: unexpected HTTP status %s", resp.Status)
	}
	b, err := readLimited(resp.Body, MaxHFResponseBytes)
	if err != nil {
		return nil, "", err
	}
	var entries []TreeEntry
	if err := json.Unmarshal(b, &entries); err != nil {
		return nil, "", fmt.Errorf("catalog: hf: tree: decode: %w", err)
	}
	return entries, resp.Header.Get("Link"), nil
}

// nextPageURL resolves a same-origin rel="next" Link header.
func nextPageURL(link string, base *url.URL) (string, error) {
	if strings.TrimSpace(link) == "" {
		return "", nil
	}
	for _, part := range strings.Split(link, ",") {
		segs := strings.Split(part, ";")
		if len(segs) < 2 {
			continue
		}
		isNext := false
		for _, p := range segs[1:] {
			p = strings.TrimSpace(p)
			if isNextRel(p) {
				isNext = true
			}
		}
		if !isNext {
			continue
		}
		raw := strings.TrimSpace(segs[0])
		if !strings.HasPrefix(raw, "<") || !strings.HasSuffix(raw, ">") {
			continue
		}
		u, err := url.Parse(strings.TrimSuffix(strings.TrimPrefix(raw, "<"), ">"))
		if err != nil {
			return "", fmt.Errorf("catalog: hf: tree: invalid next link: %w", err)
		}
		abs := base.ResolveReference(u)
		if abs.User != nil || abs.Scheme != base.Scheme || !strings.EqualFold(abs.Host, base.Host) {
			return "", fmt.Errorf("catalog: hf: tree: refusing cross-origin pagination")
		}
		return abs.String(), nil
	}
	return "", nil
}

// HFModel is one result from the GGUF search API.
type HFModel struct {
	ID           string   `json:"id"`
	ModelID      string   `json:"modelId"`
	Downloads    int64    `json:"downloads"`
	Likes        int64    `json:"likes"`
	Tags         []string `json:"tags"`
	PipelineTag  string   `json:"pipeline_tag"`
	LastModified string   `json:"lastModified"`
	Gated        bool     `json:"gated"`
	Private      bool     `json:"private"`
}

type hfModelWire struct {
	ID           string          `json:"id"`
	ModelID      string          `json:"modelId"`
	Downloads    int64           `json:"downloads"`
	Likes        int64           `json:"likes"`
	Tags         []string        `json:"tags"`
	PipelineTag  string          `json:"pipeline_tag"`
	PipelineTag2 string          `json:"pipelineTag"`
	LastModified string          `json:"lastModified"`
	Gated        json.RawMessage `json:"gated"`
	Private      bool            `json:"private"`
}

// SearchGGUF searches Hugging Face for GGUF model repositories.
func (c *HFClient) SearchGGUF(ctx context.Context, query string, limit int) ([]HFModel, error) {
	if c == nil {
		return nil, fmt.Errorf("catalog: hf: nil client")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	q := strings.TrimSpace(query)
	if q == "" {
		return nil, fmt.Errorf("catalog: hf: search query is required")
	}
	if strings.ContainsAny(q, "\r\n\x00") {
		return nil, fmt.Errorf("catalog: hf: search query is invalid")
	}
	if limit <= 0 {
		limit = DefaultSearchLimit
	}
	if limit > MaxSearchLimit {
		limit = MaxSearchLimit
	}
	u, err := url.Parse(c.base() + "/api/models")
	if err != nil {
		return nil, fmt.Errorf("catalog: hf: search: invalid URL: %w", err)
	}
	values := u.Query()
	values.Set("search", q)
	values.Set("filter", "gguf")
	values.Set("sort", "downloads")
	values.Set("direction", "-1")
	values.Set("limit", strconv.Itoa(limit))
	u.RawQuery = values.Encode()

	resp, err := c.do(ctx, u.String())
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("catalog: hf: search: unexpected HTTP status %s", resp.Status)
	}
	b, err := readLimited(resp.Body, MaxHFResponseBytes)
	if err != nil {
		return nil, err
	}
	var wire []hfModelWire
	if err := json.Unmarshal(b, &wire); err != nil {
		return nil, fmt.Errorf("catalog: hf: search: decode: %w", err)
	}
	out := make([]HFModel, len(wire))
	for i, item := range wire {
		id := item.ID
		if id == "" {
			id = item.ModelID
		}
		tag := item.PipelineTag
		if tag == "" {
			tag = item.PipelineTag2
		}
		out[i] = HFModel{
			ID:           id,
			ModelID:      item.ModelID,
			Downloads:    item.Downloads,
			Likes:        item.Likes,
			Tags:         item.Tags,
			PipelineTag:  tag,
			LastModified: item.LastModified,
			Gated:        gatedBool(item.Gated),
			Private:      item.Private,
		}
	}
	return out, nil
}

func gatedBool(raw json.RawMessage) bool {
	if len(raw) == 0 || string(raw) == "null" || string(raw) == "false" {
		return false
	}
	if raw[0] == '"' {
		var s string
		if err := json.Unmarshal(raw, &s); err != nil || s == "" || strings.EqualFold(s, "false") {
			return false
		}
		return true
	}
	var v bool
	if err := json.Unmarshal(raw, &v); err != nil {
		return false
	}
	return v
}

// ResolveURL builds a Hugging Face resolve URL without ever embedding a token.
func (c *HFClient) ResolveURL(repo, revision, filePath string) (string, error) {
	if err := validateRepo(repo); err != nil {
		return "", err
	}
	if revision == "" {
		revision = "main"
	}
	if err := validateRelPath(revision); err != nil {
		return "", fmt.Errorf("catalog: hf: revision: %w", err)
	}
	if err := validateRelPath(filePath); err != nil {
		return "", fmt.Errorf("catalog: hf: file: %w", err)
	}
	return c.base() + "/" + escapeRepo(repo) + "/resolve/" + escapePath(revision) + "/" + escapePath(filePath), nil
}

// ProbeGGUF fetches and parses the first 64 KiB of a GGUF file.
func (c *HFClient) ProbeGGUF(ctx context.Context, repo, revision, filePath string) (GGUFHeader, error) {
	if c == nil {
		return GGUFHeader{}, fmt.Errorf("catalog: hf: nil client")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	rawURL, err := c.ResolveURL(repo, revision, filePath)
	if err != nil {
		return GGUFHeader{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return GGUFHeader{}, fmt.Errorf("catalog: hf: probe: build request: %w", err)
	}
	req.Header.Set("Accept", "application/octet-stream")
	req.Header.Set("Accept-Encoding", "identity")
	req.Header.Set("Range", fmt.Sprintf("bytes=0-%d", GGUFProbeBytes-1))
	req.Header.Set("User-Agent", hfUserAgent)
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	resp, err := c.client().Do(req)
	if err != nil {
		return GGUFHeader{}, fmt.Errorf("catalog: hf: probe: request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		return GGUFHeader{}, fmt.Errorf("catalog: hf: probe: unexpected HTTP status %s", resp.Status)
	}
	// Stop after the probe window. A server that ignores Range and returns the
	// whole object must not be treated as a hard error or read to completion.
	body, err := io.ReadAll(io.LimitReader(resp.Body, GGUFProbeBytes))
	if err != nil {
		return GGUFHeader{}, fmt.Errorf("catalog: hf: probe: %w", err)
	}
	h, err := ParseGGUFHeader(body)
	if err != nil {
		return GGUFHeader{}, fmt.Errorf("catalog: hf: probe %s: %w", filePath, err)
	}
	h.TotalSize = contentRangeTotal(resp.Header.Get("Content-Range"))
	if h.TotalSize == 0 && resp.StatusCode == http.StatusOK {
		h.TotalSize = resp.ContentLength
	}
	return h, nil
}

func contentRangeTotal(v string) int64 {
	i := strings.LastIndexByte(v, '/')
	if i < 0 || i == len(v)-1 {
		return 0
	}
	total, err := strconv.ParseInt(v[i+1:], 10, 64)
	if err != nil || total < 0 {
		return 0
	}
	return total
}

// Shard is one file in a GGUF group.
type Shard struct {
	Path      string
	Index     int
	Total     int
	SizeBytes int64
	SHA256    string
}

// GGUFGroup is a single-file or split GGUF set.
type GGUFGroup struct {
	BasePath  string
	Quant     Quant
	Files     []Shard
	Total     int
	Complete  bool
	Missing   []int
	SizeBytes int64
}

// ModelFiles converts a group into catalog download entries.
func (g GGUFGroup) ModelFiles() []ModelFile {
	out := make([]ModelFile, 0, len(g.Files))
	for _, f := range g.Files {
		idx, tot := f.Index, f.Total
		if tot <= 1 {
			idx, tot = 0, 0
		}
		out = append(out, ModelFile{
			Path:       f.Path,
			SizeBytes:  f.SizeBytes,
			SHA256:     f.SHA256,
			ShardIndex: idx,
			ShardTotal: tot,
		})
	}
	return out
}

var shardPattern = regexp.MustCompile(`(?i)^(.*?)(?:[-_.])?(\d{1,6})-of-(\d{1,6})\.gguf$`)

// GroupGGUF groups flat tree entries into deterministic single/split sets.
func GroupGGUF(entries []TreeEntry) []GGUFGroup {
	type state struct {
		base  string
		quant Quant
		files map[string]Shard
		total int
	}
	states := make(map[string]*state)
	for _, e := range entries {
		if e.Type != "" && !strings.EqualFold(e.Type, "file") {
			continue
		}
		if !e.IsGGUF() || isAuxiliaryGGUF(e.Path) {
			continue
		}
		if err := validateRelPath(e.Path); err != nil {
			continue
		}
		base, index, total, split := splitShardPath(e.Path)
		key := base + "\x00single"
		if split {
			key = base + "\x00split"
		}
		st := states[key]
		if st == nil {
			q, ok := ParseQuant(base)
			if !ok {
				q, _ = ParseQuant(e.Path)
			}
			st = &state{base: base, quant: q, files: make(map[string]Shard), total: total}
			states[key] = st
		}
		if total > st.total {
			st.total = total
		}
		if _, dup := st.files[e.Path]; dup {
			continue
		}
		st.files[e.Path] = Shard{
			Path:      e.Path,
			Index:     index,
			Total:     total,
			SizeBytes: e.EffectiveSize(),
			SHA256:    e.SHA256(),
		}
	}

	out := make([]GGUFGroup, 0, len(states))
	for _, st := range states {
		g := GGUFGroup{BasePath: st.base, Quant: st.quant, Total: st.total}
		if g.Total < 1 {
			g.Total = 1
		}
		seen := make(map[int]int, len(st.files))
		inconsistent := false
		for _, f := range st.files {
			g.Files = append(g.Files, f)
			seen[f.Index]++
			g.SizeBytes += f.SizeBytes
			if f.Total != g.Total || seen[f.Index] > 1 {
				inconsistent = true
			}
		}
		sort.Slice(g.Files, func(i, j int) bool {
			if g.Files[i].Index != g.Files[j].Index {
				return g.Files[i].Index < g.Files[j].Index
			}
			return g.Files[i].Path < g.Files[j].Path
		})
		for i := 1; i <= g.Total; i++ {
			if seen[i] == 0 {
				g.Missing = append(g.Missing, i)
			}
		}
		g.Complete = !inconsistent && len(g.Missing) == 0 && len(g.Files) == g.Total
		out = append(out, g)
	}
	sort.Slice(out, func(i, j int) bool {
		ri, oki := out[i].Quant.Rank()
		rj, okj := out[j].Quant.Rank()
		if !oki {
			ri = -1
		}
		if !okj {
			rj = -1
		}
		if ri != rj {
			return ri > rj
		}
		if out[i].Complete != out[j].Complete {
			return out[i].Complete
		}
		if out[i].SizeBytes != out[j].SizeBytes {
			return out[i].SizeBytes < out[j].SizeBytes
		}
		return out[i].BasePath < out[j].BasePath
	})
	return out
}

func splitShardPath(p string) (base string, index, total int, split bool) {
	m := shardPattern.FindStringSubmatch(p)
	if m != nil && m[1] != "" {
		idx, err1 := strconv.Atoi(m[2])
		tot, err2 := strconv.Atoi(m[3])
		if err1 == nil && err2 == nil && idx >= 1 && tot >= 1 && idx <= tot {
			return m[1], idx, tot, true
		}
	}
	ext := pathpkg.Ext(p)
	return strings.TrimSuffix(p, ext), 1, 1, false
}

// SelectGGUF chooses the best complete chat group at or above the IQ4_XS floor.
// An incomplete eligible group is returned alongside ErrIncompleteShards so
// callers can display exactly which shards are missing. Embedding selection
// allows quantizations below that floor.
func SelectGGUF(entries []TreeEntry) (GGUFGroup, error) {
	return selectGroups(GroupGGUF(entries), RoleChat)
}

func selectGroups(groups []GGUFGroup, role Role) (GGUFGroup, error) {
	if !role.Valid() {
		return GGUFGroup{}, fmt.Errorf("catalog: hf: invalid role %q", role)
	}
	if len(groups) == 0 {
		return GGUFGroup{}, ErrNoGGUF
	}
	var (
		eligible []GGUFGroup
		below    bool
		unknown  bool
	)
	for _, g := range groups {
		switch {
		case g.Quant == QuantUnknown:
			unknown = true
		case role == RoleChat && !g.Quant.MeetsFloor():
			below = true
		default:
			eligible = append(eligible, g)
		}
	}
	if len(eligible) == 0 {
		if below {
			return GGUFGroup{}, ErrQuantBelowFloor
		}
		if unknown {
			return GGUFGroup{}, ErrUnknownQuant
		}
		return GGUFGroup{}, ErrNoGGUF
	}
	sort.SliceStable(eligible, func(i, j int) bool {
		if eligible[i].Complete != eligible[j].Complete {
			return eligible[i].Complete
		}
		ri, _ := eligible[i].Quant.Rank()
		rj, _ := eligible[j].Quant.Rank()
		if ri != rj {
			return ri > rj
		}
		if eligible[i].SizeBytes != eligible[j].SizeBytes {
			return eligible[i].SizeBytes < eligible[j].SizeBytes
		}
		return eligible[i].BasePath < eligible[j].BasePath
	})
	best := eligible[0]
	if !best.Complete {
		if len(best.Missing) == 0 {
			return best, fmt.Errorf("%w: %s has an inconsistent shard set", ErrIncompleteShards, best.BasePath)
		}
		return best, fmt.Errorf("%w: %s missing shards %v", ErrIncompleteShards, best.BasePath, best.Missing)
	}
	return best, nil
}

func readLimited(r io.Reader, max int64) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(r, max+1))
	if err != nil {
		return nil, fmt.Errorf("catalog: hf: read response: %w", err)
	}
	if int64(len(b)) > max {
		return nil, fmt.Errorf("catalog: hf: response exceeds %d bytes", max)
	}
	return b, nil
}

func escapeRepo(repo string) string {
	parts := strings.Split(repo, "/")
	for i, p := range parts {
		parts[i] = url.PathEscape(p)
	}
	return strings.Join(parts, "/")
}

func escapePath(p string) string {
	parts := strings.Split(p, "/")
	for i, part := range parts {
		parts[i] = url.PathEscape(part)
	}
	return strings.Join(parts, "/")
}

func isNextRel(p string) bool {
	p = strings.TrimSpace(strings.ToLower(p))
	p = strings.TrimPrefix(p, "rel=")
	p = strings.Trim(p, `"`)
	for _, part := range strings.Fields(p) {
		if strings.Trim(part, `"`) == "next" {
			return true
		}
	}
	return false
}

// isAuxiliaryGGUF reports sidecar weights that must not be selected as the
// primary model: mmproj, MTP draft heads, vocab, LoRA, and tokenizer files.
func isAuxiliaryGGUF(p string) bool {
	base := strings.TrimSuffix(pathpkg.Base(p), pathpkg.Ext(p))
	lower := strings.ToLower(base)
	if strings.HasPrefix(lower, "mmproj") || strings.HasPrefix(lower, "mtp-") || strings.HasPrefix(lower, "mtp_") {
		return true
	}
	for _, tok := range strings.FieldsFunc(lower, func(r rune) bool {
		return r == '-' || r == '_' || r == '.'
	}) {
		switch tok {
		case "mmproj", "vocab", "lora", "tokenizer":
			return true
		}
	}
	return false
}

// RemoteFile is one downloadable GGUF object. Field names match the
// downloader's source shape so callers can copy them without a package import.
type RemoteFile struct {
	URL    string `json:"url"`
	Path   string `json:"path"`
	Size   int64  `json:"size,omitempty"`
	SHA256 string `json:"sha256,omitempty"`
}

// Resolved is a floor-checked GGUF selection for one Hugging Face repository.
// A non-nil error means the selection must not be downloaded. Incomplete shard
// sets and below-floor headers still populate Group so callers can explain why.
type Resolved struct {
	Repo     string       `json:"repo"`
	Revision string       `json:"revision"`
	Role     Role         `json:"role"`
	Quant    Quant        `json:"quant,omitempty"`
	Group    GGUFGroup    `json:"group"`
	Header   GGUFHeader   `json:"header"`
	Model    Model        `json:"model"`
	Files    []RemoteFile `json:"files,omitempty"`
}

// Resolve lists repo at revision, selects a GGUF group for role, and probes
// the first shard with a 64 KiB Range request. Chat selections must stay at
// or above IQ4_XS. The header file_type overrides a mismatched filename.
func (c *HFClient) Resolve(ctx context.Context, repo, revision string, role Role) (Resolved, error) {
	if c == nil {
		return Resolved{}, fmt.Errorf("catalog: hf: nil client")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if role == "" {
		role = RoleChat
	}
	if !role.Valid() {
		return Resolved{}, fmt.Errorf("catalog: hf: invalid role %q", role)
	}
	if revision == "" {
		revision = "main"
	}
	entries, err := c.Tree(ctx, repo, revision)
	if err != nil {
		return Resolved{}, err
	}
	groups := GroupGGUF(entries)
	probed := make(map[string]GGUFHeader)
	var probeErr error
	probes := 0
	for i := range groups {
		if groups[i].Quant != QuantUnknown || len(groups[i].Files) == 0 {
			continue
		}
		if probes >= MaxUnknownProbes {
			break
		}
		probes++
		h, err := c.ProbeGGUF(ctx, repo, revision, groups[i].Files[0].Path)
		if err != nil {
			probeErr = err
			continue
		}
		probed[groups[i].Files[0].Path] = h
		if h.Quant != QuantUnknown {
			groups[i].Quant = h.Quant
		}
	}
	group, selErr := selectGroups(groups, role)
	res := Resolved{Repo: repo, Revision: revision, Role: role, Group: group, Quant: group.Quant}
	if selErr != nil {
		res.Model = modelFromResolution(repo, revision, role, group, GGUFHeader{})
		if files, ferr := c.remoteFiles(repo, revision, group); ferr == nil {
			res.Files = files
		}
		if errors.Is(selErr, ErrUnknownQuant) && probeErr != nil {
			return res, probeErr
		}
		return res, selErr
	}
	header := GGUFHeader{}
	if len(group.Files) > 0 {
		path := group.Files[0].Path
		if h, ok := probed[path]; ok {
			header = h
		} else {
			h, err := c.ProbeGGUF(ctx, repo, revision, path)
			if err != nil {
				return res, err
			}
			header = h
		}
	}
	if header.Quant != QuantUnknown && role == RoleChat && !header.Quant.MeetsFloor() {
		res.Header = header
		res.Quant = header.Quant
		group.Quant = header.Quant
		res.Group = group
		res.Model = modelFromResolution(repo, revision, role, group, header)
		if files, ferr := c.remoteFiles(repo, revision, group); ferr == nil {
			res.Files = files
		}
		return res, fmt.Errorf("%w: GGUF file_type %s", ErrQuantBelowFloor, header.Quant)
	}
	if header.Quant != QuantUnknown {
		group.Quant = header.Quant
		res.Quant = header.Quant
	}
	applyProbedSize(&group, header)
	res.Group = group
	res.Header = header
	res.Model = modelFromResolution(repo, revision, role, group, header)
	files, err := c.remoteFiles(repo, revision, group)
	if err != nil {
		return res, err
	}
	res.Files = files
	return res, nil
}

func applyProbedSize(g *GGUFGroup, h GGUFHeader) {
	if h.TotalSize <= 0 || len(g.Files) == 0 || g.Files[0].SizeBytes > 0 {
		return
	}
	g.SizeBytes += h.TotalSize
	g.Files[0].SizeBytes = h.TotalSize
}

func modelFromResolution(repo, revision string, role Role, g GGUFGroup, h GGUFHeader) Model {
	id := repo
	if revision != "" && revision != "main" {
		id = repo + "@" + revision
	}
	q := g.Quant
	if h.Quant != QuantUnknown {
		q = h.Quant
	}
	m := Model{
		ID:           id,
		Role:         role,
		Quantization: q,
		Name:         h.Name,
		Files:        g.ModelFiles(),
	}
	if h.ContextLength > 0 && h.ContextLength <= uint64(^uint(0)>>1) {
		m.ContextLength = int(h.ContextLength)
	}
	return m
}

func (c *HFClient) remoteFiles(repo, revision string, g GGUFGroup) ([]RemoteFile, error) {
	out := make([]RemoteFile, 0, len(g.Files))
	for _, f := range g.Files {
		rawURL, err := c.ResolveURL(repo, revision, f.Path)
		if err != nil {
			return nil, err
		}
		out = append(out, RemoteFile{URL: rawURL, Path: f.Path, Size: f.SizeBytes, SHA256: f.SHA256})
	}
	return out, nil
}
