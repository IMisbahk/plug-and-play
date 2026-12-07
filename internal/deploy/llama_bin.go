package deploy

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"
)

const (
	defaultReleaseRepo = "ggml-org/llama.cpp"
	defaultAPIBase     = "https://api.github.com"
	defaultMaxDownload = int64(4 << 30)
	manifestName       = "install.json"
	sumsDownloadMax    = int64(1 << 20)
)

var (
	// ErrNoCompatibleAsset reports that a release has no prebuilt archive for
	// the requested OS and architecture.
	ErrNoCompatibleAsset = errors.New("deploy: no compatible llama-server asset")
	// ErrChecksumMismatch reports that a downloaded archive failed SHA-256
	// verification.
	ErrChecksumMismatch = errors.New("deploy: llama-server archive checksum mismatch")
	// ErrAssetHost reports a download URL outside the GitHub release hosts
	// and the configured API host.
	ErrAssetHost = errors.New("deploy: asset host is not allowed")
)

// LlamaAsset is one GitHub release asset.
type LlamaAsset struct {
	Name   string `json:"name"`
	URL    string `json:"browser_download_url"`
	Size   int64  `json:"size"`
	Digest string `json:"digest,omitempty"`
}

// LlamaRelease is the subset of the GitHub release API used by pnp.
type LlamaRelease struct {
	Tag    string       `json:"tag_name"`
	Assets []LlamaAsset `json:"assets"`
}

// LlamaInstall describes an installed prebuilt llama-server tree.
type LlamaInstall struct {
	Version   string `json:"version"`
	Asset     string `json:"asset"`
	Directory string `json:"directory"`
	Binary    string `json:"binary"`
}

type llamaManifest struct {
	Version string `json:"version"`
	Asset   string `json:"asset"`
	Binary  string `json:"binary"`
}

// LlamaInstaller downloads and extracts prebuilt llama.cpp releases.
type LlamaInstaller struct {
	Client           HTTPDoer
	APIBase          string
	Repository       string
	OS               string
	Arch             string
	Token            string
	MaxDownloadBytes int64
	// AllowedHosts adds download hosts on top of GitHub and APIBase.
	// Tests use this when the asset host differs from the API host.
	AllowedHosts []string
}

// NewLlamaInstaller returns a GitHub-backed installer for the current host.
func NewLlamaInstaller() *LlamaInstaller {
	installer := &LlamaInstaller{
		APIBase:          defaultAPIBase,
		Repository:       defaultReleaseRepo,
		OS:               runtime.GOOS,
		Arch:             runtime.GOARCH,
		Token:            os.Getenv("GITHUB_TOKEN"),
		MaxDownloadBytes: defaultMaxDownload,
	}
	installer.Client = installer.defaultClient()
	return installer
}

func (i *LlamaInstaller) defaultClient() *http.Client {
	return &http.Client{
		Timeout: 30 * time.Minute,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return errors.New("deploy: too many redirects")
			}
			return i.allowDownloadURL(req.URL.String())
		},
	}
}

// LatestRelease queries GitHub for the newest stable llama.cpp release.
func (i *LlamaInstaller) LatestRelease(ctx context.Context) (release LlamaRelease, err error) {
	defer func() { err = i.redact(err) }()
	client, base, repo := i.clientConfig()
	endpoint := strings.TrimRight(base, "/") + "/repos/" + repo + "/releases/latest"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return LlamaRelease{}, fmt.Errorf("deploy: build release request: %w", err)
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("X-GitHub-Api-Version", "2022-11-28")
	req.Header.Set("User-Agent", "pnp-deploy/1")
	if i != nil && i.Token != "" {
		req.Header.Set("Authorization", "Bearer "+i.Token)
	}
	resp, err := client.Do(req)
	if err != nil {
		return LlamaRelease{}, fmt.Errorf("deploy: query llama.cpp release: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return LlamaRelease{}, fmt.Errorf("deploy: query llama.cpp release: unexpected status %s", resp.Status)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return LlamaRelease{}, fmt.Errorf("deploy: read llama.cpp release: %w", err)
	}
	if err := json.Unmarshal(body, &release); err != nil {
		return LlamaRelease{}, fmt.Errorf("deploy: parse llama.cpp release: %w", err)
	}
	if release.Tag == "" {
		return LlamaRelease{}, errors.New("deploy: llama.cpp release has no tag")
	}
	return release, nil
}

// SelectLlamaAsset chooses the best prebuilt archive for goos/goarch. CPU
// archives are preferred over vendor-specific GPU bundles. Tokens are matched
// on separators so "darwin" is not treated as "win".
func SelectLlamaAsset(goos, goarch string, assets []LlamaAsset) (LlamaAsset, error) {
	type scored struct {
		asset LlamaAsset
		score int
	}
	var candidates []scored
	for _, asset := range assets {
		score, ok := assetScore(goos, goarch, asset.Name)
		if ok {
			candidates = append(candidates, scored{asset: asset, score: score})
		}
	}
	if len(candidates) == 0 {
		return LlamaAsset{}, fmt.Errorf("%w for %s/%s", ErrNoCompatibleAsset, goos, goarch)
	}
	sort.Slice(candidates, func(a, b int) bool {
		if candidates[a].score != candidates[b].score {
			return candidates[a].score > candidates[b].score
		}
		return candidates[a].asset.Name < candidates[b].asset.Name
	})
	return candidates[0].asset, nil
}

func assetScore(goos, goarch, name string) (int, bool) {
	lower := strings.ToLower(name)
	if !(strings.HasSuffix(lower, ".zip") || strings.HasSuffix(lower, ".tar.gz") || strings.HasSuffix(lower, ".tgz")) {
		return 0, false
	}
	tokens := assetTokens(lower)
	if hasToken(tokens, "src") || hasToken(tokens, "source") || hasToken(tokens, "cudart") {
		return 0, false
	}
	osPrefs := map[string][]string{
		"linux":   {"ubuntu", "linux"},
		"darwin":  {"macos", "darwin", "osx"},
		"windows": {"win", "windows"},
	}
	archPrefs := map[string][]string{
		"amd64": {"x64", "amd64", "x86_64"},
		"arm64": {"arm64", "aarch64"},
	}
	osList, ok := osPrefs[goos]
	if !ok {
		return 0, false
	}
	archList, ok := archPrefs[goarch]
	if !ok {
		return 0, false
	}
	osScore, ok := prefScore(tokens, osList, 100, 5)
	if !ok {
		return 0, false
	}
	archScore, ok := prefScore(tokens, archList, 50, 5)
	if !ok {
		return 0, false
	}
	score := osScore + archScore
	for _, gpu := range []string{"cuda", "rocm", "vulkan", "cublas", "sycl", "hip", "kompute"} {
		if hasToken(tokens, gpu) {
			score -= 20
		}
	}
	if hasToken(tokens, "cpu") {
		score += 10
	}
	if strings.HasSuffix(lower, ".zip") {
		score += 3
	}
	return score, true
}

func assetTokens(name string) []string {
	name = strings.TrimSuffix(name, ".tar.gz")
	name = strings.TrimSuffix(name, ".tgz")
	name = strings.TrimSuffix(name, ".zip")
	var tokens []string
	start := -1
	for i := 0; i < len(name); i++ {
		c := name[i]
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' {
			if start < 0 {
				start = i
			}
			continue
		}
		if start >= 0 {
			tokens = append(tokens, name[start:i])
			start = -1
		}
	}
	if start >= 0 {
		tokens = append(tokens, name[start:])
	}
	return tokens
}

func hasToken(tokens []string, want string) bool {
	for _, token := range tokens {
		if token == want {
			return true
		}
	}
	return false
}

func prefScore(tokens, prefs []string, base, step int) (int, bool) {
	for i, pref := range prefs {
		if hasToken(tokens, pref) {
			return base - i*step, true
		}
	}
	return 0, false
}

// InstallLatest resolves the latest release and installs its matching asset.
func (i *LlamaInstaller) InstallLatest(ctx context.Context, dstDir string) (install LlamaInstall, err error) {
	defer func() { err = i.redact(err) }()
	release, err := i.LatestRelease(ctx)
	if err != nil {
		return LlamaInstall{}, err
	}
	return i.Install(ctx, release, dstDir)
}

// Install downloads, verifies, and atomically extracts a release asset into a
// versioned directory under dstDir. A repeated call for the same version and
// asset is a no-op when the install manifest and executable are present.
func (i *LlamaInstaller) Install(ctx context.Context, release LlamaRelease, dstDir string) (install LlamaInstall, err error) {
	defer func() { err = i.redact(err) }()
	if i == nil {
		return LlamaInstall{}, errors.New("deploy: nil llama installer")
	}
	if dstDir == "" || !filepath.IsAbs(dstDir) {
		return LlamaInstall{}, invalid("llama install directory must be an absolute path")
	}
	if err := validateVersionTag(release.Tag); err != nil {
		return LlamaInstall{}, err
	}
	goos, goarch := i.OS, i.Arch
	if goos == "" {
		goos = runtime.GOOS
	}
	if goarch == "" {
		goarch = runtime.GOARCH
	}
	asset, err := SelectLlamaAsset(goos, goarch, release.Assets)
	if err != nil {
		return LlamaInstall{}, err
	}
	if err := i.allowDownloadURL(asset.URL); err != nil {
		return LlamaInstall{}, fmt.Errorf("deploy: asset %s: %w", asset.Name, err)
	}
	if err := os.MkdirAll(dstDir, 0700); err != nil {
		return LlamaInstall{}, fmt.Errorf("deploy: create install directory: %w", err)
	}
	versionDir := filepath.Join(dstDir, "llama-"+release.Tag)
	if existing, ok := readInstall(versionDir, release.Tag, asset.Name); ok {
		return existing, nil
	}

	client, _, _ := i.clientConfig()
	digest := asset.Digest
	if digest == "" {
		if sums, ok := findSumsAsset(release.Assets); ok {
			got, sumsErr := i.digestFromSums(ctx, client, sums, asset.Name, dstDir)
			if sumsErr != nil {
				return LlamaInstall{}, sumsErr
			}
			digest = got
		}
	}
	archivePath, err := i.download(ctx, client, asset, dstDir, i.maxDownload())
	if err != nil {
		return LlamaInstall{}, err
	}
	defer func() { _ = os.Remove(archivePath) }()
	if digest != "" {
		if err := verifySHA256(archivePath, digest); err != nil {
			return LlamaInstall{}, err
		}
	}

	extractDir, err := os.MkdirTemp(dstDir, ".llama-extract-*")
	if err != nil {
		return LlamaInstall{}, fmt.Errorf("deploy: create extraction directory: %w", err)
	}
	cleanupExtract := true
	defer func() {
		if cleanupExtract {
			_ = os.RemoveAll(extractDir)
		}
	}()
	if err := extractArchive(archivePath, extractDir); err != nil {
		return LlamaInstall{}, err
	}
	binary, ok := findLlamaServer(extractDir)
	if !ok {
		return LlamaInstall{}, fmt.Errorf("deploy: asset %s does not contain llama-server", asset.Name)
	}
	if err := os.Chmod(binary, 0755); err != nil {
		return LlamaInstall{}, fmt.Errorf("deploy: make llama-server executable: %w", err)
	}
	rel, err := filepath.Rel(extractDir, binary)
	if err != nil || !safeRelative(rel) {
		return LlamaInstall{}, fmt.Errorf("deploy: resolve llama-server path: %w", err)
	}
	raw, err := json.MarshalIndent(llamaManifest{Version: release.Tag, Asset: asset.Name, Binary: rel}, "", "  ")
	if err != nil {
		return LlamaInstall{}, fmt.Errorf("deploy: encode install manifest: %w", err)
	}
	raw = append(raw, '\n')
	if err := writeAtomic(filepath.Join(extractDir, manifestName), raw, 0600); err != nil {
		return LlamaInstall{}, err
	}
	if err := replaceDirectory(extractDir, versionDir); err != nil {
		return LlamaInstall{}, err
	}
	cleanupExtract = false
	return LlamaInstall{
		Version:   release.Tag,
		Asset:     asset.Name,
		Directory: versionDir,
		Binary:    filepath.Join(versionDir, rel),
	}, nil
}

// LlamaRouterArgs returns the process-wide llama-server arguments for router
// mode. Per-model flags belong in presets.ini. The API key is returned only in
// the argument slice and is never included in an error.
func LlamaRouterArgs(presetPath, apiKey string) ([]string, error) {
	if presetPath == "" || !filepath.IsAbs(presetPath) {
		return nil, invalid("models preset path must be absolute")
	}
	if err := validatePresetValue("models preset path", presetPath); err != nil {
		return nil, err
	}
	if err := validateAPIKey(apiKey); err != nil {
		return nil, err
	}
	return []string{
		"--models-preset", presetPath,
		"--host", LlamaBindHost,
		"--port", LlamaBindPort,
		"--metrics",
		"--api-key", apiKey,
	}, nil
}

func (i *LlamaInstaller) digestFromSums(ctx context.Context, client HTTPDoer, sums LlamaAsset, assetName, dstDir string) (string, error) {
	if err := i.allowDownloadURL(sums.URL); err != nil {
		return "", fmt.Errorf("deploy: checksum list: %w", err)
	}
	path, err := i.download(ctx, client, sums, dstDir, sumsDownloadMax)
	if err != nil {
		return "", err
	}
	defer func() { _ = os.Remove(path) }()
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("deploy: read checksum list: %w", err)
	}
	digest, ok := lookupSums(data, assetName)
	if !ok {
		return "", fmt.Errorf("deploy: checksum list has no entry for %s", assetName)
	}
	return digest, nil
}

func findSumsAsset(assets []LlamaAsset) (LlamaAsset, bool) {
	for _, asset := range assets {
		switch strings.ToLower(asset.Name) {
		case "sha256sums", "sha256sums.txt", "sha256sum.txt", "sha256sum":
			return asset, true
		}
	}
	return LlamaAsset{}, false
}

func lookupSums(content []byte, assetName string) (string, bool) {
	for _, line := range strings.Split(string(content), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		name := strings.TrimPrefix(fields[len(fields)-1], "*")
		if name == assetName || filepath.Base(name) == assetName {
			return "sha256:" + strings.ToLower(fields[0]), true
		}
	}
	return "", false
}

func (i *LlamaInstaller) download(ctx context.Context, client HTTPDoer, asset LlamaAsset, dstDir string, max int64) (string, error) {
	if max <= 0 {
		max = defaultMaxDownload
	}
	if err := i.allowDownloadURL(asset.URL); err != nil {
		return "", err
	}
	if asset.Size > max {
		return "", fmt.Errorf("deploy: asset %s is larger than the configured limit", asset.Name)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, asset.URL, nil)
	if err != nil {
		return "", fmt.Errorf("deploy: build asset request: %w", err)
	}
	req.Header.Set("User-Agent", "pnp-deploy/1")
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("deploy: download %s: %w", asset.Name, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("deploy: download %s: unexpected status %s", asset.Name, resp.Status)
	}
	if resp.ContentLength > max {
		return "", fmt.Errorf("deploy: asset %s is larger than the configured limit", asset.Name)
	}
	f, err := os.CreateTemp(dstDir, ".llama-download-*")
	if err != nil {
		return "", fmt.Errorf("deploy: create download file: %w", err)
	}
	name := f.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(name)
		}
	}()
	if err := f.Chmod(0600); err != nil {
		_ = f.Close()
		return "", fmt.Errorf("deploy: secure download file: %w", err)
	}
	written, err := io.Copy(f, io.LimitReader(resp.Body, max+1))
	if err == nil && written > max {
		err = fmt.Errorf("deploy: asset %s exceeds the configured size limit", asset.Name)
	}
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return "", fmt.Errorf("deploy: save %s: %w", asset.Name, err)
	}
	ok = true
	return name, nil
}

func (i *LlamaInstaller) maxDownload() int64 {
	if i == nil || i.MaxDownloadBytes <= 0 {
		return defaultMaxDownload
	}
	return i.MaxDownloadBytes
}

func (i *LlamaInstaller) clientConfig() (HTTPDoer, string, string) {
	var client HTTPDoer
	base := defaultAPIBase
	repo := defaultReleaseRepo
	if i != nil {
		client = i.Client
		if i.APIBase != "" {
			base = i.APIBase
		}
		if i.Repository != "" {
			repo = i.Repository
		}
	}
	if client == nil {
		client = i.defaultClient()
	}
	return client, base, repo
}

func (i *LlamaInstaller) allowDownloadURL(raw string) error {
	if strings.TrimSpace(raw) == "" {
		return invalid("download URL is empty")
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return invalid("download URL is invalid")
	}
	if u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return invalid("download URL must not include user info, a query, or a fragment")
	}
	host := strings.ToLower(u.Hostname())
	if i.hostAllowed(host) {
		return nil
	}
	return fmt.Errorf("%w: %s", ErrAssetHost, host)
}

func (i *LlamaInstaller) hostAllowed(host string) bool {
	switch host {
	case "github.com", "api.github.com", "objects.githubusercontent.com",
		"release-assets.githubusercontent.com", "githubusercontent.com":
		return true
	}
	if i == nil {
		return false
	}
	base := i.APIBase
	if base == "" {
		base = defaultAPIBase
	}
	if u, err := url.Parse(base); err == nil && strings.EqualFold(u.Hostname(), host) {
		return true
	}
	for _, extra := range i.AllowedHosts {
		if strings.EqualFold(strings.TrimSpace(extra), host) {
			return true
		}
	}
	return false
}

func (i *LlamaInstaller) redact(err error) error {
	if err == nil || i == nil || len(i.Token) < 8 || !strings.Contains(err.Error(), i.Token) {
		return err
	}
	return errors.New(strings.ReplaceAll(err.Error(), i.Token, "[redacted]"))
}

func validateVersionTag(tag string) error {
	if tag == "" || len(tag) > 128 || tag == "." || tag == ".." {
		return invalid("llama-server version tag is invalid")
	}
	for _, r := range tag {
		if !isASCIIAlnum(r) && r != '.' && r != '_' && r != '-' {
			return invalid("llama-server version tag is invalid")
		}
	}
	return nil
}

func verifySHA256(path, digest string) error {
	algorithm, expected, ok := strings.Cut(digest, ":")
	if !ok {
		expected = digest
		algorithm = "sha256"
	}
	if !strings.EqualFold(algorithm, "sha256") {
		return fmt.Errorf("deploy: unsupported archive digest algorithm %q", algorithm)
	}
	expected = strings.TrimSpace(expected)
	if len(expected) != sha256.Size*2 {
		return fmt.Errorf("deploy: malformed archive digest")
	}
	if _, err := hex.DecodeString(expected); err != nil {
		return fmt.Errorf("deploy: malformed archive digest")
	}
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("deploy: open archive for verification: %w", err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return fmt.Errorf("deploy: hash archive: %w", err)
	}
	got := hex.EncodeToString(h.Sum(nil))
	if !strings.EqualFold(got, expected) {
		return fmt.Errorf("%w: expected %s, got %s", ErrChecksumMismatch, expected, got)
	}
	return nil
}

func readInstall(versionDir, tag, asset string) (LlamaInstall, bool) {
	data, err := os.ReadFile(filepath.Join(versionDir, manifestName))
	if err != nil {
		return LlamaInstall{}, false
	}
	var manifest llamaManifest
	if json.Unmarshal(data, &manifest) != nil {
		return LlamaInstall{}, false
	}
	if manifest.Version != tag || manifest.Asset != asset || !safeRelative(manifest.Binary) {
		return LlamaInstall{}, false
	}
	binary := filepath.Join(versionDir, manifest.Binary)
	info, err := os.Stat(binary)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 {
		return LlamaInstall{}, false
	}
	rel, err := filepath.Rel(versionDir, binary)
	if err != nil || !safeRelative(rel) {
		return LlamaInstall{}, false
	}
	return LlamaInstall{Version: tag, Asset: asset, Directory: versionDir, Binary: binary}, true
}

func safeRelative(rel string) bool {
	if rel == "" || rel == "." || filepath.IsAbs(rel) {
		return false
	}
	clean := filepath.Clean(rel)
	return clean != ".." && !strings.HasPrefix(clean, ".."+string(os.PathSeparator))
}

func findLlamaServer(root string) (string, bool) {
	var best string
	_ = filepath.WalkDir(root, func(path string, entry os.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return nil
		}
		if entry.Type()&os.ModeSymlink != 0 {
			return nil
		}
		name := entry.Name()
		if name != "llama-server" && name != "llama-server.exe" {
			return nil
		}
		info, err := entry.Info()
		if err != nil || !info.Mode().IsRegular() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil || !safeRelative(rel) {
			return nil
		}
		if best == "" || len(rel) < len(best) || (len(rel) == len(best) && rel < best) {
			best = rel
		}
		return nil
	})
	if best == "" {
		return "", false
	}
	return filepath.Join(root, best), true
}

// replaceDirectory swaps src into dst. The previous tree is removed only after
// the new directory is in place.
func replaceDirectory(src, dst string) error {
	var backup string
	if _, err := os.Stat(dst); err == nil {
		backup, err = os.MkdirTemp(filepath.Dir(dst), ".llama-old-*")
		if err != nil {
			return fmt.Errorf("deploy: reserve backup directory: %w", err)
		}
		if err := os.Remove(backup); err != nil {
			return fmt.Errorf("deploy: prepare backup directory: %w", err)
		}
		if err := os.Rename(dst, backup); err != nil {
			return fmt.Errorf("deploy: move previous install aside: %w", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("deploy: inspect install directory: %w", err)
	}
	if err := os.Rename(src, dst); err != nil {
		if backup != "" {
			_ = os.Rename(backup, dst)
		}
		return fmt.Errorf("deploy: install llama-server: %w", err)
	}
	syncDir(filepath.Dir(dst))
	if backup != "" {
		_ = os.RemoveAll(backup)
	}
	return nil
}
