package download

import (
	"fmt"
	"net/url"
	"strings"
)

// HuggingFaceResolveURL builds an https resolve URL for one repo file.
// The token is never embedded; callers pass it through Options.Token or HF_TOKEN.
// revision defaults to main. repo must be namespace/name.
func HuggingFaceResolveURL(repo, revision, filePath string) (string, error) {
	if err := validateHFRepo(repo); err != nil {
		return "", err
	}
	if strings.TrimSpace(revision) == "" {
		revision = "main"
	}
	if err := validateHFRelPath(revision); err != nil {
		return "", fmt.Errorf("download: revision: %w", err)
	}
	if err := validateHFRelPath(filePath); err != nil {
		return "", fmt.Errorf("download: file: %w", err)
	}
	return "https://huggingface.co/" + escapeHF(repo) + "/resolve/" + escapeHF(revision) + "/" + escapeHF(filePath), nil
}

func validateHFRepo(repo string) error {
	if strings.TrimSpace(repo) == "" {
		return fmt.Errorf("download: repository id must not be empty")
	}
	if strings.Contains(repo, "://") || strings.ContainsAny(repo, "\\?#\x00\r\n \t") {
		return fmt.Errorf("download: invalid repository id %q", repo)
	}
	parts := strings.Split(repo, "/")
	if len(parts) != 2 {
		return fmt.Errorf("download: repository id %q must be namespace/name", repo)
	}
	for _, part := range parts {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("download: invalid repository id %q", repo)
		}
	}
	return nil
}

func validateHFRelPath(p string) error {
	if strings.TrimSpace(p) == "" {
		return fmt.Errorf("path must not be empty")
	}
	if strings.HasPrefix(p, "/") || strings.HasPrefix(p, `\`) {
		return fmt.Errorf("path %q must be relative", p)
	}
	if strings.ContainsAny(p, "\\?#\x00\r\n\t") {
		return fmt.Errorf("path %q contains an invalid character", p)
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("path %q contains an invalid segment", p)
		}
	}
	return nil
}

func escapeHF(p string) string {
	parts := strings.Split(p, "/")
	for i, part := range parts {
		parts[i] = url.PathEscape(part)
	}
	return strings.Join(parts, "/")
}
