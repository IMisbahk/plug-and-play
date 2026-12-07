package download

import "testing"

func TestHuggingFaceResolveURL(t *testing.T) {
	got, err := HuggingFaceResolveURL("owner/repo", "", "dir/model-Q8_0.gguf")
	if err != nil {
		t.Fatal(err)
	}
	want := "https://huggingface.co/owner/repo/resolve/main/dir/model-Q8_0.gguf"
	if got != want {
		t.Fatalf("url = %s", got)
	}
	got, err = HuggingFaceResolveURL("owner/repo", "v1.2", "my model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if got != "https://huggingface.co/owner/repo/resolve/v1.2/my%20model.gguf" {
		t.Fatalf("escaped url = %s", got)
	}
	for _, repo := range []string{"", "owner", "owner/name/extra", "http://evil/repo", "../x", "owner/.."} {
		if _, err := HuggingFaceResolveURL(repo, "main", "model-Q8_0.gguf"); err == nil {
			t.Fatalf("repo %q was accepted", repo)
		}
	}
	for _, filePath := range []string{"", "/abs.gguf", "../secret.gguf", "a/../../b.gguf", "bad?.gguf"} {
		if _, err := HuggingFaceResolveURL("owner/repo", "main", filePath); err == nil {
			t.Fatalf("path %q was accepted", filePath)
		}
	}
	if _, err := HuggingFaceResolveURL("owner/repo", "../main", "model-Q8_0.gguf"); err == nil {
		t.Fatal("bad revision was accepted")
	}
}
