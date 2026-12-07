package catalog

import (
	"encoding/json"
	"testing"
)

func TestEmbeddedCatalog(t *testing.T) {
	c, err := EmbeddedCatalog()
	if err != nil {
		t.Fatal(err)
	}
	if c.SchemaVersion != SchemaVersion {
		t.Fatalf("schema = %d", c.SchemaVersion)
	}
	if len(c.Models) < 2 {
		t.Fatalf("embedded catalog has only %d models", len(c.Models))
	}
	if _, ok := c.PrimaryEmbedding(); !ok {
		t.Fatal("embedded catalog must contain an embedding model")
	}
}

func TestEmbeddedJSONIsACopy(t *testing.T) {
	first := EmbeddedJSON()
	if len(first) == 0 {
		t.Fatal("embedded JSON is empty")
	}
	first[0] = 'X'
	second := EmbeddedJSON()
	if second[0] == 'X' {
		t.Fatal("EmbeddedJSON must return a copy")
	}
	var raw struct {
		SchemaVersion int `json:"schema_version"`
	}
	if err := json.Unmarshal(second, &raw); err != nil {
		t.Fatalf("embedded JSON is not valid JSON: %v", err)
	}
	if raw.SchemaVersion != SchemaVersion {
		t.Fatalf("embedded schema_version = %d", raw.SchemaVersion)
	}
}
