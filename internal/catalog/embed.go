package catalog

import (
	"bytes"
	_ "embed"
	"fmt"
)

// The canonical catalog lives at catalog/catalog.json in the repository root.
// Go embeds cannot reach parent directories, so this reviewed copy is the
// deterministic offline fallback used when neither the network nor the disk
// cache is available.
//
//go:embed data/catalog.json
var embeddedCatalog []byte

// EmbeddedJSON returns a copy of the embedded fallback catalog bytes.
func EmbeddedJSON() []byte { return bytes.Clone(embeddedCatalog) }

// EmbeddedCatalog parses and validates the embedded fallback catalog.
func EmbeddedCatalog() (Catalog, error) {
	c, err := Parse(embeddedCatalog)
	if err != nil {
		return Catalog{}, fmt.Errorf("catalog: embedded fallback: %w", err)
	}
	return c, nil
}
