package tune

import (
	"fmt"
	"strconv"
	"strings"
)

type flagSpec struct {
	key     string
	flag    string
	boolean bool
}

// flagOrder is the stable llama-server spelling for managed tuning keys.
var flagOrder = []flagSpec{
	{key: "fa", flag: "-fa"},
	{key: "n-gpu-layers", flag: "-ngl"},
	{key: "kv-unified", flag: "--kv-unified", boolean: true},
	{key: "cache-type-k", flag: "--cache-type-k"},
	{key: "cache-type-v", flag: "--cache-type-v"},
	{key: "cache-ram", flag: "--cache-ram"},
	{key: "cache-idle-slots", flag: "--cache-idle-slots"},
	{key: "ncmoe", flag: "-ncmoe"},
	{key: "spec-type", flag: "--spec-type"},
	{key: "spec-draft-n-max", flag: "--spec-draft-n-max"},
	{key: "moe-cache-mib", flag: "--moe-cache-mib"},
	{key: "moe-cache-cpu-share", flag: "--moe-cache-cpu-share"},
	{key: "tensor-split", flag: "--tensor-split"},
	{key: "metrics", flag: "--metrics", boolean: true},
	{key: "embeddings", flag: "--embeddings", boolean: true},
	{key: "pooling", flag: "--pooling"},
}

func (c Candidate) flags(server ServerOptions) ([]string, error) {
	opts, err := c.tuningOptions(server)
	if err != nil {
		return nil, err
	}
	var flags []string
	for _, spec := range flagOrder {
		value, ok := opts[spec.key]
		if !ok {
			continue
		}
		if spec.boolean {
			if value == "true" || value == "on" {
				flags = append(flags, spec.flag)
			}
			continue
		}
		flags = append(flags, spec.flag, value)
	}
	joined := " " + strings.Join(flags, " ") + " "
	for _, banned := range []string{"--no-mmap", "--mlock", "--defrag-thold", "--api-key"} {
		if strings.Contains(joined, banned) {
			return nil, fmt.Errorf("tune: generated flags contain %s", banned)
		}
	}
	return flags, nil
}

func (c Candidate) tuningOptions(server ServerOptions) (map[string]string, error) {
	opts := map[string]string{
		"fa":           "on",
		"kv-unified":   "true",
		"cache-type-k": "q8_0",
		"cache-type-v": "q8_0",
	}
	if server.GPULayersSet {
		opts["n-gpu-layers"] = strconv.Itoa(server.GPULayers)
	}
	if server.CacheRAMMiB > 0 {
		opts["cache-ram"] = strconv.Itoa(server.CacheRAMMiB)
	}
	if server.CacheIdleSlots > 0 {
		opts["cache-idle-slots"] = strconv.Itoa(server.CacheIdleSlots)
	}
	if server.CPUMoELayers > 0 {
		opts["ncmoe"] = strconv.Itoa(server.CPUMoELayers)
	}
	if server.TensorSplit != "" {
		opts["tensor-split"] = server.TensorSplit
	}
	if !server.NoMetrics {
		opts["metrics"] = "true"
	}
	if c.MoECacheMiB > 0 {
		opts["moe-cache-mib"] = strconv.Itoa(c.MoECacheMiB)
		if c.MoECPUShare > 0 {
			opts["moe-cache-cpu-share"] = strconv.FormatFloat(c.MoECPUShare, 'f', 2, 64)
		}
	}
	if c.MTPEnabled && c.MTPDraftMax > 0 {
		opts["spec-type"] = "draft-mtp"
		opts["spec-draft-n-max"] = strconv.Itoa(c.MTPDraftMax)
	}
	if server.EmbeddingMode == EmbeddingSame {
		opts["embeddings"] = "true"
		opts["pooling"] = server.EmbedderPooling
	}
	return opts, nil
}
