package tune

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

type iniSection struct {
	name    string
	model   string
	draft   string
	mmproj  string
	options map[string]string
}

// managedKeys are rewritten from the winning candidate. Other keys are kept.
var managedKeys = map[string]bool{
	"fa":                  true,
	"kv-unified":          true,
	"cache-type-k":        true,
	"cache-type-v":        true,
	"cache-ram":           true,
	"cache-idle-slots":    true,
	"ncmoe":               true,
	"spec-type":           true,
	"spec-draft-n-max":    true,
	"moe-cache-mib":       true,
	"moe-cache-cpu-share": true,
	"tensor-split":        true,
	"metrics":             true,
	"n-gpu-layers":        true,
	"embeddings":          true,
	"pooling":             true,
}

func applyPreset(cfg Config, winner Candidate) error {
	data, err := os.ReadFile(cfg.PresetPath)
	if err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("tune: read presets: %w", err)
	}
	if len(data) > 1<<20 {
		return fmt.Errorf("tune: presets file is too large")
	}
	doc, err := parseINI(string(data))
	if err != nil {
		return err
	}
	tuning, err := winner.tuningOptions(cfg.Server)
	if err != nil {
		return err
	}
	primary := upsertSection(&doc, cfg.PresetSection)
	if err := fillSection(primary, cfg.Model.Path, draftFor(cfg, winner), tuning, cfg.Server.BaseOptions); err != nil {
		return err
	}
	if cfg.Server.EmbeddingMode == EmbeddingDedicated {
		embed := upsertSection(&doc, cfg.Server.EmbedderSection)
		embedOpts := map[string]string{"embeddings": "true", "pooling": cfg.Server.EmbedderPooling}
		if err := fillSection(embed, cfg.Server.EmbedderModel, "", embedOpts, nil); err != nil {
			return err
		}
	}
	rendered, err := renderINI(doc)
	if err != nil {
		return err
	}
	if err := writeAtomic(cfg.PresetPath, []byte(rendered), 0600); err != nil {
		return err
	}
	return nil
}

func draftFor(cfg Config, winner Candidate) string {
	if winner.MTPEnabled {
		return cfg.Server.DraftModel
	}
	return ""
}

func fillSection(sec *iniSection, model, draft string, managed, base map[string]string) error {
	if err := validateINIValue("model path", model); err != nil {
		return err
	}
	sec.model = strings.TrimSpace(model)
	sec.draft = ""
	if draft != "" {
		if err := validateINIValue("draft model", draft); err != nil {
			return err
		}
		sec.draft = strings.TrimSpace(draft)
	}
	if sec.options == nil {
		sec.options = map[string]string{}
	}
	for key := range managedKeys {
		delete(sec.options, key)
	}
	for rawKey, rawValue := range base {
		key, err := canonKey(rawKey)
		if err != nil {
			return err
		}
		if managedKeys[key] {
			continue
		}
		if err := validateINIValue(key, rawValue); err != nil {
			return err
		}
		sec.options[key] = strings.TrimSpace(rawValue)
	}
	for key, value := range managed {
		if err := validateINIValue(key, value); err != nil {
			return err
		}
		sec.options[key] = value
	}
	return nil
}

func upsertSection(doc *[]iniSection, name string) *iniSection {
	for i := range *doc {
		if (*doc)[i].name == name {
			return &(*doc)[i]
		}
	}
	*doc = append(*doc, iniSection{name: name, options: map[string]string{}})
	return &(*doc)[len(*doc)-1]
}

func parseINI(raw string) ([]iniSection, error) {
	var doc []iniSection
	var cur *iniSection
	for lineNo, line := range strings.Split(raw, "\n") {
		trim := strings.TrimSpace(line)
		if trim == "" || strings.HasPrefix(trim, "#") || strings.HasPrefix(trim, ";") {
			continue
		}
		if strings.HasPrefix(trim, "[") {
			if !strings.HasSuffix(trim, "]") || len(trim) < 3 {
				return nil, fmt.Errorf("tune: invalid preset section on line %d", lineNo+1)
			}
			name := strings.TrimSpace(trim[1 : len(trim)-1])
			if err := validateName(name); err != nil {
				return nil, err
			}
			for _, sec := range doc {
				if sec.name == name {
					return nil, fmt.Errorf("tune: duplicate preset section %q", name)
				}
			}
			doc = append(doc, iniSection{name: name, options: map[string]string{}})
			cur = &doc[len(doc)-1]
			continue
		}
		if cur == nil {
			return nil, fmt.Errorf("tune: preset option before a section on line %d", lineNo+1)
		}
		keyRaw, value, ok := strings.Cut(trim, "=")
		if !ok {
			return nil, fmt.Errorf("tune: invalid preset line %d", lineNo+1)
		}
		key, err := canonKey(keyRaw)
		if err != nil {
			return nil, err
		}
		value = strings.TrimSpace(value)
		if err := validateINIValue(key, value); err != nil {
			return nil, err
		}
		switch key {
		case "model":
			cur.model = value
		case "model-draft":
			cur.draft = value
		case "mmproj":
			cur.mmproj = value
		default:
			if _, exists := cur.options[key]; exists {
				return nil, fmt.Errorf("tune: duplicate option %q", key)
			}
			cur.options[key] = value
		}
	}
	for _, sec := range doc {
		if strings.TrimSpace(sec.model) == "" {
			return nil, fmt.Errorf("tune: preset section %q has an empty model path", sec.name)
		}
	}
	return doc, nil
}

func renderINI(doc []iniSection) (string, error) {
	var b strings.Builder
	b.WriteString("# Generated by pnp tune. Router-mode llama-server presets.\n")
	for i, sec := range doc {
		if strings.TrimSpace(sec.model) == "" {
			return "", fmt.Errorf("tune: preset section %q has an empty model path", sec.name)
		}
		if i > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "[%s]\n", sec.name)
		fmt.Fprintf(&b, "model = %s\n", sec.model)
		if sec.mmproj != "" {
			fmt.Fprintf(&b, "mmproj = %s\n", sec.mmproj)
		}
		if sec.draft != "" {
			fmt.Fprintf(&b, "model-draft = %s\n", sec.draft)
		}
		keys := make([]string, 0, len(sec.options))
		for key := range sec.options {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			fmt.Fprintf(&b, "%s = %s\n", key, sec.options[key])
		}
	}
	return b.String(), nil
}

// ApplyCandidate writes one validated candidate to the configured preset.
// Callers can restart the router and measure it before choosing a winner.
func ApplyCandidate(cfg Config, candidate Candidate) error {
	norm, err := cfg.normalize()
	if err != nil {
		return err
	}
	if err := validateServer(norm); err != nil {
		return err
	}
	candidates, err := buildCandidates(norm)
	if err != nil {
		return err
	}
	for _, c := range candidates {
		if c.MoECacheMiB == candidate.MoECacheMiB && c.MoECPUShare == candidate.MoECPUShare && c.MTPDraftMax == candidate.MTPDraftMax && c.MTPEnabled == candidate.MTPEnabled {
			data, err := os.ReadFile(norm.PresetPath)
			if err != nil {
				return fmt.Errorf("tune: read presets: %w", err)
			}
			if len(data) > 1<<20 {
				return fmt.Errorf("tune: presets file is too large")
			}
			doc, err := parseINI(string(data))
			if err != nil {
				return err
			}
			var section *iniSection
			for i := range doc {
				if doc[i].name == norm.PresetSection {
					section = &doc[i]
					break
				}
			}
			if section == nil || section.model != norm.Model.Path {
				return fmt.Errorf("tune: preset section does not match model path")
			}
			options, err := c.tuningOptions(norm.Server)
			if err != nil {
				return err
			}
			for _, key := range []string{"moe-cache-mib", "moe-cache-cpu-share", "spec-type", "spec-draft-n-max"} {
				delete(section.options, key)
				if value, ok := options[key]; ok {
					section.options[key] = value
				}
			}
			rendered, err := renderINI(doc)
			if err != nil {
				return err
			}
			return writeAtomic(norm.PresetPath, []byte(rendered), 0600)
		}
	}
	return fmt.Errorf("tune: candidate is outside the validated grid")
}
