package deploy

import (
	"fmt"
	"strings"
)

// EmbeddingMode describes how an embedding endpoint is published by the
// llama-server router.
type EmbeddingMode string

const (
	// EmbeddingNone runs only the chat/code model.
	EmbeddingNone EmbeddingMode = "none"
	// EmbeddingDedicated runs a separate co-resident embedding GGUF.
	EmbeddingDedicated EmbeddingMode = "dedicated"
	// EmbeddingSameModel exposes embeddings from the primary model.
	EmbeddingSameModel EmbeddingMode = "same-model"
)

// Preset is one router-mode model section. Options are llama.cpp long option
// names without leading dashes, for example "ctx-size" and "n-gpu-layers".
// Model paths and draft paths have dedicated fields so they cannot be
// accidentally overridden by option maps.
type Preset struct {
	ID         string
	Model      string
	MMPROJ     string
	DraftModel string
	Options    map[string]string
}

// NewPreset returns an empty preset with an initialized option map.
func NewPreset(id, model string) Preset {
	return Preset{ID: id, Model: model, Options: map[string]string{}}
}

// PresetSet is a complete presets.ini document.
type PresetSet struct {
	Mode     EmbeddingMode
	Sections []Preset
}

// ChatPresets creates a chat-only router configuration.
func ChatPresets(primary Preset) (PresetSet, error) {
	set := PresetSet{Mode: EmbeddingNone, Sections: []Preset{clonePreset(primary)}}
	if err := set.Validate(); err != nil {
		return PresetSet{}, err
	}
	return set, nil
}

// CoResidentPresets creates a chat section plus a dedicated embedding section.
// The embedder defaults to mean pooling when the caller did not select one.
// Callers that know the model (Qwen3-Embedding uses last-token pooling) should
// set pooling explicitly. The caller's preset maps are not modified.
func CoResidentPresets(primary, embedder Preset) (PresetSet, error) {
	primary = clonePreset(primary)
	embedder = clonePreset(embedder)
	if embedder.Options == nil {
		embedder.Options = map[string]string{}
	}
	setOption(embedder.Options, "embeddings", "true")
	if optionValue(embedder.Options, "pooling") == "" {
		setOption(embedder.Options, "pooling", "mean")
	}
	set := PresetSet{Mode: EmbeddingDedicated, Sections: []Preset{primary, embedder}}
	if err := set.Validate(); err != nil {
		return PresetSet{}, err
	}
	return set, nil
}

// SameModelEmbeddingPresets exposes /v1/embeddings from the primary model
// instead of loading a second GGUF. This is the lower-memory mode selected by
// the solver when a dedicated embedder does not fit.
func SameModelEmbeddingPresets(primary Preset, pooling string) (PresetSet, error) {
	primary = clonePreset(primary)
	if primary.Options == nil {
		primary.Options = map[string]string{}
	}
	if pooling == "" {
		pooling = "mean"
	}
	setOption(primary.Options, "embeddings", "true")
	setOption(primary.Options, "pooling", pooling)
	set := PresetSet{Mode: EmbeddingSameModel, Sections: []Preset{primary}}
	if err := set.Validate(); err != nil {
		return PresetSet{}, err
	}
	return set, nil
}

// Validate checks identifiers, paths, mode, and option names before rendering.
// Chat, draft, and same-model paths must meet the IQ4_XS floor. A dedicated
// embedder is exempt because the catalog allows embedding models below it.
func (s PresetSet) Validate() error {
	switch s.Mode {
	case EmbeddingNone:
		if len(s.Sections) != 1 {
			return invalid("chat-only presets need exactly one section")
		}
	case EmbeddingDedicated:
		if len(s.Sections) != 2 {
			return invalid("co-resident presets need a chat section and an embedder section")
		}
	case EmbeddingSameModel:
		if len(s.Sections) != 1 {
			return invalid("same-model embedding presets need exactly one section")
		}
	default:
		return invalid("embedding mode %q is unsupported", s.Mode)
	}
	seen := make(map[string]bool, len(s.Sections))
	for i, section := range s.Sections {
		if err := ValidateName(section.ID); err != nil {
			return fmt.Errorf("presets: section %d: %w", i+1, err)
		}
		if seen[section.ID] {
			return invalid("duplicate preset section %q", section.ID)
		}
		seen[section.ID] = true
		if strings.TrimSpace(section.Model) == "" {
			return invalid("preset %q has an empty model path", section.ID)
		}
		if err := validatePresetValue("preset model", section.Model); err != nil {
			return err
		}
		if section.MMPROJ != "" {
			if err := validatePresetValue("preset mmproj", section.MMPROJ); err != nil {
				return err
			}
		}
		if section.DraftModel != "" {
			if err := validatePresetValue("preset model-draft", section.DraftModel); err != nil {
				return err
			}
			if err := CheckQuantFloor(section.DraftModel); err != nil {
				return fmt.Errorf("preset %q draft: %w", section.ID, err)
			}
		}
		exemptEmbedder := s.Mode == EmbeddingDedicated && i == 1
		if !exemptEmbedder {
			if err := CheckQuantFloor(section.Model); err != nil {
				return fmt.Errorf("preset %q model: %w", section.ID, err)
			}
		}
		if _, err := cleanOptions(section.Options); err != nil {
			return fmt.Errorf("preset %q: %w", section.ID, err)
		}
		embeddings := optionTruthy(section.Options, "embeddings")
		switch s.Mode {
		case EmbeddingNone:
			if embeddings {
				return invalid("chat-only preset %q must not enable embeddings", section.ID)
			}
		case EmbeddingDedicated:
			if i == 0 && embeddings {
				return invalid("primary preset %q must not enable embeddings when a dedicated embedder is configured", section.ID)
			}
			if i == 1 && !embeddings {
				return invalid("embedder preset %q must enable embeddings", section.ID)
			}
		case EmbeddingSameModel:
			if !embeddings {
				return invalid("same-model preset %q must enable embeddings", section.ID)
			}
		}
		if embeddings && optionValue(section.Options, "pooling") == "" {
			return invalid("preset %q enables embeddings without pooling", section.ID)
		}
	}
	return nil
}

// Render returns deterministic presets.ini content.
func (s PresetSet) Render() ([]byte, error) {
	if err := s.Validate(); err != nil {
		return nil, err
	}
	var b strings.Builder
	b.WriteString("# Generated by pnp deploy. Router-mode llama-server presets.\n")
	for i, section := range s.Sections {
		if i > 0 {
			b.WriteString("\n")
		}
		options, err := cleanOptions(section.Options)
		if err != nil {
			return nil, fmt.Errorf("preset %q: %w", section.ID, err)
		}
		fmt.Fprintf(&b, "[%s]\n", section.ID)
		fmt.Fprintf(&b, "model = %s\n", section.Model)
		if section.MMPROJ != "" {
			fmt.Fprintf(&b, "mmproj = %s\n", section.MMPROJ)
		}
		if section.DraftModel != "" {
			fmt.Fprintf(&b, "model-draft = %s\n", section.DraftModel)
		}
		for _, key := range sortedKeys(options) {
			fmt.Fprintf(&b, "%s = %s\n", key, options[key])
		}
	}
	return []byte(b.String()), nil
}

// Write atomically saves the presets file with private permissions because it
// may contain model paths from a private catalog.
func (s PresetSet) Write(path string) error {
	data, err := s.Render()
	if err != nil {
		return err
	}
	if err := writeAtomic(path, data, 0600); err != nil {
		return fmt.Errorf("deploy: write presets: %w", err)
	}
	return nil
}

func clonePreset(p Preset) Preset {
	if p.Options == nil {
		return p
	}
	options := make(map[string]string, len(p.Options))
	for k, v := range p.Options {
		options[k] = v
	}
	p.Options = options
	return p
}

func setOption(options map[string]string, key, value string) {
	for existing := range options {
		if normalizeOptionKey(existing) == key {
			delete(options, existing)
		}
	}
	options[key] = value
}

func optionValue(options map[string]string, want string) string {
	for key, value := range options {
		if normalizeOptionKey(key) == want {
			return strings.TrimSpace(value)
		}
	}
	return ""
}

func optionTruthy(options map[string]string, want string) bool {
	switch strings.ToLower(optionValue(options, want)) {
	case "1", "true", "on", "yes":
		return true
	default:
		return false
	}
}

var forbiddenOptions = map[string]bool{
	"no-mmap":      true,
	"mlock":        true,
	"defrag-thold": true,
}

var reservedOptions = map[string]bool{
	"model":       true,
	"mmproj":      true,
	"model-draft": true,
}

func normalizeOptionKey(raw string) string {
	key := strings.ToLower(strings.TrimSpace(raw))
	key = strings.TrimLeft(key, "-")
	return strings.ReplaceAll(key, "_", "-")
}

// optionAliases maps llama.cpp short flags onto the long preset keys.
var optionAliases = map[string]string{
	"ngl": "n-gpu-layers",
	"c":   "ctx-size",
	"t":   "threads",
	"b":   "batch-size",
	"ub":  "ubatch-size",
	"np":  "parallel",
}

func canonicalOption(raw string) string {
	key := normalizeOptionKey(raw)
	if alias, ok := optionAliases[key]; ok {
		return alias
	}
	return key
}

func cleanOptions(options map[string]string) (map[string]string, error) {
	clean := make(map[string]string, len(options))
	for rawKey, rawValue := range options {
		key := canonicalOption(rawKey)
		if key == "" {
			return nil, invalid("empty option name")
		}
		if strings.ContainsAny(key, " \t\r\n=") {
			return nil, invalid("option %q contains whitespace or '='", rawKey)
		}
		for _, r := range key {
			if !isASCIIAlnum(r) && r != '-' {
				return nil, invalid("option %q contains an invalid character", rawKey)
			}
		}
		if forbiddenOptions[key] {
			return nil, invalid("option %q was removed from modern llama.cpp", key)
		}
		if reservedOptions[key] {
			return nil, invalid("option %q must use its dedicated Preset field", key)
		}
		value := strings.TrimSpace(rawValue)
		if value == "" {
			return nil, invalid("option %q has an empty value", key)
		}
		if err := validatePresetValue("option "+key, value); err != nil {
			return nil, err
		}
		if previous, ok := clean[key]; ok && previous != value {
			return nil, invalid("option %q was supplied more than once", key)
		}
		clean[key] = value
	}
	return clean, nil
}

// ParsePresetOptions converts modern llama-server CLI flags into preset option
// keys. It accepts "--key=value", "--key value", and boolean "--flag" forms.
// "on" and "off" are preserved. Callers that already have option keys can set
// Preset.Options directly.
func ParsePresetOptions(flags []string) (map[string]string, error) {
	options := make(map[string]string, len(flags))
	for i := 0; i < len(flags); i++ {
		flag := flags[i]
		if flag == "--" || !strings.HasPrefix(flag, "-") {
			return nil, invalid("expected a flag, got %q", flag)
		}
		body := strings.TrimLeft(flag, "-")
		if body == "" {
			return nil, invalid("empty flag")
		}
		key, value, hasValue := strings.Cut(body, "=")
		if !hasValue {
			if i+1 < len(flags) && isFlagValue(flags[i+1]) {
				i++
				value = flags[i]
			} else {
				value = "true"
			}
		}
		switch strings.ToLower(value) {
		case "on", "off", "true", "false":
			value = strings.ToLower(value)
		}
		if previous, ok := options[key]; ok && previous != value {
			return nil, invalid("option %q was supplied more than once", normalizeOptionKey(key))
		}
		options[key] = value
	}
	return cleanOptions(options)
}

func isFlagValue(value string) bool {
	if value == "" {
		return false
	}
	if !strings.HasPrefix(value, "-") {
		return true
	}
	return isSignedNumber(value)
}

func isSignedNumber(value string) bool {
	i := 0
	if value[0] == '+' || value[0] == '-' {
		if len(value) == 1 {
			return false
		}
		i++
	}
	digits := false
	dot := false
	for ; i < len(value); i++ {
		switch {
		case value[i] >= '0' && value[i] <= '9':
			digits = true
		case value[i] == '.' && !dot:
			dot = true
		default:
			return false
		}
	}
	return digits
}
