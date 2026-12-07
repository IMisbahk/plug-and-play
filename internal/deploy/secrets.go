package deploy

import "strings"

// scrubSecrets replaces long secret values with a fixed marker. Values shorter
// than 8 characters are left alone so ordinary flags such as "on" survive.
func scrubSecrets(text string, secrets []string) string {
	for _, secret := range secrets {
		if len(secret) < 8 {
			continue
		}
		text = strings.ReplaceAll(text, secret, "[redacted]")
	}
	return text
}
