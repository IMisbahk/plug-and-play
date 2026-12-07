// Package deploy manages the host-side deployment of a Plug-and-Play node.
//
// It fetches a prebuilt llama-server release, writes router-mode presets,
// installs a systemd user unit or a launchd agent, checks public DNS before
// ACME, and renders the Caddy + Open WebUI Compose stack.
//
// The package depends only on the standard library. Callers pass plain values
// through CommandRunner and HTTPDoer. Persisted files are fsynced to a sibling
// temporary file and renamed into place. Files that can hold secrets are mode
// 0600, and secret values are kept out of error strings.
package deploy
