package deploy

import (
	"context"
	"net/http"
)

// HTTPDoer is the small HTTP surface used by the release and DNS clients.
// *http.Client satisfies it.
type HTTPDoer interface {
	Do(*http.Request) (*http.Response, error)
}

// CommandRunner executes an external command and returns its combined output.
// os/exec-backed ExecRunner satisfies it; tests can substitute a recorder.
type CommandRunner interface {
	Run(ctx context.Context, name string, args ...string) ([]byte, error)
}

const (
	// LlamaBindHost is the loopback address llama-server listens on.
	LlamaBindHost = "127.0.0.1"
	// LlamaBindPort is the llama-server router port.
	LlamaBindPort = "9931"
	// ProxyBindHost is the loopback address of the pnp proxy.
	ProxyBindHost = "127.0.0.1"
	// ProxyBindPort is the pnp proxy port containers reach via the host gateway.
	ProxyBindPort = "8081"
	// WebUIBindHost is the loopback address published for Open WebUI.
	WebUIBindHost = "127.0.0.1"
	// WebUIBindPort is the host port published for Open WebUI.
	WebUIBindPort = "3000"
	// WebUIPublish is the Compose host-to-container port mapping.
	WebUIPublish = WebUIBindHost + ":" + WebUIBindPort + ":8080"
)
