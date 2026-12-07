package doctor

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"
	"time"
)

// GPUDevice describes one accelerator.
type GPUDevice struct {
	Name         string `json:"name"`
	VRAMTotalMiB uint64 `json:"vram_total_mib"`
	VRAMFreeMiB  uint64 `json:"vram_free_mib"`
	Driver       string `json:"driver,omitempty"`
}

// GPUInfo is the accelerator inventory returned by an injected probe.
type GPUInfo struct {
	Vendor  string      `json:"vendor,omitempty"`
	Devices []GPUDevice `json:"devices,omitempty"`
}

// MemoryInfo is host memory returned by an injected probe.
type MemoryInfo struct {
	TotalMiB     uint64 `json:"total_mib"`
	AvailableMiB uint64 `json:"available_mib"`
}

// DiskInfo is filesystem capacity returned by an injected probe.
type DiskInfo struct {
	TotalMiB uint64 `json:"total_mib"`
	FreeMiB  uint64 `json:"free_mib"`
}

// PortTarget describes an expected TCP listener state.
type PortTarget struct {
	Address       string
	Label         string
	WantListening bool
}

// DialFunc dials a TCP connection; it exists so tests can inject failures.
type DialFunc func(ctx context.Context, network, address string) (net.Conn, error)

// LookupFunc resolves a hostname to addresses.
type LookupFunc func(ctx context.Context, host string) ([]net.IP, error)

// TLSInfo summarizes a completed TLS handshake.
type TLSInfo struct {
	ServerName string    `json:"server_name"`
	Version    string    `json:"version"`
	Cipher     string    `json:"cipher"`
	Issuer     string    `json:"issuer,omitempty"`
	NotAfter   time.Time `json:"not_after"`
}

// TLSProbe performs one verified TLS handshake.
type TLSProbe func(ctx context.Context) (TLSInfo, error)

// GPUCheck verifies that accelerators are visible and have headroom.
func GPUCheck(probe func(context.Context) (GPUInfo, error), minFreeMiB uint64) Check {
	if minFreeMiB == 0 {
		minFreeMiB = 2048
	}
	return Check{
		ID:    "gpu",
		Title: "GPU visibility and free VRAM",
		Run: func(ctx context.Context) (Outcome, error) {
			if probe == nil {
				return Outcome{Status: StatusSkip, Detail: "no GPU probe configured"}, nil
			}
			info, err := probe(ctx)
			if err != nil {
				return Outcome{Status: StatusFail, Remedy: "install the vendor driver and verify GPU access"}, err
			}
			if len(info.Devices) == 0 {
				return Outcome{Status: StatusWarn, Detail: "no GPU detected; inference will use the CPU", Remedy: "install a supported CUDA, ROCm, or Metal driver"}, nil
			}
			var sb strings.Builder
			for i, d := range info.Devices {
				if i > 0 {
					sb.WriteString("; ")
				}
				fmt.Fprintf(&sb, "%s (%d MiB free / %d MiB)", d.Name, d.VRAMFreeMiB, d.VRAMTotalMiB)
			}
			out := Outcome{Status: StatusOK, Detail: sb.String()}
			for _, d := range info.Devices {
				if d.VRAMFreeMiB < minFreeMiB {
					out.Status = StatusWarn
					out.Remedy = "stop other GPU workloads or choose a smaller quantization"
					break
				}
			}
			return out, nil
		},
	}
}

// MemoryCheck verifies that enough host memory is currently available.
func MemoryCheck(probe func(context.Context) (MemoryInfo, error), minAvailableMiB uint64) Check {
	if minAvailableMiB == 0 {
		minAvailableMiB = 2048
	}
	return Check{
		ID:    "memory",
		Title: "Host memory headroom",
		Run: func(ctx context.Context) (Outcome, error) {
			if probe == nil {
				return Outcome{Status: StatusSkip, Detail: "no memory probe configured"}, nil
			}
			info, err := probe(ctx)
			if err != nil {
				return Outcome{Status: StatusFail, Remedy: "verify /proc/meminfo access or run the host probe manually"}, err
			}
			detail := fmt.Sprintf("%d MiB available of %d MiB", info.AvailableMiB, info.TotalMiB)
			if info.AvailableMiB < minAvailableMiB {
				return Outcome{Status: StatusWarn, Detail: detail, Remedy: "free memory before loading model weights"}, nil
			}
			return Outcome{Status: StatusOK, Detail: detail}, nil
		},
	}
}

// DiskCheck verifies free space on the volume that stores model weights.
func DiskCheck(probe func(context.Context, string) (DiskInfo, error), path string, minFreeMiB uint64) Check {
	if minFreeMiB == 0 {
		minFreeMiB = 8192
	}
	if strings.TrimSpace(path) == "" {
		path = "."
	}
	return Check{
		ID:    "disk",
		Title: "Model storage capacity",
		Run: func(ctx context.Context) (Outcome, error) {
			if probe == nil {
				return Outcome{Status: StatusSkip, Detail: "no disk probe configured"}, nil
			}
			info, err := probe(ctx, path)
			if err != nil {
				return Outcome{Status: StatusFail, Remedy: "check that the model directory exists and is writable"}, err
			}
			detail := fmt.Sprintf("%d MiB free of %d MiB at %s", info.FreeMiB, info.TotalMiB, path)
			if info.FreeMiB < minFreeMiB {
				return Outcome{Status: StatusWarn, Detail: detail, Remedy: "remove unused model shards or add storage"}, nil
			}
			return Outcome{Status: StatusOK, Detail: detail}, nil
		},
	}
}

// PortsCheck verifies listeners against the expected topology.
func PortsCheck(dial DialFunc, targets []PortTarget) Check {
	if dial == nil {
		d := &net.Dialer{Timeout: 750 * time.Millisecond}
		dial = d.DialContext
	}
	return Check{
		ID:    "ports",
		Title: "Local port topology",
		Run: func(ctx context.Context) (Outcome, error) {
			if len(targets) == 0 {
				return Outcome{Status: StatusSkip, Detail: "no ports configured"}, nil
			}
			var problems []string
			for _, t := range targets {
				label := t.Label
				if label == "" {
					label = t.Address
				}
				if _, _, err := net.SplitHostPort(t.Address); err != nil {
					return Outcome{Status: StatusFail, Detail: fmt.Sprintf("%s: invalid address", label)}, fmt.Errorf("doctor: invalid port address %q", t.Address)
				}
				conn, err := dial(ctx, "tcp", t.Address)
				listening := err == nil
				if conn != nil {
					_ = conn.Close()
				}
				switch {
				case t.WantListening && !listening:
					problems = append(problems, fmt.Sprintf("%s is not listening", label))
				case !t.WantListening && listening:
					problems = append(problems, fmt.Sprintf("%s is already occupied", label))
				}
			}
			if len(problems) > 0 {
				return Outcome{Status: StatusWarn, Detail: strings.Join(problems, "; "), Remedy: "restart the managed service or free the port"}, nil
			}
			return Outcome{Status: StatusOK, Detail: fmt.Sprintf("%d port(s) match the expected state", len(targets))}, nil
		},
	}
}

// DNSCheck verifies public A and AAAA records for the deployment domain.
func DNSCheck(lookup LookupFunc, domain string, wantIPv6 bool) Check {
	return Check{
		ID:    "dns",
		Title: "DNS records",
		Run: func(ctx context.Context) (Outcome, error) {
			host, err := Hostname(domain)
			if err != nil {
				return Outcome{Status: StatusFail, Detail: "invalid domain"}, err
			}
			if lookup == nil {
				lookup = func(ctx context.Context, host string) ([]net.IP, error) {
					addrs, err := net.DefaultResolver.LookupIP(ctx, "ip", host)
					if err != nil {
						return nil, err
					}
					return addrs, nil
				}
			}
			ips, err := lookup(ctx, host)
			if err != nil {
				return Outcome{Status: StatusFail, Remedy: "create an A record for the domain, or use --local"}, err
			}
			var v4, v6 []string
			for _, ip := range ips {
				if ip.To4() != nil {
					v4 = append(v4, ip.String())
				} else {
					v6 = append(v6, ip.String())
				}
			}
			if len(v4) == 0 && len(v6) == 0 {
				return Outcome{Status: StatusFail, Detail: "no address records found", Remedy: "create an A (and optionally AAAA) record"}, nil
			}
			if len(v4) == 0 {
				return Outcome{Status: StatusWarn, Detail: "only AAAA records found: " + strings.Join(v6, ", "), Remedy: "add an A record for IPv4-only clients"}, nil
			}
			detail := "A: " + strings.Join(v4, ", ")
			if len(v6) > 0 {
				detail += "; AAAA: " + strings.Join(v6, ", ")
			} else if wantIPv6 {
				return Outcome{Status: StatusWarn, Detail: detail, Remedy: "add an AAAA record for IPv6 clients"}, nil
			}
			return Outcome{Status: StatusOK, Detail: detail}, nil
		},
	}
}

// TLSCheck verifies a certificate chain and reports expiry.
func TLSCheck(probe TLSProbe, warnBefore time.Duration) Check {
	if warnBefore <= 0 {
		warnBefore = 14 * 24 * time.Hour
	}
	return Check{
		ID:    "tls",
		Title: "TLS certificate",
		Run: func(ctx context.Context) (Outcome, error) {
			if probe == nil {
				return Outcome{Status: StatusSkip, Detail: "no TLS probe configured"}, nil
			}
			info, err := probe(ctx)
			if err != nil {
				return Outcome{Status: StatusFail, Remedy: "check DNS, port 443, and the Caddy certificate log"}, err
			}
			detail := fmt.Sprintf("%s, %s, expires %s", info.Version, info.Cipher, info.NotAfter.UTC().Format(time.RFC3339))
			if time.Until(info.NotAfter) < warnBefore {
				return Outcome{Status: StatusWarn, Detail: detail, Remedy: "renew the certificate before it expires"}, nil
			}
			return Outcome{Status: StatusOK, Detail: detail}, nil
		},
	}
}

// TLSProbeFor builds a verified TLS handshake probe. roots may be nil to use
// the system trust store.
func TLSProbeFor(addr, serverName string, roots *x509.CertPool, timeout time.Duration) TLSProbe {
	return func(ctx context.Context) (TLSInfo, error) {
		cfg := &tls.Config{
			MinVersion: tls.VersionTLS12,
			ServerName: serverName,
			RootCAs:    roots,
		}
		d := &tls.Dialer{NetDialer: &net.Dialer{Timeout: timeout}, Config: cfg}
		conn, err := d.DialContext(ctx, "tcp", addr)
		if err != nil {
			return TLSInfo{}, fmt.Errorf("doctor: tls handshake: %w", err)
		}
		defer func() { _ = conn.Close() }()
		tc, ok := conn.(*tls.Conn)
		if !ok {
			return TLSInfo{}, fmt.Errorf("doctor: tls dial returned %T", conn)
		}
		state := tc.ConnectionState()
		if len(state.PeerCertificates) == 0 {
			return TLSInfo{}, fmt.Errorf("doctor: tls handshake returned no peer certificate")
		}
		cert := state.PeerCertificates[0]
		return TLSInfo{
			ServerName: state.ServerName,
			Version:    tlsVersionName(state.Version),
			Cipher:     tls.CipherSuiteName(state.CipherSuite),
			Issuer:     cert.Issuer.String(),
			NotAfter:   cert.NotAfter,
		}, nil
	}
}

func tlsVersionName(v uint16) string {
	switch v {
	case tls.VersionTLS10:
		return "TLS 1.0"
	case tls.VersionTLS11:
		return "TLS 1.1"
	case tls.VersionTLS12:
		return "TLS 1.2"
	case tls.VersionTLS13:
		return "TLS 1.3"
	default:
		return fmt.Sprintf("TLS 0x%04x", v)
	}
}

// DockerOptions configures the Docker daemon diagnostic.
type DockerOptions struct {
	Socket  string
	Client  *http.Client
	Timeout time.Duration
}

// DockerCheck pings the Docker daemon over its Unix socket.
func DockerCheck(opts DockerOptions) Check {
	return Check{
		ID:    "docker",
		Title: "Docker daemon",
		Run: func(ctx context.Context) (Outcome, error) {
			socket := opts.Socket
			if socket == "" {
				socket = "/var/run/docker.sock"
			}
			client := opts.Client
			if client == nil {
				if _, err := os.Stat(socket); err != nil {
					return Outcome{Status: StatusWarn, Detail: "Docker socket is not present", Remedy: "install Docker or skip the bundled WebUI/Caddy stack"}, nil
				}
				timeout := opts.Timeout
				if timeout <= 0 {
					timeout = 2 * time.Second
				}
				tr := &http.Transport{
					DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
						return (&net.Dialer{Timeout: timeout}).DialContext(ctx, "unix", socket)
					},
				}
				client = &http.Client{Transport: tr, Timeout: timeout}
			}
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://docker/_ping", nil)
			if err != nil {
				return Outcome{Status: StatusFail}, fmt.Errorf("doctor: build docker request: %w", err)
			}
			resp, err := client.Do(req)
			if err != nil {
				return Outcome{Status: StatusWarn, Remedy: "start the Docker daemon and re-run pnp doctor"}, err
			}
			defer func() { _ = resp.Body.Close() }()
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			if resp.StatusCode < 200 || resp.StatusCode >= 300 {
				return Outcome{Status: StatusWarn, Detail: fmt.Sprintf("daemon returned HTTP %d", resp.StatusCode), Remedy: "restart the Docker daemon"}, nil
			}
			detail := "daemon reachable"
			if v := resp.Header.Get("Api-Version"); v != "" {
				detail += " (API " + v + ")"
			}
			return Outcome{Status: StatusOK, Detail: detail}, nil
		},
	}
}

// AuthOptions configures the proxy authentication diagnostic.
type AuthOptions struct {
	BaseURL string
	APIKey  string
	Client  *http.Client
	Timeout time.Duration
}

// AuthCheck verifies that the proxy accepts a configured key and rejects
// unauthenticated requests. The key is never included in details or errors.
func AuthCheck(opts AuthOptions) Check {
	return Check{
		ID:    "auth",
		Title: "Proxy authentication",
		Run: func(ctx context.Context) (Outcome, error) {
			base, err := normalizeHTTPURL(opts.BaseURL)
			if err != nil {
				return Outcome{Status: StatusFail, Detail: "invalid proxy URL"}, err
			}
			if strings.TrimSpace(opts.APIKey) == "" {
				return Outcome{Status: StatusWarn, Detail: "no API key configured; authentication was not exercised", Remedy: "run pnp key create and set the key for this host"}, nil
			}
			client := withSafeRedirects(opts.Client, opts.Timeout)
			endpoint := base + "/v1/models"

			authed, err := probeStatus(ctx, client, endpoint, opts.APIKey)
			if err != nil {
				return Outcome{Status: StatusFail, Detail: "proxy request failed"}, err
			}
			switch {
			case authed == http.StatusUnauthorized || authed == http.StatusForbidden:
				return Outcome{Status: StatusFail, Detail: fmt.Sprintf("configured key was rejected (HTTP %d)", authed), Remedy: "mint a new key with pnp key create and update the client"}, nil
			case authed < 200 || authed >= 300:
				return Outcome{Status: StatusFail, Detail: fmt.Sprintf("proxy returned HTTP %d", authed), Remedy: "inspect pnp proxy logs and upstream health"}, nil
			}

			anon, err := probeStatus(ctx, client, endpoint, "")
			if err != nil {
				return Outcome{Status: StatusWarn, Detail: "authenticated request succeeded but the anonymous probe failed", Remedy: "verify the proxy control socket"}, nil
			}
			if anon >= 200 && anon < 300 {
				return Outcome{Status: StatusWarn, Detail: "authentication is not enforced: an anonymous request succeeded", Remedy: "restart pnp proxy with key enforcement enabled"}, nil
			}
			return Outcome{Status: StatusOK, Detail: fmt.Sprintf("key accepted; anonymous request rejected with HTTP %d", anon)}, nil
		},
	}
}

func withSafeRedirects(client *http.Client, timeout time.Duration) *http.Client {
	if client == nil {
		if timeout <= 0 {
			timeout = 3 * time.Second
		}
		return &http.Client{Timeout: timeout, CheckRedirect: refuseCrossHostRedirect}
	}
	cp := *client
	if cp.CheckRedirect == nil {
		cp.CheckRedirect = refuseCrossHostRedirect
	}
	return &cp
}

func refuseCrossHostRedirect(req *http.Request, via []*http.Request) error {
	if len(via) == 0 || req.URL == nil || via[0].URL == nil {
		return nil
	}
	if !strings.EqualFold(req.URL.Host, via[0].URL.Host) {
		return fmt.Errorf("doctor: refused cross-host redirect")
	}
	if len(via) >= 3 {
		return fmt.Errorf("doctor: too many redirects")
	}
	return nil
}

func probeStatus(ctx context.Context, client *http.Client, endpoint, key string) (int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return 0, fmt.Errorf("doctor: build auth probe: %w", err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, fmt.Errorf("doctor: auth probe: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	return resp.StatusCode, nil
}

// ConfigPermissionsCheck verifies that a secret-bearing config is private.
func ConfigPermissionsCheck(path string) Check {
	return Check{
		ID:    "config",
		Title: "Config file permissions",
		Run: func(ctx context.Context) (Outcome, error) {
			if strings.TrimSpace(path) == "" {
				return Outcome{Status: StatusSkip, Detail: "no config path configured"}, nil
			}
			info, err := os.Stat(path)
			if err != nil {
				if os.IsNotExist(err) {
					return Outcome{Status: StatusWarn, Detail: "config has not been created yet", Remedy: "run pnp init"}, nil
				}
				return Outcome{Status: StatusFail, Remedy: "check access to the config directory"}, err
			}
			if mode := info.Mode().Perm(); mode&0o077 != 0 {
				return Outcome{Status: StatusFail, Detail: fmt.Sprintf("mode %04o is accessible to group or others", mode), Remedy: fmt.Sprintf("chmod 600 %s", path)}, nil
			}
			return Outcome{Status: StatusOK, Detail: fmt.Sprintf("mode %04o", info.Mode().Perm())}, nil
		},
	}
}

// Hostname extracts a DNS name from a URL or host[:port].
func Hostname(target string) (string, error) {
	raw := strings.TrimSpace(target)
	if raw == "" {
		return "", fmt.Errorf("doctor: empty host")
	}
	if strings.ContainsAny(raw, " \t\r\n") {
		return "", fmt.Errorf("doctor: invalid host")
	}
	host := raw
	if strings.Contains(raw, "://") {
		u, err := url.Parse(raw)
		if err != nil || u.Host == "" || u.User != nil {
			return "", fmt.Errorf("doctor: invalid host")
		}
		host = u.Hostname()
	} else {
		if h, _, err := net.SplitHostPort(raw); err == nil {
			host = h
		}
	}
	host = strings.TrimSuffix(host, ".")
	if host == "" {
		return "", fmt.Errorf("doctor: invalid host")
	}
	if net.ParseIP(host) == nil && !hostnameRE.MatchString(host) {
		return "", fmt.Errorf("doctor: invalid host")
	}
	return host, nil
}

var hostnameRE = regexp.MustCompile(`^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$`)

func normalizeHTTPURL(raw string) (string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.ContainsAny(raw, " \t\r\n\"'`$\\") {
		return "", fmt.Errorf("doctor: invalid URL")
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return "", fmt.Errorf("doctor: invalid URL")
	}
	u.Path = strings.TrimRight(u.Path, "/")
	return u.String(), nil
}
