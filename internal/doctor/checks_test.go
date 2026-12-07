package doctor

import (
	"context"
	"crypto/x509"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func runCheck(t *testing.T, c Check) Result {
	t.Helper()
	res := (&Doctor{Checks: []Check{c}}).Run(context.Background())
	return res.Checks[0]
}

func TestGPUCheck(t *testing.T) {
	ok := GPUCheck(func(context.Context) (GPUInfo, error) {
		return GPUInfo{Vendor: "nvidia", Devices: []GPUDevice{{Name: "RTX 4090", VRAMTotalMiB: 24576, VRAMFreeMiB: 20000}}}, nil
	}, 0)
	if res := runCheck(t, ok); res.Status != StatusOK || !strings.Contains(res.Detail, "RTX 4090") {
		t.Fatalf("unexpected ok result: %+v", res)
	}
	low := GPUCheck(func(context.Context) (GPUInfo, error) {
		return GPUInfo{Devices: []GPUDevice{{Name: "A10G", VRAMTotalMiB: 24576, VRAMFreeMiB: 100}}}, nil
	}, 2048)
	if res := runCheck(t, low); res.Status != StatusWarn || res.Remedy == "" {
		t.Fatalf("unexpected low result: %+v", res)
	}
	empty := GPUCheck(func(context.Context) (GPUInfo, error) { return GPUInfo{}, nil }, 0)
	if res := runCheck(t, empty); res.Status != StatusWarn {
		t.Fatalf("unexpected empty result: %+v", res)
	}
	bad := GPUCheck(func(context.Context) (GPUInfo, error) { return GPUInfo{}, errors.New("nvidia-smi missing") }, 0)
	if res := runCheck(t, bad); res.Status != StatusFail || !strings.Contains(res.Error, "nvidia-smi") {
		t.Fatalf("unexpected bad result: %+v", res)
	}
	skip := GPUCheck(nil, 0)
	if res := runCheck(t, skip); res.Status != StatusSkip {
		t.Fatalf("unexpected skip result: %+v", res)
	}
}

func TestMemoryAndDiskChecks(t *testing.T) {
	mem := MemoryCheck(func(context.Context) (MemoryInfo, error) {
		return MemoryInfo{TotalMiB: 65536, AvailableMiB: 32768}, nil
	}, 0)
	if res := runCheck(t, mem); res.Status != StatusOK {
		t.Fatalf("memory = %+v", res)
	}
	lowMem := MemoryCheck(func(context.Context) (MemoryInfo, error) {
		return MemoryInfo{TotalMiB: 16384, AvailableMiB: 100}, nil
	}, 2048)
	if res := runCheck(t, lowMem); res.Status != StatusWarn {
		t.Fatalf("low memory = %+v", res)
	}

	disk := DiskCheck(func(_ context.Context, path string) (DiskInfo, error) {
		if path != "/models" {
			t.Fatalf("path = %q", path)
		}
		return DiskInfo{TotalMiB: 100000, FreeMiB: 50000}, nil
	}, "/models", 0)
	if res := runCheck(t, disk); res.Status != StatusOK {
		t.Fatalf("disk = %+v", res)
	}
	lowDisk := DiskCheck(func(context.Context, string) (DiskInfo, error) {
		return DiskInfo{TotalMiB: 1000, FreeMiB: 10}, nil
	}, ".", 8192)
	if res := runCheck(t, lowDisk); res.Status != StatusWarn {
		t.Fatalf("low disk = %+v", res)
	}
}

func TestPortsCheck(t *testing.T) {
	errDial := func(context.Context, string, string) (net.Conn, error) {
		return nil, errors.New("connection refused")
	}
	okFree := PortsCheck(errDial, []PortTarget{{Address: "127.0.0.1:8081", Label: "proxy", WantListening: false}})
	if res := runCheck(t, okFree); res.Status != StatusOK {
		t.Fatalf("free port = %+v", res)
	}
	down := PortsCheck(errDial, []PortTarget{{Address: "127.0.0.1:9931", Label: "upstream", WantListening: true}})
	if res := runCheck(t, down); res.Status != StatusWarn || !strings.Contains(res.Detail, "not listening") {
		t.Fatalf("down port = %+v", res)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skipf("cannot listen: %v", err)
	}
	defer func() { _ = ln.Close() }()
	addr := ln.Addr().String()
	up := PortsCheck(nil, []PortTarget{{Address: addr, WantListening: true}})
	if res := runCheck(t, up); res.Status != StatusOK {
		t.Fatalf("listening port = %+v", res)
	}
	occupied := PortsCheck(nil, []PortTarget{{Address: addr, WantListening: false}})
	if res := runCheck(t, occupied); res.Status != StatusWarn || !strings.Contains(res.Detail, "occupied") {
		t.Fatalf("occupied port = %+v", res)
	}
	invalid := PortsCheck(nil, []PortTarget{{Address: "not-an-address"}})
	if res := runCheck(t, invalid); res.Status != StatusFail {
		t.Fatalf("invalid port = %+v", res)
	}
	if res := runCheck(t, PortsCheck(nil, nil)); res.Status != StatusSkip {
		t.Fatalf("empty ports = %+v", res)
	}
}

func TestDNSCheck(t *testing.T) {
	lookup := func(v4, v6 bool) LookupFunc {
		return func(context.Context, string) ([]net.IP, error) {
			var out []net.IP
			if v4 {
				out = append(out, net.ParseIP("203.0.113.7"))
			}
			if v6 {
				out = append(out, net.ParseIP("2001:db8::1"))
			}
			return out, nil
		}
	}
	if res := runCheck(t, DNSCheck(lookup(true, true), "https://example.com/chat", true)); res.Status != StatusOK || !strings.Contains(res.Detail, "203.0.113.7") {
		t.Fatalf("dual stack = %+v", res)
	}
	if res := runCheck(t, DNSCheck(lookup(true, false), "example.com:443", true)); res.Status != StatusWarn {
		t.Fatalf("missing aaaa = %+v", res)
	}
	if res := runCheck(t, DNSCheck(lookup(false, true), "example.com", false)); res.Status != StatusWarn {
		t.Fatalf("missing a = %+v", res)
	}
	if res := runCheck(t, DNSCheck(lookup(false, false), "example.com", false)); res.Status != StatusFail {
		t.Fatalf("empty dns = %+v", res)
	}
	failing := func(context.Context, string) ([]net.IP, error) { return nil, errors.New("NXDOMAIN") }
	if res := runCheck(t, DNSCheck(failing, "example.com", false)); res.Status != StatusFail {
		t.Fatalf("dns error = %+v", res)
	}
	if res := runCheck(t, DNSCheck(nil, "bad host", false)); res.Status != StatusFail {
		t.Fatalf("bad domain = %+v", res)
	}
}

func TestTLSCheck(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("ok"))
	}))
	defer ts.Close()
	u, err := url.Parse(ts.URL)
	if err != nil {
		t.Fatal(err)
	}
	roots := x509.NewCertPool()
	roots.AddCert(ts.Certificate())
	probe := TLSProbeFor(u.Host, "127.0.0.1", roots, 2*time.Second)
	if res := runCheck(t, TLSCheck(probe, 0)); res.Status != StatusOK || !strings.Contains(res.Detail, "TLS") {
		t.Fatalf("tls = %+v", res)
	}
	badProbe := TLSProbeFor(u.Host, "127.0.0.1", x509.NewCertPool(), 2*time.Second)
	if res := runCheck(t, TLSCheck(badProbe, 0)); res.Status != StatusFail {
		t.Fatalf("untrusted tls = %+v", res)
	}
	if res := runCheck(t, TLSCheck(nil, 0)); res.Status != StatusSkip {
		t.Fatalf("nil tls = %+v", res)
	}
}

func startDocker(t *testing.T, status int) string {
	t.Helper()
	dir := t.TempDir()
	sock := filepath.Join(dir, "docker.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Skipf("unix sockets unavailable: %v", err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Api-Version", "1.45")
		w.WriteHeader(status)
		_, _ = w.Write([]byte("OK"))
	})}
	done := make(chan struct{})
	go func() {
		_ = srv.Serve(ln)
		close(done)
	}()
	t.Cleanup(func() {
		_ = srv.Close()
		<-done
	})
	return sock
}

func TestDockerCheck(t *testing.T) {
	if res := runCheck(t, DockerCheck(DockerOptions{Socket: startDocker(t, http.StatusOK)})); res.Status != StatusOK {
		t.Fatalf("docker ok = %+v", res)
	}
	if res := runCheck(t, DockerCheck(DockerOptions{Socket: startDocker(t, http.StatusInternalServerError)})); res.Status != StatusWarn {
		t.Fatalf("docker 500 = %+v", res)
	}
	missing := filepath.Join(t.TempDir(), "absent.sock")
	if res := runCheck(t, DockerCheck(DockerOptions{Socket: missing})); res.Status != StatusWarn {
		t.Fatalf("docker missing = %+v", res)
	}
}

func TestAuthCheck(t *testing.T) {
	const key = "sk-pnp-test-key-123456"
	newServer := func(mode string) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/models" {
				http.NotFound(w, r)
				return
			}
			authed := r.Header.Get("Authorization") == "Bearer "+key
			switch mode {
			case "good":
				if !authed {
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				w.WriteHeader(http.StatusOK)
			case "open":
				w.WriteHeader(http.StatusOK)
			case "wrongkey":
				w.WriteHeader(http.StatusUnauthorized)
			default:
				w.WriteHeader(http.StatusInternalServerError)
			}
		}))
	}

	good := newServer("good")
	defer good.Close()
	res := runCheck(t, AuthCheck(AuthOptions{BaseURL: good.URL, APIKey: key}))
	if res.Status != StatusOK {
		t.Fatalf("auth good = %+v", res)
	}
	if strings.Contains(res.Detail+res.Error, key) {
		t.Fatalf("key leaked: %+v", res)
	}

	open := newServer("open")
	defer open.Close()
	if res := runCheck(t, AuthCheck(AuthOptions{BaseURL: open.URL, APIKey: key})); res.Status != StatusWarn {
		t.Fatalf("auth open = %+v", res)
	}

	wrong := newServer("wrongkey")
	defer wrong.Close()
	if res := runCheck(t, AuthCheck(AuthOptions{BaseURL: wrong.URL, APIKey: key})); res.Status != StatusFail {
		t.Fatalf("auth wrong = %+v", res)
	}

	if res := runCheck(t, AuthCheck(AuthOptions{BaseURL: good.URL})); res.Status != StatusWarn {
		t.Fatalf("auth missing key = %+v", res)
	}
	if res := runCheck(t, AuthCheck(AuthOptions{BaseURL: "ftp://example.com", APIKey: key})); res.Status != StatusFail {
		t.Fatalf("auth invalid url = %+v", res)
	}

	var leaked atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.Header.Get("Authorization"), key) {
			leaked.Add(1)
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer other.Close()
	mainSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+"/v1/models", http.StatusFound)
	}))
	defer mainSrv.Close()
	redirectRes := runCheck(t, AuthCheck(AuthOptions{BaseURL: mainSrv.URL, APIKey: key}))
	if redirectRes.Status != StatusFail {
		t.Fatalf("auth redirect = %+v", redirectRes)
	}
	if leaked.Load() != 0 || strings.Contains(redirectRes.Detail+redirectRes.Error, key) {
		t.Fatalf("redirect leaked key or followed cross-host: hits=%d result=%+v", leaked.Load(), redirectRes)
	}
}

func TestConfigPermissionsCheck(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0600); err != nil {
		t.Fatal(err)
	}
	if res := runCheck(t, ConfigPermissionsCheck(path)); res.Status != StatusOK {
		t.Fatalf("private config = %+v", res)
	}
	if err := os.Chmod(path, 0644); err != nil {
		t.Fatal(err)
	}
	if res := runCheck(t, ConfigPermissionsCheck(path)); res.Status != StatusFail {
		t.Fatalf("open config = %+v", res)
	}
	if res := runCheck(t, ConfigPermissionsCheck(filepath.Join(t.TempDir(), "missing.json"))); res.Status != StatusWarn {
		t.Fatalf("missing config = %+v", res)
	}
}

func TestHostname(t *testing.T) {
	cases := []struct {
		in   string
		want string
		ok   bool
	}{
		{"example.com", "example.com", true},
		{"https://example.com/chat", "example.com", true},
		{"example.com:443", "example.com", true},
		{"127.0.0.1:8081", "127.0.0.1", true},
		{"[::1]:443", "::1", true},
		{"https://user:pass@example.com", "", false},
		{"http://", "", false},
		{"bad host", "", false},
		{"", "", false},
	}
	for _, tc := range cases {
		got, err := Hostname(tc.in)
		if tc.ok {
			if err != nil || got != tc.want {
				t.Fatalf("Hostname(%q) = %q, %v; want %q", tc.in, got, err, tc.want)
			}
		} else if err == nil {
			t.Fatalf("Hostname(%q) succeeded unexpectedly: %q", tc.in, got)
		}
	}
}

func TestDefaultProbes(t *testing.T) {
	disk := DefaultDiskProbe()
	if disk == nil {
		if runtime.GOOS == "linux" || runtime.GOOS == "darwin" {
			t.Fatal("DefaultDiskProbe is nil")
		}
		return
	}
	info, err := disk(context.Background(), t.TempDir())
	if err != nil {
		t.Fatalf("disk probe: %v", err)
	}
	if info.TotalMiB == 0 {
		t.Fatalf("disk probe returned zero capacity: %+v", info)
	}

	if runtime.GOOS != "linux" {
		return
	}
	mem, err := DefaultMemoryProbe()
	if err != nil {
		t.Fatalf("memory probe: %v", err)
	}
	mi, err := mem(context.Background())
	if err != nil {
		t.Fatalf("memory probe run: %v", err)
	}
	if mi.TotalMiB == 0 {
		t.Fatalf("memory probe returned zero: %+v", mi)
	}
}

func TestDefaultChecksOrder(t *testing.T) {
	checks := DefaultChecks(Options{
		GPUProbe:    func(context.Context) (GPUInfo, error) { return GPUInfo{}, nil },
		MemoryProbe: func(context.Context) (MemoryInfo, error) { return MemoryInfo{}, nil },
		DiskProbe:   func(context.Context, string) (DiskInfo, error) { return DiskInfo{}, nil },
		DiskPath:    ".",
		Ports:       []PortTarget{{Address: "127.0.0.1:1"}},
		Domain:      "example.com",
		TLSAddr:     "example.com:443",
		TLSRoots:    x509.NewCertPool(),
		SkipDocker:  true,
		ProxyURL:    "https://example.com",
		APIKey:      "sk-pnp-x",
		ConfigPath:  "config.json",
	})
	var ids []string
	for _, c := range checks {
		ids = append(ids, c.ID)
	}
	want := []string{"gpu", "memory", "disk", "ports", "dns", "tls", "auth", "config"}
	if strings.Join(ids, ",") != strings.Join(want, ",") {
		t.Fatalf("ids = %v, want %v", ids, want)
	}
	none := DefaultChecks(Options{SkipDNS: true, SkipTLS: true, SkipDocker: true})
	if len(none) != 0 {
		t.Fatalf("empty options produced %d checks", len(none))
	}
}

func TestTLSVersionName(t *testing.T) {
	if got := tlsVersionName(0x0303); got != "TLS 1.2" {
		t.Fatalf("TLS 1.2 name = %q", got)
	}
	if got := tlsVersionName(0x0304); got != "TLS 1.3" {
		t.Fatalf("TLS 1.3 name = %q", got)
	}
	if got := tlsVersionName(1); !strings.Contains(got, "0x") {
		t.Fatalf("unknown version = %q", got)
	}
}

func ExampleHostname() {
	h, err := Hostname("https://api.example.com:443/v1")
	fmt.Println(h, err)
	// Output: api.example.com <nil>
}
