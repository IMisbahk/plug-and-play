package deploy

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type staticResolver struct {
	addrs []net.IP
	err   error
}

func (r staticResolver) LookupIPAddr(ctx context.Context, host string) ([]net.IPAddr, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r.err != nil {
		return nil, r.err
	}
	out := make([]net.IPAddr, len(r.addrs))
	for i, ip := range r.addrs {
		out[i] = net.IPAddr{IP: ip}
	}
	return out, nil
}

func TestPublicIPFailover(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/fail":
			http.Error(w, "nope", http.StatusBadGateway)
		case "/private":
			_, _ = w.Write([]byte("10.1.1.1\n"))
		case "/cgnat":
			_, _ = w.Write([]byte("100.64.0.1\n"))
		case "/link":
			_, _ = w.Write([]byte("169.254.1.1\n"))
		case "/json":
			_, _ = w.Write([]byte(`{"ip":"203.0.113.8"}`))
		case "/ok":
			_, _ = w.Write([]byte("203.0.113.10\n"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	v := &DNSValidator{Client: srv.Client(), PublicIPURLs: []string{
		srv.URL + "/fail",
		srv.URL + "/private",
		srv.URL + "/cgnat",
		srv.URL + "/link",
		srv.URL + "/ok",
	}}
	ip, err := v.PublicIP(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if ip.String() != "203.0.113.10" {
		t.Fatalf("ip %s", ip)
	}
	v.PublicIPURLs = []string{srv.URL + "/json"}
	ip, err = v.PublicIP(context.Background())
	if err != nil || ip.String() != "203.0.113.8" {
		t.Fatalf("json ip %v %v", ip, err)
	}
}

func TestDNSValidate(t *testing.T) {
	v := &DNSValidator{Resolver: staticResolver{addrs: []net.IP{
		net.ParseIP("203.0.113.10"),
		net.ParseIP("198.51.100.2"),
		net.ParseIP("203.0.113.10"),
		net.ParseIP("2001:db8::10"),
	}}}
	report, err := v.Lookup(context.Background(), "api.example.com")
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(report.A, ",") != "198.51.100.2,203.0.113.10" {
		t.Fatalf("A %v", report.A)
	}
	if strings.Join(report.AAAA, ",") != "2001:db8::10" {
		t.Fatalf("AAAA %v", report.AAAA)
	}
	report, err = v.Validate(context.Background(), "api.example.com", net.ParseIP("203.0.113.10"))
	if err != nil || !report.Matched || report.PublicIP != "203.0.113.10" {
		t.Fatalf("match %+v %v", report, err)
	}
	report, err = v.Validate(context.Background(), "api.example.com", net.ParseIP("203.0.113.11"))
	if !errors.Is(err, ErrDNSMismatch) || report.Matched {
		t.Fatalf("mismatch %+v %v", report, err)
	}
	raw, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), "203.0.113.11") || strings.Contains(string(raw), "sk-pnp-") {
		t.Fatalf("report %s", raw)
	}

	empty := &DNSValidator{Resolver: staticResolver{}}
	if _, err := empty.Lookup(context.Background(), "example.com"); !errors.Is(err, ErrDNSNoRecords) {
		t.Fatalf("empty lookup %v", err)
	}
	if _, err := v.Lookup(context.Background(), "not a domain"); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("bad domain %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := v.PublicIP(ctx); err == nil {
		t.Fatal("expected canceled public IP lookup")
	}
}

func TestDNSPreflight(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("203.0.113.10"))
	}))
	defer srv.Close()
	v := &DNSValidator{
		Client:       srv.Client(),
		PublicIPURLs: []string{srv.URL},
		Resolver:     staticResolver{addrs: []net.IP{net.ParseIP("203.0.113.10")}},
	}
	report, err := v.Preflight(context.Background(), "api.example.com")
	if err != nil || !report.Matched {
		t.Fatalf("preflight %+v %v", report, err)
	}
	broken := &DNSValidator{Resolver: staticResolver{err: errors.New("dns down")}}
	ctx, cancel := context.WithTimeout(context.Background(), time.Millisecond)
	defer cancel()
	if _, err := broken.Lookup(ctx, "example.com"); err == nil {
		t.Fatal("expected resolver error")
	}
}
