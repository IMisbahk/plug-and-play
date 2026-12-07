package deploy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"time"
)

var (
	// ErrDNSMismatch reports that a domain does not resolve to the public IP
	// observed from the host.
	ErrDNSMismatch = errors.New("deploy: domain does not resolve to the host public IP")
	// ErrDNSNoRecords reports that a domain has no A or AAAA records.
	ErrDNSNoRecords = errors.New("deploy: domain has no A or AAAA records")
)

// IPResolver resolves a host name to IP addresses. *net.Resolver satisfies it.
type IPResolver interface {
	LookupIPAddr(ctx context.Context, host string) ([]net.IPAddr, error)
}

// DNSValidator checks that a public domain points at this host before Caddy
// attempts ACME certificate issuance.
type DNSValidator struct {
	Client       HTTPDoer
	Resolver     IPResolver
	PublicIPURLs []string
}

// NewDNSValidator returns a validator using short-lived outbound requests.
func NewDNSValidator() *DNSValidator {
	return &DNSValidator{
		Client:   &http.Client{Timeout: 5 * time.Second},
		Resolver: net.DefaultResolver,
		PublicIPURLs: []string{
			"https://api.ipify.org",
			"https://ifconfig.me/ip",
			"https://icanhazip.com",
		},
	}
}

// DNSReport is a deterministic, log-safe summary of a DNS pre-flight.
type DNSReport struct {
	Domain   string   `json:"domain"`
	PublicIP string   `json:"public_ip"`
	A        []string `json:"a,omitempty"`
	AAAA     []string `json:"aaaa,omitempty"`
	Matched  bool     `json:"matched"`
}

// PublicIP discovers the host's public egress address using the configured
// endpoints in order.
func (v *DNSValidator) PublicIP(ctx context.Context) (net.IP, error) {
	if v == nil {
		return nil, errors.New("deploy: nil DNS validator")
	}
	client := v.Client
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	urls := v.PublicIPURLs
	if len(urls) == 0 {
		urls = []string{"https://api.ipify.org"}
	}
	var errs []error
	for _, endpoint := range urls {
		ip, err := fetchPublicIP(ctx, client, endpoint)
		if err == nil {
			return ip, nil
		}
		errs = append(errs, err)
		if ctx.Err() != nil {
			break
		}
	}
	return nil, fmt.Errorf("deploy: discover public IP: %w", errors.Join(errs...))
}

func fetchPublicIP(ctx context.Context, client HTTPDoer, endpoint string) (net.IP, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("User-Agent", "pnp-deploy/1")
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("request %s: %w", endpoint, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("request %s: unexpected status %s", endpoint, resp.Status)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1024))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", endpoint, err)
	}
	text := strings.TrimSpace(string(body))
	if strings.HasPrefix(text, "{") {
		var payload struct {
			IP string `json:"ip"`
		}
		if err := json.Unmarshal(body, &payload); err == nil {
			text = strings.TrimSpace(payload.IP)
		}
	}
	ip := net.ParseIP(text)
	if ip == nil || !isPublicIP(ip) {
		return nil, fmt.Errorf("response from %s is not a public IP", endpoint)
	}
	return ip, nil
}

func isPublicIP(ip net.IP) bool {
	if ip == nil || !ip.IsGlobalUnicast() || ip.IsPrivate() || ip.IsLoopback() ||
		ip.IsLinkLocalUnicast() || ip.IsMulticast() || ip.IsUnspecified() || isCarrierGradeNAT(ip) {
		return false
	}
	return true
}

// isCarrierGradeNAT reports addresses in 100.64.0.0/10.
func isCarrierGradeNAT(ip net.IP) bool {
	v4 := ip.To4()
	if v4 == nil {
		return false
	}
	return v4[0] == 100 && v4[1]&0xc0 == 64
}

// Lookup resolves all A and AAAA records for domain.
func (v *DNSValidator) Lookup(ctx context.Context, domain string) (DNSReport, error) {
	if err := ValidateDomain(domain); err != nil {
		return DNSReport{}, err
	}
	if v == nil || v.Resolver == nil {
		return DNSReport{}, errors.New("deploy: nil DNS resolver")
	}
	addrs, err := v.Resolver.LookupIPAddr(ctx, domain)
	if err != nil {
		return DNSReport{}, fmt.Errorf("deploy: lookup %s: %w", domain, err)
	}
	report := DNSReport{Domain: domain}
	seen4 := map[string]bool{}
	seen6 := map[string]bool{}
	for _, addr := range addrs {
		ip := addr.IP
		if ip == nil {
			continue
		}
		if v4 := ip.To4(); v4 != nil {
			s := v4.String()
			if !seen4[s] {
				seen4[s] = true
				report.A = append(report.A, s)
			}
			continue
		}
		s := ip.String()
		if !seen6[s] {
			seen6[s] = true
			report.AAAA = append(report.AAAA, s)
		}
	}
	sort.Strings(report.A)
	sort.Strings(report.AAAA)
	if len(report.A) == 0 && len(report.AAAA) == 0 {
		return report, fmt.Errorf("%w: %s", ErrDNSNoRecords, domain)
	}
	return report, nil
}

// Validate checks that domain resolves to publicIP. If publicIP is nil it is
// discovered first.
func (v *DNSValidator) Validate(ctx context.Context, domain string, publicIP net.IP) (DNSReport, error) {
	if publicIP == nil {
		ip, err := v.PublicIP(ctx)
		if err != nil {
			return DNSReport{}, err
		}
		publicIP = ip
	}
	report, err := v.Lookup(ctx, domain)
	if err != nil {
		return report, err
	}
	report.PublicIP = publicIP.String()
	for _, raw := range append(append([]string{}, report.A...), report.AAAA...) {
		if ip := net.ParseIP(raw); ip != nil && ip.Equal(publicIP) {
			report.Matched = true
			return report, nil
		}
	}
	return report, fmt.Errorf("%w: %s resolves to A=%v AAAA=%v, public IP is %s",
		ErrDNSMismatch, domain, report.A, report.AAAA, publicIP)
}

// Preflight discovers the public IP and validates domain in one call.
func (v *DNSValidator) Preflight(ctx context.Context, domain string) (DNSReport, error) {
	ip, err := v.PublicIP(ctx)
	if err != nil {
		return DNSReport{}, err
	}
	return v.Validate(ctx, domain, ip)
}
