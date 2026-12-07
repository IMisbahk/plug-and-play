package doctor

import (
	"context"
	"crypto/x509"
)

// Options assembles the standard pnp diagnostics. Probes are injected by the
// CLI so this package never imports the hardware or deployment packages.
type Options struct {
	GPUProbe    func(context.Context) (GPUInfo, error)
	MemoryProbe func(context.Context) (MemoryInfo, error)
	DiskProbe   func(context.Context, string) (DiskInfo, error)
	DiskPath    string
	Ports       []PortTarget

	Domain  string
	SkipDNS bool

	TLSAddr       string
	TLSServerName string
	TLSRoots      *x509.CertPool
	SkipTLS       bool

	Docker     DockerOptions
	SkipDocker bool

	ProxyURL   string
	APIKey     string
	ConfigPath string
}

// DefaultChecks returns the diagnostics that apply to the supplied options, in
// a stable order.
func DefaultChecks(o Options) []Check {
	checks := make([]Check, 0, 9)
	if o.GPUProbe != nil {
		checks = append(checks, GPUCheck(o.GPUProbe, 0))
	}
	if o.MemoryProbe != nil {
		checks = append(checks, MemoryCheck(o.MemoryProbe, 0))
	}
	if o.DiskProbe != nil {
		checks = append(checks, DiskCheck(o.DiskProbe, o.DiskPath, 0))
	}
	if len(o.Ports) > 0 {
		checks = append(checks, PortsCheck(nil, o.Ports))
	}
	if !o.SkipDNS && o.Domain != "" {
		checks = append(checks, DNSCheck(nil, o.Domain, true))
	}
	if !o.SkipTLS && o.TLSAddr != "" {
		checks = append(checks, TLSCheck(TLSProbeFor(o.TLSAddr, o.TLSServerName, o.TLSRoots, 0), 0))
	}
	if !o.SkipDocker {
		checks = append(checks, DockerCheck(o.Docker))
	}
	if o.ProxyURL != "" {
		checks = append(checks, AuthCheck(AuthOptions{BaseURL: o.ProxyURL, APIKey: o.APIKey}))
	}
	if o.ConfigPath != "" {
		checks = append(checks, ConfigPermissionsCheck(o.ConfigPath))
	}
	return checks
}
