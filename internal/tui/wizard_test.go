package tui

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"charm.land/huh/v2"
)

func TestWizardLocalModeMasksToken(t *testing.T) {
	const token = "hf_secretvalue"
	m := NewWizardModel(WizardOptions{
		Theme:   coreTestTheme(),
		Local:   true,
		HFToken: token,
		Model:   "Qwen3.5-9B-abliterated · IQ4_XS",
	})
	if !m.View().AltScreen {
		t.Fatal("wizard must use the alternate screen")
	}
	if strings.Contains(m.View().Content, token) {
		t.Fatal("the form rendered the hugging face token")
	}

	m.form.State = huh.StateCompleted
	m, cmd := updateCore[WizardModel](t, m, struct{}{})
	if cmd != nil {
		t.Fatal("local mode must not start a DNS lookup")
	}
	if !m.Done() || m.DNSSkipped() || m.DNSVerified() {
		t.Fatalf("done=%v skipped=%v verified=%v", m.Done(), m.DNSSkipped(), m.DNSVerified())
	}
	cfg, ok := m.Result()
	if !ok || !cfg.Local || cfg.HFToken != token || cfg.Model == "" {
		t.Fatalf("result = %+v ok=%v", cfg, ok)
	}
	view := m.View().Content
	for _, needle := range []string{"Ready to deploy", "local-only", "stored (masked)", "not required"} {
		if !strings.Contains(view, needle) {
			t.Fatalf("summary missing %q:\n%s", needle, view)
		}
	}
	if strings.Contains(view, token) {
		t.Fatal("summary rendered the hugging face token")
	}
}

func TestWizardDNSRetryThenSuccess(t *testing.T) {
	lookups := 0
	m := NewWizardModel(WizardOptions{
		Theme:    coreTestTheme(),
		Domain:   "llm.example.com",
		LookupTO: time.Second,
		DNS: DNSResolverFunc(func(context.Context, string) ([]string, error) {
			lookups++
			if lookups == 1 {
				return nil, errors.New("no such host sk-pnp-supersecret")
			}
			return []string{"203.0.113.10"}, nil
		}),
	})
	m.form.State = huh.StateCompleted
	m, cmd := updateCore[WizardModel](t, m, struct{}{})
	if cmd == nil || m.phase != wizardPhaseDNS {
		t.Fatalf("phase=%v cmd nil=%v", m.phase, cmd == nil)
	}
	if !strings.Contains(m.View().Content, "Verifying DNS") || !strings.Contains(m.View().Content, "llm.example.com") {
		t.Fatalf("dns view:\n%s", m.View().Content)
	}

	m, cmd = updateCore[WizardModel](t, m, m.verifyDNSCmd()())
	if cmd != nil || m.phase != wizardPhaseDNSError || m.Attempts() != 1 {
		t.Fatalf("phase=%v attempts=%d err=%v", m.phase, m.Attempts(), m.dnsErr)
	}
	failed := m.View().Content
	if strings.Contains(failed, "sk-pnp-supersecret") || !strings.Contains(failed, "[redacted]") {
		t.Fatalf("dns error leaked or was not redacted:\n%s", failed)
	}

	m, _ = updateCore[WizardModel](t, m, WizardDNSResultMsg{Host: "other.example", Addrs: []string{"198.51.100.8"}})
	if m.phase != wizardPhaseDNSError || m.Attempts() != 1 {
		t.Fatal("a stale DNS result changed the wizard")
	}

	m, cmd = updateCore[WizardModel](t, m, coreKey("r"))
	if cmd == nil || m.phase != wizardPhaseDNS || m.Attempts() != 1 {
		t.Fatalf("retry phase=%v attempts=%d", m.phase, m.Attempts())
	}
	m, cmd = updateCore[WizardModel](t, m, wizardSpinTickMsg{})
	if m.frame == 0 || cmd == nil {
		t.Fatal("spinner tick should advance and reschedule")
	}
	m, _ = updateCore[WizardModel](t, m, m.verifyDNSCmd()())
	if !m.Done() || !m.DNSVerified() || m.DNSSkipped() || m.Attempts() != 2 {
		t.Fatalf("done=%v verified=%v skipped=%v attempts=%d", m.Done(), m.DNSVerified(), m.DNSSkipped(), m.Attempts())
	}
	if !strings.Contains(m.View().Content, "verified") {
		t.Fatalf("summary:\n%s", m.View().Content)
	}
}

func TestWizardSkipInvalidDomainAndAbort(t *testing.T) {
	m := NewWizardModel(WizardOptions{Theme: coreTestTheme(), Domain: "llm.example.com", SkipDNS: true})
	m.form.State = huh.StateCompleted
	m, _ = updateCore[WizardModel](t, m, struct{}{})
	if !m.Done() || !m.DNSSkipped() {
		t.Fatalf("done=%v skipped=%v", m.Done(), m.DNSSkipped())
	}
	if !strings.Contains(m.View().Content, "skipped") {
		t.Fatal("summary should mark DNS as skipped")
	}

	m = NewWizardModel(WizardOptions{Theme: coreTestTheme(), Domain: "not a host"})
	m.form.State = huh.StateCompleted
	m, cmd := updateCore[WizardModel](t, m, struct{}{})
	if cmd != nil || m.phase != wizardPhaseDNSError || m.Done() {
		t.Fatalf("invalid domain phase=%v done=%v", m.phase, m.Done())
	}

	m = NewWizardModel(WizardOptions{
		Theme:  coreTestTheme(),
		Domain: "llm.example.com",
		DNS: DNSResolverFunc(func(context.Context, string) ([]string, error) {
			return nil, nil
		}),
	})
	m.form.State = huh.StateCompleted
	m, _ = updateCore[WizardModel](t, m, struct{}{})
	m, _ = updateCore[WizardModel](t, m, m.verifyDNSCmd()())
	if m.phase != wizardPhaseDNSError {
		t.Fatal("empty address list should fail the DNS gate")
	}
	m, _ = updateCore[WizardModel](t, m, coreKey("s"))
	if !m.Done() || !m.DNSSkipped() {
		t.Fatal("s should skip a failed DNS check")
	}
	m, cmd = updateCore[WizardModel](t, m, coreKey("enter"))
	if cmd == nil || !m.Quitting() {
		t.Fatal("enter should close the summary")
	}

	m = NewWizardModel(WizardOptions{Theme: coreTestTheme(), Domain: "llm.example.com"})
	m.form.State = huh.StateCompleted
	m, _ = updateCore[WizardModel](t, m, struct{}{})
	m, cmd = updateCore[WizardModel](t, m, coreKey("esc"))
	if cmd == nil || !m.Quitting() || m.phase != wizardPhaseAborted {
		t.Fatalf("esc quitting=%v phase=%v", m.Quitting(), m.phase)
	}
	if _, ok := m.Result(); ok {
		t.Fatal("aborted wizard must not return a config")
	}
}

func TestValidWizardDomain(t *testing.T) {
	if !validWizardDomain("llm.example.com.") || !validWizardDomain("a.b") {
		t.Fatal("expected valid hostnames")
	}
	for _, bad := range []string{"", "localhost", "llm.example.com/x", "-bad.example.com", "llm.example.com:443"} {
		if validWizardDomain(bad) {
			t.Fatalf("accepted %q", bad)
		}
	}
}
