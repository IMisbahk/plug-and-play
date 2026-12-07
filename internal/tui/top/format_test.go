package top

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/x/ansi"
)

func TestFormatDuration(t *testing.T) {
	cases := []struct {
		in   time.Duration
		want string
	}{
		{0, "—"},
		{-time.Millisecond, "—"},
		{250 * time.Microsecond, "250µs"},
		{12 * time.Millisecond, "12ms"},
		{1500 * time.Millisecond, "1.50s"},
		{90 * time.Second, "1m30s"},
		{2*time.Hour + 5*time.Minute, "2h05m"},
	}
	for _, tc := range cases {
		if got := formatDuration(tc.in); got != tc.want {
			t.Errorf("formatDuration(%s) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestFormatCountBytesPctRate(t *testing.T) {
	if got := formatCount(1234567); got != "1,234,567" {
		t.Fatalf("formatCount = %q", got)
	}
	if got := formatCount(-1200); got != "-1,200" {
		t.Fatalf("negative count = %q", got)
	}
	if got := formatBytes(1536); got != "2KiB" {
		t.Fatalf("formatBytes KiB = %q", got)
	}
	if got := formatBytes(5 << 30); got != "5.0GiB" {
		t.Fatalf("formatBytes GiB = %q", got)
	}
	if got := formatPct(math.NaN()); got != "0.0%" {
		t.Fatalf("NaN pct = %q", got)
	}
	if got := formatPct(12.34); got != "12.3%" {
		t.Fatalf("pct = %q", got)
	}
	if got := formatRate(math.Inf(1)); got != "0.0 tok/s" {
		t.Fatalf("inf rate = %q", got)
	}
	if got := formatFloat(math.NaN()); got != "—" {
		t.Fatalf("NaN float = %q", got)
	}
	if got := formatClock(time.Time{}); got != "—" {
		t.Fatalf("zero clock = %q", got)
	}
	at := time.Date(2026, 12, 8, 15, 4, 5, 0, time.UTC)
	if got := formatClock(at); got != "15:04:05" {
		t.Fatalf("clock = %q", got)
	}
}

func TestGaugeTruncatePadAndClip(t *testing.T) {
	full := gauge(1, 4)
	if full != "████" {
		t.Fatalf("full gauge = %q", full)
	}
	empty := gauge(math.NaN(), 4)
	if empty != "░░░░" {
		t.Fatalf("empty gauge = %q", empty)
	}
	if got := truncate("abcdef", 4); got != "abc…" {
		t.Fatalf("truncate = %q", got)
	}
	if got := pad("ab", 4); ansi.StringWidth(got) != 4 || got != "ab  " {
		t.Fatalf("pad = %q", got)
	}
	if got := padLeft("ab", 4); got != "  ab" {
		t.Fatalf("padLeft = %q", got)
	}
	clipped := clipBlock("one\ntwo\nthree", 2, 2)
	lines := strings.Split(clipped, "\n")
	if len(lines) != 2 || lines[0] != "on" || lines[1] != "tw" {
		t.Fatalf("clip = %#v", lines)
	}
}

func TestRedactSecrets(t *testing.T) {
	in := "key sk-pnp-testsecret token hf_abcdefgh bearer Bearer supersecret"
	got := redactSecrets(in)
	if strings.Contains(got, "testsecret") || strings.Contains(got, "abcdefgh") || strings.Contains(got, "supersecret") {
		t.Fatalf("secret leaked: %q", got)
	}
	if !strings.Contains(got, "sk-pnp-••••") || !strings.Contains(got, "hf_••••") || !strings.Contains(got, "Bearer ••••") {
		t.Fatalf("redaction markers missing: %q", got)
	}
	if redactSecrets("skill and prefix") != "skill and prefix" {
		t.Fatal("redaction changed an ordinary word")
	}
}

func TestTabWindowAndRequestMath(t *testing.T) {
	if TabOverview.Label() != "OVERVIEW" || TabLogs.String() != "logs" {
		t.Fatalf("tab labels = %s %s", TabOverview.Label(), TabLogs.String())
	}
	if Tab(99).String() != "unknown" || Tab(99).Label() != "UNKNOWN" {
		t.Fatal("unknown tab label mismatch")
	}
	if Window5m.Next() != Window1h || Window1h.Next() != WindowAll || WindowAll.Next() != Window5m {
		t.Fatal("window cycle is not 5m -> 1h -> all")
	}
	if Window(99).String() != "all" || Window(99).Next() != Window5m {
		t.Fatal("unknown window did not fall back safely")
	}
	req := RequestRecord{TokOut: 30, Latency: 2 * time.Second}
	if req.TokPerSec() != 15 {
		t.Fatalf("tok/s = %v", req.TokPerSec())
	}
	if (RequestRecord{}).TokPerSec() != 0 {
		t.Fatal("empty request should report 0 tok/s")
	}
	info := ProxyInfo{Upstreams: []Upstream{{Healthy: true}, {Healthy: false}, {Healthy: true}}}
	if info.HealthyUpstreams() != 2 {
		t.Fatalf("healthy = %d", info.HealthyUpstreams())
	}
	if (Snapshot{}).PercentilesFor(Window1h).Requests != 0 {
		t.Fatal("missing window should be a zero percentile set")
	}
}

func TestMintedKeyJSONOmitsSecret(t *testing.T) {
	payload, err := json.Marshal(MintedKey{
		KeyRecord: KeyRecord{ID: "key_1", Name: "laptop", Prefix: "sk-pnp-abcd…"},
		Secret:    "sk-pnp-testsecret",
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(payload), "testsecret") || strings.Contains(string(payload), "Secret") {
		t.Fatalf("secret present in JSON: %s", payload)
	}
	if !strings.Contains(string(payload), "laptop") {
		t.Fatalf("name missing: %s", payload)
	}
}
