package doctor

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func fixedNow() time.Time { return time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC) }

func okCheck(id string) Check {
	return Check{ID: id, Title: id, Run: func(context.Context) (Outcome, error) {
		return Outcome{Status: StatusOK, Detail: "fine"}, nil
	}}
}

func TestRunPreservesOrderAndBoundsConcurrency(t *testing.T) {
	var inFlight, maxFlight int32
	mk := func(id string) Check {
		return Check{ID: id, Title: id, Run: func(context.Context) (Outcome, error) {
			cur := atomic.AddInt32(&inFlight, 1)
			for {
				old := atomic.LoadInt32(&maxFlight)
				if cur <= old || atomic.CompareAndSwapInt32(&maxFlight, old, cur) {
					break
				}
			}
			defer atomic.AddInt32(&inFlight, -1)
			time.Sleep(10 * time.Millisecond)
			return Outcome{Status: StatusOK, Detail: id}, nil
		}}
	}
	d := &Doctor{
		Checks:      []Check{mk("a"), mk("b"), mk("c"), mk("d"), mk("e"), mk("f")},
		Concurrency: 2,
		Now:         fixedNow,
	}
	report := d.Run(context.Background())
	if got := atomic.LoadInt32(&maxFlight); got > 2 {
		t.Fatalf("max in-flight = %d, want <= 2", got)
	}
	if len(report.Checks) != 6 {
		t.Fatalf("got %d checks", len(report.Checks))
	}
	want := []string{"a", "b", "c", "d", "e", "f"}
	for i, r := range report.Checks {
		if r.ID != want[i] {
			t.Fatalf("check %d = %q, want %q", i, r.ID, want[i])
		}
		if r.Status != StatusOK {
			t.Fatalf("check %q status = %q", r.ID, r.Status)
		}
	}
	if !report.OK || report.Passed != 6 || report.Failures != 0 {
		t.Fatalf("unexpected aggregate: %+v", report)
	}
	if !report.GeneratedAt.Equal(fixedNow()) {
		t.Fatalf("GeneratedAt = %v", report.GeneratedAt)
	}
}

func TestRunHonorsPerCheckTimeout(t *testing.T) {
	d := &Doctor{Checks: []Check{{
		ID:      "slow",
		Title:   "slow",
		Timeout: 10 * time.Millisecond,
		Run: func(ctx context.Context) (Outcome, error) {
			<-ctx.Done()
			return Outcome{}, ctx.Err()
		},
	}}}
	report := d.Run(context.Background())
	if report.Checks[0].Status != StatusFail || report.Failures != 1 {
		t.Fatalf("unexpected result: %+v", report.Checks[0])
	}
	if !strings.Contains(report.Checks[0].Error, "deadline") {
		t.Fatalf("error = %q", report.Checks[0].Error)
	}
}

func TestRunRecoversPanic(t *testing.T) {
	d := &Doctor{Checks: []Check{{
		ID: "boom", Title: "boom",
		Run: func(context.Context) (Outcome, error) { panic("explode") },
	}}}
	report := d.Run(context.Background())
	if report.Checks[0].Status != StatusFail {
		t.Fatalf("status = %q", report.Checks[0].Status)
	}
	if !strings.Contains(report.Checks[0].Error, "explode") {
		t.Fatalf("error = %q", report.Checks[0].Error)
	}
}

func TestRunRedactsSecrets(t *testing.T) {
	const secret = "sk-pnp-supersecretvalue"
	d := &Doctor{
		Checks: []Check{{
			ID: "auth", Title: "auth",
			Run: func(context.Context) (Outcome, error) {
				return Outcome{Status: StatusFail, Detail: "Authorization: Bearer " + secret}, context.DeadlineExceeded
			},
		}},
		Redactor: NewRedactor(secret),
	}
	report := d.Run(context.Background())
	raw := report.Checks[0].Detail + report.Checks[0].Error
	if strings.Contains(raw, secret) || strings.Contains(raw, "supersecretvalue") {
		t.Fatalf("secret leaked: %q", raw)
	}
	b, err := report.JSON()
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "supersecretvalue") {
		t.Fatalf("secret leaked through JSON: %s", b)
	}
	var decoded Report
	if err := json.Unmarshal(b, &decoded); err != nil {
		t.Fatalf("report JSON invalid: %v", err)
	}
}

func TestRunCountsWarningsAndSkips(t *testing.T) {
	d := &Doctor{Checks: []Check{
		okCheck("ok"),
		{ID: "warn", Title: "warn", Run: func(context.Context) (Outcome, error) {
			return Outcome{Status: StatusWarn, Detail: "meh"}, nil
		}},
		{ID: "fail", Title: "fail", Run: func(context.Context) (Outcome, error) {
			return Outcome{}, context.Canceled
		}},
		{ID: "skip", Title: "skip", Run: func(context.Context) (Outcome, error) {
			return Outcome{Status: StatusSkip}, nil
		}},
	}}
	report := d.Run(context.Background())
	if report.Passed != 1 || report.Warnings != 1 || report.Failures != 1 || report.Skipped != 1 {
		t.Fatalf("unexpected counts: %+v", report)
	}
	if report.OK || !report.Failed() {
		t.Fatalf("report OK/failed mismatch: %+v", report)
	}
}

func TestRunEmptyReportIsOK(t *testing.T) {
	d := &Doctor{Now: fixedNow}
	report := d.Run(context.Background())
	if !report.OK || len(report.Checks) != 0 {
		t.Fatalf("unexpected report: %+v", report)
	}
}

func TestValidate(t *testing.T) {
	good := &Doctor{Checks: []Check{okCheck("a")}}
	if err := good.Validate(); err != nil {
		t.Fatalf("valid doctor rejected: %v", err)
	}
	cases := []struct {
		name string
		d    *Doctor
	}{
		{"empty id", &Doctor{Checks: []Check{{ID: "", Title: "x", Run: func(context.Context) (Outcome, error) { return Outcome{}, nil }}}}},
		{"empty title", &Doctor{Checks: []Check{{ID: "x", Title: "", Run: func(context.Context) (Outcome, error) { return Outcome{}, nil }}}}},
		{"nil run", &Doctor{Checks: []Check{{ID: "x", Title: "x"}}}},
		{"duplicate", &Doctor{Checks: []Check{okCheck("x"), okCheck("x")}}},
	}
	for _, tc := range cases {
		if err := tc.d.Validate(); err == nil {
			t.Fatalf("%s: expected error", tc.name)
		}
	}
}

func TestRenderIsPlainWithoutATTY(t *testing.T) {
	const secret = "sk-pnp-rendersecret"
	d := &Doctor{
		Now: fixedNow,
		Checks: []Check{{
			ID: "gpu", Title: "GPU",
			Run: func(context.Context) (Outcome, error) {
				return Outcome{Status: StatusWarn, Detail: "vram \x1b[31m" + secret + "\x1b[0m"}, nil
			},
		}},
		Redactor: NewRedactor(secret),
	}
	report := d.Run(context.Background())
	styled := false
	got, err := report.Render(false, nil, nil, func(Status, string) string {
		styled = true
		return "\x1b[32mstyled\x1b[0m"
	})
	if err != nil {
		t.Fatal(err)
	}
	if styled {
		t.Fatal("style function ran without a terminal")
	}
	if strings.Contains(got, "\x1b") || strings.Contains(got, secret) {
		t.Fatalf("unsafe text: %q", got)
	}
	if !strings.Contains(got, "warn") || !strings.Contains(got, "[REDACTED]") {
		t.Fatalf("text = %q", got)
	}
	js, err := report.Render(true, nil, nil, func(Status, string) string {
		t.Fatal("style function ran for JSON output")
		return ""
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(js, "\x1b") || strings.Contains(js, secret) || !strings.HasPrefix(js, "{") {
		t.Fatalf("json = %s", js)
	}
}

func TestInteractiveRequiresTerminal(t *testing.T) {
	if Interactive(true, os.Stdin, os.Stdout) {
		t.Fatal("JSON output was treated as interactive")
	}
	if Interactive(false, nil, os.Stdout) || Interactive(false, os.Stdin, nil) {
		t.Fatal("nil files were treated as interactive")
	}
}

func TestParentCancelFailsCheck(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	d := &Doctor{Checks: []Check{{
		ID: "late", Title: "late",
		Run: func(context.Context) (Outcome, error) {
			return Outcome{Status: StatusOK, Detail: "ignored"}, nil
		},
	}}}
	report := d.Run(ctx)
	if report.Checks[0].Status != StatusFail || !strings.Contains(report.Checks[0].Error, "cancel") {
		t.Fatalf("canceled parent = %+v", report.Checks[0])
	}
}

func TestRedactor(t *testing.T) {
	r := NewRedactor("abcdef123456")
	cases := []struct {
		in      string
		mustNot string
		must    string
	}{
		{"token abcdef123456 here", "abcdef123456", "[REDACTED]"},
		{"Authorization: Bearer tok_123", "tok_123", "Bearer [REDACTED]"},
		{"key sk-pnp-abcDEF_123", "abcDEF_123", "sk-pnp-[REDACTED]"},
		{"HF_TOKEN=hf_secret", "hf_secret", "HF_TOKEN=[REDACTED]"},
		{"api_key=abc", "abc", "api_key=[REDACTED]"},
		{"access_token: xyz", "xyz", "access_token=[REDACTED]"},
		{"nothing to hide", "", "nothing to hide"},
	}
	for _, tc := range cases {
		got := r.Redact(tc.in)
		if tc.mustNot != "" && strings.Contains(got, tc.mustNot) {
			t.Fatalf("Redact(%q) = %q, still contains %q", tc.in, got, tc.mustNot)
		}
		if !strings.Contains(got, tc.must) {
			t.Fatalf("Redact(%q) = %q, want substring %q", tc.in, got, tc.must)
		}
	}
	var nilRedactor *Redactor
	if got := nilRedactor.Redact("sk-pnp-abc"); strings.Contains(got, "abc") {
		t.Fatalf("nil redactor leaked: %q", got)
	}
}
