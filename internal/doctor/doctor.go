// Package doctor runs bounded, concurrent readiness diagnostics for a pnp node.
//
// Every diagnostic is expressed as a Check whose only inputs are injected
// functions. This keeps the package decoupled from the hardware, proxy, and
// deployment packages while still letting the CLI compose real probes.
package doctor

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"time"
)

// Status is the severity of a completed diagnostic.
type Status string

const (
	StatusOK   Status = "ok"
	StatusWarn Status = "warn"
	StatusFail Status = "fail"
	StatusSkip Status = "skip"
)

// Outcome is the result a check reports when it does not return an error.
type Outcome struct {
	Status Status
	Detail string
	Remedy string
}

// Check is a single diagnostic. Timeout bounds one execution; zero uses the
// Doctor default.
type Check struct {
	ID      string
	Title   string
	Timeout time.Duration
	Run     func(ctx context.Context) (Outcome, error)
}

// Result is the serializable result of one check.
type Result struct {
	ID         string `json:"id"`
	Title      string `json:"title"`
	Status     Status `json:"status"`
	Detail     string `json:"detail,omitempty"`
	Remedy     string `json:"remedy,omitempty"`
	Error      string `json:"error,omitempty"`
	DurationMS int64  `json:"duration_ms"`
}

// Report is a deterministic, ordered snapshot of all diagnostics.
type Report struct {
	GeneratedAt time.Time `json:"generated_at"`
	Checks      []Result  `json:"checks"`
	OK          bool      `json:"ok"`
	Passed      int       `json:"passed"`
	Warnings    int       `json:"warnings"`
	Failures    int       `json:"failures"`
	Skipped     int       `json:"skipped"`
}

// Doctor executes a list of checks with bounded concurrency.
type Doctor struct {
	Checks      []Check
	Concurrency int
	Timeout     time.Duration
	Now         func() time.Time
	Redactor    *Redactor
}

// DefaultConcurrency is used when Doctor.Concurrency is not positive.
const DefaultConcurrency = 6

// DefaultTimeout bounds a single check when neither the check nor the Doctor
// declares one.
const DefaultTimeout = 5 * time.Second

// Validate rejects checks that cannot be reported unambiguously.
func (d *Doctor) Validate() error {
	seen := make(map[string]struct{}, len(d.Checks))
	for i, c := range d.Checks {
		if strings.TrimSpace(c.ID) == "" {
			return fmt.Errorf("doctor: check %d has an empty id", i)
		}
		if strings.TrimSpace(c.Title) == "" {
			return fmt.Errorf("doctor: check %q has an empty title", c.ID)
		}
		if c.Run == nil {
			return fmt.Errorf("doctor: check %q has no run function", c.ID)
		}
		if _, ok := seen[c.ID]; ok {
			return fmt.Errorf("doctor: duplicate check id %q", c.ID)
		}
		seen[c.ID] = struct{}{}
	}
	return nil
}

// Run executes every check. Results always follow the declared check order,
// even though checks execute concurrently. A panicking check is reported as a
// failure instead of crashing the program.
func (d *Doctor) Run(ctx context.Context) Report {
	now := d.Now
	if now == nil {
		now = time.Now
	}
	report := Report{GeneratedAt: now().UTC(), Checks: make([]Result, len(d.Checks))}
	if len(d.Checks) == 0 {
		report.OK = true
		return report
	}

	limit := d.Concurrency
	if limit <= 0 {
		limit = DefaultConcurrency
	}
	if limit > len(d.Checks) {
		limit = len(d.Checks)
	}
	sem := make(chan struct{}, limit)
	var wg sync.WaitGroup
	for i := range d.Checks {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			report.Checks[i] = d.runOne(ctx, d.Checks[i])
		}(i)
	}
	wg.Wait()

	for _, r := range report.Checks {
		switch r.Status {
		case StatusFail:
			report.Failures++
		case StatusWarn:
			report.Warnings++
		case StatusSkip:
			report.Skipped++
		default:
			report.Passed++
		}
	}
	report.OK = report.Failures == 0
	return report
}

func (d *Doctor) runOne(parent context.Context, check Check) Result {
	timeout := check.Timeout
	if timeout <= 0 {
		timeout = d.Timeout
	}
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	start := time.Now()
	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()

	out, err := safeRun(ctx, check.Run)
	if err == nil && ctx.Err() != nil {
		err = ctx.Err()
	}
	res := Result{
		ID:         check.ID,
		Title:      check.Title,
		Status:     out.Status,
		Detail:     out.Detail,
		Remedy:     out.Remedy,
		DurationMS: time.Since(start).Milliseconds(),
	}
	if res.Status == "" {
		if err != nil {
			res.Status = StatusFail
		} else {
			res.Status = StatusOK
		}
	}
	if err != nil {
		res.Error = err.Error()
		if res.Status != StatusWarn && res.Status != StatusSkip {
			res.Status = StatusFail
		}
	}
	r := d.Redactor
	if r == nil {
		r = DefaultRedactor
	}
	res.Detail = sanitizeText(r.Redact(res.Detail))
	res.Remedy = sanitizeText(r.Redact(res.Remedy))
	res.Error = sanitizeText(r.Redact(res.Error))
	return res
}

func safeRun(ctx context.Context, run func(context.Context) (Outcome, error)) (out Outcome, err error) {
	defer func() {
		if p := recover(); p != nil {
			out = Outcome{Status: StatusFail, Detail: "diagnostic panicked"}
			err = fmt.Errorf("doctor: panic: %v", p)
		}
	}()
	return run(ctx)
}

// JSON encodes the report as indented JSON without ANSI escapes.
func (r Report) JSON() ([]byte, error) {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("doctor: encode report: %w", err)
	}
	return append(b, '\n'), nil
}

// Failed reports whether any check failed.
func (r Report) Failed() bool { return r.Failures > 0 }

// Redactor removes credentials from diagnostic text. The zero value and a nil
// pointer are safe to use.
type Redactor struct {
	secrets []string
}

var defaultPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)bearer\s+[A-Za-z0-9._~+/=-]+`),
	regexp.MustCompile(`sk-pnp-[A-Za-z0-9._~-]+`),
	regexp.MustCompile(`(?i)\bhf_token\s*[:=]\s*["']?[^"'&\s,}]+`),
	regexp.MustCompile(`(?i)\bapi[_-]?key\s*[:=]\s*["']?[^"'&\s,}]+`),
	regexp.MustCompile(`(?i)\baccess[_-]?token\s*[:=]\s*["']?[^"'&\s,}]+`),
}

// DefaultRedactor catches common credential shapes.
var DefaultRedactor = &Redactor{}

// NewRedactor additionally redacts exact secret values (longest first).
func NewRedactor(secrets ...string) *Redactor {
	cp := make([]string, 0, len(secrets))
	for _, s := range secrets {
		if len(strings.TrimSpace(s)) >= 4 {
			cp = append(cp, s)
		}
	}
	// Longest first so a prefix of a longer secret cannot be partially
	// replaced before the full value is matched.
	for i := 1; i < len(cp); i++ {
		for j := i; j > 0 && len(cp[j]) > len(cp[j-1]); j-- {
			cp[j], cp[j-1] = cp[j-1], cp[j]
		}
	}
	return &Redactor{secrets: cp}
}

// Redact removes registered secrets and credential-shaped substrings.
func (r *Redactor) Redact(s string) string {
	if s == "" {
		return s
	}
	if r != nil {
		for _, secret := range r.secrets {
			s = strings.ReplaceAll(s, secret, "[REDACTED]")
		}
	}
	for _, re := range defaultPatterns {
		s = re.ReplaceAllStringFunc(s, func(match string) string {
			switch {
			case strings.HasPrefix(strings.ToLower(match), "bearer"):
				return "Bearer [REDACTED]"
			case strings.HasPrefix(match, "sk-pnp-"):
				return "sk-pnp-[REDACTED]"
			default:
				key, _, _ := strings.Cut(match, "=")
				if key == match {
					key, _, _ = strings.Cut(match, ":")
				}
				return strings.TrimSpace(key) + "=[REDACTED]"
			}
		})
	}
	return s
}
