package tui

import (
	"context"
	"fmt"
	"net"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/huh/v2"

	"github.com/IMisbahk/plug-and-play/internal/config"
)

// DNSResolver resolves a public hostname. It is kept local to the TUI so the
// wizard does not depend on the deploy package and tests can inject fakes.
type DNSResolver interface {
	LookupHost(ctx context.Context, host string) ([]string, error)
}

// DNSResolverFunc adapts a function to DNSResolver.
type DNSResolverFunc func(ctx context.Context, host string) ([]string, error)

// LookupHost implements DNSResolver.
func (f DNSResolverFunc) LookupHost(ctx context.Context, host string) ([]string, error) {
	return f(ctx, host)
}

type netDNSResolver struct{}

func (netDNSResolver) LookupHost(ctx context.Context, host string) ([]string, error) {
	return net.DefaultResolver.LookupHost(ctx, host)
}

// WizardDNSResultMsg carries a completed DNS check back to the wizard.
type WizardDNSResultMsg struct {
	Host  string
	Addrs []string
	Err   error
}

type wizardSpinTickMsg struct{}

type wizardPhase int

const (
	wizardPhaseForm wizardPhase = iota
	wizardPhaseDNS
	wizardPhaseDNSError
	wizardPhaseDone
	wizardPhaseAborted
)

// WizardOptions configures the interactive `pnp init` wizard.
type WizardOptions struct {
	Theme    Theme
	Dark     bool
	Width    int
	Height   int
	Local    bool
	Domain   string
	Model    string
	HFToken  string
	Models   []string
	DNS      DNSResolver
	SkipDNS  bool
	LookupTO time.Duration
}

type wizardFill struct {
	local       bool
	domain      string
	modelChoice string
	hfToken     string
}

// WizardModel is the huh v2 setup wizard with a live, retryable DNS gate.
type WizardModel struct {
	theme    Theme
	dark     bool
	width    int
	height   int
	phase    wizardPhase
	form     *huh.Form
	dns      DNSResolver
	skipDNS  bool
	lookupTO time.Duration

	fields *wizardFill
	models []string

	attempts    int
	dnsAddrs    []string
	dnsErr      error
	dnsVerified bool
	dnsSkipped  bool
	frame       int
	quitting    bool
}

const wizardSpinTickRate = 90 * time.Millisecond

var wizardFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

// NewWizardModel builds the setup wizard. The returned model does not touch the
// network; DNS lookups only run through the Init/submit command.
func NewWizardModel(opts WizardOptions) WizardModel {
	theme := opts.Theme
	huhDark := opts.Dark
	if theme.Title.Value() == "" && theme.Muted.Value() == "" && theme.Accent.Value() == "" {
		// An unset Dark flag means "follow the shared dark default", matching
		// the other views. Callers that pass an explicit Theme keep it.
		huhDark = true
		theme = NewTheme(true)
	}
	width, height := opts.Width, opts.Height
	if width <= 0 {
		width = 84
	}
	if height <= 0 {
		height = 26
	}
	models := opts.Models
	if len(models) == 0 {
		models = []string{
			"Qwen4-35B-A3B-abliterated · IQ4_XS",
			"Qwen3.8-27B-abliterated · IQ4_XS",
			"Gemma-4-26B-A4B-abliterated · IQ4_XS",
			"Qwen3.5-9B-abliterated · IQ4_XS",
		}
	}
	modelChoice := opts.Model
	if modelChoice == "" {
		modelChoice = models[0]
	}

	resolver := opts.DNS
	if resolver == nil {
		resolver = netDNSResolver{}
	}
	m := WizardModel{
		theme:    theme,
		dark:     huhDark,
		width:    width,
		height:   height,
		dns:      resolver,
		skipDNS:  opts.SkipDNS,
		lookupTO: opts.LookupTO,
		fields: &wizardFill{
			local:       opts.Local,
			domain:      opts.Domain,
			modelChoice: modelChoice,
			hfToken:     opts.HFToken,
		},
		models: append([]string(nil), models...),
	}
	if m.lookupTO <= 0 {
		m.lookupTO = 5 * time.Second
	}
	m.form = m.buildForm()
	return m
}

func (m *WizardModel) buildForm() *huh.Form {
	domainField := huh.NewInput().
		Key("domain").
		Title("Public domain").
		Description("Point an A/AAAA record at this host (ignored in local-only mode).").
		Placeholder("llm.example.com").
		CharLimit(253).
		Value(&m.fields.domain).
		Validate(func(value string) error {
			if m.fields.local && strings.TrimSpace(value) == "" {
				return nil
			}
			if !validWizardDomain(value) {
				return fmt.Errorf("enter a valid DNS hostname such as llm.example.com")
			}
			return nil
		})

	modelField := huh.NewSelect[string]().
		Key("model").
		Title("Primary model").
		Description("The catalog enforces the IQ4_XS intelligence floor.").
		Options(huh.NewOptions(m.models...)...).
		Value(&m.fields.modelChoice).
		Height(coreMinInt(len(m.models), 6))

	tokenField := huh.NewInput().
		Key("hf_token").
		Title("Hugging Face token (optional)").
		Description("Stored with 0600 permissions and never rendered in logs or JSON.").
		EchoMode(huh.EchoModePassword).
		Value(&m.fields.hfToken)

	localField := huh.NewConfirm().
		Key("local").
		Title("Local-only mode?").
		Description("Skip DNS and Caddy; bind the proxy to 127.0.0.1:8081.").
		Affirmative("Yes, local only").
		Negative("No, deploy HTTPS").
		Value(&m.fields.local)

	form := huh.NewForm(
		huh.NewGroup(
			huh.NewNote().
				Title("Deploy a tuned LLM node").
				Description("A few answers, then pnp probes hardware, solves flags, and starts the stack."),
			localField,
			domainField,
			modelField,
			tokenField,
		),
	)
	form.WithTheme(wizardHuhTheme(m.theme, m.dark))
	form.WithWidth(m.width)
	form.WithHeight(m.height)
	return form
}

// Init starts the form.
func (m WizardModel) Init() tea.Cmd { return m.form.Init() }

// Update implements tea.Model.
func (m WizardModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = coreMaxInt(48, msg.Width)
		m.height = coreMaxInt(12, msg.Height)
		m.form.WithWidth(m.width).WithHeight(m.height)
		return m, nil

	case wizardSpinTickMsg:
		if m.phase == wizardPhaseDNS {
			m.frame++
			return m, wizardSpinTickCmd()
		}
		return m, nil

	case WizardDNSResultMsg:
		if m.phase != wizardPhaseDNS {
			return m, nil
		}
		if msg.Host != "" && !strings.EqualFold(msg.Host, m.fields.domain) {
			return m, nil
		}
		m.attempts++
		if msg.Err != nil {
			m.dnsErr = msg.Err
			m.dnsAddrs = nil
			m.phase = wizardPhaseDNSError
			return m, nil
		}
		if len(msg.Addrs) == 0 {
			m.dnsErr = fmt.Errorf("no A/AAAA records returned")
			m.phase = wizardPhaseDNSError
			return m, nil
		}
		m.dnsAddrs = append([]string(nil), msg.Addrs...)
		m.dnsErr = nil
		m.dnsVerified = true
		m.phase = wizardPhaseDone
		return m, nil

	case tea.KeyPressMsg:
		switch m.phase {
		case wizardPhaseDNS:
			if msg.String() == "esc" || msg.String() == "ctrl+c" {
				m.phase = wizardPhaseAborted
				m.quitting = true
				return m, tea.Quit
			}
			return m, nil
		case wizardPhaseDNSError:
			switch msg.String() {
			case "r":
				m.phase = wizardPhaseDNS
				m.dnsErr = nil
				return m, tea.Batch(m.verifyDNSCmd(), wizardSpinTickCmd())
			case "s":
				m.dnsSkipped = true
				m.phase = wizardPhaseDone
				return m, nil
			case "esc", "ctrl+c":
				m.phase = wizardPhaseAborted
				m.quitting = true
				return m, tea.Quit
			}
			return m, nil
		case wizardPhaseDone:
			if msg.String() == "enter" || msg.String() == "esc" || msg.String() == "ctrl+c" {
				m.quitting = true
				return m, tea.Quit
			}
			return m, nil
		}
	}

	if m.phase != wizardPhaseForm {
		return m, nil
	}

	updated, cmd := m.form.Update(msg)
	if form, ok := updated.(*huh.Form); ok {
		m.form = form
	}
	switch m.form.State {
	case huh.StateCompleted:
		if dnsCmd := m.submit(); dnsCmd != nil {
			return m, dnsCmd
		}
		return m, nil
	case huh.StateAborted:
		m.phase = wizardPhaseAborted
		m.quitting = true
		return m, tea.Quit
	}
	return m, cmd
}

func (m *WizardModel) submit() tea.Cmd {
	if !m.fields.local && !validWizardDomain(m.fields.domain) {
		m.dnsErr = fmt.Errorf("enter a valid DNS hostname such as llm.example.com")
		m.phase = wizardPhaseDNSError
		return nil
	}
	if m.fields.local {
		m.dnsSkipped = false
		m.phase = wizardPhaseDone
		return nil
	}
	if m.skipDNS || m.dns == nil {
		m.dnsSkipped = true
		m.phase = wizardPhaseDone
		return nil
	}
	m.phase = wizardPhaseDNS
	m.attempts = 0
	m.dnsErr = nil
	return tea.Batch(m.verifyDNSCmd(), wizardSpinTickCmd())
}

func (m WizardModel) verifyDNSCmd() tea.Cmd {
	host := strings.TrimSpace(m.fields.domain)
	resolver := m.dns
	timeout := m.lookupTO
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		addrs, err := resolver.LookupHost(ctx, host)
		return WizardDNSResultMsg{Host: host, Addrs: addrs, Err: err}
	}
}

func wizardSpinTickCmd() tea.Cmd {
	return tea.Tick(wizardSpinTickRate, func(time.Time) tea.Msg { return wizardSpinTickMsg{} })
}

// View implements tea.Model.
func (m WizardModel) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "pnp · Initialize"
	return v
}

// Result returns the collected configuration once the wizard is done.
func (m WizardModel) Result() (config.Config, bool) {
	if m.phase != wizardPhaseDone {
		return config.Config{}, false
	}
	return config.Config{
		Domain:         strings.TrimSpace(m.fields.domain),
		Local:          m.fields.local,
		Model:          m.fields.modelChoice,
		HFToken:        m.fields.hfToken,
		InternalAPIKey: "",
	}, true
}

// Done reports whether the wizard reached its summary screen.
func (m WizardModel) Done() bool { return m.phase == wizardPhaseDone }

// Quitting reports whether the wizard asked to exit.
func (m WizardModel) Quitting() bool { return m.quitting }

// DNSSkipped reports that the public-DNS gate was bypassed.
func (m WizardModel) DNSSkipped() bool { return m.dnsSkipped }

// DNSVerified reports a successful DNS resolution.
func (m WizardModel) DNSVerified() bool { return m.dnsVerified }

// Attempts returns the number of completed DNS attempts.
func (m WizardModel) Attempts() int { return m.attempts }

func (m WizardModel) render() string {
	var body string
	switch m.phase {
	case wizardPhaseDNS:
		frame := wizardFrames[m.frame%len(wizardFrames)]
		body = m.theme.Title.Render("Verifying DNS") + "\n\n" +
			m.theme.Accent.Render(frame+" ") + "Resolving " + m.fields.domain + "\n" +
			m.theme.Muted.Render(fmt.Sprintf("Attempt %d · timeout %s", m.attempts+1, m.lookupTO)) + "\n\n" +
			m.theme.Muted.Render("A/AAAA records must point at this host before Caddy can issue TLS.")
	case wizardPhaseDNSError:
		errText := "dns check failed"
		if m.dnsErr != nil {
			errText = coreRedactSecrets(m.dnsErr.Error())
		}
		body = m.theme.Title.Render("DNS check failed") + "\n\n" +
			m.theme.Error.Render(errText) + "\n\n" +
			m.theme.Muted.Render(fmt.Sprintf("Attempts: %d", m.attempts)) + "\n" +
			m.theme.Muted.Render("Fix the record, then retry. You can skip and use local-only mode later.") + "\n\n" +
			m.theme.Accent.Render("r") + " retry   " +
			m.theme.Accent.Render("s") + " skip   " +
			m.theme.Accent.Render("esc") + " cancel"
	case wizardPhaseDone:
		body = m.renderSummary()
	case wizardPhaseAborted:
		body = m.theme.Warning.Render("Setup cancelled.")
	default:
		body = m.form.View()
		body += "\n\n" + m.theme.Muted.Render("tab/enter next · shift+tab back · ctrl+c cancel")
	}
	return m.theme.Border.Width(m.width).Padding(1, 2).Render(body)
}

func (m WizardModel) renderSummary() string {
	mode := "public HTTPS"
	if m.fields.local {
		mode = "local-only"
	}
	dns := m.theme.Success.Render("verified")
	switch {
	case m.fields.local:
		dns = m.theme.Muted.Render("not required")
	case m.dnsSkipped:
		dns = m.theme.Warning.Render("skipped")
	}
	token := m.theme.Muted.Render("not set")
	if m.fields.hfToken != "" {
		token = m.theme.Success.Render("stored (masked)")
	}
	lines := []string{
		m.theme.Title.Render("Ready to deploy"),
		"",
		"Mode      " + mode,
		"Domain    " + wizardValueOr(m.fields.domain, m.theme.Muted.Render("—")),
		"Model     " + m.fields.modelChoice,
		"HF token  " + token,
		"DNS       " + dns,
		"",
		m.theme.Muted.Render("enter close · pnp init will probe hardware and start the stack"),
	}
	return strings.Join(lines, "\n")
}

func wizardValueOr(value, fallback string) string {
	if strings.TrimSpace(value) == "" {
		return fallback
	}
	return value
}

func wizardHuhTheme(theme Theme, dark bool) huh.ThemeFunc {
	return func(isDark bool) *huh.Styles {
		styles := huh.ThemeCharm(dark || isDark)
		if c := theme.Accent.GetForeground(); c != nil {
			styles.Focused.Title = styles.Focused.Title.Foreground(c)
			styles.Focused.NoteTitle = styles.Focused.NoteTitle.Foreground(c)
			styles.Focused.SelectSelector = styles.Focused.SelectSelector.Foreground(c)
			styles.Focused.TextInput.Prompt = styles.Focused.TextInput.Prompt.Foreground(c)
			styles.Focused.FocusedButton = styles.Focused.FocusedButton.Background(c)
		}
		if c := theme.Error.GetForeground(); c != nil {
			styles.Focused.ErrorIndicator = styles.Focused.ErrorIndicator.Foreground(c)
			styles.Focused.ErrorMessage = styles.Focused.ErrorMessage.Foreground(c)
		}
		if c := theme.Success.GetForeground(); c != nil {
			styles.Focused.SelectedOption = styles.Focused.SelectedOption.Foreground(c)
			styles.Focused.SelectedPrefix = styles.Focused.SelectedPrefix.Foreground(c)
		}
		if c := theme.Muted.GetForeground(); c != nil {
			styles.Focused.Description = styles.Focused.Description.Foreground(c)
			styles.Focused.TextInput.Placeholder = styles.Focused.TextInput.Placeholder.Foreground(c)
		}
		if c := theme.Title.GetForeground(); c != nil {
			styles.Focused.Option = styles.Focused.Option.Foreground(c)
			styles.Focused.TextInput.Text = styles.Focused.TextInput.Text.Foreground(c)
		}
		return styles
	}
}

func validWizardDomain(value string) bool {
	value = strings.TrimSpace(strings.TrimSuffix(value, "."))
	if value == "" || len(value) > 253 {
		return false
	}
	if strings.ContainsAny(value, "/:@ ") {
		return false
	}
	labels := strings.Split(value, ".")
	if len(labels) < 2 {
		return false
	}
	for _, label := range labels {
		if label == "" || len(label) > 63 {
			return false
		}
		if strings.HasPrefix(label, "-") || strings.HasSuffix(label, "-") {
			return false
		}
		for _, r := range label {
			if (r < 'a' || r > 'z') && (r < 'A' || r > 'Z') && (r < '0' || r > '9') && r != '-' {
				return false
			}
		}
	}
	return true
}
