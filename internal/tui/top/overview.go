package top

import (
	"fmt"
	"strings"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/IMisbahk/plug-and-play/internal/tui"
)

// panel renders a bordered titled panel that fits inside totalWidth.
func (m *Model) panel(title, body string, totalWidth int) string {
	inner := contentWidth(m.styles.panel, totalWidth)
	content := m.styles.panelHead.Render(title)
	if body != "" {
		content += "\n" + body
	}
	return m.styles.panel.Width(inner).Render(content)
}

// panelBody clips each body line to the panel's content width.
func (m *Model) panelBody(body string, totalWidth int) string {
	return clipWidth(body, contentWidth(m.styles.panel, totalWidth))
}

// contentWidth is the text width that keeps a style's border and padding
// inside totalWidth. Lip Gloss Width is the content box; the frame is extra.
func contentWidth(style lipgloss.Style, totalWidth int) int {
	inner := totalWidth - style.GetHorizontalFrameSize()
	if inner < 1 {
		return 1
	}
	return inner
}

func clipWidth(s string, width int) string {
	lines := strings.Split(s, "\n")
	for i, line := range lines {
		lines[i] = ansi.Truncate(line, maxInt(0, width), "")
	}
	return strings.Join(lines, "\n")
}

func (m *Model) renderOverview(width, height int) string {
	blocks := []string{m.runtimePanel(width)}
	used := lipgloss.Height(blocks[0])
	avail := height - used

	const chartPanelHeight = chartHeight + 3
	if avail >= chartPanelHeight+4 {
		chart := m.chartPanel(width)
		blocks = append(blocks, chart)
		avail -= lipgloss.Height(chart)
	}

	if avail >= 4 {
		lines := minInt(4, maxInt(1, avail-3))
		blocks = append(blocks, m.latencyPanel(width, lines))
	}

	return clipBlock(lipgloss.JoinVertical(lipgloss.Left, blocks...), width, height)
}

func (m *Model) runtimePanel(width int) string {
	if !m.received {
		if m.err != nil {
			return m.panel("Runtime", m.panelBody(m.styles.danger.Render("proxy unreachable — retrying every "+formatDuration(m.opts.PollInterval)), width), width)
		}
		return m.panel("Runtime", m.panelBody(m.styles.muted.Render("No telemetry yet — connect a proxy with `pnp proxy`."), width), width)
	}

	proxyAddr := m.snap.Proxy.Addr
	if proxyAddr == "" {
		proxyAddr = "127.0.0.1:8081"
	}
	live := m.styles.badge(true).Render("● live")
	upstreams := "upstreams —"
	if len(m.snap.Proxy.Upstreams) > 0 {
		upstreams = fmt.Sprintf("upstreams %d/%d", m.snap.Proxy.HealthyUpstreams(), len(m.snap.Proxy.Upstreams))
	}
	uptime := "up —"
	if m.snap.Proxy.Uptime > 0 {
		uptime = "up " + formatDuration(m.snap.Proxy.Uptime)
	}
	line1 := label3(m.styles, "proxy", proxyAddr, live) + "   " + upstreams + "   " + uptime

	worker := "worker  —"
	if m.snap.Worker.Model != "" || m.snap.Worker.Addr != "" {
		ready := m.styles.badge(m.snap.Worker.Healthy).Render("● ready")
		if !m.snap.Worker.Healthy {
			ready = m.styles.badge(false).Render("● down")
		}
		model := m.snap.Worker.Model
		if model == "" {
			model = "unknown model"
		}
		worker = label3(m.styles, "worker", model, ready)
		if m.snap.Worker.SlotsTotal > 0 {
			worker += fmt.Sprintf("   slots %d/%d", m.snap.Worker.SlotsBusy, m.snap.Worker.SlotsTotal)
		}
		if badge := m.workerBadge(); badge != "" {
			worker += "   " + m.styles.accent.Render(badge)
		}
	}

	active, revoked := 0, 0
	for _, k := range m.snap.Keys {
		if k.Revoked {
			revoked++
		} else {
			active++
		}
	}
	keys := fmt.Sprintf("keys %d active · %d revoked", active, revoked)
	if len(m.snap.Keys) == 0 {
		keys = "keys —"
	}
	reqs := "requests —"
	if total := m.snap.PercentilesFor(m.window).Requests; total > 0 {
		reqs = "requests " + formatCount(total)
	} else if n := len(m.snap.Requests); n > 0 {
		reqs = "requests " + formatCount(int64(n))
	}
	line3 := keys + "   " + reqs

	body := strings.Join([]string{line1, line2OrMuted(m.styles, worker), line3}, "\n")
	return m.panel("Runtime", m.panelBody(body, width), width)
}

func (m *Model) workerBadge() string {
	parts := make([]string, 0, 2)
	if badge := strings.TrimSpace(m.snap.Worker.Badge); badge != "" {
		parts = append(parts, badge)
	}
	if m.snap.Worker.MTP && !strings.Contains(m.snap.Worker.Badge, "MTP") {
		parts = append(parts, tui.BadgeMTP)
	}
	return strings.Join(parts, " ")
}

func line2OrMuted(s styles, line string) string {
	if strings.TrimSpace(line) == "" {
		return s.muted.Render("—")
	}
	return line
}

func label3(s styles, label, value, suffix string) string {
	return s.label.Render(fmt.Sprintf("%-7s", label)) + s.value.Render(value) + "   " + suffix
}

func (m *Model) chartPanel(width int) string {
	style := m.styles.panel.UnsetPadding()
	inner := contentWidth(style, width)
	style = style.Width(inner)
	latest := 0.0
	if len(m.history) > 0 {
		latest = m.history[len(m.history)-1]
	}
	title := m.styles.panelHead.Render(fmt.Sprintf("Throughput · last %ds · %s", len(m.history), formatRate(latest)))
	content := title + "\n" + clipWidth(m.chart.View(), inner)
	return style.Render(content)
}

func (m *Model) latencyPanel(width, lines int) string {
	set := m.snap.PercentilesFor(m.window)
	bodyLines := []string{
		latencyLine("TTFT", set.TTFT),
		latencyLine("E2E", set.E2E),
		fmt.Sprintf("Load     %s requests · %s", formatCount(set.Requests), formatRate(set.TokPerSec)),
		fmt.Sprintf("Tokens   %s in / %s out", formatCount(set.TokensIn), formatCount(set.TokensOut)),
	}
	if lines < len(bodyLines) {
		bodyLines = bodyLines[:lines]
	}
	title := fmt.Sprintf("Latency · window [%s]", m.window)
	return m.panel(title, m.panelBody(strings.Join(bodyLines, "\n"), width), width)
}

func latencyLine(label string, stats LatencyStats) string {
	return fmt.Sprintf("%-5s p50 %-9s p95 %-9s p99 %s",
		label,
		formatDuration(stats.P50),
		formatDuration(stats.P95),
		formatDuration(stats.P99),
	)
}
