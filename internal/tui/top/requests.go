package top

import (
	"fmt"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
)

type requestColumn struct {
	title string
	width int
	right bool
	value func(RequestRecord) string
}

func (m *Model) renderRequests(width, height int) string {
	set := m.snap.PercentilesFor(m.window)
	summary := fmt.Sprintf("Window [%s] · %s requests · p95 E2E %s · p95 TTFT %s",
		m.window, formatCount(set.Requests), formatDuration(set.E2E.P95), formatDuration(set.TTFT.P95))
	lines := []string{m.styles.muted.Render(truncate(summary, width))}

	cols := m.requestColumns(width)
	header := m.styles.column.Render(buildRowValues("", columnTitles(cols), cols))
	lines = append(lines, header)

	rowsHeight := maxInt(1, height-len(lines))
	var drawer string
	if m.drawerID != "" {
		drawer = m.renderRequestDrawer(width)
		dh := lipgloss.Height(drawer)
		rowsHeight = maxInt(1, rowsHeight-dh)
	}

	total := len(m.snap.Requests)
	if total == 0 {
		empty := m.styles.muted.Render(truncate("No requests recorded in this window yet.", width))
		lines = append(lines, empty)
	} else {
		offset := windowOffset(m.reqCursor, rowsHeight, total)
		for i := offset; i < total && i < offset+rowsHeight; i++ {
			lines = append(lines, m.requestRow(cols, m.snap.Requests[i], i == m.reqCursor))
		}
	}

	if drawer != "" {
		lines = append(lines, drawer)
	}
	return clipBlock(strings.Join(lines, "\n"), width, height)
}

func (m *Model) requestColumns(width int) []requestColumn {
	cols := []requestColumn{
		{"TIME", 8, false, func(r RequestRecord) string { return formatClock(r.At) }},
	}
	modelWidth := 18
	if width < 70 {
		modelWidth = maxInt(8, width-38)
	}
	cols = append(cols,
		requestColumn{"MODEL", modelWidth, false, func(r RequestRecord) string {
			if r.Model == "" {
				return "—"
			}
			return r.Model
		}},
		requestColumn{"STATUS", 6, true, func(r RequestRecord) string {
			if r.Status == 0 {
				return "—"
			}
			return fmt.Sprintf("%d", r.Status)
		}},
		requestColumn{"TTFT", 8, true, func(r RequestRecord) string { return formatDuration(r.TTFT) }},
		requestColumn{"E2E", 8, true, func(r RequestRecord) string { return formatDuration(r.Latency) }},
	)
	if width >= 78 {
		cols = append(cols, requestColumn{"KEY", 10, false, func(r RequestRecord) string {
			if r.KeyName == "" {
				return "—"
			}
			return r.KeyName
		}})
	}
	if width >= 90 {
		cols = append(cols, requestColumn{"TOK/S", 9, true, func(r RequestRecord) string {
			return formatFloat(r.TokPerSec())
		}})
	}
	used := 2
	for _, c := range cols {
		used += c.width + 1
	}
	if rest := width - used; rest >= 12 {
		cols = append(cols, requestColumn{"PATH", rest, false, func(r RequestRecord) string {
			if r.Path == "" {
				return "—"
			}
			return r.Path
		}})
	}
	return cols
}

func (m *Model) requestRow(cols []requestColumn, r RequestRecord, selected bool) string {
	cells := make([]string, len(cols))
	for i, c := range cols {
		cells[i] = c.value(r)
	}
	line := buildRowValues(marker(selected), cells, cols)
	if selected {
		return m.styles.selected.Render(line)
	}
	if r.Status >= 400 {
		return m.styles.danger.Render(line)
	}
	return line
}

func columnTitles(cols []requestColumn) []string {
	cells := make([]string, len(cols))
	for i, c := range cols {
		cells[i] = c.title
	}
	return cells
}

// buildRowValues renders one table row with the two-cell marker prefix.
func buildRowValues(mark string, cells []string, cols []requestColumn) string {
	var b strings.Builder
	b.WriteString(pad(mark, 2))
	b.WriteByte(' ')
	for i, c := range cols {
		if i > 0 {
			b.WriteByte(' ')
		}
		cell := ""
		if i < len(cells) {
			cell = cells[i]
		}
		if c.right {
			b.WriteString(padLeft(cell, c.width))
		} else {
			b.WriteString(pad(cell, c.width))
		}
	}
	return b.String()
}

func marker(selected bool) string {
	if selected {
		return "▸"
	}
	return " "
}

func windowOffset(cursor, rows, total int) int {
	if rows <= 0 || total <= rows {
		return 0
	}
	offset := cursor - rows + 1
	if offset < 0 {
		return 0
	}
	if offset > total-rows {
		return total - rows
	}
	return offset
}

func (m *Model) renderRequestDrawer(width int) string {
	idx := m.findRequest(m.drawerID)
	if idx < 0 {
		return ""
	}
	r := m.snap.Requests[idx]
	statusStyle := m.styles.success
	if r.Status >= 500 {
		statusStyle = m.styles.danger
	} else if r.Status >= 400 {
		statusStyle = m.styles.warning
	}
	stream := "sync"
	if r.Stream {
		stream = "stream"
	}
	line1 := fmt.Sprintf("%s  %s  %s  %s",
		formatClock(r.At),
		orDash(r.Model),
		statusStyle.Render(fmt.Sprintf("HTTP %d", r.Status)),
		m.styles.muted.Render(stream),
	)
	line2 := fmt.Sprintf("%s %s   %s %s   %s %s",
		m.styles.label.Render("key"),
		orDash(r.KeyName),
		m.styles.label.Render("upstream"),
		orDash(r.Upstream),
		m.styles.label.Render("path"),
		orDash(r.Path),
	)
	line3 := fmt.Sprintf("%s %s   %s %s   %s %d in / %d out   %s",
		m.styles.label.Render("ttft"),
		formatDuration(r.TTFT),
		m.styles.label.Render("e2e"),
		formatDuration(r.Latency),
		m.styles.label.Render("tokens"),
		r.TokIn, r.TokOut,
		formatRate(r.TokPerSec()),
	)
	line4 := m.styles.label.Render("id ") + orDash(r.ID)
	if r.Reason != "" {
		line4 += "   " + m.styles.label.Render("reason ") + redactSecrets(r.Reason)
	}
	body := strings.Join([]string{line1, line2, line3, line4}, "\n")
	return m.panel("Request "+orDash(r.ID), m.panelBody(body, width), width)
}

func orDash(s string) string {
	if s == "" {
		return "—"
	}
	return s
}

func (m *Model) handleRequestsKey(key string) tea.Cmd {
	switch key {
	case "up", "k":
		if len(m.snap.Requests) > 0 {
			m.reqCursor = clampInt(m.reqCursor-1, 0, len(m.snap.Requests)-1)
		}
	case "down", "j":
		if len(m.snap.Requests) > 0 {
			m.reqCursor = clampInt(m.reqCursor+1, 0, len(m.snap.Requests)-1)
		}
	case "g", "home":
		m.reqCursor = 0
	case "end":
		if len(m.snap.Requests) > 0 {
			m.reqCursor = len(m.snap.Requests) - 1
		}
	case "enter":
		if len(m.snap.Requests) > 0 {
			m.drawerID = m.snap.Requests[m.reqCursor].ID
		}
	case "esc":
		m.drawerID = ""
	}
	return nil
}
