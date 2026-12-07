package top

import (
	"sort"
	"strings"

	tea "charm.land/bubbletea/v2"
)

func (m *Model) renderLogs(width, height int) string {
	logs := m.filteredLogs()
	filter := "all sources"
	if m.logFilter != "" {
		filter = m.logFilter
	}
	summary := "logs " + filter + " · " + itoa(len(logs))
	if len(m.snap.Logs) != len(logs) {
		summary += " of " + itoa(len(m.snap.Logs))
	}
	lines := []string{m.styles.muted.Render(truncate(summary, width))}
	cols := m.logColumns(width)
	lines = append(lines, m.styles.column.Render(truncate(buildRowValues("", columnTitles(cols), cols), width)))

	rowsHeight := maxInt(1, height-len(lines))
	if len(logs) == 0 {
		empty := "No log lines yet."
		if m.logFilter != "" {
			empty = "No log lines for " + m.logFilter + "."
		}
		lines = append(lines, m.styles.muted.Render(truncate(empty, width)))
		return clipBlock(strings.Join(lines, "\n"), width, height)
	}

	offset := windowOffset(m.logCursor, rowsHeight, len(logs))
	for i := offset; i < len(logs) && i < offset+rowsHeight; i++ {
		lines = append(lines, m.logRow(cols, logs[i], i == m.logCursor, width))
	}
	return clipBlock(strings.Join(lines, "\n"), width, height)
}

func (m *Model) logColumns(width int) []requestColumn {
	sourceWidth := 10
	if width < 70 {
		sourceWidth = 8
	}
	messageWidth := maxInt(8, width-2-8-1-5-1-sourceWidth-4)
	return []requestColumn{
		{title: "TIME", width: 8},
		{title: "LVL", width: 5},
		{title: "SOURCE", width: sourceWidth},
		{title: "MESSAGE", width: messageWidth},
	}
}

func (m *Model) logRow(cols []requestColumn, entry LogEntry, selected bool, width int) string {
	message := strings.ReplaceAll(entry.Message, "\n", " ")
	message = strings.Join(strings.Fields(message), " ")
	cells := []string{
		formatClock(entry.At),
		logLevelLabel(entry.Level),
		orDash(entry.Source),
		orDash(message),
	}
	line := truncate(buildRowValues(marker(selected), cells, cols), width)
	if selected {
		return m.styles.selected.Render(line)
	}
	return m.styles.level(strings.ToLower(strings.TrimSpace(entry.Level))).Render(line)
}

func logLevelLabel(level string) string {
	level = strings.ToLower(strings.TrimSpace(level))
	switch level {
	case "":
		return "info"
	case "warning":
		return "warn"
	}
	runes := []rune(level)
	if len(runes) > 5 {
		return string(runes[:5])
	}
	return level
}

func (m *Model) filteredLogs() []LogEntry {
	if m.logFilter == "" {
		return m.snap.Logs
	}
	out := make([]LogEntry, 0, len(m.snap.Logs))
	for _, entry := range m.snap.Logs {
		if strings.EqualFold(entry.Source, m.logFilter) {
			out = append(out, entry)
		}
	}
	return out
}

func (m *Model) logAtTail() bool {
	logs := m.filteredLogs()
	return len(logs) == 0 || m.logCursor >= len(logs)-1
}

func (m *Model) logSources() []string {
	seen := make(map[string]struct{})
	sources := make([]string, 0)
	for _, entry := range m.snap.Logs {
		source := strings.TrimSpace(entry.Source)
		if source == "" {
			continue
		}
		key := strings.ToLower(source)
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		sources = append(sources, source)
	}
	sort.Slice(sources, func(i, j int) bool {
		return strings.ToLower(sources[i]) < strings.ToLower(sources[j])
	})
	return sources
}

func (m *Model) cycleLogFilter() {
	sources := m.logSources()
	if m.logFilter == "" {
		if len(sources) == 0 {
			return
		}
		m.logFilter = sources[0]
	} else {
		next := ""
		for i, source := range sources {
			if strings.EqualFold(source, m.logFilter) {
				if i+1 < len(sources) {
					next = sources[i+1]
				}
				break
			}
		}
		m.logFilter = next
	}
	if n := len(m.filteredLogs()); n > 0 {
		m.logCursor = n - 1
	} else {
		m.logCursor = 0
	}
}

func (m *Model) handleLogsKey(key string) tea.Cmd {
	logs := m.filteredLogs()
	switch key {
	case "up", "k":
		if len(logs) > 0 {
			m.logCursor = clampInt(m.logCursor-1, 0, len(logs)-1)
		}
	case "down", "j":
		if len(logs) > 0 {
			m.logCursor = clampInt(m.logCursor+1, 0, len(logs)-1)
		}
	case "g", "home":
		m.logCursor = 0
	case "end":
		if len(logs) > 0 {
			m.logCursor = len(logs) - 1
		}
	case "f":
		m.cycleLogFilter()
	}
	return nil
}

func itoa(n int) string {
	return formatCount(int64(n))
}
