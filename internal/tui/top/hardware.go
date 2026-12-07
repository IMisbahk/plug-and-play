package top

import (
	"fmt"
	"strings"

	tea "charm.land/bubbletea/v2"
)

func (m *Model) renderHardware(width, height int) string {
	summary := []string{m.hardwareSummary(width)}
	summary = append(summary, m.gpuLines(width)...)
	if m.snap.SlotsError != "" {
		summary = append(summary, m.styles.danger.Render(truncate("slots: "+m.snap.SlotsError, width)))
	}
	header := []string{
		m.styles.panelHead.Render("SLOTS"),
		m.styles.column.Render(m.slotHeaderLine(width)),
	}
	// Keep the /slots heading on screen when the GPU summary is tall.
	room := maxInt(0, height-len(header))
	if len(summary) > room {
		summary = summary[:room]
	}
	lines := append(summary, header...)
	rowsHeight := maxInt(1, height-len(lines))
	total := len(m.snap.Slots)
	if total == 0 {
		empty := "No /slots rows yet."
		if m.snap.SlotsError != "" {
			empty = "Slot table unavailable."
		}
		lines = append(lines, m.styles.muted.Render(truncate(empty, width)))
	} else {
		offset := windowOffset(m.slotCursor, rowsHeight, total)
		for i := offset; i < total && i < offset+rowsHeight; i++ {
			lines = append(lines, m.slotRow(m.snap.Slots[i], i == m.slotCursor, width))
		}
	}
	return clipBlock(strings.Join(lines, "\n"), width, height)
}

func (m *Model) hardwareSummary(width int) string {
	hw := m.snap.Hardware
	parts := []string{"cpu " + formatPct(hw.CPUPct)}
	if hw.RAMTotal > 0 {
		frac := float64(hw.RAMUsed) / float64(hw.RAMTotal)
		parts = append(parts, fmt.Sprintf("ram %s %s/%s", gauge(frac, 10), formatBytes(hw.RAMUsed), formatBytes(hw.RAMTotal)))
	} else {
		parts = append(parts, "ram —")
	}
	if hw.DiskTotal > 0 {
		used := uint64(0)
		if hw.DiskTotal > hw.DiskFree {
			used = hw.DiskTotal - hw.DiskFree
		}
		frac := float64(used) / float64(hw.DiskTotal)
		parts = append(parts, fmt.Sprintf("disk %s %s free", gauge(frac, 10), formatBytes(hw.DiskFree)))
	} else {
		parts = append(parts, "disk —")
	}
	line := strings.Join(parts, "   ")
	if m.snap.Worker.Model != "" || m.snap.Worker.Addr != "" {
		state := "down"
		if m.snap.Worker.Healthy {
			state = "ready"
		}
		name := m.snap.Worker.Model
		if name == "" {
			name = m.snap.Worker.Addr
		}
		line = truncate(name, 24) + " " + state + "  ·  " + line
	}
	return truncate(line, width)
}

func (m *Model) gpuLines(width int) []string {
	gpus := m.snap.Hardware.GPUs
	if len(gpus) == 0 {
		return []string{m.styles.muted.Render(truncate("No accelerators reported.", width))}
	}
	limit := len(gpus)
	extra := 0
	if limit > 4 {
		extra = limit - 4
		limit = 4
	}
	lines := make([]string, 0, limit+1)
	for _, gpu := range gpus[:limit] {
		lines = append(lines, truncate(gpuLine(gpu), width))
	}
	if extra > 0 {
		lines = append(lines, m.styles.muted.Render(truncate(fmt.Sprintf("+%d more GPUs", extra), width)))
	}
	return lines
}

func gpuLine(gpu GPUInfo) string {
	temp := "—"
	if gpu.TempC > 0 {
		temp = fmt.Sprintf("%dC", gpu.TempC)
	}
	power := "—"
	if gpu.PowerW > 0 {
		power = fmt.Sprintf("%.0fW", gpu.PowerW)
	}
	vram := "vram —"
	if gpu.VRAMTotal > 0 {
		frac := float64(gpu.VRAMUsed) / float64(gpu.VRAMTotal)
		vram = fmt.Sprintf("vram %s %s/%s", gauge(frac, 12), formatBytes(gpu.VRAMUsed), formatBytes(gpu.VRAMTotal))
	}
	return fmt.Sprintf("%s  %s  %s  %s  %s", orDash(gpu.Name), formatPct(gpu.UtilPct), temp, power, vram)
}

func (m *Model) slotHeaderLine(width int) string {
	return truncate(buildRowValues("", []string{"ID", "STATE", "CTX", "TOK/S", "MODEL"}, m.slotColumns(width)), width)
}

func (m *Model) slotColumns(width int) []requestColumn {
	modelWidth := maxInt(8, width-40)
	if modelWidth > 28 {
		modelWidth = 28
	}
	return []requestColumn{
		{title: "ID", width: 4, right: true},
		{title: "STATE", width: 12},
		{title: "CTX", width: 11},
		{title: "TOK/S", width: 7, right: true},
		{title: "MODEL", width: modelWidth},
	}
}

func (m *Model) slotRow(slot SlotRecord, selected bool, width int) string {
	ctx := "—"
	if slot.CtxTotal > 0 {
		ctx = fmt.Sprintf("%d/%d", slot.CtxUsed, slot.CtxTotal)
	}
	rate := "—"
	if slot.TokPerSec > 0 {
		rate = formatFloat(slot.TokPerSec)
	}
	cells := []string{
		fmt.Sprintf("%d", slot.ID),
		slotStateLabel(slot),
		ctx,
		rate,
		orDash(slot.Model),
	}
	line := truncate(buildRowValues(marker(selected), cells, m.slotColumns(width)), width)
	if selected {
		return m.styles.selected.Render(line)
	}
	switch strings.ToLower(slot.State) {
	case "error", "failed":
		return m.styles.danger.Render(line)
	case "processing", "busy":
		return m.styles.accent.Render(line)
	default:
		return line
	}
}

func slotStateLabel(slot SlotRecord) string {
	if strings.TrimSpace(slot.State) == "" {
		return "idle"
	}
	return slot.State
}

func (m *Model) handleHardwareKey(key string) tea.Cmd {
	total := len(m.snap.Slots)
	switch key {
	case "up", "k":
		if total > 0 {
			m.slotCursor = clampInt(m.slotCursor-1, 0, total-1)
		}
	case "down", "j":
		if total > 0 {
			m.slotCursor = clampInt(m.slotCursor+1, 0, total-1)
		}
	case "g", "home":
		m.slotCursor = 0
	case "end":
		if total > 0 {
			m.slotCursor = total - 1
		}
	}
	return nil
}
