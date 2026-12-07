package top

import (
	"fmt"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
)

func (m *Model) renderKeys(width, height int) string {
	active, revoked := 0, 0
	for _, k := range m.snap.Keys {
		if k.Revoked {
			revoked++
		} else {
			active++
		}
	}
	summary := fmt.Sprintf("%d active · %d revoked · %d total", active, revoked, len(m.snap.Keys))
	if m.admin == nil {
		summary += " · read-only (key admin unavailable)"
	}
	lines := []string{m.styles.muted.Render(truncate(summary, width))}

	cols := m.keyColumns(width)
	lines = append(lines, m.styles.column.Render(buildRowValues("", columnTitles(cols), cols)))
	rowsHeight := maxInt(1, height-len(lines))

	if len(m.snap.Keys) == 0 {
		lines = append(lines, m.styles.muted.Render(truncate("No keys yet — press n to mint one.", width)))
		return clipBlock(strings.Join(lines, "\n"), width, height)
	}

	offset := windowOffset(m.keyCursor, rowsHeight, len(m.snap.Keys))
	for i := offset; i < len(m.snap.Keys) && i < offset+rowsHeight; i++ {
		lines = append(lines, m.keyRow(cols, m.snap.Keys[i], i == m.keyCursor))
	}
	return clipBlock(strings.Join(lines, "\n"), width, height)
}

func (m *Model) keyColumns(width int) []requestColumn {
	cols := []requestColumn{
		{"STATE", 8, false, func(r RequestRecord) string { return "" }},
	}
	if width >= 64 {
		cols = append(cols, requestColumn{"PREFIX", 16, false, func(r RequestRecord) string { return "" }})
	} else {
		cols = append(cols, requestColumn{"PREFIX", maxInt(10, width-46), false, func(r RequestRecord) string { return "" }})
	}
	cols = append(cols,
		requestColumn{"NAME", 18, false, func(r RequestRecord) string { return "" }},
		requestColumn{"RPM", 6, true, func(r RequestRecord) string { return "" }},
	)
	if width >= 62 {
		cols = append(cols, requestColumn{"TPM", 10, true, func(r RequestRecord) string { return "" }})
	}
	if width >= 84 {
		cols = append(cols, requestColumn{"CREATED", 10, false, func(r RequestRecord) string { return "" }})
	}
	if width >= 96 {
		cols = append(cols, requestColumn{"LAST USED", 10, false, func(r RequestRecord) string { return "" }})
	}
	return cols
}

func (m *Model) keyRow(cols []requestColumn, k KeyRecord, selected bool) string {
	state := "active"
	if k.Revoked {
		state = "revoked"
	}
	prefix := orDash(k.Prefix)
	if k.Prefix == "" {
		prefix = orDash(k.ID)
	}
	cells := []string{state, prefix, orDash(k.Name), fmt.Sprintf("%d", k.RPM)}
	if len(cols) > 4 {
		cells = append(cells, formatCount(int64(k.TPM)))
	}
	if len(cols) > 5 {
		cells = append(cells, formatDay(k.Created))
	}
	if len(cols) > 6 {
		cells = append(cells, formatClock(k.LastUsed))
	}
	line := buildRowValues(marker(selected), cells, cols)
	switch {
	case selected:
		return m.styles.selected.Render(line)
	case k.Revoked:
		return m.styles.danger.Render(line)
	default:
		return line
	}
}

func formatDay(t interface {
	IsZero() bool
	Format(string) string
}) string {
	if t.IsZero() {
		return "—"
	}
	return t.Format("2006-01-02")
}

func (m *Model) handleKeysKey(key string) tea.Cmd {
	switch key {
	case "up", "k":
		if len(m.snap.Keys) > 0 {
			m.keyCursor = clampInt(m.keyCursor-1, 0, len(m.snap.Keys)-1)
		}
	case "down", "j":
		if len(m.snap.Keys) > 0 {
			m.keyCursor = clampInt(m.keyCursor+1, 0, len(m.snap.Keys)-1)
		}
	case "home", "g":
		m.keyCursor = 0
	case "end":
		if len(m.snap.Keys) > 0 {
			m.keyCursor = len(m.snap.Keys) - 1
		}
	case "n":
		return m.openMint()
	case "x":
		m.openRevoke()
	case "esc":
		m.notice = ""
	}
	return nil
}

func (m *Model) openMint() tea.Cmd {
	if m.admin == nil {
		m.setNotice("key admin unavailable in this build", false)
		return nil
	}
	m.modal = modalMint
	m.input.SetValue("")
	m.notice = ""
	return m.input.Focus()
}

func (m *Model) openRevoke() {
	if m.admin == nil {
		m.setNotice("key admin unavailable in this build", false)
		return
	}
	if len(m.snap.Keys) == 0 {
		m.setNotice("no keys to revoke", false)
		return
	}
	key := m.snap.Keys[clampInt(m.keyCursor, 0, len(m.snap.Keys)-1)]
	if key.Revoked {
		m.setNotice("key already revoked: "+orDash(key.Prefix), false)
		return
	}
	m.pendingRevoke = key
	m.modal = modalRevoke
	m.notice = ""
}

func (m *Model) handleModalKey(msg tea.KeyPressMsg, key string) tea.Cmd {
	switch m.modal {
	case modalMint:
		switch key {
		case "esc":
			m.modal = modalNone
			m.input.Blur()
			m.notice = ""
			return nil
		case "enter":
			name := strings.TrimSpace(m.input.Value())
			if name == "" {
				m.setNotice("key name is required", false)
				return nil
			}
			m.input.Blur()
			m.setNotice("minting key…", true)
			return m.mintCmd(name)
		default:
			var cmd tea.Cmd
			m.input, cmd = m.input.Update(msg)
			return cmd
		}
	case modalMintResult:
		switch key {
		case "enter", "esc":
			m.minted = MintedKey{}
			m.modal = modalNone
			m.notice = "secret cleared from the screen"
			m.noticeOK = true
		}
		return nil
	case modalRevoke:
		switch key {
		case "esc", "n":
			m.pendingRevoke = KeyRecord{}
			m.modal = modalNone
			m.notice = ""
		case "y", "enter":
			id := m.pendingRevoke.ID
			if id == "" {
				id = m.pendingRevoke.Prefix
			}
			m.pendingRevoke = KeyRecord{}
			m.modal = modalNone
			m.setNotice("revoking key…", true)
			return m.revokeCmd(id)
		}
		return nil
	}
	return nil
}

func (m *Model) renderModal(width, height int) string {
	var box string
	switch m.modal {
	case modalMint:
		box = m.renderMintModal(width)
	case modalMintResult:
		box = m.renderMintResultModal(width)
	case modalRevoke:
		box = m.renderRevokeModal(width)
	default:
		return ""
	}
	if box == "" {
		return ""
	}
	if lipgloss.Width(box) >= width || lipgloss.Height(box) >= height {
		return clipBlock(box, width, height)
	}
	return lipgloss.Place(width, height, lipgloss.Center, lipgloss.Center, box)
}

func (m *Model) modalWidth(width int) int {
	return minInt(52, maxInt(24, width-8))
}

func (m *Model) renderMintModal(width int) string {
	inner := m.modalWidth(width) - 6
	m.input.SetWidth(maxInt(12, inner-8))
	body := strings.Join([]string{
		m.styles.muted.Render("Create a scoped key with the default rate limits."),
		"",
		m.styles.label.Render("name"),
		m.input.View(),
		"",
		m.styles.muted.Render(fmt.Sprintf("rpm %d · tpm %s · shown once", defaultRPM, formatCount(defaultTPM))),
		"",
		m.styles.hint.Render("enter mint · esc cancel"),
	}, "\n")
	box := m.styles.modal.Width(maxInt(20, inner)).Render(m.styles.modalHead.Render("MINT API KEY") + "\n\n" + body)
	return clipWidthBox(box, width)
}

func (m *Model) renderMintResultModal(width int) string {
	inner := m.modalWidth(width) - 6
	secret := m.minted.Secret
	body := strings.Join([]string{
		m.styles.muted.Render("Copy this secret now. It is shown once and never stored."),
		"",
		m.styles.label.Render("name    ") + orDash(m.minted.Name),
		m.styles.label.Render("prefix  ") + orDash(mintedPrefix(m.minted)),
		m.styles.label.Render("secret  ") + m.styles.accent.Render(secret),
		"",
		m.styles.warning.Render("This value will disappear when you press esc."),
		"",
		m.styles.hint.Render("esc dismiss"),
	}, "\n")
	box := m.styles.modal.Width(maxInt(20, inner)).Render(m.styles.modalHead.Render("KEY MINTED · SHOWN ONCE") + "\n\n" + body)
	return clipWidthBox(box, width)
}

func (m *Model) renderRevokeModal(width int) string {
	inner := m.modalWidth(width) - 6
	name := orDash(m.pendingRevoke.Name)
	body := strings.Join([]string{
		m.styles.muted.Render("This immediately invalidates the key for every client."),
		"",
		m.styles.label.Render("name    ") + name,
		m.styles.label.Render("prefix  ") + orDash(m.pendingRevoke.Prefix),
		"",
		m.styles.warning.Render("Revocation cannot be undone."),
		"",
		m.styles.hint.Render("y confirm · esc cancel"),
	}, "\n")
	box := m.styles.modal.Width(maxInt(20, inner)).Render(m.styles.modalHead.Render("REVOKE API KEY?") + "\n\n" + body)
	return clipWidthBox(box, width)
}

func mintedPrefix(k MintedKey) string {
	if k.Prefix != "" {
		return k.Prefix
	}
	return k.ID
}

func clipWidthBox(box string, width int) string {
	return clipWidth(box, width)
}
