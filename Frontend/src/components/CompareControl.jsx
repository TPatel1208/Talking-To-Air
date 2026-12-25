const PANEL_COUNTS = [2, 3, 4]

const compareButtonStyle = {
  fontFamily: 'var(--font)', fontSize: '12.5px', fontWeight: 700, color: 'var(--teal-text)',
  background: 'var(--teal-light)', border: '1px solid var(--teal)',
  borderRadius: '7px', padding: '7px 12px', cursor: 'pointer',
}
const countButtonStyle = {
  fontFamily: 'var(--font)', fontSize: '12.5px', fontWeight: 700, color: 'var(--text-primary)',
  background: 'var(--bg-card)', border: '1px solid var(--border)',
  borderRadius: '7px', padding: '6px 12px', cursor: 'pointer', minWidth: '32px',
}
const exitButtonStyle = {
  fontFamily: 'var(--font)', fontSize: '12.5px', fontWeight: 700, color: 'var(--text-secondary)',
  background: 'var(--bg-card)', border: '1px solid var(--border)',
  borderRadius: '7px', padding: '7px 12px', cursor: 'pointer',
}
const cancelChooserStyle = {
  fontSize: '14px', fontWeight: 700, color: 'var(--text-muted)',
  background: 'transparent', border: 'none', cursor: 'pointer', padding: '4px 6px',
}

// Compare control: idle "Compare" button -> inline 2/3/4 chooser ->
// active status + exit. Sits in the chat header while the artifact pane is
// closed, and in the pane's header while it is open.
export default function CompareControl({ compareMode, compareCount, filledCount, onStart, onCancelChoosing, onPickCount, onExit }) {
  if (compareMode === 'choosing-count') {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
        <span style={{ fontSize: '12px', color: 'var(--text-muted)', marginRight: '2px' }}>Compare how many?</span>
        {PANEL_COUNTS.map(n => (
          <button key={n} type="button" onClick={() => onPickCount(n)} style={countButtonStyle}>{n}</button>
        ))}
        <button type="button" onClick={onCancelChoosing} style={cancelChooserStyle} aria-label="Cancel compare">×</button>
      </div>
    )
  }

  if (compareMode === 'active') {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        <span style={{ fontSize: '12.5px', fontWeight: 700, color: 'var(--text-secondary)' }}>
          Comparing {filledCount} of {compareCount}
        </span>
        <button type="button" onClick={onExit} style={exitButtonStyle}>Exit compare</button>
      </div>
    )
  }

  return (
    <button type="button" onClick={onStart} style={compareButtonStyle}>
      Compare
    </button>
  )
}
