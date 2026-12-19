const TABS = [
  { id: 'discover', label: 'Discover' },
  { id: 'jobs', label: 'Jobs' },
  { id: 'documents', label: 'Documents' },
]

const tabButtonStyle = {
  flex: 1,
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  border: 'none',
  fontSize: '12.5px',
  fontWeight: 700,
  cursor: 'pointer',
  gap: '5px',
  whiteSpace: 'nowrap',
}

const iconButtonStyle = {
  background: 'transparent',
  border: 'none',
  padding: '4px 6px',
  cursor: 'pointer',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  color: 'var(--text-muted)',
  flexShrink: 0,
}

function Chevron({ up }) {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <polyline points={up ? '18 15 12 9 6 15' : '6 9 12 15 18 9'} />
    </svg>
  )
}

/* The right panel's tabs: Discover, Jobs and Documents. Collapsed, each opens its tab; open, the current one
   closes the panel when clicked again. */
export default function DiscoverJobsControl({ tab, onSelectTab, hasRunningJobs, style: customStyle = {} }) {
  const isMinimized = tab === null

  return (
    <div style={{
      width: '100%',
      display: 'flex',
      alignItems: 'center',
      gap: '4px',
      background: 'var(--bg-secondary)',
      border: '1px solid var(--border)',
      borderRadius: '9px',
      padding: '3px',
      boxSizing: 'border-box',
      ...customStyle,
    }}>
      {TABS.map((item, index) => {
        const active = tab === item.id
        return (
          <span key={item.id} style={{ display: 'contents' }}>
            {isMinimized && index > 0 && (
              <span style={{ color: 'var(--text-hint)', fontSize: '12px', userSelect: 'none', flexShrink: 0, margin: '0 1px' }}>|</span>
            )}
            <button
              type="button"
              onClick={() => onSelectTab(active ? null : item.id)}
              style={{
                ...tabButtonStyle,
                padding: isMinimized ? '6px 8px' : '6px 10px',
                borderRadius: isMinimized ? '6px' : '7px',
                background: active ? 'var(--bg-card)' : 'transparent',
                color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                boxShadow: active ? 'var(--shadow-sm)' : 'none',
              }}
            >
              {item.label}
              {item.id === 'jobs' && hasRunningJobs && (
                <span style={{ display: 'inline-block', width: '6px', height: '6px', borderRadius: '50%', background: 'var(--warning)' }} />
              )}
            </button>
          </span>
        )
      })}
      <button
        type="button"
        onClick={() => onSelectTab(isMinimized ? 'discover' : null)}
        title={isMinimized ? 'Expand the side panel' : 'Collapse the side panel'}
        aria-label={isMinimized ? 'Expand the side panel' : 'Collapse the side panel'}
        style={iconButtonStyle}
      >
        <Chevron up={!isMinimized} />
      </button>
    </div>
  )
}
