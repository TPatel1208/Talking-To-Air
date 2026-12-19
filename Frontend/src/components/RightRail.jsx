import { RIGHT_RAIL_WIDTH } from '../utils/columnWidths.js'

// The folded right panel: one icon per tab, each opening the panel on that tab.
const RAIL_ITEMS = [
  {
    id: 'discover',
    label: 'Discover',
    icon: (
      <>
        <circle cx="11" cy="11" r="7" />
        <line x1="21" y1="21" x2="16.65" y2="16.65" />
      </>
    ),
  },
  {
    id: 'jobs',
    label: 'Jobs',
    icon: (
      <>
        <circle cx="12" cy="12" r="9" />
        <polyline points="12 7 12 12 15 14" />
      </>
    ),
  },
]


export default function RightRail({ onSelectTab, hasRunningJobs = false }) {
  return (
    <div style={{
      width: `${RIGHT_RAIL_WIDTH}px`,
      flexShrink: 0,
      borderLeft: '1px solid var(--border)',
      background: 'var(--bg-card)',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      gap: '6px',
      paddingTop: '12px',
      boxSizing: 'border-box',
    }}>
      {RAIL_ITEMS.map(item => (
        <button
          key={item.id}
          type="button"
          onClick={() => onSelectTab(item.id)}
          title={`Open ${item.label}`}
          aria-label={`Open ${item.label}`}
          style={{
            position: 'relative',
            width: '32px', height: '32px', borderRadius: '8px',
            border: 'none', background: 'transparent', cursor: 'pointer',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            color: 'var(--text-muted)',
            transition: 'color 0.15s, background 0.15s',
          }}
          onMouseEnter={e => { e.currentTarget.style.color = 'var(--text-primary)'; e.currentTarget.style.background = 'var(--bg-secondary)' }}
          onMouseLeave={e => { e.currentTarget.style.color = 'var(--text-muted)'; e.currentTarget.style.background = 'transparent' }}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            {item.icon}
          </svg>
          {item.id === 'jobs' && hasRunningJobs && (
            <span style={{
              position: 'absolute', top: '5px', right: '5px',
              width: '6px', height: '6px', borderRadius: '50%', background: 'var(--warning)',
            }} />
          )}
        </button>
      ))}
    </div>
  )
}
