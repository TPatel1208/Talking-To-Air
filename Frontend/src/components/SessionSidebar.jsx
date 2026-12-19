import { SIDEBAR_COLLAPSED_WIDTH, SIDEBAR_WIDTH } from '../utils/columnWidths.js'
import { useMemo, useState } from 'react'
import ConnectorsPanel from './ConnectorsPanel'
import DocumentsPanel from './DocumentsPanel.jsx'
import AccountMenu from './AccountMenu.jsx'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { filterSessions, sessionTitle } from '../utils/sessionSearch.js'
import { outputsOf, outputLabel, canDownloadCsv } from '../utils/outputList.js'
import { activateOnKey } from '../utils/keyboard.js'

function downloadBlob(filename, blob) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

function filenameFromDisposition(disposition, fallback) {
  const match = /filename="?([^";]+)"?/i.exec(disposition || '')
  return match?.[1]?.trim() || fallback
}

// Tables export from the artifact route, charts from the chart route.
async function downloadOutputCsv(item) {
  const data = item.data
  const isTable = item.kind === 'artifact' && data.type === 'table'
  const id = item.kind === 'artifact' ? data.id : (data.chart_id ?? data.id)
  const url = isTable
    ? `${API_BASE}/artifacts/${id}/csv`
    : `${API_BASE}/chart/${id}/export.csv`
  const res = await apiFetch(url)
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  const blob = await res.blob()
  downloadBlob(filenameFromDisposition(res.headers.get('content-disposition'), `${data.title || id}.csv`), blob)
}

const NAV = [
  { key: 'chats', label: 'Chats', icon: <path d="M4 5.5h16v10.5H9.5L5 20v-4H4z" strokeLinejoin="round" /> },
  {
    key: 'documents', label: 'Documents',
    icon: <><path d="M7 3.5h7l4 4V20.5H7z" strokeLinejoin="round" /><path d="M14 3.5v4h4M9.5 12h6M9.5 15.5h6" strokeLinecap="round" strokeLinejoin="round" /></>,
  },
  { key: 'artifacts', label: 'Artifacts', icon: <path d="M4 19.5V10M10 19.5V5M16 19.5v-7M21 19.5H3" strokeLinecap="round" strokeLinejoin="round" /> },
  {
    key: 'connectors', label: 'Connectors',
    icon: <><path d="M9 12a3 3 0 1 0 6 0 3 3 0 0 0-6 0z" /><path d="M6 12H3m18 0h-3M12 6V3m0 18v-3" strokeLinecap="round" /></>,
  },
]

const SECTION_LABEL_STYLE = {
  fontSize: '10.5px', fontWeight: 700, letterSpacing: '0.06em', color: 'var(--text-muted)',
  textTransform: 'uppercase', padding: '0 10px 8px',
}

/** One row of the Artifacts tab: a chat output, with a CSV download where one exists. */
function OutputRow({ item, active, onClick }) {
  const [state, setState] = useState('')
  const { title, subtitle, tag } = outputLabel(item)
  const downloadable = canDownloadCsv(item)

  const handleDownload = async (event) => {
    event.stopPropagation()
    setState('downloading')
    try {
      await downloadOutputCsv(item)
      setState('')
    } catch (err) {
      setState(err.message || 'Failed')
      window.setTimeout(() => setState(''), 2000)
    }
  }

  return (
    <div
      role="button"
      tabIndex={0}
      aria-pressed={active}
      aria-label={`Open ${title}`}
      onClick={onClick}
      onKeyDown={activateOnKey(onClick)}
      style={{
        display: 'flex', alignItems: 'center', gap: '9px',
        padding: '9px 10px', borderRadius: '8px', cursor: 'pointer',
        background: active ? 'var(--teal-light)' : 'var(--bg-card)',
        border: `1px solid ${active ? 'var(--teal)' : 'var(--border)'}`,
      }}
    >
      <div style={{
        minWidth: '26px', height: '26px', padding: '0 4px', boxSizing: 'border-box', borderRadius: '6px', flexShrink: 0,
        background: 'var(--teal-light)', display: 'flex', alignItems: 'center', justifyContent: 'center',
        fontSize: '8.5px', fontWeight: 800, letterSpacing: '0.02em', color: 'var(--teal-text)', textTransform: 'uppercase',
      }}>
        {tag.slice(0, 3)}
      </div>
      <div style={{ minWidth: 0, flex: 1 }}>
        <div style={{ fontSize: '12px', fontWeight: 700, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {title}
        </div>
        <div style={{
          fontSize: '10.5px', marginTop: '1px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
          color: state && state !== 'downloading' ? 'var(--error)' : 'var(--text-muted)',
        }}>
          {state === 'downloading' ? 'Downloading…' : (state || subtitle || tag)}
        </div>
      </div>
      {downloadable && (
        <button
          type="button"
          onClick={handleDownload}
          title="Download CSV"
          aria-label="Download CSV"
          style={{
            background: 'transparent', border: 'none', padding: '2px', cursor: 'pointer', flexShrink: 0,
            display: 'flex', color: 'var(--text-muted)',
          }}
        >
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path d="M12 4v12m0 0l-4.5-4.5M12 16l4.5-4.5" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M5 19h14" strokeLinecap="round" />
          </svg>
        </button>
      )}
    </div>
  )
}

const STATUS_LABEL = { running: 'Still working', done: 'Finished', error: "Didn't finish" }

/** The badge on a "Recent analyses" row: a thread this browser sent a
 * message to, told apart from an ordinary row by what its turn is doing.
 *
 * Absent entirely once the user is looking at the thread it describes
 * (`SessionSidebar` only passes a status for rows that are not `threadId`):
 * the chat panel already shows that one's own progress, and a second
 * indicator saying the same thing would just be noise next to it.
 */
function TurnStatusDot({ status }) {
  if (!status) return null
  const color = status === 'running' ? 'var(--teal)' : status === 'done' ? 'var(--success)' : 'var(--error)'
  return (
    <span
      title={STATUS_LABEL[status]}
      aria-label={STATUS_LABEL[status]}
      style={{
        width: '7px', height: '7px', borderRadius: '50%', flexShrink: 0,
        background: color,
        animation: status === 'running' ? 'tta-turn-pulse 1.1s ease-in-out infinite' : 'none',
      }}
    />
  )
}

export default function SessionSidebar({
  sessions,
  hasMoreSessions = false,
  onLoadMoreSessions,
  threadId,
  turnStatus = {},
  onSwitch,
  onNew,
  onDelete,
  onLogout,
  user,
  messages = [],
  focusedOutput = null,
  onFocusOutput,
  onOpenDocument,
  openDocumentId = null,
  collapsed = false,
  connectorsRequest = null,
  onCollapse,
  onExpand,
}) {
  const [nav, setNav] = useState('chats')
  const [query, setQuery] = useState('')
  // A connectors request from the chat switches to that view once per request.
  const [seenRequest, setSeenRequest] = useState(connectorsRequest?.nonce ?? 0)
  if (connectorsRequest && connectorsRequest.nonce !== seenRequest) {
    setSeenRequest(connectorsRequest.nonce)
    setNav('connectors')
  }

  const getSessionId = (session) => typeof session === 'string' ? session : session?.id
  // Titles are resolved on the full list so "Session N" keeps its number while filtering.
  const titled = sessions.map((session, i) => ({ id: getSessionId(session), title: sessionTitle(session, i) }))
  const visibleSessions = filterSessions(titled, query)
  const outputs = useMemo(() => outputsOf(messages), [messages])

  const handleDelete = (event, id) => {
    event.stopPropagation()
    if (!window.confirm('Delete this session?\n\nThis action cannot be undone.')) return
    onDelete(id)
  }

  if (collapsed) {
    return (
      <div style={{
        width:         `${SIDEBAR_COLLAPSED_WIDTH}px`,
        flexShrink:    0,
        background:    'var(--bg-card)',
        borderRight:   '1px solid var(--border)',
        display:       'flex',
        flexDirection: 'column',
        alignItems:    'center',
        overflow:      'hidden',
        padding:       '14px 10px',
        boxSizing:     'border-box',
      }}>
        {/* Top: Expand and New chat */}
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px', marginBottom: '16px', width: '100%' }}>
          {onExpand && (
            <button
              type="button"
              onClick={onExpand}
              title="Expand sidebar"
              aria-label="Expand sidebar"
              style={{
                background: 'transparent', border: 'none', padding: '4px', cursor: 'pointer',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                borderRadius: '6px', color: 'var(--text-muted)',
                transition: 'color 0.15s, background 0.15s',
              }}
              onMouseEnter={e => { e.currentTarget.style.color = 'var(--text-primary)'; e.currentTarget.style.background = 'var(--bg-secondary)' }}
              onMouseLeave={e => { e.currentTarget.style.color = 'var(--text-muted)'; e.currentTarget.style.background = 'transparent' }}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="9 18 15 12 9 6" />
              </svg>
            </button>
          )}
          <button
            type="button"
            onClick={onNew}
            title="New chat"
            aria-label="New chat"
            style={{
              width: '36px', height: '36px', borderRadius: '9px', background: 'var(--teal)',
              color: 'white', border: 'none', display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: '18px', fontWeight: 700, cursor: 'pointer', lineHeight: 1,
              transition: 'opacity 0.15s',
            }}
            onMouseEnter={e => { e.currentTarget.style.opacity = '0.9' }}
            onMouseLeave={e => { e.currentTarget.style.opacity = '1' }}
          >
            +
          </button>
        </div>

        {/* Navigation icons: Chats, Documents, Artifacts, Connectors */}
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '6px', marginBottom: '16px', width: '100%' }}>
          {NAV.map(({ key, label, icon }) => (
            <button
              key={key}
              type="button"
              onClick={() => { setNav(key); if (onExpand) onExpand() }}
              title={label}
              aria-label={label}
              style={{
                width: '36px', height: '36px', borderRadius: '8px', border: 'none',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                background: nav === key ? 'var(--bg-secondary)' : 'transparent',
                color: nav === key ? 'var(--text-primary)' : 'var(--text-secondary)',
                cursor: 'pointer', transition: 'background 0.15s, color 0.15s',
              }}
              onMouseEnter={e => { if (nav !== key) e.currentTarget.style.background = 'var(--bg-secondary)' }}
              onMouseLeave={e => { if (nav !== key) e.currentTarget.style.background = 'transparent' }}
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
                {icon}
              </svg>
            </button>
          ))}
        </div>

        {/* Bottom: Profile picture and Logout */}
        <div style={{
          borderTop: '1px solid var(--border)',
          paddingTop: '12px',
          marginTop: 'auto',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: '8px',
          width: '100%',
        }}>
          <div
            title="Talking to Air"
            style={{
              width: '32px', height: '32px', borderRadius: '50%', background: 'var(--teal)',
              display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 700,
              fontSize: '12px', flexShrink: 0, color: 'white',
            }}
          >
            T
          </div>
          <button
            type="button"
            onClick={onLogout}
            title="Sign out"
            aria-label="Sign out"
            style={{
              background: 'transparent', border: 'none', padding: '6px', cursor: 'pointer',
              display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
              borderRadius: '6px', color: 'var(--text-muted)',
              transition: 'color 0.15s, background 0.15s',
            }}
            onMouseEnter={e => { e.currentTarget.style.color = 'var(--text-primary)'; e.currentTarget.style.background = 'var(--bg-secondary)' }}
            onMouseLeave={e => { e.currentTarget.style.color = 'var(--text-muted)'; e.currentTarget.style.background = 'transparent' }}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
              <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
              <path d="M16 17l5-5-5-5" />
              <path d="M21 12H9" />
            </svg>
          </button>
        </div>
      </div>
    )
  }

  return (
    <div style={{
      width:         `${SIDEBAR_WIDTH}px`,
      flexShrink:    0,
      background:    'var(--bg-card)',
      borderRight:   '1px solid var(--border)',
      display:       'flex',
      flexDirection: 'column',
      overflow:      'hidden',
      padding:       '16px 14px',
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '16px' }}>
        <button
          type="button"
          onClick={onNew}
          style={{
            display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px',
            padding: '9px 12px', borderRadius: '9px', background: 'var(--teal)', color: 'white',
            fontWeight: 700, fontSize: '13px', fontFamily: 'inherit', cursor: 'pointer', flex: 1, border: 'none',
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '7px' }}>
            <span aria-hidden="true" style={{ fontSize: '15px', lineHeight: 1 }}>+</span> New chat
          </span>
        </button>
        {onCollapse && (
          <button
            type="button"
            onClick={onCollapse}
            title="Minimize sidebar"
            aria-label="Minimize sidebar"
            style={{
              background: 'transparent', border: 'none', padding: '4px', cursor: 'pointer',
              display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
              color: 'var(--text-muted)', borderRadius: '4px',
              transition: 'color 0.15s, background 0.15s',
            }}
            onMouseEnter={e => { e.currentTarget.style.color = 'var(--text-primary)'; e.currentTarget.style.background = 'var(--bg-secondary)' }}
            onMouseLeave={e => { e.currentTarget.style.color = 'var(--text-muted)'; e.currentTarget.style.background = 'transparent' }}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="15 6 9 12 15 18" />
            </svg>
          </button>
        )}
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '1px', marginBottom: '16px' }}>
        {NAV.map(({ key, label, icon }) => (
          <button
            key={key}
            type="button"
            aria-pressed={nav === key}
            onClick={() => setNav(key)}
            style={{
              display: 'flex', alignItems: 'center', gap: '9px', padding: '8px 10px', borderRadius: '7px',
              fontSize: '13px', fontWeight: nav === key ? 700 : 600, fontFamily: 'inherit', textAlign: 'left',
              color: nav === key ? 'var(--text-primary)' : 'var(--text-secondary)',
              background: nav === key ? 'var(--bg-secondary)' : 'transparent', cursor: 'pointer', border: 'none',
            }}
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" style={{ flexShrink: 0 }}>
              {icon}
            </svg>
            {label}
          </button>
        ))}
      </div>

      {nav === 'chats' && (
        <>
          <div style={SECTION_LABEL_STYLE}>
            Recent analyses
          </div>
          <input
            type="search"
            value={query}
            onChange={e => setQuery(e.target.value)}
            onKeyDown={e => { if (e.key === 'Escape') setQuery('') }}
            placeholder="Search chats"
            aria-label="Search chats"
            style={{
              width: '100%', boxSizing: 'border-box', marginBottom: '8px', padding: '7px 10px',
              borderRadius: '8px', border: '1px solid var(--border)', background: 'var(--bg-secondary)',
              color: 'var(--text-primary)', fontSize: '12.5px', outline: 'none',
            }}
          />
          <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '2px' }}>
            {sessions.length === 0 && (
              <div style={{ padding: '12px 10px', color: 'var(--text-hint, var(--text-muted))', fontSize: '12px', fontStyle: 'italic' }}>
                No sessions yet
              </div>
            )}
            {sessions.length > 0 && visibleSessions.length === 0 && (
              <div style={{ padding: '12px 10px', color: 'var(--text-hint, var(--text-muted))', fontSize: '12px', fontStyle: 'italic' }}>
                No chats match
              </div>
            )}
            {visibleSessions.map(({ id, title }) => {
              const isActive = id === threadId
              return (
                <div
                  key={id}
                  className="session-row"
                  onClick={() => onSwitch(id)}
                  style={{
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px',
                    padding: '9px 10px', borderRadius: '8px', cursor: 'pointer',
                    background: isActive ? 'var(--teal-light)' : 'transparent',
                    borderLeft: `2px solid ${isActive ? 'var(--teal)' : 'transparent'}`,
                    transition: 'background 0.15s',
                  }}
                  onMouseEnter={e => { if (!isActive) e.currentTarget.style.background = 'var(--bg-secondary)' }}
                  onMouseLeave={e => { if (!isActive) e.currentTarget.style.background = 'transparent' }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', overflow: 'hidden' }}>
                    <span style={{
                      width: '6px', height: '6px', borderRadius: '50%', flexShrink: 0,
                      background: isActive ? 'var(--teal)' : 'var(--border-hover)',
                    }} />
                    <span style={{
                      fontSize: '12.5px', fontWeight: isActive ? 700 : 500,
                      color: 'var(--text-primary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
                    }}>
                      {title}
                    </span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexShrink: 0 }}>
                    {/* Not shown for the thread on screen: its own progress is
                        already visible in the chat panel next to it. This is
                        for the one the user just navigated away from. */}
                    {!isActive && <TurnStatusDot status={turnStatus[id]} />}
                    <button
                      onClick={e => handleDelete(e, id)}
                      className="session-delete-btn"
                      title="Delete session"
                      style={{
                        background: 'transparent', border: 'none', color: 'var(--text-muted)', cursor: 'pointer',
                        fontSize: '13px', padding: '2px 4px', borderRadius: '4px', flexShrink: 0, lineHeight: 1,
                        opacity: 0, transition: 'opacity 0.15s, color 0.15s',
                      }}
                    >
                      ✕
                    </button>
                  </div>
                </div>
              )
            })}
            {hasMoreSessions && (
              <button
                type="button"
                onClick={onLoadMoreSessions}
                style={{
                  background: 'transparent', border: 'none', cursor: 'pointer', textAlign: 'left',
                  padding: '9px 10px', borderRadius: '8px', fontSize: '12px', fontWeight: 600,
                  color: 'var(--text-muted)',
                }}
              >
                Load older analyses
              </button>
            )}
          </div>
        </>
      )}

      {nav === 'documents' && (
        <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          <DocumentsPanel onOpen={onOpenDocument} openId={openDocumentId} />
        </div>
      )}

      {nav === 'artifacts' && (
        <>
          <div style={SECTION_LABEL_STYLE}>
            Outputs in this chat
          </div>
          <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '6px' }}>
            {outputs.length === 0 && (
              <div style={{ padding: '12px 10px', color: 'var(--text-muted)', fontSize: '12px', fontStyle: 'italic' }}>
                No outputs in this chat yet
              </div>
            )}
            {outputs.map((item, i) => (
              <OutputRow
                key={`${item.kind}-${item.data.id ?? item.data.chart_id ?? i}`}
                item={item}
                active={focusedOutput?.data === item.data}
                onClick={() => onFocusOutput?.(item)}
              />
            ))}
          </div>
        </>
      )}

      {nav === 'connectors' && (
        <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column' }}>
          <div style={SECTION_LABEL_STYLE}>
            Connected services
          </div>
          <ConnectorsPanel key={connectorsRequest?.nonce ?? 0} focusType={connectorsRequest?.connectorType} />
        </div>
      )}

      <div style={{ marginTop: 'auto' }}>
        <AccountMenu user={user} onLogout={onLogout} onManageConnectors={() => setNav('connectors')} />
      </div>

      <style>{`
        .session-row:hover .session-delete-btn,
        .session-delete-btn:focus { opacity: 1 !important; }
        @keyframes tta-turn-pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.25; }
        }
      `}</style>
    </div>
  )
}
