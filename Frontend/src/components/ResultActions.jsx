import { useState } from 'react'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { connectorNotices, downloadableResults, offersConnect } from '../utils/resultMode.js'
import { fetchResultArchive } from '../utils/resultDownload.js'
import { downloadsWithoutCard } from '../utils/outputList.js'
import ModeBadge from './ModeBadge'

const linkStyle = {
  border: 0, background: 'transparent', color: 'var(--teal-text)', fontSize: '11.5px',
  fontWeight: 700, cursor: 'pointer', padding: 0, fontFamily: 'var(--font)', textDecoration: 'underline',
}

const errorStyle = { fontSize: '11px', color: 'var(--error, #b42318)' }

function saveBlob(filename, blob) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

// '' when idle, 'downloading' while the archive is fetched, else the error to show.
function useResultDownload(item) {
  const [state, setState] = useState('')

  async function download() {
    setState('downloading')
    try {
      const { blob, filename } = await fetchResultArchive({
        apiBase: API_BASE, runId: item.runId, fallbackName: item.filename, fetcher: apiFetch,
      })
      saveBlob(filename, blob)
      setState('')
    } catch (error) {
      setState(error.message || 'Download failed')
    }
  }

  return [state, download]
}

function DownloadResult({ item, many }) {
  const [state, download] = useResultDownload(item)

  return (
    <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
      <button type="button" onClick={download} disabled={state === 'downloading'} style={linkStyle}>
        {state === 'downloading' ? 'Preparing download' : 'Download result'}
      </button>
      {many && <ModeBadge badge={item.badge} />}
      {state && state !== 'downloading' && (
        <span style={errorStyle}>{state}</span>
      )}
    </div>
  )
}

/* In the artifact pane's header: the download of the result that made the
 * output it shows. */
export function PaneResultDownload({ item }) {
  const [state, download] = useResultDownload(item)
  const busy = state === 'downloading'
  const error = state && !busy ? state : ''

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
      {error && (
        <span role="alert" title={error} style={{ ...errorStyle, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {error}
        </span>
      )}
      <button
        type="button"
        onClick={download}
        disabled={busy}
        title="Download the result that made this (.zip)"
        style={{
          display: 'flex', alignItems: 'center', gap: '6px', flexShrink: 0,
          height: '30px', padding: '0 10px', borderRadius: '8px',
          border: '1px solid var(--border)', background: 'var(--bg-card)',
          color: 'var(--teal-text)', fontFamily: 'var(--font)', fontSize: '12px', fontWeight: 700,
          cursor: busy ? 'progress' : 'pointer',
        }}
      >
        <svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 3v12M7 10l5 5 5-5M5 21h14" />
        </svg>
        {busy ? 'Preparing download' : 'Download result'}
      </button>
    </div>
  )
}

/* Under an answer: why a run stopped on a missing connector, with a way to
 * connect it (none when the service is down), and a download of each
 * finished result no output card carries. */
export default function ResultActions({ results, onOpenConnectors, carriedOutputs = [] }) {
  const notices = connectorNotices(results)
  const downloads = downloadsWithoutCard(downloadableResults(results), carriedOutputs)
  if (!notices.length && !downloads.length) return null

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', padding: '2px 2px 0' }}>
      {notices.map((notice, i) => (
        <div
          key={notice.runId || i}
          style={{
            fontSize: '12px', lineHeight: 1.5, color: 'var(--text-secondary)',
            background: 'var(--amber-bg, #fff8e6)', border: '1px solid var(--amber, #d99100)',
            borderRadius: '8px', padding: '8px 10px',
          }}
        >
          <span>{notice.reason}</span>{' '}
          {onOpenConnectors && offersConnect(notice) && (
            <button type="button" onClick={() => onOpenConnectors(notice.connector)} style={linkStyle}>
              Connect {notice.connectorName}
            </button>
          )}
        </div>
      ))}
      {downloads.map(item => (
        <DownloadResult key={item.runId} item={item} many={downloads.length > 1} />
      ))}
    </div>
  )
}
