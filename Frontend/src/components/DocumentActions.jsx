import { useState } from 'react'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { fetchDocumentDocx, normalizeDocuments } from '../utils/documentDownload.js'
import { saveBlob } from '../utils/saveBlob.js'
import { updatedLabel } from '../utils/documentView.js'

const linkStyle = {
  border: 0, background: 'transparent', color: 'var(--teal-text)', fontSize: '11.5px',
  fontWeight: 700, cursor: 'pointer', padding: 0, fontFamily: 'var(--font)', textDecoration: 'underline',
}

function DocumentRow({ item, onOpen, open, listed }) {
  const [state, setState] = useState('')

  async function download() {
    setState('downloading')
    try {
      const { blob, filename } = await fetchDocumentDocx({
        apiBase: API_BASE, documentId: item.id, title: item.title, fetcher: apiFetch,
      })
      saveBlob(filename, blob)
      setState('')
    } catch (error) {
      setState(error.message || 'Download failed')
    }
  }

  const updated = listed ? updatedLabel(item.updatedAt) : ''
  return (
    <div style={{
      display: 'flex', gap: '4px 8px', alignItems: 'center', flexWrap: 'wrap',
      ...(listed ? { padding: '10px 2px', borderBottom: '1px solid var(--border)' } : {}),
    }}>
      <span style={{
        fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)', overflowWrap: 'anywhere',
        ...(listed ? { flexBasis: '100%', lineHeight: 1.4 } : {}),
      }}>
        {item.title}
      </span>
      {updated && <span style={{ flexBasis: '100%', fontSize: '11px', color: 'var(--text-muted)' }}>{updated}</span>}
      {onOpen && (
        <button type="button" onClick={() => onOpen(item)} disabled={open} style={{ ...linkStyle, opacity: open ? 0.6 : 1 }}>
          {open ? 'Opened' : 'Open'}
        </button>
      )}
      <button type="button" onClick={download} disabled={state === 'downloading'} style={linkStyle}>
        {state === 'downloading' ? 'Preparing download' : 'Download Word'}
      </button>
      {state && state !== 'downloading' && (
        <span role="alert" style={{ fontSize: '11px', color: 'var(--error, #b42318)' }}>{state}</span>
      )}
    </div>
  )
}

/* Under an answer: each document the turn wrote, to open in the centre pane or download as Word. */
// `listed` lays the rows out as the Documents tab's list, each with when it was last updated.
export default function DocumentActions({ documents, onOpen, openId = null, listed = false }) {
  const items = listed ? documents : normalizeDocuments(documents)
  if (!items.length) return null
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: listed ? 0 : '6px', padding: '2px 2px 0' }}>
      {items.map(item => <DocumentRow key={item.id} item={item} onOpen={onOpen} open={item.id === openId} listed={listed} />)}
    </div>
  )
}
