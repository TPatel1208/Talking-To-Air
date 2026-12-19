import { useEffect, useState } from 'react'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { fetchDocumentList } from '../utils/documentView.js'
import { smallButtonStyle } from '../utils/metadataUiHelpers.js'
import DocumentActions from './DocumentActions'

/* The Documents tab: every document the user has, newest first, each to open in the centre pane or download. */
export default function DocumentsPanel({ onOpen, openId = null }) {
  const [nonce, setNonce] = useState(0)
  const [loaded, setLoaded] = useState({ nonce: -1, documents: [], error: null })
  const loading = loaded.nonce !== nonce

  useEffect(() => {
    let alive = true
    fetchDocumentList({ apiBase: API_BASE, fetcher: apiFetch })
      .then(documents => { if (alive) setLoaded({ nonce, documents, error: null }) })
      .catch(error => { if (alive) setLoaded(prev => ({ nonce, documents: prev.documents, error: error.message || 'Loading documents failed' })) })
    return () => { alive = false }
  }, [nonce])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', minHeight: 0, flex: 1 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ fontSize: '13px', fontWeight: 800, color: 'var(--text-primary)' }}>Documents</div>
        <button type="button" onClick={() => setNonce(n => n + 1)} disabled={loading} style={smallButtonStyle}>
          {loading ? 'Loading…' : 'Refresh'}
        </button>
      </div>
      {loaded.error && <div role="alert" style={{ fontSize: '12px', color: 'var(--error)' }}>{loaded.error}</div>}
      {!loading && !loaded.error && !loaded.documents.length && (
        <div style={{ fontSize: '12px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
          No documents yet. Ask the chat to write up your results as a report.
        </div>
      )}
      <div style={{ overflow: 'auto', minHeight: 0 }}>
        <DocumentActions documents={loaded.documents} onOpen={onOpen} openId={openId} listed />
      </div>
    </div>
  )
}
