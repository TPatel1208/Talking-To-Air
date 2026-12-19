import { useState } from 'react'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { fetchDocumentDocx, normalizeDocuments } from '../utils/documentDownload.js'

const linkStyle = {
  border: 0, background: 'transparent', color: 'var(--teal-text)', fontSize: '11.5px',
  fontWeight: 700, cursor: 'pointer', padding: 0, fontFamily: 'var(--font)', textDecoration: 'underline',
}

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

function DocumentRow({ item }) {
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

  return (
    <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
      <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)', overflowWrap: 'anywhere' }}>
        {item.title}
      </span>
      <button type="button" onClick={download} disabled={state === 'downloading'} style={linkStyle}>
        {state === 'downloading' ? 'Preparing download' : 'Download Word'}
      </button>
      {state && state !== 'downloading' && (
        <span role="alert" style={{ fontSize: '11px', color: 'var(--error, #b42318)' }}>{state}</span>
      )}
    </div>
  )
}

/* Under an answer: a Word download for each document the turn wrote. */
export default function DocumentActions({ documents }) {
  const items = normalizeDocuments(documents)
  if (!items.length) return null
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', padding: '2px 2px 0' }}>
      {items.map(item => <DocumentRow key={item.id} item={item} />)}
    </div>
  )
}
