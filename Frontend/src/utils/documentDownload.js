// The documents a chat turn wrote, as {id, title} rows. Anything else is dropped.
export function normalizeDocuments(documents) {
  if (!Array.isArray(documents)) return []
  return documents
    .filter(d => d && typeof d.id === 'string' && d.id)
    .map(d => ({ id: d.id, title: typeof d.title === 'string' && d.title.trim() ? d.title.trim() : 'Report' }))
}

export function documentFileUrl(apiBase, documentId, format) {
  return `${apiBase}/documents/${encodeURIComponent(documentId)}/${format}`
}

function filenameFromDisposition(disposition, fallback) {
  const match = /filename="?([^";]+)"?/i.exec(disposition || '')
  return match?.[1]?.trim() || fallback
}

function fallbackFilename(title, format) {
  const base = String(title || '').replace(/[\\/:*?"<>|]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 80)
  return `${base || 'report'}.${format}`
}

// Fetches a document as 'docx' or 'pdf' through `fetcher` (apiFetch, so the request is
// authenticated) and returns its blob and filename. Throws on a failed fetch.
export async function fetchDocumentFile({ apiBase, documentId, title, format, fetcher }) {
  const response = await fetcher(documentFileUrl(apiBase, documentId, format))
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(body?.detail || `Download failed with status ${response.status}`)
  }
  const blob = await response.blob()
  return {
    blob,
    filename: filenameFromDisposition(response.headers?.get?.('content-disposition'), fallbackFilename(title, format)),
  }
}
