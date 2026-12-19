// The documents a chat turn wrote, as {id, title} rows. Anything else is dropped.
export function normalizeDocuments(documents) {
  if (!Array.isArray(documents)) return []
  return documents
    .filter(d => d && typeof d.id === 'string' && d.id)
    .map(d => ({ id: d.id, title: typeof d.title === 'string' && d.title.trim() ? d.title.trim() : 'Report' }))
}

export function documentDocxUrl(apiBase, documentId) {
  return `${apiBase}/documents/${encodeURIComponent(documentId)}/docx`
}

function filenameFromDisposition(disposition, fallback) {
  const match = /filename="?([^";]+)"?/i.exec(disposition || '')
  return match?.[1]?.trim() || fallback
}

function fallbackFilename(title) {
  const base = String(title || '').replace(/[\\/:*?"<>|]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 80)
  return `${base || 'report'}.docx`
}

// Fetches a document's Word file through `fetcher` (apiFetch, so the request is
// authenticated) and returns its blob and filename. Throws on a failed fetch.
export async function fetchDocumentDocx({ apiBase, documentId, title, fetcher }) {
  const response = await fetcher(documentDocxUrl(apiBase, documentId))
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(body?.detail || `Download failed with status ${response.status}`)
  }
  const blob = await response.blob()
  return {
    blob,
    filename: filenameFromDisposition(response.headers?.get?.('content-disposition'), fallbackFilename(title)),
  }
}
