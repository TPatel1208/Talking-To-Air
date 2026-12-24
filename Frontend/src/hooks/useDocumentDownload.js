import { useState } from 'react'
import { API_BASE } from '../config.js'
import { apiFetch } from '../utils/apiFetch.js'
import { fetchDocumentFile } from '../utils/documentDownload.js'
import { saveBlob } from '../utils/saveBlob.js'

// Saves a document as 'docx' or 'pdf'. `busy` is the format being prepared, or null; `error` is why the last one failed.
export function useDocumentDownload(documentId, title) {
  const [state, setState] = useState({ busy: null, error: '' })
  async function download(format) {
    setState({ busy: format, error: '' })
    try {
      const { blob, filename } = await fetchDocumentFile({ apiBase: API_BASE, documentId, title, format, fetcher: apiFetch })
      saveBlob(filename, blob)
      setState({ busy: null, error: '' })
    } catch (error) {
      setState({ busy: null, error: error.message || 'Download failed' })
    }
  }
  return { ...state, download }
}
