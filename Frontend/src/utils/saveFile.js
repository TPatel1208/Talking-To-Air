import { apiFetch } from './apiFetch.js'
import { saveBlob } from './saveBlob.js'

export function filenameFromDisposition(disposition, fallback) {
  const match = /filename="?([^";]+)"?/i.exec(disposition || '')
  return match?.[1]?.trim() || fallback
}

export function fileBase(title, fallback = 'chart') {
  return String(title || fallback)
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 80) || fallback
}

// Fetches a file from the API and saves it under the name the server gives it. Throws the server's reason on failure.
export async function saveFromUrl(url, fallbackFilename) {
  const response = await apiFetch(url)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = typeof body?.detail === 'string' ? body.detail : ''
    throw new Error(detail || `Download failed with status ${response.status}`)
  }
  saveBlob(filenameFromDisposition(response.headers.get('content-disposition'), fallbackFilename), await response.blob())
}

function csvEscape(value) {
  if (value == null) return ''
  const text = String(value)
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

export function saveRowsAsCsv(rows, filename) {
  const headers = Object.keys(rows[0] || {})
  const lines = [headers, ...rows.map(row => headers.map(header => row[header]))]
  saveBlob(filename, new Blob([lines.map(line => line.map(csvEscape).join(',')).join('\n')], { type: 'text/csv;charset=utf-8' }))
}
