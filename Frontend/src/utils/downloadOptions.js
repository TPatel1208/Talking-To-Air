// The files a document, an output or a result can be saved as. Every Download menu is built from these:
// { key, label, detail, save }. Instead of `save`, `unavailable` marks a file that cannot be made, and `onScreen` a picture
// only the pane showing it can save.
import { API_BASE } from '../config.js'
import { apiFetch } from './apiFetch.js'
import { harnessRunOf, resolveCsvExport, resolveNetcdfExport } from './chartExport.js'
import { fetchDocumentFile } from './documentDownload.js'
import { fetchResultArchive } from './resultDownload.js'
import { satelliteImageFilename } from './satelliteImage.js'
import { saveBlob } from './saveBlob.js'
import { fileBase, saveFromUrl, saveRowsAsCsv } from './saveFile.js'

// Polygon maps have no server export of their own.
const POLYGON_TYPES = new Set(['smoke_map', 'polygon_map'])

export function documentDownloads(doc) {
  const save = format => async () => {
    const { blob, filename } = await fetchDocumentFile({
      apiBase: API_BASE, documentId: doc.id, title: doc.title, format, fetcher: apiFetch,
    })
    saveBlob(filename, blob)
  }
  return [
    { key: 'docx', label: 'Word', detail: 'Editable document (.docx)', save: save('docx') },
    { key: 'pdf', label: 'PDF', detail: 'For reading and sharing (.pdf)', save: save('pdf') },
  ]
}

export function resultDownloads(result) {
  if (!result) return []
  return [{
    key: 'zip', label: 'Full result', detail: 'Data, methods and provenance (.zip)',
    save: async () => {
      const { blob, filename } = await fetchResultArchive({
        apiBase: API_BASE, runId: result.runId, fallbackName: result.filename, fetcher: apiFetch,
      })
      saveBlob(filename, blob)
    },
  }]
}

function unavailable(option, chart, resolved) {
  const detail = harnessRunOf(chart) ? 'Not available for this chart; its result may hold the data' : resolved.message
  return { ...option, detail, unavailable: true }
}

function chartDownloads(chart, onScreen) {
  const base = fileBase(chart.title || chart.metadata?.name || chart.type)
  const png = { key: 'png', label: 'PNG', detail: 'Image (.png)' }
  if (POLYGON_TYPES.has(chart.type)) return onScreen ? [{ ...png, onScreen: true }] : []

  if (chart.type === 'satellite_image') {
    const url = chart.overlay?.url
    return url ? [{ ...png, save: () => saveFromUrl(`${API_BASE}${url}`, satelliteImageFilename(chart)) }] : []
  }

  if (chart.type === 'weather_chart') {
    return chart.chart_id ? [{ ...png, save: () => saveFromUrl(`${API_BASE}/chart/${chart.chart_id}/export.png`, `${base}.png`) }] : []
  }

  const options = []
  if (chart.chart_id && chart.export) {
    options.push({ ...png, save: () => saveFromUrl(`${API_BASE}/chart/${chart.chart_id}/export.png`, `${base}.png`) })
  } else if (onScreen) {
    options.push({ ...png, onScreen: true })
  }

  const csv = { key: 'csv', label: 'CSV', detail: 'Values as a table (.csv)' }
  const rows = resolveCsvExport(chart)
  if (rows.kind === 'unavailable') options.push(unavailable(csv, chart, rows))
  else if (rows.kind === 'client') options.push({ ...csv, save: async () => saveRowsAsCsv(rows.rows, `${base}.csv`) })
  else options.push({ ...csv, save: () => saveFromUrl(rows.url, `${base}.csv`) })

  const netcdf = { key: 'nc', label: 'NetCDF', detail: 'Source data with its grid and units (.nc)' }
  const grid = resolveNetcdfExport(chart)
  if (grid.kind === 'unavailable') options.push(unavailable(netcdf, chart, grid))
  else options.push({ ...netcdf, save: () => saveFromUrl(grid.url, `${base}.nc`) })
  return options
}

// The files of a chart or artifact. `onScreen` says the pane is drawing it, so its picture can be saved from there when
// the server does not draw it.
export function outputDownloads(item, { onScreen = false } = {}) {
  const data = item?.data
  if (!data) return []
  if (item.kind === 'chart') return chartDownloads(data, onScreen)
  if (data.id == null) return []
  const base = fileBase(data.title || data.id, 'artifact')
  const csv = url => ({ key: 'csv', label: 'CSV', detail: 'Values as a table (.csv)', save: () => saveFromUrl(url, `${base}.csv`) })
  if (data.type === 'table') return [csv(`${API_BASE}/artifacts/${data.id}/csv`)]
  return [
    { key: 'png', label: 'PNG', detail: 'Image (.png)', save: () => saveFromUrl(`${API_BASE}/chart/${data.id}/export.png`, `${base}.png`) },
    csv(`${API_BASE}/chart/${data.id}/export.csv`),
  ]
}

export const availableDownloads = options => options.filter(option => !option.unavailable)
