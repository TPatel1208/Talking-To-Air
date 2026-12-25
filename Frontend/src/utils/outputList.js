// The outputs of a chat, for the Artifacts tab.
import { reachableArtifacts } from './artifactReachability.js'
import { harnessRunOf } from './chartExport.js'
import { compactDateRange } from './displayFormat.js'
import { isGroundMapArtifact } from './groundMap.js'

const TYPE_LABEL = { map: 'Map', comparison: 'Comparison', timeseries: 'Time series', ranked: 'Ranked days', table: 'Table' }

function chartKey(chart) {
  return chart?.chart_id ?? chart?.id ?? null
}

// Every chart and reachable artifact of the assistant messages, in message
// order. Artifacts are deduped by id; charts by chart_id/id when present,
// otherwise by object identity.
export function outputsOf(messages) {
  const items = []
  const seenArtifacts = new Set()
  const seenCharts = new Set()
  const seenObjects = new Set()
  for (const msg of messages || []) {
    if (!msg || msg.role === 'user') continue
    for (const chart of msg.charts || []) {
      if (!chart) continue
      const key = chartKey(chart)
      if (key != null) {
        if (seenCharts.has(key)) continue
        seenCharts.add(key)
      } else {
        if (seenObjects.has(chart)) continue
        seenObjects.add(chart)
      }
      items.push({ kind: 'chart', data: chart })
    }
    for (const artifact of reachableArtifacts(msg)) {
      if (artifact.id != null) {
        if (seenArtifacts.has(artifact.id)) continue
        seenArtifacts.add(artifact.id)
      } else {
        if (seenObjects.has(artifact)) continue
        seenObjects.add(artifact)
      }
      items.push({ kind: 'artifact', data: artifact })
    }
  }
  return items
}

function chartTag(chart) {
  const type = String(chart.chart_type ?? chart.type ?? '').toLowerCase()
  if (type === 'ranked') return 'Ranked days'
  if (type.includes('compar')) return 'Comparison'
  if (type.includes('map') || type.includes('heat')) return 'Map'
  if (type.includes('time') || type.includes('series') || type.includes('line')) return 'Time series'
  return 'Chart'
}

// { title, subtitle, tag } for a row.
export function outputLabel(item) {
  if (item.kind === 'chart') {
    const chart = item.data
    const p = chart.provenance || {}
    const dateRange = compactDateRange(p.start_date, p.end_date)
    return {
      title: chart.title || p.variable || chart.variable || 'Output',
      subtitle: [p.region_name, dateRange].filter(Boolean).join(' · '),
      tag: chartTag(chart),
    }
  }
  const artifact = item.data
  const rowCount = artifact.rows?.length || artifact.row_count
  let tag = TYPE_LABEL[artifact.type] || artifact.type || 'Output'
  let subtitle = tag
  if (rowCount) {
    if (isGroundMapArtifact(artifact)) {
      tag = 'Map'
      subtitle = `Map · ${rowCount} monitors`
    } else {
      subtitle = `Table · ${rowCount} rows`
    }
  }
  return { title: artifact.title || 'Output', subtitle, tag }
}

// Whether the row offers a CSV download.
export function canDownloadCsv(item) {
  return item.kind === 'artifact' ? item.data?.id != null : chartKey(item.data) != null
}

// The download of the result that made an output (a chart or a table), from a
// reply's downloadableResults; null when that result has none.
export function downloadForOutput(downloads, output) {
  const runId = harnessRunOf(output)
  return runId ? (downloads || []).find(item => item.runId === runId) ?? null : null
}

// The downloads no output card of the reply carries, listed under it instead.
export function downloadsWithoutCard(downloads, outputs) {
  const carried = new Set((outputs || []).map(harnessRunOf).filter(Boolean))
  return (downloads || []).filter(item => !carried.has(item.runId))
}
