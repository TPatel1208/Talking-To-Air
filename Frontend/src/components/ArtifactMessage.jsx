import { useEffect, useMemo, useState } from 'react'
import { sortArtifactRows } from '../utils/artifactTable'
import { apiFetch } from '../utils/apiFetch.js'
import { formatStatValue, formatUnits } from '../utils/displayFormat.js'
import SciText from './SciText.jsx'
import { API_BASE } from '../config.js'

const PAGE_SIZE = 100

function formatCell(value) {
  if (value === null || value === undefined) return ''
  if (Array.isArray(value)) return value.join(', ')
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

const TYPE_LABEL = { map: 'Map', comparison: 'Comparison', timeseries: 'Time series', ranked: 'Ranked days' }

function TypeBadge({ type }) {
  return (
    <span style={{
      fontSize: '10px', fontWeight: 600, color: 'var(--text-muted)',
      textTransform: 'uppercase', letterSpacing: '0.04em',
      border: '1px solid var(--border)', borderRadius: '4px', padding: '2px 6px',
    }}>
      {TYPE_LABEL[type] || type}
    </span>
  )
}

function CardShell({ artifact, children }) {
  return (
    <div style={{
      border: '1px solid var(--border)', borderRadius: '8px', margin: '12px 0',
      background: 'var(--bg-primary)', overflow: 'hidden',
    }}>
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px',
        padding: '10px 12px', borderBottom: '1px solid var(--border)',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
          <TypeBadge type={artifact.type} />
          <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-primary)', overflowWrap: 'anywhere' }}>
            {artifact.title || 'Untitled artifact'}
          </div>
        </div>
      </div>
      <div style={{ padding: '10px 12px', fontSize: '12px', color: 'var(--text-secondary)' }}>
        {children}
      </div>
    </div>
  )
}

export function MetaRow({ label, value }) {
  if (value === null || value === undefined || value === '') return null
  return (
    <div style={{ display: 'flex', gap: '6px', marginBottom: '4px' }}>
      <span style={{ color: 'var(--text-muted)', flexShrink: 0 }}>{label}:</span>
      <span style={{ overflowWrap: 'anywhere' }}><SciText>{value}</SciText></span>
    </div>
  )
}

function MapArtifactCard({ artifact }) {
  const meta = artifact.metadata || {}
  return (
    <CardShell artifact={artifact}>
      <MetaRow label="Variable" value={meta.variable} />
      <MetaRow label="Units" value={formatUnits(meta.units)} />
      <MetaRow label="Bounding box" value={meta.bbox?.map(v => Number(v).toFixed(2)).join(', ')} />
      <MetaRow label="Color range" value={meta.colorbar ? `${meta.colorbar.vmin} to ${meta.colorbar.vmax}` : null} />
      <MetaRow label="Source handles" value={meta.source_handles?.join(', ')} />
    </CardShell>
  )
}

// A vertical profile's card. Layer ordering is on it because "which end of
// this array is the sky" is a fact about the product, not a rendering choice --
// a reader pulling this artifact months later needs it as much as the chart did.
function ProfileArtifactCard({ artifact }) {
  const meta = artifact.metadata || {}
  return (
    <CardShell artifact={artifact}>
      <MetaRow label="Variable" value={meta.variable} />
      <MetaRow label="Units" value={formatUnits(meta.units)} />
      <MetaRow label="Layers" value={meta.layer_count} />
      <MetaRow
        label="Vertical axis"
        value={meta.vertical_axis && `${meta.vertical_axis}${meta.vertical_units ? ` (${formatUnits(meta.vertical_units)})` : ''}`}
      />
      <MetaRow label="Layer order" value={meta.layer_order} />
      <MetaRow label="Source handles" value={meta.source_handles?.join(', ')} />
    </CardShell>
  )
}

function RankedArtifactCard({ artifact }) {
  const meta = artifact.metadata || {}
  const reference = meta.reference
  return (
    <CardShell artifact={artifact}>
      <MetaRow label="Variable" value={meta.variable} />
      <MetaRow label="Units" value={formatUnits(meta.units)} />
      <MetaRow label="Days ranked" value={meta.day_count} />
      <MetaRow label="Event days" value={meta.event_days?.join(', ')} />
      <MetaRow label={reference?.label || 'Reference'} value={reference ? formatStatValue(reference.value, meta.units) : null} />
      <MetaRow label="Source handles" value={meta.source_handles?.join(', ')} />
    </CardShell>
  )
}

function ComparisonArtifactCard({ artifact }) {
  const meta = artifact.metadata || {}
  return (
    <CardShell artifact={artifact}>
      <MetaRow label="Mode" value={meta.mode} />
      <MetaRow
        label="Panels"
        value={(meta.panels || []).map(p => p.title || p.handle).join(', ')}
      />
      <MetaRow label="Source handles" value={meta.source_handles?.join(', ')} />
    </CardShell>
  )
}

function TimeseriesArtifactCard({ artifact }) {
  const meta = artifact.metadata || {}
  return (
    <CardShell artifact={artifact}>
      <MetaRow
        label="Series"
        value={(meta.series || [])
          .map(s => s.station_id ? `${s.label} (${s.source_kind}, ${s.station_id})` : `${s.label} (${s.source_kind})`)
          .join('; ')}
      />
      <MetaRow label="Source handles" value={meta.source_handles?.join(', ')} />
    </CardShell>
  )
}

export function TableArtifactMessage({ artifact }) {
  const [page, setPage] = useState({ columns: [], rows: [], total_rows: artifact?.row_count || 0, offset: 0, limit: PAGE_SIZE })
  const [offset, setOffset] = useState(0)
  const [sort, setSort] = useState({ column: null, direction: 'asc' })
  const [status, setStatus] = useState('loading')
  const [error, setError] = useState('')

  useEffect(() => {
    if (!artifact?.id || artifact.type !== 'table') return undefined
    let cancelled = false
    async function loadPage() {
      setStatus('loading')
      setError('')
      try {
        const response = await apiFetch(`${API_BASE}/artifacts/${artifact.id}?offset=${offset}&limit=${PAGE_SIZE}`)
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const data = await response.json()
        if (!cancelled) {
          setPage(data)
          setStatus('ready')
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message || 'Unable to load table')
          setStatus('failed')
        }
      }
    }
    loadPage()
    return () => {
      cancelled = true
    }
  }, [artifact?.id, artifact?.type, offset])

  const visibleColumns = useMemo(() => (
    page.columns?.length
      ? page.columns
      : Object.keys(page.rows?.[0] || {})
  ), [page.columns, page.rows])

  const visibleRows = useMemo(() => {
    const rows = [...(page.rows || [])]
    if (!sort.column) return rows
    return sortArtifactRows(rows, sort.column, sort.direction)
  }, [page.rows, sort])

  const totalRows = page.total_rows ?? artifact.row_count ?? 0
  const pageStart = totalRows ? offset + 1 : 0
  const pageEnd = Math.min(offset + (page.rows?.length || 0), totalRows)
  const canPrev = offset > 0
  const canNext = offset + PAGE_SIZE < totalRows

  if (!artifact || artifact.type !== 'table') return null

  function toggleSort(column) {
    setSort(current => (
      current.column === column
        ? { column, direction: current.direction === 'asc' ? 'desc' : 'asc' }
        : { column, direction: 'asc' }
    ))
  }

  return (
    <div style={{
      border: '1px solid var(--border)',
      borderRadius: '8px',
      overflow: 'hidden',
      margin: '12px 0',
      background: 'var(--bg-primary)',
    }}>
      {status === 'failed' ? (
        <div style={{ padding: '12px', fontSize: '12px', color: 'var(--danger, #b42318)' }}>
          {error}
        </div>
      ) : (
        <>
          <div style={{ overflow: 'auto', maxHeight: '420px' }}>
            <table style={{ borderCollapse: 'collapse', width: '100%', fontSize: '12px' }}>
              <thead>
                <tr>
                  {visibleColumns.map(column => (
                    <th key={column} onClick={() => toggleSort(column)} style={{
                      position: 'sticky',
                      top: 0,
                      background: 'var(--bg-secondary)',
                      borderBottom: '1px solid var(--border)',
                      color: 'var(--text-secondary)',
                      fontWeight: 600,
                      padding: '7px 10px',
                      textAlign: 'left',
                      whiteSpace: 'nowrap',
                      cursor: 'pointer',
                      userSelect: 'none',
                    }}>
                      {column}{sort.column === column ? ` ${sort.direction}` : ''}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {status === 'loading' ? (
                  <tr>
                    <td colSpan={Math.max(visibleColumns.length, 1)} style={{ padding: '12px', color: 'var(--text-muted)' }}>
                      Loading table...
                    </td>
                  </tr>
                ) : visibleRows.map((row, rowIndex) => (
                  <tr key={`${offset}-${rowIndex}`}>
                    {visibleColumns.map(column => (
                      <td key={column} style={{
                        borderBottom: '1px solid var(--border)',
                        padding: '7px 10px',
                        color: 'var(--text-primary)',
                        whiteSpace: 'nowrap',
                      }}>
                        {formatCell(row[column])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '8px',
            padding: '9px 12px',
            borderTop: '1px solid var(--border)',
            fontSize: '12px',
            color: 'var(--text-muted)',
          }}>
            <span>{pageStart.toLocaleString()}-{pageEnd.toLocaleString()} of {totalRows.toLocaleString()}</span>
            <div style={{ display: 'flex', gap: '6px' }}>
              <button type="button" disabled={!canPrev} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))} style={pagerStyle(canPrev)}>
                Prev
              </button>
              <button type="button" disabled={!canNext} onClick={() => setOffset(offset + PAGE_SIZE)} style={pagerStyle(canNext)}>
                Next
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

function pagerStyle(enabled) {
  return {
    border: '1px solid var(--border)',
    borderRadius: '6px',
    background: enabled ? 'var(--bg-secondary)' : 'transparent',
    color: enabled ? 'var(--text-secondary)' : 'var(--text-muted)',
    padding: '5px 9px',
    fontSize: '12px',
    cursor: enabled ? 'pointer' : 'default',
  }
}

export default function ArtifactMessage({ artifact }) {
  if (!artifact) return null
  switch (artifact.type) {
    case 'table': return <TableArtifactMessage artifact={artifact} />
    case 'map': return <MapArtifactCard artifact={artifact} />
    case 'comparison': return <ComparisonArtifactCard artifact={artifact} />
    case 'timeseries': return <TimeseriesArtifactCard artifact={artifact} />
    case 'profile': return <ProfileArtifactCard artifact={artifact} />
    case 'ranked': return <RankedArtifactCard artifact={artifact} />
    default: return null
  }
}
