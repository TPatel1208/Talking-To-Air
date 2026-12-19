import { useMemo, useState, useEffect, useRef } from 'react'
import { asSmokeMap } from '../utils/hmsMap.js'
import { TimeSeriesPanel, ProfilePanel, ChartToolbar } from './ChartMessage'
import MapLibreHeatmapPanel from './MapLibreHeatmapPanel.jsx'
import MapLibreSmokePanel from './MapLibreSmokePanel.jsx'
import MapLibrePolygonPanel from './MapLibrePolygonPanel.jsx'
import HeatmapMultiPanel from './HeatmapMultiPanel.jsx'
import CompareGrid from './CompareGrid.jsx'
import ArtifactMessage, { TableArtifactMessage } from './ArtifactMessage'
import TableMapPanel from './TableMapPanel.jsx'
import DocumentViewer from './DocumentViewer.jsx'
import RelatedVariablesPanel from './RelatedVariablesPanel.jsx'
import MapScrubber from './MapScrubber.jsx'
import DiscoverJobsControl from './DiscoverJobsControl.jsx'
import { useFrameStack } from '../hooks/useFrameStack.js'
import { resolveFrameState } from '../utils/frameAxis.js'
import { resolveScrubberScale } from '../utils/frameScale.js'
import { resolveFrameDelta } from '../utils/frameDelta.js'
import { statsForStop, formatFrameQaRate } from '../utils/frameStats.js'
import {
  extentOverstatementNote, resolveScrubStop, resolveStatisticChoice, resolveStatisticSource,
} from '../utils/frameStatistic.js'
import { selectFrame } from '../utils/frameStack.js'
import { PANEL_MIN_WIDTH, PANEL_HEADER_HEIGHT } from '../utils/panelLayout.js'
import { MetadataOverview } from './MetadataOverview.jsx'
import ModeBadge from './ModeBadge'
import { modeBadge } from '../utils/resultMode.js'
import { MetaField } from './metadataPrimitives.jsx'
import { smallButtonStyle, copyToClipboard } from '../utils/metadataUiHelpers.js'
import { resolveMasking, resolveRegionFidelity, formatQaPassRate, regionTypeNote, regionOriginNote } from '../utils/maskingProvenance'
import { evidenceRows } from '../utils/evidenceSummary'
import { compactDateRange, formatStatValue, formatUnits } from '../utils/displayFormat.js'
import SciText from './SciText.jsx'
import { filledCharts } from '../utils/compareMode'
import { focusChartPayload } from '../utils/compareSlotOverview'
import { shouldShowCollapseHint } from '../utils/compareLayoutHint'
import {
  NOT_AVAILABLE, fmt, spatialFields, temporalFields,
  qaMethodologyFields, variableDefinitionFields, reproducibilityFields,
  reproducibilityQuery, rawMetadataJson,
} from '../utils/metadataDisplay'
import {
  tableOverviewFields, tableDetailsFields,
  groundValidationOverviewFields, groundValidationDetailsFields,
  rawArtifactMetadataJson,
} from '../utils/artifactMetadataDisplay'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { isGroundMapArtifact } from '../utils/groundMap.js'

// Every render branch of this panel is the same flex child of the app's one
// row, so every one of them needs the same floor. It used to be `minWidth: 0`
// written out five times -- and `minWidth: 0` is precisely what defeats the
// automatic minimum content size, so with the three fixed-width side panels
// open at a 556 px viewport this column resolved to 0 px and went off-screen,
// map included. Five literals is five chances for one branch to keep the bug;
// the one that keeps it is the branch nobody opens on a narrow screen.
const panelRootStyle = {
  flex: 1,
  minWidth: `${PANEL_MIN_WIDTH}px`,
  display: 'flex',
  flexDirection: 'column',
  background: 'var(--bg-primary)',
}

// Most branches also clip their own overflow; the empty state deliberately does
// not, because it centres its content rather than scrolling it.
const panelRootClipped = { ...panelRootStyle, overflow: 'hidden' }

// Shared header style so the bottom border aligns with the chat header border.
const panelHeaderStyle = {
  height: `${PANEL_HEADER_HEIGHT}px`,
  padding: '0 22px',
  borderBottom: '1px solid var(--border)',
  display: 'flex',
  alignItems: 'center',
  gap: '24px',
  flexShrink: 0,
  boxSizing: 'border-box',
}

const panelTitleStyle = {
  fontSize: '16px',
  fontWeight: 800,
  color: 'var(--text-primary)',
  minWidth: 0,
  display: '-webkit-box',
  WebkitLineClamp: 2,
  WebkitBoxOrient: 'vertical',
  overflow: 'hidden',
  textOverflow: 'ellipsis',
  wordBreak: 'break-word',
  lineHeight: 1.25,
}

const SINGLE_MAP_MAX_HEIGHT = 560
const SINGLE_MAP_MIN_HEIGHT = 320

// The single map, sized to the visible height of the scroll pane it sits in so
// the map, its title and its colorbar fit on a laptop screen without scrolling.
// Capped at the old fixed height so taller screens look the same. It mounts
// only once measured, so maplibre is built at its real size.
function FittedSingleMap(props) {
  const ref = useRef(null)
  const [height, setHeight] = useState(null)
  useEffect(() => {
    const wrapper = ref.current
    const pane = wrapper?.parentElement
    if (!pane) return undefined
    const measure = () => {
      const style = getComputedStyle(pane)
      const visible = pane.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)
      // `height` sizes the map and colorbar only; the panel's title sits on
      // top of it and wraps with the width, so take off whatever the last
      // render drew beyond `height`.
      setHeight((prev) => {
        const extra = prev === null ? 0 : wrapper.offsetHeight - prev
        return Math.floor(Math.min(SINGLE_MAP_MAX_HEIGHT, Math.max(SINGLE_MAP_MIN_HEIGHT, visible - extra)))
      })
    }
    const observer = new ResizeObserver(measure)
    observer.observe(pane)
    observer.observe(wrapper)
    return () => observer.disconnect()
  }, [])
  return (
    <div ref={ref} style={{ flexShrink: 0 }}>
      {height !== null && <MapLibreHeatmapPanel {...props} height={height} />}
    </div>
  )
}

function chartTitle(chart) {
  return chart.title || chart.provenance?.variable || chart.variable || 'Output'
}

function chartMetaChips(chart) {
  const p = chart.provenance || {}
  const chips = []
  if (p.dataset) chips.push(p.dataset)
  const units = chart.units || p.units
  if (units) chips.push(formatUnits(units))
  const dateRange = compactDateRange(p.start_date, p.end_date, ' → ')
  if (dateRange) chips.push(dateRange)
  if (p.region_name) chips.push(p.region_name)
  return chips
}

function artifactMetaChips(artifact) {
  const meta = artifact?.metadata || {}
  const chips = []
  const firstRow = Array.isArray(artifact?.rows) ? artifact.rows[0] : null
  const variable = meta.variable || firstRow?.pollutant_standard || meta.endpoint
  const units = meta.units || firstRow?.units
  const date = firstRow?.date || firstRow?.period
  if (variable) chips.push(variable)
  if (units) chips.push(formatUnits(units))
  if (date) chips.push(date)
  if (Array.isArray(meta.bbox)) chips.push(meta.bbox.map(v => Number(v).toFixed(2)).join(', '))
  if (Array.isArray(artifact?.rows) && artifact.rows.length) {
    chips.push(`${artifact.rows.length} stations`)
  }
  return chips
}

function TabButton({ label, active, onClick }) {
  return (
    <div
      onClick={onClick}
      style={{
        fontSize: '13px', fontWeight: 700,
        color: active ? 'var(--text-primary)' : 'var(--text-muted)',
        padding: '8px 14px 12px', cursor: 'pointer',
        borderBottom: `2px solid ${active ? 'var(--teal)' : 'transparent'}`,
      }}
    >
      {label}
    </div>
  )
}

function MetaChip({ children }) {
  return (
    <div style={{
      fontSize: '11.5px', fontWeight: 600, color: 'var(--text-secondary)',
      background: 'var(--bg-secondary)', border: '1px solid var(--border)',
      borderRadius: '7px', padding: '5px 10px',
    }}>
      <SciText>{children}</SciText>
    </div>
  )
}

// `subtitle` states what a number was computed over. Two percentages in one
// grid that answer different questions are only safe when each says so.
function StatCard({ label, value, subtitle }) {
  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: '10px', padding: '11px 13px',
    }}>
      <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '5px' }}>{label}</div>
      <div style={{ fontSize: '15px', fontWeight: 800, fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}><SciText>{value}</SciText></div>
      {subtitle && (
        <div style={{ fontSize: '10.5px', color: 'var(--text-muted)', marginTop: '4px', lineHeight: 1.35 }}>
          {subtitle}
        </div>
      )}
    </div>
  )
}

// Read-only QA-flag masking provenance. Lets the user see whether QA masking
// actually ran on the plotted data (and by which tier) rather than inferring
// it from the valid-pixel count above. Renders nothing when the payload
// carries no masking record.
// The plain-language caveat for a region_type that isn't faithful lives in
// utils/maskingProvenance so it can be tested (no jsdom here).

// `masking` is optional: StatisticsTab hoists one resolveMasking(chart) and
// shares it with the pass-rate card so both read the identical object. Falls
// back to resolving its own so the component stays independently usable
// (MetadataOverview and the compare surface render it standalone).
function MaskingDisclosure({ chart, masking: hoistedMasking }) {
  const ownMasking = useMemo(() => resolveMasking(chart), [chart])
  const masking = hoistedMasking !== undefined ? hoistedMasking : ownMasking
  const region = useMemo(() => resolveRegionFidelity(chart), [chart])
  const passRate = formatQaPassRate(masking)
  if (!masking && !region) return null
  return (
    <div style={{
      background: 'var(--bg-secondary)', border: '1px solid var(--border)',
      borderRadius: '10px', padding: '11px 13px',
    }}>
      {masking && (
        <>
          <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '5px' }}>
            QA-flag masking
          </div>
          {/* The status and the rate it produced read as one fact --
              "verified" alone never said how much data the mask discarded. */}
          <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {masking.qaStatus}{passRate !== null && ` — ${passRate} of checked pixels passed`}
          </div>
          {masking.qaSource && (
            <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '4px' }}>
              Source: {masking.qaSource}
            </div>
          )}
          {masking.qaNote && (
            <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '4px', lineHeight: 1.45 }}>
              {masking.qaNote}
            </div>
          )}
        </>
      )}
      {region && (
        <div style={{ marginTop: masking ? '9px' : 0 }}>
          <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '5px' }}>
            Region fidelity
          </div>
          <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
            {region.displayName ? <strong>{region.displayName}</strong> : 'Region'}{' '}
            {regionTypeNote(region.regionType)}
            {/* Rasterization fidelity and shape provenance are two
                facts, and a self-healed composite must still say it was a
                construction. Rendered only when the origin adds something the
                note above doesn't already say. */}
            {regionOriginNote(region.regionOrigin) && ` — ${regionOriginNote(region.regionOrigin)}`}
          </div>
        </div>
      )}
    </div>
  )
}

// Deterministic "Supporting information": factual companion
// evidence -- QA pass rate, retrieval uncertainty, cloud fraction, aerosol
// index -- co-located with the plotted science variable and carrying honest
// coverage, computed backend-side (provenance.evidence). No narrative: a
// checklist of facts. Omits itself entirely when the file carries no evidence
// bands (e.g. MODIS AOD), rather than showing an empty grid.
function EvidenceSection({ chart }) {
  const rows = useMemo(() => evidenceRows(chart), [chart])
  if (!rows.length) return null
  return (
    <div style={{
      background: 'var(--bg-secondary)', border: '1px solid var(--border)',
      borderRadius: '10px', padding: '11px 13px',
    }}>
      <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '8px' }}>
        Supporting information
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '9px' }}>
        {rows.map(row => (
          <div key={row.key} style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: '12px' }}>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: '12.5px', fontWeight: 700, color: 'var(--text-primary)', overflowWrap: 'anywhere' }}>
                {row.label}
              </div>
              {row.coverageText && (
                <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                  {row.coverageText}
                </div>
              )}
            </div>
            <div style={{ fontSize: '13px', fontWeight: 800, fontFamily: 'var(--font-mono)', color: 'var(--text-primary)', whiteSpace: 'nowrap', textAlign: 'right' }}>
              <SciText>{row.valueText}</SciText>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

// The QA pass-rate card's subtitle: the denominator, stated on screen, so
// "QA pass rate" and "Valid values" are visibly answering different questions
// rather than looking interchangeable. A scene with nothing retrievable to
// check is its own diagnosable state, not "Not applied".
function qaPassRateCard(masking) {
  if (!masking) return null
  const rate = formatQaPassRate(masking)
  const checked = masking.qaCheckedPixels
  if (rate === null) {
    if (checked === 0) return { value: '—', subtitle: 'No retrievable pixels to check' }
    return { value: 'Not applied', subtitle: masking.qaStatus }
  }
  const parts = [`of ${checked?.toLocaleString() ?? '—'} checked pixels`]
  if (masking.qaFlagMissingPixels) {
    parts.push(`${masking.qaFlagMissingPixels.toLocaleString()} had no usable flag`)
  }
  return { value: rate, subtitle: parts.join(' · ') }
}

// The same card for one scrubber interval. `qa_pass_rate` is null when QA never
// ran on that interval and 0.0 when it ran and rejected everything -- two states
// a blank map cannot tell apart on its own, so the card names which.
function framePassRateCard(stop) {
  const rate = formatFrameQaRate(stop?.qaPassRate)
  if (rate === null) return { value: 'Not applied', subtitle: 'QA never ran on this interval' }
  return { value: rate, subtitle: 'of the checkable area in this interval' }
}

// What extent each figure was counted over, keyed by computeChartStats' basis.
const VALID_BASIS = {
  'analyzed-region': 'finite cells in the analyzed region',
  'rendered-grid': 'finite cells in the rendered grid',
  series: 'time steps carrying a value',
}
const COUNT_BASIS = {
  'analyzed-region': 'observations in the analyzed region',
  'rendered-grid': 'cells in the rendered grid, not observations',
  series: 'time steps',
}

// `stop` is the scrubber's current position: statistics and QA
// disclosure follow the slider, while masking provenance and evidence below
// describe the ARTIFACT and stay put -- provenance flickering per frame would
// imply the source changed. `stop` is null, or the aggregate, whenever the
// scrubber is closed or parked, and then this renders exactly what it always did.
// `statistic` is the mean/max/min toggle. It changes no number here -- these
// are the per-frame REGIONAL scalars off the mean field -- so it only scopes
// the three cards those numbers belong to. `count`, `validPct` and the pass rate
// are facts about the interval and stay uncaveated.
function StatisticsTab({ chart, stop, statistic = 'mean' }) {
  const stats = useMemo(() => statsForStop(chart, stop, statistic), [chart, stop, statistic])
  const masking = useMemo(() => resolveMasking(chart), [chart])
  const isInterval = stop?.kind === 'interval'
  const passRate = isInterval ? framePassRateCard(stop) : qaPassRateCard(masking)
  if (!stats) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div style={{ padding: '24px', color: 'var(--text-muted)', fontSize: '13px' }}>No numeric values available for this output.</div>
        {/* An all-masked scene is exactly when the pass rate matters most --
            this branch used to show nothing but the sentence above. */}
        <MaskingDisclosure chart={chart} masking={masking} />
        <EvidenceSection chart={chart} />
      </div>
    )
  }
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
      {isInterval && (
        <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-secondary)' }}>
          {stats.scope} — one interval of {chart.frames?.cadence || 'the'} cadence, not the period aggregate
        </div>
      )}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '10px' }}>
        {/* `fieldNote` is absent entirely in mean mode, so these three render
            exactly as they always have. In a plane mode it names the field
            they are of -- the regional max of the MEAN field is a different
            number from the max plane's peak, though both are called "max". */}
        <StatCard label="Mean" value={formatStatValue(stats.mean, stats.units)} subtitle={stats.fieldNote} />
        <StatCard label="Max" value={formatStatValue(stats.max, stats.units)} subtitle={stats.fieldNote} />
        <StatCard label="Min" value={formatStatValue(stats.min, stats.units)} subtitle={stats.fieldNote} />
        {/* "Valid values" answers "did we get data at all"; the QA pass rate
            answers "how much of what we got survived the quality mask". Both
            stay, and each states its basis so they can't be conflated. The
            basis is not fixed: statistics computed server-side describe the
            analyzed region, while an artifact predating that field can only be
            recomputed from the thinned grid it shipped. */}
        <StatCard label="Valid values" value={`${stats.validPct.toFixed(1)}%`} subtitle={VALID_BASIS[stats.basis] || VALID_BASIS['rendered-grid']} />
        {passRate && <StatCard label="QA pass rate" value={passRate.value} subtitle={passRate.subtitle} />}
        <StatCard label="Sample count" value={stats.count.toLocaleString()} subtitle={COUNT_BASIS[stats.basis] || COUNT_BASIS['rendered-grid']} />
      </div>
      <MaskingDisclosure chart={chart} masking={masking} />
      <EvidenceSection chart={chart} />
    </div>
  )
}

// ── Metadata tab: Overview (fully expanded) / Details (accordion) ──────────
// Field derivation (which fact goes in which section, "Not available"
// fallbacks, citation/query string-building) lives in utils/metadataDisplay
// -- pure and unit-tested there; this file is just the JSX shell around it.
// MetaField/smallButtonStyle/copyToClipboard live in metadataPrimitives.jsx
// and MetadataOverview in its own module (imported above) so CompareGrid.jsx
// can use MetadataOverview without importing this file.

function DetailsSection({ title, children }) {
  return (
    <details style={{ border: '1px solid var(--border)', borderRadius: '10px', background: 'var(--bg-card)' }}>
      <summary style={{ cursor: 'pointer', padding: '10px 13px', fontSize: '12.5px', fontWeight: 700, color: 'var(--text-primary)' }}>
        {title}
      </summary>
      <div style={{ padding: '0 13px 13px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
        {children}
      </div>
    </details>
  )
}

function SpatialSection({ chart }) {
  const { regionName, bbox } = spatialFields(chart)
  return (
    <>
      <MetaField label="Region" value={regionName} />
      <MetaField label="Bounding box" value={bbox} />
    </>
  )
}

function TemporalSection({ chart }) {
  const { dateRange, cadence, dates } = temporalFields(chart)
  return (
    <>
      <MetaField label="Date Range" value={dateRange} />
      <MetaField label="Cadence" value={cadence} />
      <div>
        <div style={{ fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '4px' }}>
          Granule dates
        </div>
        {dates.length ? (
          <div style={{ maxHeight: '140px', overflow: 'auto', fontSize: '11px', lineHeight: 1.5, color: 'var(--text-secondary)' }}>
            {dates.map((date, i) => <div key={`${date}-${i}`}>{date}</div>)}
          </div>
        ) : (
          <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{NOT_AVAILABLE}</div>
        )}
      </div>
    </>
  )
}

function ProvenanceSection({ chart }) {
  const {
    qualityFlagVar, qaGoodValues, qaBadValues, fillValueSource, validRangeSource,
    qaPassRate, qaPassRateBasis,
  } = qaMethodologyFields(chart)
  return (
    <>
      <MetaField label="Quality flag variable" value={qualityFlagVar} />
      <MetaField label="QA good values" value={qaGoodValues ? JSON.stringify(qaGoodValues) : null} />
      <MetaField label="QA bad values" value={qaBadValues ? JSON.stringify(qaBadValues) : null} />
      {/* What the rule above actually did to this data. */}
      <MetaField label="QA pass rate" value={qaPassRate} />
      <MetaField label="QA pass rate basis" value={qaPassRateBasis} />
      <MetaField label="Fill-value source" value={fillValueSource} />
      <MetaField label="Valid-range source" value={validRangeSource} />
    </>
  )
}

function VariableDefinitionSection({ chart }) {
  const { longName, units, advisoryNotes, validRange, maskNote } = variableDefinitionFields(chart)
  return (
    <>
      <MetaField label="Long name" value={longName} />
      <MetaField label="Units" value={formatUnits(units)} />
      <MetaField label="Advisory notes" value={advisoryNotes} />
      <MetaField label="Valid range" value={validRange} />
      <MetaField label="Mask note" value={maskNote} />
    </>
  )
}

function ReproducibilitySection({ chart }) {
  const [copyState, setCopyState] = useState('')
  const { dataset, startDate, endDate, bbox, aggregation, sourceHandles } = reproducibilityFields(chart)
  const handleCopy = () => {
    copyToClipboard(JSON.stringify(reproducibilityQuery(chart), null, 2), setCopyState)
  }
  return (
    <>
      <MetaField label="Dataset" value={dataset} />
      <MetaField label="Start date" value={startDate} />
      <MetaField label="End date" value={endDate} />
      <MetaField label="Bounding box" value={bbox} />
      <MetaField label="Aggregation" value={aggregation} />
      <MetaField label="Source handles" value={sourceHandles} />
      <button type="button" onClick={handleCopy} style={{ ...smallButtonStyle, alignSelf: 'flex-start' }}>
        {copyState || 'Copy query'}
      </button>
    </>
  )
}

function RawJsonToggle({ chart }) {
  return (
    <DetailsSection title="Raw JSON">
      <pre style={{
        fontSize: '10.5px', overflow: 'auto', maxHeight: '260px',
        background: 'var(--bg-secondary)', padding: '8px', borderRadius: '6px', margin: 0,
      }}>
        {JSON.stringify(rawMetadataJson(chart), null, 2)}
      </pre>
    </DetailsSection>
  )
}

function MetadataDetails({ chart }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      <DetailsSection title="Spatial"><SpatialSection chart={chart} /></DetailsSection>
      <DetailsSection title="Temporal"><TemporalSection chart={chart} /></DetailsSection>
      <DetailsSection title="Provenance"><ProvenanceSection chart={chart} /></DetailsSection>
      <DetailsSection title="Variable Definition"><VariableDefinitionSection chart={chart} /></DetailsSection>
      <DetailsSection title="Reproducibility"><ReproducibilitySection chart={chart} /></DetailsSection>
      <RawJsonToggle chart={chart} />
    </div>
  )
}

const metaViewButtonStyle = (active) => ({
  fontSize: '12px', fontWeight: 700,
  color: active ? 'var(--text-primary)' : 'var(--text-muted)',
  background: active ? 'var(--bg-secondary)' : 'transparent',
  border: '1px solid var(--border)', borderRadius: '7px',
  padding: '5px 11px', cursor: 'pointer',
})

// ── Artifact-shaped Metadata tab: table and ground-validation
// timeseries artifacts (map/comparison/chart-backed timeseries are
// deliberately excluded -- see utils/artifactReachability.js). A sibling to
// MetadataOverview/MetadataDetails above, reading ArtifactReference.metadata
// shape via utils/artifactMetadataDisplay.js instead of chart provenance.

// Table artifacts' ArtifactReference is a lightweight stub (id/title/
// row_count/metadata) -- the full column list only exists on the paginated
// `/api/artifacts/{id}` response, so Overview/Details fetch a minimal
// (limit=1) page themselves to learn it, same endpoint TableArtifactMessage
// already pages through for the grid.
function useTableColumnsPreview(artifact) {
  const [state, setState] = useState({ page: null, status: 'loading' })
  useEffect(() => {
    if (!artifact?.id || artifact.type !== 'table') return undefined
    let cancelled = false
    apiFetch(`${API_BASE}/artifacts/${artifact.id}?offset=0&limit=1`)
      .then(response => (response.ok ? response.json() : Promise.reject(new Error(`HTTP ${response.status}`))))
      .then(page => { if (!cancelled) setState({ page, status: 'ready' }) })
      .catch(() => { if (!cancelled) setState({ page: null, status: 'failed' }) })
    return () => { cancelled = true }
  }, [artifact?.id, artifact?.type])
  return state
}

function TableMetadataOverview({ artifact, page, status }) {
  const fields = tableOverviewFields(artifact, page)
  const loadingOr = (value) => (status === 'loading' ? '…' : fmt(value))
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
      <ModeBadge badge={modeBadge(artifact?.mode)} />
      <div>
        <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '8px' }}>
          This table
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '10px' }}>
          <StatCard label="Rows" value={loadingOr(fields.rowCount?.toLocaleString?.() ?? fields.rowCount)} />
          <StatCard label="Columns" value={loadingOr(fields.columnCount)} />
        </div>
      </div>
      <div style={{ background: 'var(--bg-secondary)', border: '1px solid var(--border)', borderRadius: '10px', padding: '11px 13px' }}>
        <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '5px' }}>
          Source dataset
        </div>
        <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)' }}>{fmt(fields.sourceDataset)}</div>
      </div>
    </div>
  )
}

function TableCsvExport({ artifact }) {
  const [state, setState] = useState('')
  async function downloadCsv() {
    setState('downloading')
    try {
      const response = await apiFetch(`${API_BASE}/artifacts/${artifact.id}/csv`)
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const blob = await response.blob()
      const disposition = response.headers.get('content-disposition')
      const match = /filename="?([^";]+)"?/i.exec(disposition || '')
      const filename = match?.[1]?.trim() || `${artifact.title || artifact.id}.csv`
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = filename
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(url)
      setState('')
    } catch (err) {
      setState(err.message || 'Export failed')
    }
  }
  return (
    <button type="button" onClick={downloadCsv} disabled={state === 'downloading'} style={smallButtonStyle}>
      {state === 'downloading' ? 'Exporting…' : (state || 'Download CSV')}
    </button>
  )
}

function ArtifactRawJsonToggle({ artifact }) {
  return (
    <DetailsSection title="Raw JSON">
      <pre style={{
        fontSize: '10.5px', overflow: 'auto', maxHeight: '260px',
        background: 'var(--bg-secondary)', padding: '8px', borderRadius: '6px', margin: 0,
      }}>
        {JSON.stringify(rawArtifactMetadataJson(artifact), null, 2)}
      </pre>
    </DetailsSection>
  )
}

function TableMetadataDetails({ artifact, page, status }) {
  const { columns } = tableDetailsFields(artifact, page)
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      <DetailsSection title="Columns">
        {status === 'loading' ? (
          <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Loading…</div>
        ) : columns.length ? (
          <div style={{ maxHeight: '160px', overflow: 'auto', fontSize: '11px', lineHeight: 1.5, color: 'var(--text-secondary)' }}>
            {columns.map(column => <div key={column}>{column}</div>)}
          </div>
        ) : (
          <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{NOT_AVAILABLE}</div>
        )}
      </DetailsSection>
      <DetailsSection title="Export">
        <TableCsvExport artifact={artifact} />
      </DetailsSection>
      <ArtifactRawJsonToggle artifact={artifact} />
    </div>
  )
}

function GroundValidationOverview({ artifact }) {
  const fields = groundValidationOverviewFields(artifact)
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
      <div>
        <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '8px' }}>
          This comparison
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '10px' }}>
          <MetaField label="Satellite variable" value={fields.satelliteVariable} />
          <MetaField label="Ground station(s)" value={fields.groundStations} />
        </div>
      </div>
      <div style={{ background: 'var(--bg-secondary)', border: '1px solid var(--border)', borderRadius: '10px', padding: '11px 13px' }}>
        <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '5px' }}>
          Correlation / coverage
        </div>
        <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)' }}>{fmt(fields.correlationSummary)}</div>
      </div>
      <div style={{ background: 'var(--bg-secondary)', border: '1px solid var(--border)', borderRadius: '10px', padding: '11px 13px' }}>
        <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '5px' }}>
          Data quality
        </div>
        <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)' }}>{fmt(fields.qaStatus)}</div>
      </div>
    </div>
  )
}

function GroundValidationDetails({ artifact }) {
  const fields = groundValidationDetailsFields(artifact)
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      <DetailsSection title="Series">
        {fields.series.length ? fields.series.map((s, i) => (
          <MetaField key={i} label={s.source_kind} value={s.station_id ? `${s.label} (${s.station_id})` : s.label} />
        )) : <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{NOT_AVAILABLE}</div>}
      </DetailsSection>
      {fields.exceedanceDates?.length ? (
        <DetailsSection title="Exceedance dates">
          <div style={{ maxHeight: '140px', overflow: 'auto', fontSize: '11px', lineHeight: 1.5, color: 'var(--text-secondary)' }}>
            {fields.exceedanceDates.map(date => <div key={date}>{date}</div>)}
          </div>
        </DetailsSection>
      ) : fields.stats ? (
        <DetailsSection title="Correlation methodology">
          <MetaField label="Pearson r" value={fields.stats.r != null ? fields.stats.r.toFixed(3) : null} />
          <MetaField label="N paired days" value={fields.stats.n} />
          <MetaField label="Coverage fraction" value={fields.stats.coverage_fraction != null ? `${(fields.stats.coverage_fraction * 100).toFixed(1)}%` : null} />
        </DetailsSection>
      ) : null}
      <MetaField label="Source handles" value={fields.sourceHandles} />
      <ArtifactRawJsonToggle artifact={artifact} />
    </div>
  )
}

function MetadataTab({ chart, artifact, onViewStatistics }) {
  const [view, setView] = useState('overview')
  // Lifted above the Overview/Details toggle so switching
  // between the two sub-tabs on a table artifact reuses the same fetched
  // page instead of each mounting its own useTableColumnsPreview and
  // refetching /api/artifacts/{id} every time the user toggles.
  const { page: tablePage, status: tablePageStatus } = useTableColumnsPreview(artifact)
  if (chart) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <div style={{ display: 'flex', gap: '6px' }}>
          <button type="button" onClick={() => setView('overview')} style={metaViewButtonStyle(view === 'overview')}>Overview</button>
          <button type="button" onClick={() => setView('details')} style={metaViewButtonStyle(view === 'details')}>Details</button>
        </div>
        {view === 'overview'
          ? <MetadataOverview chart={chart} onViewStatistics={onViewStatistics} />
          : <MetadataDetails chart={chart} />}
      </div>
    )
  }
  if (artifact?.type === 'table' || artifact?.type === 'timeseries') {
    const isTable = artifact.type === 'table'
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <div style={{ display: 'flex', gap: '6px' }}>
          <button type="button" onClick={() => setView('overview')} style={metaViewButtonStyle(view === 'overview')}>Overview</button>
          <button type="button" onClick={() => setView('details')} style={metaViewButtonStyle(view === 'details')}>Details</button>
        </div>
        {isTable
          ? (view === 'overview'
            ? <TableMetadataOverview artifact={artifact} page={tablePage} status={tablePageStatus} />
            : <TableMetadataDetails artifact={artifact} page={tablePage} status={tablePageStatus} />)
          : (view === 'overview'
            ? <GroundValidationOverview artifact={artifact} />
            : <GroundValidationDetails artifact={artifact} />)}
      </div>
    )
  }
  if (artifact) {
    // Everything the table and ground-validation branches above do not claim:
    // map, comparison, timeseries and profile artifacts, which render through
    // CardShell and so carry ExportButtons.
    //
    // No credential is passed here: apiFetch reads the session at call time,
    // so these exports authenticate like every other request. (Don't name the
    // old token prop in this comment -- the authWiring guard reads raw source.)
    return <ArtifactMessage artifact={artifact} />
  }
  return null
}

const CHART_TABS = {
  smoke_map: ['map'],
  // A polygon map that is not smoke; smoke is shown as smoke_map (asSmokeMap).
  polygon_map: ['map', 'metadata'],
  heatmap: ['map', 'statistics', 'metadata'],
  heatmap_multi: ['map', 'metadata'],
  timeseries: ['chart', 'statistics', 'metadata'],
  // No Statistics tab: that tab summarizes a field (sample count, min/max over
  // cells), and a profile has already reduced its field away. Its 24 numbers
  // ARE the summary, and its per-layer coverage is disclosed on the chart
  // itself -- a second "statistics" view could only restate them less well.
  profile: ['chart', 'metadata'],
}
// Table artifacts keep their existing grid alongside the new Metadata tab;
// ground-validation timeseries artifacts have no chartable series data of
// their own, so Metadata is their only tab.
const ARTIFACT_TABS = {
  ground_map: ['map', 'table', 'metadata'],
  table: ['table', 'metadata'],
  timeseries: ['metadata'],
}
// Polygon maps have no gridded variable to relate and no figure or table export of their own.
const POLYGON_TYPES = new Set(['smoke_map', 'polygon_map'])
const TAB_LABELS = { map: 'Map', chart: 'Chart', statistics: 'Statistics', metadata: 'Metadata', table: 'Table' }

const PANEL_COUNTS = [2, 3, 4]

const compareButtonStyle = {
  fontSize: '12.5px', fontWeight: 700, color: 'var(--teal-text)',
  background: 'var(--teal-light)', border: '1px solid var(--teal)',
  borderRadius: '7px', padding: '7px 12px', cursor: 'pointer',
}
const countButtonStyle = {
  fontSize: '12.5px', fontWeight: 700, color: 'var(--text-primary)',
  background: 'var(--bg-card)', border: '1px solid var(--border)',
  borderRadius: '7px', padding: '6px 12px', cursor: 'pointer', minWidth: '32px',
}
const exitButtonStyle = {
  fontSize: '12.5px', fontWeight: 700, color: 'var(--text-secondary)',
  background: 'var(--bg-card)', border: '1px solid var(--border)',
  borderRadius: '7px', padding: '7px 12px', cursor: 'pointer',
}
const cancelChooserStyle = {
  fontSize: '14px', fontWeight: 700, color: 'var(--text-muted)',
  background: 'transparent', border: 'none', cursor: 'pointer', padding: '4px 6px',
}
const hintActionStyle = {
  fontSize: '11.5px', fontWeight: 700, color: 'var(--text-secondary)',
  background: 'var(--bg-primary)', border: '1px solid var(--border)',
  borderRadius: '6px', padding: '4px 9px', cursor: 'pointer', whiteSpace: 'nowrap',
}
const hintDismissStyle = {
  fontSize: '14px', fontWeight: 700, color: 'var(--text-muted)',
  background: 'transparent', border: 'none', cursor: 'pointer', padding: '2px 4px',
}

// Nudge (not an auto-collapse -- that jumped the layout around outside the
// user's control, see App.jsx) offering a one-click way to free up width
// when every side panel is still expanded during active compare.
function CollapseHint({ onCollapseSessions, onCollapseRightPanel, onDismiss }) {
  return (
    <div style={{
      margin: '10px 22px 0', padding: '8px 12px', borderRadius: '6px',
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      display: 'flex', alignItems: 'center', justifyContent: 'space-between',
      gap: '12px', fontSize: '12px', color: 'var(--text-secondary)', flexShrink: 0,
    }}>
      <span>Comparing side by side needs room — collapse a side panel for more space.</span>
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexShrink: 0 }}>
        <button type="button" onClick={onCollapseSessions} style={hintActionStyle}>Hide sessions</button>
        <button type="button" onClick={onCollapseRightPanel} style={hintActionStyle}>Hide jobs &amp; discover</button>
        <button type="button" onClick={onDismiss} aria-label="Dismiss hint" style={hintDismissStyle}>×</button>
      </div>
    </div>
  )
}

// Compare control: idle "Compare" button -> inline 2/3/4 chooser ->
// active status + exit. Lives in the output panel header regardless of
// which body is currently rendered (empty state, single output, or grid).
function CompareControl({ compareMode, compareCount, filledCount, onStart, onCancelChoosing, onPickCount, onExit }) {
  if (compareMode === 'choosing-count') {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
        <span style={{ fontSize: '12px', color: 'var(--text-muted)', marginRight: '2px' }}>Compare how many?</span>
        {PANEL_COUNTS.map(n => (
          <button key={n} type="button" onClick={() => onPickCount(n)} style={countButtonStyle}>{n}</button>
        ))}
        <button type="button" onClick={onCancelChoosing} style={cancelChooserStyle} aria-label="Cancel compare">×</button>
      </div>
    )
  }

  if (compareMode === 'active') {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        <span style={{ fontSize: '12.5px', fontWeight: 700, color: 'var(--text-secondary)' }}>
          Comparing {filledCount} of {compareCount}
        </span>
        <button type="button" onClick={onExit} style={exitButtonStyle}>Exit compare</button>
      </div>
    )
  }

  return (
    <button type="button" onClick={onStart} style={compareButtonStyle}>
      Compare
    </button>
  )
}

function HeaderRightControls({
  compareControlProps,
  rightPanelTab = null,
  onSelectRightPanelTab,
  hasRunningJobs = false,
}) {
  if (rightPanelTab === null) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexShrink: 0, paddingLeft: '16px' }}>
        <CompareControl {...compareControlProps} />
        <span style={{ color: 'var(--text-hint)', fontSize: '13px', margin: '0 2px', userSelect: 'none' }}>|</span>
        <DiscoverJobsControl
          tab={null}
          onSelectTab={onSelectRightPanelTab}
          hasRunningJobs={hasRunningJobs}
          style={{ width: '300px' }}
        />
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', alignItems: 'center', flexShrink: 0, paddingLeft: '16px' }}>
      <CompareControl {...compareControlProps} />
    </div>
  )
}

// Table and ground-validation timeseries artifacts get an outer tab
// bar of their own -- table keeps its existing grid alongside a new
// Metadata tab; ground-validation timeseries has no chartable series data
// of its own, so Metadata is its only tab (see ARTIFACT_TABS). The caller
// keys this by artifact.id so switching artifacts remounts it fresh
// (activeTab reset) instead of needing an effect to resync local state.
function ArtifactTabsPanel({
  artifact,
  compareControlProps,
  rightPanelTab,
  onSelectRightPanelTab,
  hasRunningJobs,
}) {
  const tabs = ARTIFACT_TABS[isGroundMapArtifact(artifact) ? 'ground_map' : artifact.type] || ['metadata']
  const [activeTab, setActiveTab] = useState(tabs[0])
  const metaChips = useMemo(() => artifactMetaChips(artifact), [artifact])

  return (
    <div style={panelRootClipped}>
      <div style={{ ...panelHeaderStyle, justifyContent: 'space-between' }}>
        <div title={artifact.title || 'Output'} style={panelTitleStyle}>{artifact.title || 'Output'}</div>
        <HeaderRightControls
          compareControlProps={compareControlProps}
          rightPanelTab={rightPanelTab}
          onSelectRightPanelTab={onSelectRightPanelTab}
          hasRunningJobs={hasRunningJobs}
        />
      </div>

      {(metaChips.length > 0 || artifact.mode) && (
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center', padding: '12px 22px 0' }}>
          <ModeBadge badge={modeBadge(artifact.mode)} />
          {metaChips.map((chip, i) => <MetaChip key={i}>{chip}</MetaChip>)}
        </div>
      )}

      <div style={{ display: 'flex', gap: '4px', padding: '14px 22px 0', borderBottom: '1px solid var(--border)', flexShrink: 0 }}>
        {tabs.map(tab => (
          <TabButton key={tab} label={TAB_LABELS[tab]} active={activeTab === tab} onClick={() => setActiveTab(tab)} />
        ))}
      </div>

      <div style={{
        flex: 1,
        minHeight: 0,
        overflow: 'auto',
        padding: '18px 22px',
        display: 'flex',
        flexDirection: 'column',
        gap: '14px',
      }}>
        {activeTab === 'map' && <TableMapPanel artifact={artifact} />}
        {activeTab === 'table' && <TableArtifactMessage artifact={artifact} />}
        {activeTab === 'metadata' && <MetadataTab artifact={artifact} />}
      </div>
    </div>
  )
}

export default function OutputPanel({
  focusedOutput, onFocusOutput, onSend,
  compareMode = 'off', compareCount = 2, compareSelection = [], compareSessionId = 0,
  onStartCompare, onCancelChooseCompare, onEnterCompare, onExitCompare,
  sessionsCollapsed = false, chatCollapsed = false, rightPanelCollapsed = false,
  onCollapseSessions, onCollapseRightPanel,
  rightPanelTab = null, onSelectRightPanelTab, hasRunningJobs = false,
}) {
  const kind = focusedOutput?.kind
  const chart = kind === 'chart' ? asSmokeMap(focusedOutput.data) : null
  const artifact = kind === 'artifact' ? focusedOutput.data : null
  const isMetadataTabbedArtifact = artifact?.type === 'table' || artifact?.type === 'timeseries'

  const availableTabs = chart ? (CHART_TABS[chart.type] || ['metadata']) : []
  // Reset to the first tab when the focused output -- or its tab set -- changes,
  // derived during render rather than via an effect. This is what
  // ArtifactTabsPanel gets for free from the `key` prop its caller passes (see
  // its comment); the chart tabs live inline here, so the previous
  // focusedOutput is tracked explicitly instead. Re-focusing the *same* object
  // keeps the user on their current tab, matching the old effect's deps.
  const tabsSignature = availableTabs.join(',')
  const [tabChoice, setTabChoice] = useState({ source: focusedOutput, signature: tabsSignature, tab: availableTabs[0] })
  const tabChoiceIsStale = tabChoice.source !== focusedOutput || tabChoice.signature !== tabsSignature
  const activeTab = tabChoiceIsStale ? availableTabs[0] : tabChoice.tab
  const setActiveTab = tab => setTabChoice({ source: focusedOutput, signature: tabsSignature, tab })
  const [autoScaleEach, setAutoScaleEach] = useState(true)
  // Keyed by compareSessionId (bumped once per enterCompare in App.jsx)
  // rather than a boolean, so a dismissal doesn't leak into the next fresh
  // compare session -- purely derived from props, no effect/ref needed.
  const [hintDismissedForSession, setHintDismissedForSession] = useState(null)
  const plotRootRef = useRef(null)

  // ── Scrubber state ────────────────────────────────────────────────────────
  // Keyed by the focused output the same way tabChoice is, so focusing a
  // different chart drops back to the period aggregate without an effect
  // resyncing it. Lifted to this level (not into MapLibreHeatmapPanel) because
  // the Statistics tab follows the slider, and that tab is a sibling.
  // `statistic` (the mean/max/min toggle) rides the same key: focusing a
  // different chart drops back to the mean as well as to the aggregate, since
  // the plane a reader chose on one chart says nothing about the next.
  const [scrubChoice, setScrubChoice] = useState({ source: null, on: false, index: 0, statistic: 'mean' })
  const scrubStale = scrubChoice.source !== focusedOutput
  const scrubbing = !scrubStale && scrubChoice.on
  const askedStatistic = scrubStale ? 'mean' : scrubChoice.statistic
  // One url in flight at a time, which is also the eviction policy: the hook
  // holds one result keyed by one url, so switching statistic drops the
  // previous stack rather than accumulating three. Coming back is an HTTP
  // cache hit (`private, immutable, max-age=31536000`) and costs a re-decode,
  // not a re-download.
  const frameSource = useMemo(
    () => resolveStatisticSource(chart, askedStatistic),
    [chart, askedStatistic],
  )
  const frameLoad = useFrameStack(frameSource, scrubbing)
  // `selected` is what the reader asked for; `rendered` is what is actually on
  // screen. Everything that SPEAKS keys off `rendered`, so the mean's pixels
  // can never sit under a max label while the bytes are in flight.
  const statistic = useMemo(
    () => resolveStatisticChoice(chart, askedStatistic, frameLoad.loadState),
    [chart, askedStatistic, frameLoad.loadState],
  )
  const frameState = useMemo(
    () => resolveFrameState(chart, frameLoad.loadState, statistic.selected),
    [chart, frameLoad.loadState, statistic.selected],
  )
  const scrubStops = frameState?.axis?.stops || null
  // Decision 2: parked on the aggregate whenever the slider cannot move -- the
  // only stop whose pixels are on screen while the blob is in flight or gone.
  // The remembered index is NOT reset by any of that, so a statistic switch
  // returns the reader to the stop they were on once the pixels land.
  const currentStop = scrubbing
    ? resolveScrubStop({
      stops: scrubStops,
      index: scrubChoice.index,
      sliderEnabled: Boolean(frameState?.sliderEnabled) && !scrubStale,
    })
    : null
  const scrubScale = useMemo(
    () => resolveScrubberScale(chart, scrubbing, statistic.rendered),
    [chart, scrubbing, statistic.rendered],
  )
  const frameDelta = useMemo(
    () => resolveFrameDelta(chart, statistic.rendered),
    [chart, statistic.rendered],
  )
  const stopStats = useMemo(
    () => statsForStop(chart, currentStop, statistic.rendered),
    [chart, currentStop, statistic.rendered],
  )
  const overstatement = useMemo(
    () => extentOverstatementNote(chart, statistic.rendered),
    [chart, statistic.rendered],
  )
  // A zero-copy `subarray` view over the one flat stack, never a slice -- Phase
  // 2 measured 100 copies at +7.64 MB, a full duplicate. Recomputed per stop,
  // which costs nothing: the view is a window, not an allocation.
  const activeFrame = useMemo(
    () => (scrubbing ? selectFrame(chart, frameLoad.stack, currentStop) : null),
    [scrubbing, chart, frameLoad.stack, currentStop],
  )
  const toggleScrub = () => setScrubChoice({ source: focusedOutput, on: !scrubbing, index: 0, statistic: 'mean' })
  const selectStop = (index) => setScrubChoice({ ...scrubChoice, source: focusedOutput, on: true, index })
  // The stop is deliberately CARRIED, not reset. Finding a peak is the whole
  // reason the max plane exists, so someone who scrubbed to hour 17 and then
  // asked for its maximum has done exactly the thing that must not send them
  // back to stop 0. `resolveScrubStop` parks the DISPLAY on the aggregate
  // while the pixels are absent and hands this index back when they land.
  const selectStatistic = (name) => setScrubChoice({ ...scrubChoice, source: focusedOutput, on: true, statistic: name })

  const showCollapseHint = shouldShowCollapseHint({
    compareMode, sessionsCollapsed, chatCollapsed, rightPanelCollapsed,
  }) && hintDismissedForSession !== compareSessionId

  const compareControlProps = {
    compareMode, compareCount, filledCount: filledCharts(compareSelection).length,
    onStart: onStartCompare, onCancelChoosing: onCancelChooseCompare,
    onPickCount: onEnterCompare, onExit: onExitCompare,
  }

  if (compareMode === 'active') {
    return (
      <div style={panelRootClipped}>
        <div style={{ ...panelHeaderStyle, justifyContent: 'space-between' }}>
          <div style={{ fontSize: '16px', fontWeight: 800, color: 'var(--text-primary)' }}>Compare</div>
          <HeaderRightControls
            compareControlProps={compareControlProps}
            rightPanelTab={rightPanelTab}
            onSelectRightPanelTab={onSelectRightPanelTab}
            hasRunningJobs={hasRunningJobs}
          />
        </div>
        {showCollapseHint && (
          <CollapseHint
            onCollapseSessions={onCollapseSessions}
            onCollapseRightPanel={onCollapseRightPanel}
            onDismiss={() => setHintDismissedForSession(compareSessionId)}
          />
        )}
        <div style={{ flex: 1, minHeight: 0, overflow: 'auto', padding: '18px 22px', display: 'flex' }}>
          <CompareGrid
            compareCount={compareCount}
            compareSelection={compareSelection}
            autoScaleEach={autoScaleEach}
            onToggleAutoScale={setAutoScaleEach}
            onFocusChart={onFocusOutput ? (chart) => {
              onFocusOutput(focusChartPayload(chart))
              onExitCompare?.()
            } : undefined}
          />
        </div>
      </div>
    )
  }

  if (!focusedOutput) {
    return (
      <div style={panelRootStyle}>
        <div style={{ ...panelHeaderStyle, justifyContent: 'flex-end' }}>
          <HeaderRightControls
            compareControlProps={compareControlProps}
            rightPanelTab={rightPanelTab}
            onSelectRightPanelTab={onSelectRightPanelTab}
            hasRunningJobs={hasRunningJobs}
          />
        </div>
        <div style={{
          flex: 1, display: 'flex', flexDirection: 'column',
          alignItems: 'center', justifyContent: 'center', textAlign: 'center',
          color: 'var(--text-muted)', padding: '0 24px',
        }}>
          <div style={{ fontSize: '15px', fontWeight: 700, color: 'var(--text-secondary)', marginBottom: '6px' }}>
            Ask a question to get started
          </div>
          <div style={{ fontSize: '13px', lineHeight: 1.5, maxWidth: '360px' }}>
            Run an analysis in the chat, then click any output card to open it here — map, chart, statistics, and metadata all in one place.
          </div>
        </div>
      </div>
    )
  }

  if (kind === 'document') {
    const doc = focusedOutput.data
    return (
      <div style={panelRootClipped}>
        <div style={{ ...panelHeaderStyle, justifyContent: 'space-between' }}>
          <div title={doc.title} style={panelTitleStyle}>{doc.title || 'Report'}</div>
          <HeaderRightControls
            compareControlProps={compareControlProps}
            rightPanelTab={rightPanelTab}
            onSelectRightPanelTab={onSelectRightPanelTab}
            hasRunningJobs={hasRunningJobs}
          />
        </div>
        <DocumentViewer key={doc.id} documentId={doc.id} title={doc.title} />
      </div>
    )
  }

  if (isMetadataTabbedArtifact) {
    return (
      <ArtifactTabsPanel
        key={artifact.id}
        artifact={artifact}
        compareControlProps={compareControlProps}
        rightPanelTab={rightPanelTab}
        onSelectRightPanelTab={onSelectRightPanelTab}
        hasRunningJobs={hasRunningJobs}
      />
    )
  }

  if (artifact && !chart) {
    return (
      <div style={panelRootClipped}>
        <div style={{ ...panelHeaderStyle, justifyContent: 'flex-end' }}>
          <HeaderRightControls
            compareControlProps={compareControlProps}
            rightPanelTab={rightPanelTab}
            onSelectRightPanelTab={onSelectRightPanelTab}
            hasRunningJobs={hasRunningJobs}
          />
        </div>
        <div style={{ flex: 1, minHeight: 0, overflow: 'auto', padding: '18px 22px' }}>
          <div style={{ fontSize: '16px', fontWeight: 800, color: 'var(--text-primary)', marginBottom: '4px' }}>{artifact.title || 'Output'}</div>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center', margin: '10px 0 16px' }}>
            <ModeBadge badge={modeBadge(artifact.mode)} />
            {artifactMetaChips(artifact).map((chip, i) => <MetaChip key={i}>{chip}</MetaChip>)}
          </div>
          <ArtifactMessage artifact={artifact} />
        </div>
      </div>
    )
  }

  const title = chartTitle(chart)
  const metaChips = chartMetaChips(chart)

  return (
    <div style={panelRootClipped}>
      <div style={{ ...panelHeaderStyle, justifyContent: 'space-between' }}>
        <div title={title} style={panelTitleStyle}>{title}</div>
        <HeaderRightControls
          compareControlProps={compareControlProps}
          rightPanelTab={rightPanelTab}
          onSelectRightPanelTab={onSelectRightPanelTab}
          hasRunningJobs={hasRunningJobs}
        />
      </div>

      {(metaChips.length > 0 || chart.mode) && (
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center', padding: '12px 22px 0' }}>
          <ModeBadge badge={modeBadge(chart.mode)} />
          {metaChips.map((chip, i) => <MetaChip key={i}>{chip}</MetaChip>)}
        </div>
      )}

      <div style={{ display: 'flex', gap: '4px', padding: '14px 22px 0', borderBottom: '1px solid var(--border)', flexShrink: 0 }}>
        {availableTabs.map(tab => (
          <TabButton key={tab} label={TAB_LABELS[tab]} active={activeTab === tab} onClick={() => setActiveTab(tab)} />
        ))}
      </div>

      <div ref={plotRootRef} style={{ flex: 1, minHeight: 0, overflow: 'auto', padding: '18px 22px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
        {activeTab === 'map' && chart.type === 'heatmap' && (
          <>
            <FittedSingleMap
              payload={chart}
              colorScaleOverride={scrubScale}
              frame={activeFrame}
            />
            {/* The scrubber lives INSIDE the Map tab. CHART_TABS.heatmap
                is unchanged and payload.type stays "heatmap". */}
            <MapScrubber
              state={frameState}
              delta={frameDelta}
              stop={currentStop}
              stats={stopStats}
              scrubbing={scrubbing}
              onToggle={toggleScrub}
              onSelect={selectStop}
              choice={statistic}
              overstatement={overstatement}
              onSelectStatistic={selectStatistic}
            />
          </>
        )}
        {activeTab === 'map' && chart.type === 'smoke_map' && <MapLibreSmokePanel payload={chart} />}
        {activeTab === 'map' && chart.type === 'polygon_map' && <MapLibrePolygonPanel payload={chart} />}
        {activeTab === 'map' && chart.type === 'heatmap_multi' && <HeatmapMultiPanel payload={chart} />}
        {activeTab === 'chart' && chart.type === 'timeseries' && <TimeSeriesPanel payload={chart} />}
        {activeTab === 'chart' && chart.type === 'profile' && <ProfilePanel payload={chart} />}
        {!POLYGON_TYPES.has(chart.type) && (activeTab === 'map' || activeTab === 'chart') && (
          <RelatedVariablesPanel chart={chart} onSend={onSend} />
        )}
        {/* The tab follows the slider. It also has to follow the TOGGLE,
            because `stop.statistics` are the regional scalars of the MEAN
            field whichever plane the map is drawing. */}
        {activeTab === 'statistics' && <StatisticsTab chart={chart} stop={currentStop} statistic={statistic.rendered} />}
        {activeTab === 'metadata' && (
          <MetadataTab
            chart={chart}
            onViewStatistics={availableTabs.includes('statistics') ? () => setActiveTab('statistics') : undefined}
          />
        )}
      </div>

      {!POLYGON_TYPES.has(chart.type) && (activeTab === 'map' || activeTab === 'chart') && (
        <div style={{ padding: '0 22px 14px', flexShrink: 0 }}>
          <ChartToolbar chart={chart} plotRootRef={plotRootRef} />
        </div>
      )}
    </div>
  )
}
