/**
 * ChartMessage.jsx
 * ----------------
 * The Plotly line panels -- time-series (TimeSeriesPanel/
 * TimeSeriesOverlayPanel) and vertical profile (ProfilePanel) -- consumed
 * by OutputPanel.jsx. Geo charts render via MapLibreHeatmapPanel/
 * HeatmapMultiPanel directly, not through this file.
 */
import { useState, useEffect, useMemo, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'
import _createPlotlyComponent from 'react-plotly.js/factory'
import { buildOverlayTraces } from '../utils/timeseriesCompare.js'
import { axisUnits, chartLines, hasMultipleLines } from '../utils/timeseriesSeries.js'
import { availableAxes, profileLayout, profileTraces, spreadCaveat } from '../utils/verticalProfile.js'
import { formatUnits, plotlySuperscript } from '../utils/displayFormat.js'

// react-plotly.js/factory is CommonJS, so the shape of its default import is
// whatever the bundler's interop decides. Under the dev pre-bundler it is the
// CJS exports object (`{__esModule: true, default: fn}`), so this unwrap is
// required, not merely defensive; where a bundler hands back the factory
// directly the first branch takes it. It cannot rescue a module Vite failed to
// convert at all -- see the optimizeDeps note in vite.config.js.
const createPlotlyComponent =
  typeof _createPlotlyComponent === 'function'
    ? _createPlotlyComponent
    : _createPlotlyComponent.default

const Plot = createPlotlyComponent(Plotly)

// ── Shared config ─────────────────────────────────────────────────────────────
const BASE_CONFIG = {
  displayModeBar: true,
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d'],
  displaylogo:    false,
  responsive:     true,
  toImageButtonOptions: { format: 'png', scale: 2 },
}

// ── Time-series ───────────────────────────────────────────────────────────────
export function TimeSeriesPanel({ payload }) {
  const { title, units, stat, times, values } = payload

  const [revision, setRevision] = useState(0)
  const mounted = useRef(false)
  useEffect(() => {
    if (!mounted.current) { mounted.current = true; requestAnimationFrame(() => setRevision(r => r + 1)) }
  }, [])

  const multiple = hasMultipleLines(payload)
  const lines = chartLines(payload)
  const unitsByAxis = axisUnits(lines)
  const secondAxis = lines.some(line => line.axis === 'y2')

  const data = multiple
    ? lines.map(line => ({
      type: 'scatter', mode: 'lines+markers', name: line.label,
      x: line.times, y: line.values, yaxis: line.axis,
      line: { color: line.color, width: 2 },
      marker: { color: line.color, size: 4 },
      hovertemplate: `%{x|%Y-%m-%d %H:%M}<br>${line.label}: %{y:.4~g} ${plotlySuperscript(formatUnits(line.units))}<extra></extra>`,
    }))
    : [{
      type: 'scatter', mode: 'lines+markers',
      x: times, y: values,
      line:          { color: '#1D9E75', width: 2 },
      marker:        { color: '#1D9E75', size: 5 },
      fill:          'tozeroy', fillcolor: 'rgba(29,158,117,0.08)',
      hovertemplate: `%{x|%Y-%m-%d %H:%M}<br>${stat}: %{y:.3e} ${plotlySuperscript(formatUnits(units))}<extra></extra>`,
    }]

  const yTitle = multiple ? plotlySuperscript(formatUnits(unitsByAxis.y)) : `${stat} (${plotlySuperscript(formatUnits(units))})`
  const layout = {
    paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
    font:   { family: "'Manrope', system-ui, sans-serif", size: 12, color: '#333333' },
    margin: { t: 40, r: secondAxis ? 48 : 16, b: multiple ? 60 : 40, l: 16 },
    title:  { text: title, font: { size: 13, weight: 500 }, x: 0.5, xanchor: 'center' },
    height: 300,
    xaxis:  { title: { text: 'Time' }, showgrid: true, gridcolor: 'rgba(0,0,0,0.06)', zeroline: false, tickfont: { size: 10 } },
    yaxis:  { title: { text: yTitle }, showgrid: true, gridcolor: 'rgba(0,0,0,0.06)', zeroline: false, tickfont: { size: 10 }, exponentformat: 'power' },
    ...(secondAxis ? {
      yaxis2: {
        title: { text: plotlySuperscript(formatUnits(unitsByAxis.y2)) }, overlaying: 'y', side: 'right',
        showgrid: false, zeroline: false, tickfont: { size: 10 }, exponentformat: 'power',
      },
    } : {}),
    ...(multiple ? { showlegend: true, legend: { orientation: 'h', y: -0.25 } } : {}),
    datarevision: revision,
  }

  return (
    <Plot data={data} layout={layout} config={BASE_CONFIG} revision={revision}
      style={{ width: '100%' }} useResizeHandler />
  )
}

// The vertical profile: one value per atmospheric layer, plotted against
// the layer's physical pressure or altitude rather than its index.
//
// Everything decidable about this chart lives in utils/verticalProfile.js --
// which axis to draw, which way up, whether a log scale is safe, and how much
// of an approximation the regional-mean axis is. That split is deliberate:
// "layer 0 is the top of the atmosphere" is the one thing here that can be
// silently wrong, and it has to be testable without a DOM.
export function ProfilePanel({ payload }) {
  const [axisKind, setAxisKind] = useState(payload?.default_axis || 'pressure')
  const axes = useMemo(() => availableAxes(payload), [payload])
  // Derived during render rather than reset in an effect: focusing a different
  // chart whose axis this one doesn't publish must fall back immediately, not
  // after a frame of drawing against nothing.
  const activeAxis = axes.includes(axisKind) ? axisKind : (payload?.default_axis || axes[0])

  const [revision, setRevision] = useState(0)
  const mounted = useRef(false)
  useEffect(() => {
    if (!mounted.current) { mounted.current = true; requestAnimationFrame(() => setRevision(r => r + 1)) }
  }, [])

  const data = useMemo(() => profileTraces(payload, activeAxis), [payload, activeAxis])
  const layout = useMemo(
    () => ({ ...profileLayout(payload, activeAxis), datarevision: revision }),
    [payload, activeAxis, revision],
  )
  const caveat = useMemo(() => spreadCaveat(payload, activeAxis), [payload, activeAxis])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      {axes.length > 1 && (
        <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
          <span style={{ fontSize: '11.5px', fontWeight: 700, color: 'var(--text-muted)' }}>
            Vertical axis
          </span>
          {axes.map(kind => (
            <button
              key={kind}
              onClick={() => setAxisKind(kind)}
              style={{
                fontSize: '11.5px', fontWeight: 700, cursor: 'pointer',
                padding: '4px 10px', borderRadius: '7px',
                border: `1px solid ${kind === activeAxis ? 'var(--teal)' : 'var(--border)'}`,
                background: kind === activeAxis ? 'var(--teal)' : 'var(--bg-secondary)',
                color: kind === activeAxis ? '#ffffff' : 'var(--text-secondary)',
              }}
            >
              {kind}
            </button>
          ))}
        </div>
      )}
      <Plot data={data} layout={layout} config={BASE_CONFIG} revision={revision}
        style={{ width: '100%' }} useResizeHandler />
      {caveat && (
        <div style={{
          fontSize: '11.5px', color: 'var(--text-muted)', lineHeight: 1.5,
          background: 'var(--bg-secondary)', border: '1px solid var(--border)',
          borderRadius: '7px', padding: '8px 10px',
        }}>
          {caveat.text}
        </div>
      )}
    </div>
  )
}

// Compare mode's chart-overlay path: one Plotly figure, one trace (and
// legend entry) per series, sharing a single time and value axis. Only
// mounted when the compatibility check (utils/timeseriesCompare.js) finds
// matching units and overlapping time ranges across every slot -- reuses
// TimeSeriesPanel's axis formatting/hover conventions rather than
// reimplementing chart chrome.
export function TimeSeriesOverlayPanel({ series, height = 320 }) {
  const [revision, setRevision] = useState(0)
  const mounted = useRef(false)
  useEffect(() => {
    if (!mounted.current) { mounted.current = true; requestAnimationFrame(() => setRevision(r => r + 1)) }
  }, [])

  const data = useMemo(() => buildOverlayTraces(series), [series])
  const units = series?.[0]?.units || ''

  const layout = {
    paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
    font:   { family: "'Manrope', system-ui, sans-serif", size: 12, color: '#333333' },
    margin: { t: 40, r: 16, b: 60, l: 16 },
    title:  { text: 'Comparison', font: { size: 13, weight: 500 }, x: 0.5, xanchor: 'center' },
    height,
    xaxis:  { title: { text: 'Time' }, showgrid: true, gridcolor: 'rgba(0,0,0,0.06)', zeroline: false, tickfont: { size: 10 } },
    yaxis:  { title: { text: plotlySuperscript(formatUnits(units)) }, showgrid: true, gridcolor: 'rgba(0,0,0,0.06)', zeroline: false, tickfont: { size: 10 }, exponentformat: 'power' },
    showlegend: true,
    legend: { orientation: 'h', y: -0.25 },
    datarevision: revision,
  }

  return (
    <Plot data={data} layout={layout} config={BASE_CONFIG} revision={revision}
      style={{ width: '100%' }} useResizeHandler />
  )
}

