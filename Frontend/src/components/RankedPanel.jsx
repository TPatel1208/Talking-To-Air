import { useEffect, useMemo, useRef, useState } from 'react'
import Plotly from 'plotly.js-dist-min'
import _createPlotlyComponent from 'react-plotly.js/factory'
import { HEIGHT, rankedLabels, rankedLayout, rankedSummary, rankedTraces } from '../utils/rankedDays.js'
import SciText from './SciText.jsx'

// The factory is CommonJS; see ChartMessage.jsx for why it is unwrapped.
const createPlotlyComponent =
  typeof _createPlotlyComponent === 'function' ? _createPlotlyComponent : _createPlotlyComponent.default
const Plot = createPlotlyComponent(Plotly)

const CONFIG = {
  displayModeBar: true,
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d'],
  displaylogo: false,
  responsive: true,
  toImageButtonOptions: { format: 'png', scale: 2 },
}

// Every day at a monitor from highest to lowest, with the event days marked
// and dated. Placement and wording live in utils/rankedDays.js.
export default function RankedPanel({ payload }) {
  const [revision, setRevision] = useState(0)
  const mounted = useRef(false)
  useEffect(() => {
    if (!mounted.current) { mounted.current = true; requestAnimationFrame(() => setRevision(r => r + 1)) }
  }, [])

  const placed = useMemo(() => (payload?.values?.length ? rankedLabels(payload) : null), [payload])
  const data = useMemo(() => (placed ? rankedTraces(payload, placed.labels.length) : []), [payload, placed])
  const layout = useMemo(
    () => (placed ? { ...rankedLayout(payload, placed), datarevision: revision } : null),
    [payload, placed, revision],
  )

  if (!placed) {
    return <div style={{ padding: '24px', color: 'var(--text-muted)', fontSize: '13px' }}>This chart has no days to rank.</div>
  }
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      <Plot data={data} layout={layout} config={CONFIG} revision={revision}
        style={{ width: '100%', height: HEIGHT }} useResizeHandler />
      <div style={{ fontSize: '12.5px', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
        <SciText>{rankedSummary(payload)}</SciText>
      </div>
    </div>
  )
}
