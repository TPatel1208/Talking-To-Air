import { pointLegend } from '../utils/mapPoints.js'

// The title and colour key of a map's points.
export default function PointLegend({ chart }) {
  const legend = pointLegend(chart)
  if (!legend) return null
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 16, marginBottom: 12 }}>
      <strong>{legend.title}</strong>
      {legend.entries.map(({ label, color }) => <span key={label}>
        <span aria-hidden="true" style={{ display: 'inline-block', width: 12, height: 12, borderRadius: '50%', background: color, marginRight: 5 }} />
        {label}
      </span>)}
    </div>
  )
}
