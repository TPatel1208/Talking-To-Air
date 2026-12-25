// The point overlay (`overlays.points`) as a MapLibre circle layer with a popup.
import { overlayPointsGeoJSON } from './hmsMap.js'

const LAYER = 'overlay-points'
const DOTS = { 'circle-radius': 4, 'circle-color': '#111827', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1 }
// Small with a thin dark outline, so thousands of detections stay readable.
const FIRES = { 'circle-radius': 3, 'circle-color': ['get', 'color'], 'circle-stroke-color': '#1f2937', 'circle-stroke-width': 0.5 }

function utcMinute(time) {
  const date = new Date(time || '')
  return Number.isNaN(date.getTime()) ? null : `${date.toISOString().slice(0, 16).replace('T', ' ')} UTC`
}

// A clicked point's popup text; missing parts are left out.
export function pointPopupText(properties, style) {
  const { id, name, value, time, confidence } = properties || {}
  const parts = style === 'fires'
    ? [
      'Fire detection',
      value != null && value !== '' ? `FRP ${value} MW` : null,
      utcMinute(time),
      confidence ? `${confidence} confidence` : null,
    ]
    : [name || id, value]
  return parts.filter(part => part != null && part !== '').join(' | ')
}

const NO_FIRES_TEXT = 'No fire detections in this area and period. Cloud and gaps between satellite passes can hide fires, so this does not mean there were none.'

// The points' legend when it has entries, else null.
export function pointLegend(chart) {
  const legend = chart?.overlays?.points?.legend
  return legend?.entries?.length ? legend : null
}

// The line shown for a fires overlay with no detections, else null.
export function noFiresNotice(chart) {
  const points = chart?.overlays?.points
  return points?.style === 'fires' && !points.points?.length ? NO_FIRES_TEXT : null
}

// Adds the chart's points to the map, if it has any. A click handled here is
// marked defaultPrevented, so layers underneath can leave it alone.
export function addPointOverlay(map, chart, showPopup) {
  const data = overlayPointsGeoJSON(chart)
  if (!data.features.length) return
  const style = chart.overlays.points.style
  map.addSource(LAYER, { type: 'geojson', data })
  map.addLayer({ id: LAYER, type: 'circle', source: LAYER, paint: style === 'fires' ? FIRES : DOTS })
  map.on('click', LAYER, event => {
    event.preventDefault()
    showPopup(event.lngLat, pointPopupText(event.features?.[0]?.properties, style))
  })
}
