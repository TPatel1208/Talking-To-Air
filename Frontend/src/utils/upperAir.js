// The layers of an upper-air weather chart: height contours, wind barbs, and
// marks for highs, lows and a place (`overlays.contours`, `.barbs`, `.marks`).
// The base style has no fonts, so labels and barbs are drawn as images.
export const CONTOURS = 'upper-air-contours'
const LABELS = 'upper-air-labels'
const BARBS = 'upper-air-barbs'
const MARKS = 'upper-air-marks'
const RATIO = 2
const COLORS = { high: '#1d4ed8', low: '#b91c1c', place: '#facc15', ink: '#111827' }

export function isUpperAir(chart) {
  return Array.isArray(chart?.overlays?.contours?.geojson?.features)
}

// A speed in knots as barb parts, rounded to the nearest 5: triangles of 50, full lines of 10 and half lines of 5.
export function barbParts(speed) {
  const fives = Math.round((Number(speed) || 0) / 5)
  return { knots: fives * 5, pennants: Math.floor(fives / 10), fulls: Math.floor((fives % 10) / 2), halves: fives % 2 }
}

const point = (entry, properties) => ({
  type: 'Feature', properties, geometry: { type: 'Point', coordinates: [entry.lon, entry.lat] },
})
const placed = entries => (Array.isArray(entries) ? entries : [])
  .filter(e => Number.isFinite(e?.lon) && Number.isFinite(e?.lat))

export function upperAirLayers(chart) {
  const { contours, barbs, marks } = chart.overlays
  return {
    contours: {
      type: 'FeatureCollection',
      features: contours.geojson.features.map(f => ({ ...f, properties: { ...f.properties, icon: `level-${f.properties?.level}` } })),
    },
    barbs: {
      type: 'FeatureCollection',
      features: placed(barbs?.points).map(b => point(b, { icon: `barb-${barbParts(b.speed).knots}`, direction: b.direction })),
    },
    marks: {
      type: 'FeatureCollection',
      features: placed(marks).map(m => point(m, { icon: `mark-${m.kind}`, text: markText(m) })),
    },
  }
}

export function markText(mark) {
  if (mark.kind === 'place') return mark.label || ''
  return `${mark.kind === 'high' ? 'High' : 'Low'}: ${mark.value} m`
}

// How to read the chart, shown under its map; null for any other chart.
export function upperAirNote(chart) {
  if (!isUpperAir(chart)) return null
  const { contours, marks } = chart.overlays
  const kinds = new Set(placed(marks).map(m => m.kind))
  return [
    `Lines: height every ${contours.interval} m`,
    'Barbs: wind in knots (half line 5, full line 10, triangle 50), pointing to where it comes from',
    kinds.has('high') || kinds.has('low') ? 'H and L: highs and lows' : null,
    kinds.has('place') ? `Star: ${placed(marks).find(m => m.kind === 'place').label || 'marked place'}` : null,
  ].filter(Boolean).join(' · ')
}

function image(width, height, draw) {
  const canvas = document.createElement('canvas')
  canvas.width = width * RATIO
  canvas.height = height * RATIO
  const ctx = canvas.getContext('2d')
  ctx.scale(RATIO, RATIO)
  draw(ctx)
  return ctx.getImageData(0, 0, canvas.width, canvas.height)
}

function textImage(text, size, color) {
  return image(Math.ceil(text.length * size * 0.65) + 6, size + 8, ctx => {
    ctx.font = `600 ${size}px sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.lineWidth = 3
    ctx.strokeStyle = '#ffffff'
    const x = (Math.ceil(text.length * size * 0.65) + 6) / 2
    const y = (size + 8) / 2
    ctx.strokeText(text, x, y)
    ctx.fillStyle = color
    ctx.fillText(text, x, y)
  })
}

function starImage() {
  return image(24, 24, ctx => {
    ctx.beginPath()
    for (let i = 0; i < 10; i += 1) {
      const radius = i % 2 ? 4 : 10
      const angle = (i * Math.PI) / 5
      ctx.lineTo(12 + radius * Math.sin(angle), 12 - radius * Math.cos(angle))
    }
    ctx.closePath()
    ctx.fillStyle = COLORS.place
    ctx.fill()
    ctx.strokeStyle = COLORS.ink
    ctx.stroke()
  })
}

// A barb for wind from the north, centred on its place; the layer turns it.
// In the northern hemisphere the lines lie clockwise of the staff.
function barbImage(speed) {
  const { knots, pennants, fulls, halves } = barbParts(speed)
  return image(52, 52, ctx => {
    ctx.strokeStyle = COLORS.ink
    ctx.fillStyle = COLORS.ink
    ctx.lineWidth = 1.1
    if (knots === 0) {
      ctx.beginPath()
      ctx.arc(26, 26, 3, 0, 2 * Math.PI)
      ctx.stroke()
      return
    }
    const line = (x1, y1, x2, y2) => { ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke() }
    line(26, 26, 26, 3)
    let y = 3
    for (let i = 0; i < pennants; i += 1, y += 6) {
      ctx.beginPath()
      ctx.moveTo(26, y)
      ctx.lineTo(35, y)
      ctx.lineTo(26, y + 5)
      ctx.closePath()
      ctx.fill()
    }
    for (let i = 0; i < fulls; i += 1, y += 4) line(26, y, 35, y - 3)
    // A lone half line sits in from the end, so it is not read as a full one.
    if (halves) {
      if (y === 3) y += 4
      line(26, y, 30.5, y - 1.5)
    }
  })
}

function imageFor(name) {
  const [kind, value] = [name.slice(0, name.indexOf('-')), name.slice(name.indexOf('-') + 1)]
  if (kind === 'level') return textImage(value, 11, COLORS.ink)
  if (kind === 'barb') return barbImage(Number(value))
  return value === 'place' ? starImage() : textImage(value === 'high' ? 'H' : 'L', 26, COLORS[value] || COLORS.ink)
}

// Adds an upper-air chart's layers to a loaded map; does nothing for any other chart.
export function addUpperAirOverlay(map, chart, showPopup, makeImage = imageFor) {
  if (!isUpperAir(chart)) return
  const layers = upperAirLayers(chart)
  const icons = new Set(Object.values(layers).flatMap(l => l.features.map(f => f.properties.icon)))
  for (const icon of icons) map.addImage(icon, makeImage(icon), { pixelRatio: RATIO })
  map.addSource(CONTOURS, { type: 'geojson', data: layers.contours })
  map.addSource(BARBS, { type: 'geojson', data: layers.barbs })
  map.addSource(MARKS, { type: 'geojson', data: layers.marks })
  map.addLayer({ id: CONTOURS, type: 'line', source: CONTOURS, paint: { 'line-color': COLORS.ink, 'line-width': 1.8 } })
  map.addLayer({
    id: BARBS, type: 'symbol', source: BARBS,
    layout: {
      'icon-image': ['get', 'icon'], 'icon-rotate': ['get', 'direction'], 'icon-rotation-alignment': 'map',
      'icon-allow-overlap': true, 'icon-ignore-placement': true,
      'icon-size': ['interpolate', ['linear'], ['zoom'], 2, 0.45, 4, 0.8, 6, 1],
    },
  })
  map.addLayer({
    id: LABELS, type: 'symbol', source: CONTOURS,
    layout: { 'symbol-placement': 'line', 'symbol-spacing': 320, 'icon-image': ['get', 'icon'], 'icon-keep-upright': true },
  })
  map.addLayer({
    id: MARKS, type: 'symbol', source: MARKS,
    layout: { 'icon-image': ['get', 'icon'], 'icon-allow-overlap': true, 'icon-ignore-placement': true },
  })
  map.on('click', MARKS, event => {
    event.preventDefault()
    showPopup(event.lngLat, event.features?.[0]?.properties?.text)
  })
}
