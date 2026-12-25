// One legend definition for the map UI and exported PNG.
export const SMOKE_COLORS = { light: '#e6bc46', medium: '#da7734', heavy: '#943b60', unknown: '#777777' }
export const SMOKE_LEGEND = Object.entries(SMOKE_COLORS).map(([key, color]) => ({
  key, color, label: key[0].toUpperCase() + key.slice(1),
}))

export function waitForSmokeMap(map, signal, timeoutMs = 20000) {
  return new Promise((resolve, reject) => {
    let timer
    function finish(error) {
      clearTimeout(timer)
      map.off('idle', ready)
      map.off('error', failed)
      signal?.removeEventListener('abort', aborted)
      if (error) reject(error)
      else resolve()
    }
    function ready() {
      if (map.loaded() && map.areTilesLoaded() && !map.isMoving()) finish()
    }
    function failed() { finish(new Error('Map tiles could not be loaded. Please reload the map before exporting.')) }
    function aborted() { finish(new DOMException('Export cancelled.', 'AbortError')) }
    map.on('idle', ready)
    map.on('error', failed)
    signal?.addEventListener('abort', aborted, { once: true })
    timer = setTimeout(() => finish(new Error('The map is still loading. Wait for the tiles to appear and try again.')), timeoutMs)
    if (signal?.aborted) aborted()
    else { ready(); map.triggerRepaint() }
  })
}

// The point legend takes a title row and then its entries, in wider columns than smoke's.
function pointLegendLayout(legend, cssWidth) {
  const columns = Math.max(1, Math.min(4, Math.floor((cssWidth - 24) / 150)))
  return { columns, height: legend ? (1 + Math.ceil(legend.entries.length / columns)) * 28 : 0 }
}

function drawPointLegend(ctx, { title, entries }, { columns, cssWidth, top }) {
  const width = (cssWidth - 24) / columns
  ctx.font = '14px sans-serif'
  ctx.fillStyle = '#202020'
  ctx.fillText(title, 12, top + 7, cssWidth - 24)
  entries.forEach(({ label, color }, index) => {
    const x = 12 + (index % columns) * width
    const y = top + 28 + Math.floor(index / columns) * 28
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.arc(x + 7, y + 7, 7, 0, 2 * Math.PI)
    ctx.fill()
    ctx.fillStyle = '#202020'
    ctx.fillText(label, x + 21, y + 7)
  })
}

export async function smokeMapPng(map, { signal, legend, createCanvas = () => document.createElement('canvas') } = {}) {
  await waitForSmokeMap(map, signal)
  if (signal?.aborted) throw new DOMException('Export cancelled.', 'AbortError')
  // Capture the existing framebuffer, not a second map or a stretched screenshot.
  // MapLibre's anonymous cross-origin tile requests preserve canvas readability
  // when the tile server supplies Access-Control-Allow-Origin (as OSM does).
  const source = map.getCanvas()
  const cssWidth = source.clientWidth
  if (!cssWidth || !source.width || !source.height) throw new Error('The map must be visible before exporting.')
  const scale = source.width / cssWidth
  const columns = Math.max(1, Math.min(4, Math.floor((cssWidth - 24) / 110)))
  const rows = Math.ceil(SMOKE_LEGEND.length / columns)
  const points = pointLegendLayout(legend, cssWidth)
  const footerHeight = 24 + rows * 28 + points.height + (legend ? 52 : 36)
  const output = createCanvas()
  output.width = source.width
  output.height = source.height + Math.ceil(footerHeight * scale)
  const ctx = output.getContext('2d')
  if (!ctx) throw new Error('Your browser could not create the PNG canvas.')
  try {
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, output.width, output.height)
    ctx.drawImage(source, 0, 0)
    ctx.scale(scale, scale)
    const top = source.height / scale + 16
    ctx.font = '14px sans-serif'
    ctx.textBaseline = 'middle'
    SMOKE_LEGEND.forEach(({ label, color }, index) => {
      const x = 12 + (index % columns) * ((cssWidth - 24) / columns)
      const y = top + Math.floor(index / columns) * 28
      ctx.fillStyle = color
      ctx.fillRect(x, y, 14, 14)
      ctx.fillStyle = '#202020'
      ctx.fillText(label, x + 21, y + 7)
    })
    if (legend) drawPointLegend(ctx, legend, { columns: points.columns, cssWidth, top: top + rows * 28 })
    const credits = top + rows * 28 + points.height
    ctx.font = '11px sans-serif'
    ctx.fillText('© OpenStreetMap contributors', 12, credits + 6)
    ctx.fillText('Smoke data: NOAA HMS', 12, credits + 22)
    if (legend) ctx.fillText('Fire data: NASA FIRMS', 12, credits + 38)
    return await new Promise((resolve, reject) => {
      output.toBlob(blob => blob ? resolve(blob) : reject(new Error('PNG encoding failed. Please try again.')), 'image/png')
    })
  } catch (error) {
    if (error.name === 'SecurityError') {
      throw new Error('PNG export was blocked by cross-origin tile permissions. Reload the public basemap and try again; the tile server must allow CORS.', { cause: error })
    }
    throw error
  }
}
