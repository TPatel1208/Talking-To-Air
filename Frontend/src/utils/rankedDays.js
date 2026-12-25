// Turning a `ranked` payload (every day from highest to lowest, event days
// marked) into Plotly traces and a layout. Kept out of the component so the
// label placement is testable without a DOM.
import { formatScientific, formatUnits, plotlySuperscript } from './displayFormat.js'

export const DAY_COLOUR = '#8b95a3'
export const EVENT_COLOUR = '#c2410c'
const EVENT_EDGE = '#431407'
const REFERENCE_COLOUR = '#1f2937'
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// The figure's height in pixels.
export const HEIGHT = 440
const FONT = 11
const LINE = 15
const CHAR = 6.2
const MARGIN = { t: 34, r: 16, b: 88, l: 68 }
// The narrowest plot labels are placed for; a wider one only spreads them.
const MIN_PLOT_WIDTH = 340
// The most of the y axis opened above the highest day to hold labels.
const HEADROOMS = [0, 0.1, 0.2, 0.3]
const MAX_DATED = 14

const isNum = (v) => typeof v === 'number' && Number.isFinite(v)

function ordinal(n) {
  const rest = n % 100
  const suffix = rest >= 10 && rest <= 20 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th')
  return `${n.toLocaleString('en-US')}${suffix}`
}

export function dayLabel(date) {
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(date))
  return match ? `${MONTHS[Number(match[2]) - 1]} ${Number(match[3])}, ${match[1]}` : String(date)
}

// The rank of each day, 1 the highest. Tied days share the rank of the first
// of them, while each keeps its own position on the axis.
export function sharedRanks(values) {
  const first = new Map()
  const count = new Map()
  values.forEach((v, i) => {
    if (!first.has(v)) first.set(v, i + 1)
    count.set(v, (count.get(v) || 0) + 1)
  })
  return values.map(v => ({ rank: first.get(v), tied: count.get(v) > 1 }))
}

export function rankText({ rank, tied }) {
  return `${tied ? 'tied ' : ''}${ordinal(rank)}`
}

function eventsOf(chart) {
  return [...(chart?.highlighted || [])]
    .filter(e => isNum(e?.value) && isNum(e?.position))
    .sort((a, b) => a.position - b.position)
}

function referenceOf(chart) {
  return isNum(chart?.reference?.value) ? chart.reference : null
}

const referenceText = (reference, units) =>
  `${reference.label || 'Reference'}: ${reference.text || formatScientific(reference.value)} ${units}`.trim()

function valueRange(values, reference) {
  const shown = reference ? [...values, reference.value] : values
  const low = shown.reduce((a, b) => Math.min(a, b), Infinity)
  const high = shown.reduce((a, b) => Math.max(a, b), -Infinity)
  const span = (high - low) || Math.abs(high) || 1
  // Amounts start at zero unless that would leave the days in the top half of the plot.
  const floor = low >= 0 && low < high / 2 ? 0 : low - span * 0.05
  return { floor, tallest: high + (high - floor) * 0.06 }
}

const overlaps = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1

// Labels for `events`, in pixels from the plot's bottom left. A label goes
// right of its marker, above the days, and moves up past what it would cover;
// one with no room on the right goes left of its marker, below the days, and
// moves down. Null when one leaves the plot.
function placeLabels({ values, events, texts, reference, refText, range, xRange, width, height }) {
  const px = (x) => ((x - xRange[0]) / (xRange[1] - xRange[0])) * width
  const py = (y) => ((y - range[0]) / (range[1] - range[0])) * height
  const curve = (x) => {
    const day = Math.round(xRange[0] + (x / width) * (xRange[1] - xRange[0]))
    return py(values[Math.min(Math.max(day, 1), values.length) - 1])
  }
  const gap = 14
  const half = 6
  const taken = events.map(e => ({ x0: px(e.position) - half, x1: px(e.position) + half, y0: py(e.value) - half, y1: py(e.value) + half }))
  if (reference) {
    const y = py(reference.value)
    taken.push({ x0: 0, x1: width, y0: y - 1, y1: y + 1 })
    taken.push({ x0: width - refText.length * CHAR, x1: width, y0: y, y1: y + LINE + 3 })
  }
  const placed = []
  const add = (event, text, x0, w, start, up) => {
    let y0 = start
    const box = () => ({ x0, x1: x0 + w, y0, y1: y0 + LINE })
    for (;;) {
      const hit = taken.filter(other => overlaps(box(), other))
      if (!hit.length) break
      y0 = up ? Math.max(...hit.map(o => o.y1)) + 0.5 : Math.min(...hit.map(o => o.y0)) - LINE - 0.5
    }
    taken.push(box())
    placed.push({ event, text, right: up, dx: up ? gap : -gap, dy: y0 + LINE / 2 - py(event.value), ...box() })
  }
  const items = events.map((event, i) => ({ event, text: texts[i], w: texts[i].length * CHAR, x: px(event.position), y: py(event.value) }))
  const fitsRight = (item) => item.x + gap + item.w <= width
  for (const item of items.filter(fitsRight).reverse()) {
    add(item.event, item.text, item.x + gap, item.w, Math.max(item.y - LINE / 2, curve(item.x + gap) + 3), true)
  }
  for (const item of items.filter(i => !fitsRight(i))) {
    const start = Math.max(Math.min(item.y - LINE / 2, curve(item.x - gap) - 3 - LINE), 1)
    add(item.event, item.text, item.x - gap - item.w, item.w, start, false)
  }
  return placed.every(p => p.y0 >= 0 && p.y1 <= height) ? placed : null
}

// The labels shown and the y range that holds them. When they do not all fit,
// the highest event days keep theirs.
export function rankedLabels(chart, { height = HEIGHT, plotWidth = MIN_PLOT_WIDTH } = {}) {
  const values = chart?.values || []
  const reference = referenceOf(chart)
  const refText = reference ? referenceText(reference, formatUnits(chart?.units)) : ''
  const ranks = sharedRanks(values)
  const pad = Math.max(values.length * 0.02, 0.5)
  const xRange = [1 - pad, values.length + pad]
  const { floor, tallest } = valueRange(values, reference)
  let events = eventsOf(chart).slice(0, MAX_DATED)
  for (;;) {
    const texts = events.map(e => `${dayLabel(e.date)} (${rankText(ranks[e.position - 1])})`)
    for (const headroom of HEADROOMS) {
      const range = [floor, floor + (tallest - floor) / (1 - headroom)]
      const labels = placeLabels({
        values, events, texts, reference, refText, range, xRange,
        width: plotWidth, height: height - MARGIN.t - MARGIN.b,
      })
      if (labels) return { labels, range, xRange }
    }
    events = events.slice(0, -1)
  }
}

function xTicks(count) {
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 250, 500, 1000, 2000, 5000].find(s => count / s <= 6) || Math.ceil(count / 6)
  const ticks = [1]
  for (let t = step; t <= count; t += step) if (t > 1) ticks.push(t)
  return ticks
}

export function rankedTraces(chart, dated) {
  const values = chart?.values || []
  const units = plotlySuperscript(formatUnits(chart?.units))
  const ranks = sharedRanks(values)
  const events = eventsOf(chart)
  const marked = new Set(events.map(e => e.position))
  const hover = (position) => [
    dayLabel(chart?.dates?.[position - 1]),
    `${formatScientific(values[position - 1])} ${units}`.trim(),
    `${rankText(ranks[position - 1])} highest of ${values.length.toLocaleString('en-US')} days`,
  ].join('<br>')
  const others = values.map((_, i) => i + 1).filter(p => !marked.has(p))
  const named = dated === events.length ? ', with date and rank among these days' : dated ? `, highest ${dated} dated` : ''
  return [
    {
      type: 'scatter', mode: 'markers', cliponaxis: false,
      name: `${events.length ? 'Other day' : 'Day'} (${others.length.toLocaleString('en-US')})`,
      x: others, y: others.map(p => values[p - 1]), text: others.map(hover),
      marker: { color: DAY_COLOUR, size: 4, symbol: 'circle' }, hovertemplate: '%{text}<extra></extra>',
    },
    ...(events.length ? [{
      type: 'scatter', mode: 'markers', cliponaxis: false,
      name: `Event day (${events.length.toLocaleString('en-US')})${named}`,
      x: events.map(e => e.position), y: events.map(e => e.value), text: events.map(e => hover(e.position)),
      marker: { color: EVENT_COLOUR, size: 10, symbol: 'diamond', line: { color: EVENT_EDGE, width: 1 } },
      hovertemplate: '<b>Event day</b><br>%{text}<extra></extra>',
    }] : []),
  ]
}

// The chart's title is in the panel header, so the layout has none.
export function rankedLayout(chart, placed, { height = HEIGHT } = {}) {
  const units = formatUnits(chart?.units)
  const reference = referenceOf(chart)
  const name = String(chart?.variable || 'Daily value').replaceAll('_', ' ')
  return {
    paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
    font: { family: "'Manrope', system-ui, sans-serif", size: 12, color: '#333333' },
    margin: MARGIN, autosize: true, height, hovermode: 'closest',
    showlegend: true, legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: -0.2, yanchor: 'top', font: { size: 11 } },
    xaxis: {
      title: { text: 'Days, ranked from highest to lowest' }, range: placed.xRange,
      tickvals: xTicks((chart?.values || []).length), tickformat: ',d',
      showgrid: false, showline: true, linecolor: '#9ca3af', zeroline: false, tickfont: { size: 10 },
    },
    yaxis: {
      title: { text: plotlySuperscript(units ? `${name} (${units})` : name) }, range: placed.range,
      // Powers of ten only for column amounts; ppm values stay plain.
      exponentformat: 'power', minexponent: 5,
      showgrid: true, gridcolor: 'rgba(0,0,0,0.06)', zeroline: false, tickfont: { size: 10 },
    },
    shapes: reference ? [{
      type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: reference.value, y1: reference.value,
      line: { color: REFERENCE_COLOUR, width: 1.5, dash: 'dash' },
    }] : [],
    annotations: [
      ...(reference ? [{
        xref: 'paper', x: 1, xanchor: 'right', yref: 'y', y: reference.value, yanchor: 'bottom', showarrow: false,
        text: plotlySuperscript(referenceText(reference, units)), font: { size: FONT, color: REFERENCE_COLOUR },
      }] : []),
      ...placed.labels.map(label => ({
        x: label.event.position, y: label.event.value, text: label.text,
        // A leader is drawn only for a label that had to move off its marker's level.
        showarrow: true, arrowhead: 0, arrowwidth: 0.8, standoff: 5,
        arrowcolor: Math.abs(label.dy) > 6 ? '#6b7280' : 'rgba(0,0,0,0)',
        ax: label.dx, ay: -label.dy, xanchor: label.right ? 'left' : 'right', yanchor: 'middle', align: 'left',
        borderpad: 0, font: { size: FONT, color: '#111827' },
      })),
    ],
  }
}

// The chosen days that are not among those ranked.
function unmarkedText(chart) {
  const days = chart?.unmarked || []
  return days.length ? ` Not on the chart, being outside the season or without a valid reading: ${days.map(dayLabel).join('; ')}.` : ''
}

// One sentence saying how unusual the event days were.
export function rankedSummary(chart) {
  const values = chart?.values || []
  const events = eventsOf(chart)
  const total = `${values.length.toLocaleString('en-US')} days`
  if (!events.length) return `${total}; no event days are marked.${unmarkedText(chart)}`
  const rank = rankText(sharedRanks(values)[events[0].position - 1])
  const days = events.length === 1 ? '1 event day' : `${events.length.toLocaleString('en-US')} event days`
  const highest = `${days} among ${total}; the highest, ${dayLabel(events[0].date)}, ranks ${rank} of them.${unmarkedText(chart)}`
  const reference = referenceOf(chart)
  if (!reference) return highest
  const above = events.filter(e => e.value > reference.value).length
  return `${highest} ${above} of ${events.length} ${above === 1 ? 'is' : 'are'} above the ${referenceText(reference, formatUnits(chart?.units)).replace(': ', ' (')}).`
}
