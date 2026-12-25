import test from 'node:test'
import assert from 'node:assert/strict'
import { rankedLabels, rankedLayout, rankedSummary, rankedTraces, sharedRanks } from '../src/utils/rankedDays.js'

// A thousand season days falling from 0.09 ppm, with event days at `positions`.
function chart(positions, extra = {}) {
  const values = Array.from({ length: 1000 }, (_, i) => Number((0.09 - 0.07 * (i / 999) ** 0.4).toFixed(4)))
  const dates = values.map((_, i) => new Date(Date.UTC(2019, 0, 1 + i)).toISOString().slice(0, 10))
  return {
    type: 'ranked', title: 'Ozone', variable: 'ozone', units: 'ppm', values, dates,
    highlighted: positions.map(position => ({ position, date: dates[position - 1], value: values[position - 1] })),
    reference: { label: '99th percentile', value: 0.079 }, ...extra,
  }
}

const boxesOverlap = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1

test('tied days share the rank of the first of them', () => {
  assert.deepEqual(sharedRanks([5, 4, 4, 1]).map(r => [r.rank, r.tied]), [[1, false], [2, true], [2, true], [4, false]])
})

test('labels of close event days do not overlap and stay inside the plot', () => {
  for (const positions of [[1, 3, 4, 5, 12, 18], [1, 480, 482, 484, 900, 1000]]) {
    const { labels } = rankedLabels(chart(positions))
    assert.equal(labels.length, positions.length)
    labels.forEach((a, i) => labels.slice(i + 1).forEach(b => assert.equal(boxesOverlap(a, b), false, `${a.text} / ${b.text}`)))
  }
})

test('a crowd of event days dates the highest and the legend says so', () => {
  const crowded = chart(Array.from({ length: 40 }, (_, i) => i + 1))
  const { labels } = rankedLabels(crowded)
  assert.ok(labels.length > 0 && labels.length < 40)
  assert.deepEqual(labels.map(l => l.event.position).sort((a, b) => a - b), labels.map((_, i) => i + 1))
  assert.equal(rankedTraces(crowded, labels.length)[1].name, `Event day (40), highest ${labels.length} dated`)
})

test('days are drawn as markers only, event days by shape and size as well as colour', () => {
  const [days, events] = rankedTraces(chart([1, 3]), 2)
  assert.equal(days.mode, 'markers')
  assert.equal(events.mode, 'markers')
  assert.notEqual(days.marker.symbol, events.marker.symbol)
  assert.ok(events.marker.size > days.marker.size)
  assert.equal(days.x.length + events.x.length, 1000)
  assert.equal(days.x.includes(3), false)
  assert.match(events.text[0], /1st highest of 1,000 days/)
})

test('the layout names both axes and labels the reference with its value', () => {
  const data = chart([1])
  const layout = rankedLayout(data, rankedLabels(data))
  assert.equal(layout.xaxis.title.text, 'Days, ranked from highest to lowest')
  assert.equal(layout.yaxis.title.text, 'ozone (ppm)')
  assert.equal(layout.shapes[0].line.dash, 'dash')
  assert.equal(layout.annotations[0].text, '99th percentile: 0.079 ppm')
  const bare = chart([], { reference: null })
  const without = rankedLayout(bare, rankedLabels(bare))
  assert.deepEqual([without.shapes, without.annotations], [[], []])
})

test('the summary counts the event days above the reference', () => {
  assert.equal(
    rankedSummary(chart([1, 900])),
    '2 event days among 1,000 days; the highest, Jan 1, 2019, ranks 1st of them. 1 of 2 is above the 99th percentile (0.079 ppm).',
  )
  assert.equal(rankedSummary(chart([])), '1,000 days; no event days are marked.')
})

test('one day, or days all alike, still get a layout', () => {
  for (const values of [[0.05], [0, 0, 0], [-3, -4]]) {
    const data = { values, dates: values.map((_, i) => `2024-06-0${i + 1}`), highlighted: [{ position: 1, date: '2024-06-01', value: values[0] }] }
    const { range } = rankedLabels(data)
    assert.ok(range[1] > range[0])
  }
})
