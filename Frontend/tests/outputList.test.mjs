import test from 'node:test'
import assert from 'node:assert/strict'
import { outputsOf, outputLabel, canDownloadCsv } from '../src/utils/outputList.js'

test('lists charts then artifacts in message order, skipping user messages', () => {
  const c1 = { chart_id: 'c1', title: 'One' }
  const c2 = { title: 'Two' }
  const t1 = { id: 't1', type: 'table', title: 'T' }
  const out = outputsOf([
    { role: 'user', charts: [{ chart_id: 'x' }] },
    { role: 'assistant', charts: [c1], artifacts: [t1] },
    { role: 'assistant', charts: [c2] },
  ])
  assert.deepEqual(out.map(o => o.data), [c1, t1, c2])
  assert.deepEqual(out.map(o => o.kind), ['chart', 'artifact', 'chart'])
})

test('dedupes by id, chart id, or identity', () => {
  const t = { id: 't1', type: 'table' }
  const loose = { title: 'loose' }
  const out = outputsOf([
    { role: 'assistant', charts: [{ chart_id: 'c1' }, loose], artifacts: [t] },
    { role: 'assistant', charts: [{ chart_id: 'c1' }, loose, { title: 'other' }], artifacts: [{ id: 't1', type: 'table' }] },
  ])
  assert.equal(out.length, 4)
})

test('omits chart-backed artifacts', () => {
  const out = outputsOf([{ role: 'assistant', charts: [{ chart_id: 'm' }], artifacts: [{ id: 'm', type: 'map' }] }])
  assert.equal(out.length, 1)
})

test('handles missing messages', () => {
  assert.deepEqual(outputsOf(undefined), [])
})

test('labels charts and artifacts', () => {
  assert.equal(outputLabel({ kind: 'chart', data: { title: 'PM', chart_type: 'timeseries' } }).tag, 'Time series')
  assert.equal(outputLabel({ kind: 'chart', data: { type: 'ranked' } }).tag, 'Ranked days')
  assert.equal(outputLabel({ kind: 'chart', data: {} }).title, 'Output')
  const l = outputLabel({ kind: 'artifact', data: { type: 'table', title: 'Rows', row_count: 4 } })
  assert.equal(l.tag, 'Table')
  assert.equal(l.subtitle, 'Table · 4 rows')
})

test('csv download needs an id', () => {
  assert.equal(canDownloadCsv({ kind: 'artifact', data: { id: 'a' } }), true)
  assert.equal(canDownloadCsv({ kind: 'chart', data: {} }), false)
})
