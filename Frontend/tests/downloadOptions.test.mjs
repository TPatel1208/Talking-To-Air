import test from 'node:test'
import assert from 'node:assert/strict'
import { availableDownloads, documentDownloads, outputDownloads, resultDownloads } from '../src/utils/downloadOptions.js'

const RUN = 'a'.repeat(32)
const labels = options => options.map(option => option.label)
const chart = (data, where) => outputDownloads({ kind: 'chart', data }, where)

test('a stored chart downloads as an image, a table and its source grid', () => {
  const options = chart({ chart_id: 'c1', type: 'timeseries', title: 'NO2', export: {}, metadata: { source_handles: ['h1'] } })
  assert.deepEqual(labels(availableDownloads(options)), ['PNG', 'CSV', 'NetCDF'])
})

test('files a harness map cannot give are marked, not offered', () => {
  const options = chart({ chart_id: 'c1', type: 'heatmap', export: {}, metadata: { harness: { run_id: RUN }, source_handles: [`grid_${RUN}`] } })
  assert.deepEqual(labels(options), ['PNG', 'CSV', 'NetCDF'])
  assert.deepEqual(labels(availableDownloads(options)), ['PNG'])
  for (const option of options.slice(1)) assert.doesNotMatch(option.detail, /export\.zip/)
})

test('a picture the server does not draw is offered only where it is on screen', () => {
  const series = { type: 'timeseries', times: ['2026-01-01'], values: [1] }
  assert.deepEqual(labels(availableDownloads(chart(series))), ['CSV'])
  assert.deepEqual(labels(availableDownloads(chart(series, { onScreen: true }))), ['PNG', 'CSV'])
  assert.deepEqual(chart({ type: 'polygon_map' }), [])
  assert.equal(chart({ type: 'smoke_map' }, { onScreen: true })[0].onScreen, true)
})

test('a satellite image downloads as the stored picture', () => {
  assert.deepEqual(labels(chart({ type: 'satellite_image', overlay: { url: '/chart/s/overlay.png' } })), ['PNG'])
  assert.deepEqual(chart({ type: 'satellite_image' }), [])
})

test('tables, documents and results list their own files', () => {
  assert.deepEqual(labels(outputDownloads({ kind: 'artifact', data: { id: 't', type: 'table' } })), ['CSV'])
  assert.deepEqual(outputDownloads({ kind: 'artifact', data: { type: 'table' } }), [])
  assert.deepEqual(labels(documentDownloads({ id: 'd', title: 'Ozone' })), ['Word', 'PDF'])
  assert.deepEqual(labels(resultDownloads({ runId: RUN, filename: 'r.zip' })), ['Full result'])
  assert.deepEqual(resultDownloads(null), [])
})
