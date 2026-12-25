import test from 'node:test'
import assert from 'node:assert/strict'
import { outputDownloads } from '../src/utils/downloadOptions.js'
import { outputLabel } from '../src/utils/outputList.js'

const chart = { type: 'weather_chart', title: 'A chart', chart_id: 'c1' }

test('a weather chart is saved as a picture, and offers no values', () => {
  assert.deepEqual(outputDownloads({ kind: 'chart', data: chart }).map(o => o.label), ['PNG'])
  assert.deepEqual(outputDownloads({ kind: 'chart', data: { type: 'weather_chart' } }), [])
})

test('its card says what it is', () => {
  assert.equal(outputLabel({ kind: 'chart', data: chart }).tag, 'Weather chart')
})
