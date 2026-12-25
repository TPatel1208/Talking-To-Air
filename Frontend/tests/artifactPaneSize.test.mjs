import assert from 'node:assert/strict'
import test from 'node:test'
import { paneWidth, PANE_MIN_WIDTH } from '../src/utils/artifactPaneSize.js'
import { PANEL_MIN_WIDTH } from '../src/utils/panelLayout.js'

test('the pane floor is the output panel floor', () => {
  assert.equal(PANE_MIN_WIDTH, PANEL_MIN_WIDTH)
})

test('compare gets the widest default', () => {
  assert.equal(paneWidth({ compareActive: true }), '62%')
  assert.equal(paneWidth({ kind: 'chart', chartType: 'timeseries', compareActive: true }), '62%')
})

test('documents and artifacts are half the row', () => {
  assert.equal(paneWidth({ kind: 'document' }), '50%')
  assert.equal(paneWidth({ kind: 'artifact' }), '50%')
})

test('map charts are wider than plot charts', () => {
  for (const chartType of ['heatmap', 'heatmap_multi', 'smoke_map', 'polygon_map', 'satellite_image', 'weather_chart']) {
    assert.equal(paneWidth({ kind: 'chart', chartType }), '55%', chartType)
  }
  for (const chartType of ['timeseries', 'profile', 'ranked']) {
    assert.equal(paneWidth({ kind: 'chart', chartType }), '48%', chartType)
  }
})

test('unknown input falls back to half', () => {
  assert.equal(paneWidth({}), '50%')
  assert.equal(paneWidth(), '50%')
  assert.equal(paneWidth({ kind: 'chart', chartType: 'mystery' }), '50%')
  assert.equal(paneWidth({ kind: 'mystery' }), '50%')
})

test('widened always wins', () => {
  assert.equal(paneWidth({ kind: 'document', widened: true }), '100%')
  assert.equal(paneWidth({ compareActive: true, widened: true }), '100%')
  assert.equal(paneWidth({ kind: 'chart', chartType: 'heatmap', widened: true }), '100%')
})
