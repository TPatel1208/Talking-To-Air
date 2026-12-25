import test from 'node:test'
import assert from 'node:assert/strict'
import { asSmokeMap, overlayPointsGeoJSON, polygonMapLayers } from '../src/utils/hmsMap.js'
import { addPointOverlay, noFiresNotice, pointLegend, pointPopupText } from '../src/utils/mapPoints.js'
import { cardPreview } from '../src/utils/cardPreview.js'
import { stageLabel } from '../src/utils/workflowStage.js'

const LEGEND = { title: 'Hours before 2026-11-27 00:00 UTC', entries: [{ label: 'Under 1 hour', color: '#7f0000' }] }
const FIRE = { id: 'f1', lat: 34.1, lon: -118.2, value: 12.3, color: '#7f0000', time: '2026-11-26T18:42:00Z', confidence: 'nominal' }
const fires = (points = [FIRE]) => ({
  type: 'polygon_map', polygons: [], feature_count: 0, bounds: [-125, 32, -114, 42],
  provenance: { sources: [{ handle: 'points_a', kind: 'points' }] },
  overlays: { points: { handle: 'points_a', style: 'fires', points, legend: LEGEND } },
})

function fakeMap() {
  const map = { sources: {}, layers: [], handlers: [] }
  map.addSource = (id, source) => { map.sources[id] = source }
  map.addLayer = layer => map.layers.push(layer)
  map.on = (type, layer, handler) => map.handlers.push({ type, layer, handler })
  return map
}

test('fire popup text lists FRP, time and confidence, leaving out what is missing', () => {
  assert.equal(pointPopupText(FIRE, 'fires'), 'Fire detection | FRP 12.3 MW | 2026-11-26 18:42 UTC | nominal confidence')
  assert.equal(pointPopupText({ value: null, time: null, confidence: null }, 'fires'), 'Fire detection')
  assert.equal(pointPopupText({ value: 0, time: 'bad' }, 'fires'), 'Fire detection | FRP 0 MW')
})

test('a plain point popup is its name or id and its value', () => {
  assert.equal(pointPopupText({ id: 'site-1', name: 'Trenton', value: 12.5 }), 'Trenton | 12.5')
  assert.equal(pointPopupText({ id: 'site-2', name: null, value: null }), 'site-2')
})

test('point features carry the fire fields only when present', () => {
  const [feature] = overlayPointsGeoJSON(fires([{ ...FIRE, confidence: null }])).features
  assert.deepEqual(feature.properties, { id: 'f1', name: null, value: 12.3, color: '#7f0000', time: FIRE.time })
})

test('plain points stay black dots and fires take their own colour', () => {
  const plain = fakeMap()
  addPointOverlay(plain, { overlays: { points: { points: [{ id: 'a', lat: 1, lon: 2 }] } } }, () => {})
  assert.deepEqual(plain.layers[0].paint,
    { 'circle-radius': 4, 'circle-color': '#111827', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1 })
  const fire = fakeMap()
  addPointOverlay(fire, fires(), () => {})
  assert.deepEqual(fire.layers[0].paint['circle-color'], ['get', 'color'])
  assert.ok(fire.layers[0].paint['circle-radius'] < 4)
})

test('a point click shows its popup and marks the event as handled', () => {
  const map = fakeMap()
  const shown = []
  addPointOverlay(map, fires(), (...args) => shown.push(args))
  let prevented = false
  map.handlers[0].handler({ lngLat: 'here', features: [{ properties: FIRE }], preventDefault: () => { prevented = true } })
  assert.deepEqual(shown, [['here', 'Fire detection | FRP 12.3 MW | 2026-11-26 18:42 UTC | nominal confidence']])
  assert.equal(prevented, true)
})

test('nothing is added without points', () => {
  const map = fakeMap()
  addPointOverlay(map, fires([]), () => {})
  addPointOverlay(map, {}, () => {})
  assert.deepEqual(map.layers, [])
})

test('the point legend is returned only when it has entries', () => {
  assert.deepEqual(pointLegend(fires()), LEGEND)
  assert.equal(pointLegend({ overlays: { points: { points: [] } } }), null)
  assert.equal(pointLegend({ overlays: { points: { legend: { entries: [] } } } }), null)
  assert.equal(pointLegend({}), null)
})

test('the no-detections notice is only for an empty fires overlay', () => {
  assert.match(noFiresNotice(fires([])), /^No fire detections/)
  assert.equal(noFiresNotice(fires()), null)
  assert.equal(noFiresNotice({ overlays: { points: { points: [] } } }), null)
})

test('a fires-only polygon map stays on the polygon panel, fitted to its bounds', () => {
  for (const chart of [fires(), fires([])]) assert.equal(asSmokeMap(chart), chart)
  assert.deepEqual(polygonMapLayers(fires()).bounds, [[-125, 32], [-114, 42]])
})

test('smoke with fires goes to the smoke panel, with or without smoke polygons', () => {
  const smokeSource = { handle: 'polygons_a', kind: 'polygons', quantity: 'smoke_extent' }
  const base = fires()
  const empty = { ...base, provenance: { sources: [smokeSource, ...base.provenance.sources] } }
  const filled = { ...base, polygons: [{ geojson: { features: [{ properties: { density: 'light' } }] } }] }
  for (const chart of [empty, filled]) {
    const smoke = asSmokeMap(chart)
    assert.equal(smoke.type, 'smoke_map')
    assert.equal(smoke.overlays, base.overlays)
  }
})

test('a points-only polygon map card falls back to an icon, and the fire step is labelled', () => {
  assert.deepEqual(cardPreview({ kind: 'chart', data: fires() }), { kind: 'icon', icon: 'generic' })
  assert.equal(stageLabel('sources.fires.detections'), 'Finding active fire detections')
})
