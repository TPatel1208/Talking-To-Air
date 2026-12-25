import test from 'node:test'
import assert from 'node:assert/strict'
import { addUpperAirOverlay, barbParts, CONTOURS, isUpperAir, upperAirLayers, upperAirNote } from '../src/utils/upperAir.js'
import { bordersBeforeId, overlayBeforeId } from '../src/utils/regionBorders.js'
import { stageLabel } from '../src/utils/workflowStage.js'

const chart = {
  type: 'heatmap',
  overlays: {
    contours: { interval: 30, unit: 'm', geojson: { type: 'FeatureCollection', features: [
      { type: 'Feature', properties: { level: 1500 }, geometry: { type: 'LineString', coordinates: [[-90, 40], [-80, 41]] } },
    ] } },
    barbs: { unit: 'kt', points: [{ lat: 40, lon: -90, speed: 27, direction: 270 }, { lat: null, lon: -80, speed: 5, direction: 0 }] },
    marks: [{ kind: 'low', lat: 30.4, lon: -87.7, value: 1396 }, { kind: 'place', lat: 39.8, lon: -75.2, label: 'Clarksboro' }],
  },
}

function fakeMap(existing = []) {
  const map = { images: [], sources: {}, layers: existing.map(id => ({ id })), handlers: [] }
  map.addImage = name => map.images.push(name)
  map.addSource = (id, source) => { map.sources[id] = source }
  map.addLayer = layer => map.layers.push(layer)
  map.getLayer = id => map.layers.find(l => l.id === id)
  map.on = (type, layer, handler) => map.handlers.push({ type, layer, handler })
  return map
}

test('a speed is split into triangles, full and half lines', () => {
  assert.deepEqual(barbParts(2.4), { knots: 0, pennants: 0, fulls: 0, halves: 0 })
  assert.deepEqual(barbParts(27), { knots: 25, pennants: 0, fulls: 2, halves: 1 })
  assert.deepEqual(barbParts(65), { knots: 65, pennants: 1, fulls: 1, halves: 1 })
  assert.deepEqual(barbParts(undefined).knots, 0)
})

test('barbs keep the direction the wind comes from and skip places without coordinates', () => {
  const { barbs } = upperAirLayers(chart)
  assert.deepEqual(barbs.features.map(f => f.properties), [{ icon: 'barb-25', direction: 270 }])
  assert.deepEqual(barbs.features[0].geometry.coordinates, [-90, 40])
})

test('the layers are added in order with one image per icon', () => {
  const map = fakeMap()
  const shown = []
  addUpperAirOverlay(map, chart, (at, text) => shown.push(text), () => ({}))
  assert.deepEqual(map.layers.map(l => l.id), [CONTOURS, 'upper-air-barbs', 'upper-air-labels', 'upper-air-marks'])
  assert.deepEqual(map.images.sort(), ['barb-25', 'level-1500', 'mark-low', 'mark-place'])
  const [mark] = map.sources['upper-air-marks'].data.features
  map.handlers[0].handler({ preventDefault() {}, lngLat: {}, features: [mark] })
  assert.deepEqual(shown, ['Low: 1396 m'])
})

test('any other chart is left alone', () => {
  const map = fakeMap()
  addUpperAirOverlay(map, { type: 'heatmap' }, () => {}, () => ({}))
  assert.equal(map.layers.length, 0)
  assert.equal(isUpperAir({ overlays: { points: {} } }), false)
  assert.equal(upperAirNote({ type: 'heatmap' }), null)
})

test('the temperature stays under the borders and the lines on top', () => {
  assert.equal(overlayBeforeId(fakeMap()), undefined)
  assert.equal(overlayBeforeId(fakeMap([CONTOURS])), CONTOURS)
  assert.equal(bordersBeforeId(fakeMap([CONTOURS])), CONTOURS)
  assert.equal(overlayBeforeId(fakeMap(['region-borders-halo', CONTOURS])), 'region-borders-halo')
})

test('the note names what is drawn', () => {
  assert.match(upperAirNote(chart), /every 30 m.*knots.*H and L.*Star: Clarksboro/)
  const plain = { overlays: { ...chart.overlays, marks: [] } }
  assert.doesNotMatch(upperAirNote(plain), /H and L|Star/)
  assert.equal(stageLabel('render.upper_air_map'), 'Drawing an 850 hPa weather chart')
})
