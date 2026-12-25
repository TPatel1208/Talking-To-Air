import assert from 'node:assert/strict'
import test from 'node:test'
import { resolveCsvExport, resolveNetcdfExport } from '../src/utils/chartExport.js'

test('a heatmap without full-resolution export metadata offers no CSV at all', () => {
  // The payload's grid is thinned to <=8000 cells for rendering, so a CSV
  // built from it is a stride sample -- 8000 of 22.3M cells on a TEMPO CONUS
  // scene, 0.036% of the field. It used to download under the same filename
  // and report the same "Export complete" as the real thing, so nothing told
  // the reader which one they had. Refusing is the honest answer: the missing
  // values are not recoverable client-side.
  const chart = {
    type: 'heatmap',
    lats: [1, 2],
    lons: [3, 4],
    values: [[1, 2], [3, 4]],
  }

  const resolved = resolveCsvExport(chart)

  assert.equal(resolved.kind, 'unavailable')
  assert.match(resolved.message, /full-resolution/i)
})

test('a heatmap with export metadata exports from the server at full resolution', () => {
  const chart = {
    type: 'heatmap',
    chart_id: 'abc123',
    export: { type: 'heatmap', source_handles: ['cube_xyz'] },
    lats: [1, 2],
    lons: [3, 4],
    values: [[1, 2], [3, 4]],
  }

  const resolved = resolveCsvExport(chart)

  assert.equal(resolved.kind, 'server')
  assert.equal(resolved.url, '/api/chart/abc123/export.csv')
})

test('a timeseries without export metadata still exports client-side, complete', () => {
  // The heatmap fallback was removed because the grid it reads is thinned.
  // A timeseries payload is NOT thinned -- it ships every time and value it
  // has -- so a client-side CSV of one is the whole series, not a sample of
  // it. That difference is the entire reason this branch survives.
  const chart = {
    type: 'timeseries',
    variable: 'NO2',
    units: 'mol/cm2',
    stat: 'mean',
    times: ['2024-06-01', '2024-06-02', '2024-06-03'],
    values: [1.5, 2.5, 3.5],
  }

  const resolved = resolveCsvExport(chart)

  assert.equal(resolved.kind, 'client')
  assert.equal(resolved.rows.length, 3)
  assert.deepEqual(resolved.rows[0], {
    variable: 'NO2',
    time: '2024-06-01',
    stat: 'mean',
    value: 1.5,
    units: 'mol/cm2',
  })
  assert.deepEqual(resolved.rows.map(r => r.value), [1.5, 2.5, 3.5])
})

test('a chart with source handles can export NetCDF from the server', () => {
  // NetCDF is the right artifact for a gridded field: it keeps the grid
  // structure, CF metadata, units and attributes that a lat/lon/value CSV
  // throws away. The endpoint has existed since T10 and nothing ever called
  // it. Availability mirrors the backend's own gate (_chart_source_handles):
  // metadata.source_handles, falling back to provenance.source_handles.
  const chart = {
    type: 'heatmap',
    chart_id: 'abc123',
    metadata: { source_handles: ['cube_xyz'] },
  }

  const resolved = resolveNetcdfExport(chart)

  assert.equal(resolved.kind, 'server')
  assert.equal(resolved.url, '/api/chart/abc123/export.nc')
})

test('NetCDF export falls back to provenance source handles', () => {
  const chart = {
    type: 'heatmap',
    chart_id: 'abc123',
    provenance: { source_handles: ['cube_xyz'] },
  }

  assert.equal(resolveNetcdfExport(chart).kind, 'server')
})

test('a multi-source chart offers no NetCDF export', () => {
  // /chart/{id}/export.nc converts source_handles[0] and only that one. A
  // comparison carries [region_a, region_b, aligned], so offering the button
  // would hand the reader region A's granule named after the whole
  // comparison -- an artifact that misrepresents its own provenance, with
  // nothing on screen or in the filename to catch it.
  const chart = {
    type: 'heatmap_multi',
    chart_id: 'abc123',
    metadata: { source_handles: ['cube_a', 'cube_b', 'cube_aligned'] },
  }

  const resolved = resolveNetcdfExport(chart)

  assert.equal(resolved.kind, 'unavailable')
  assert.match(resolved.message, /3 sources/)
})

test('a chart with no source handles offers no NetCDF export', () => {
  // The backend 422s this case ("does not include a source handle to
  // export"), so offering the button would only produce a failed download.
  const chart = { type: 'heatmap', chart_id: 'abc123', metadata: { source_handles: [] } }

  const resolved = resolveNetcdfExport(chart)

  assert.equal(resolved.kind, 'unavailable')
  assert.match(resolved.message, /source handle/i)
})

test('a profile with no server export still exports every layer client-side', () => {
  // A profile payload is not thinned: 24 numbers per axis IS the measurement,
  // so a browser-built CSV loses nothing -- the same reason a timeseries
  // qualifies and a heatmap does not.
  const chart = {
    type: 'profile',
    variable: 'ozone_profile',
    units: 'DU',
    layers: [0, 1],
    values: [0.23, 30.0],
    valid_fraction: [0.5, 1],
    default_axis: 'pressure',
    vertical: {
      pressure: { units: 'hPa', values: [0.175, 902], spread: [0, 43.1] },
      altitude: { units: 'km', values: [60, 1], spread: [0.06, 0.42] },
    },
  }

  const resolved = resolveCsvExport(chart)

  assert.equal(resolved.kind, 'client')
  assert.equal(resolved.rows.length, 2)
  assert.deepEqual(resolved.rows[0], {
    variable: 'ozone_profile',
    layer: 0,
    value: 0.23,
    units: 'DU',
    pressure: 0.175,
    pressure_units: 'hPa',
    pressure_spread: 0,
    altitude: 60,
    altitude_units: 'km',
    altitude_spread: 0.06,
    valid_fraction: 0.5,
  })
})

test('a profile CSV never labels a pressure as a time', () => {
  // Sharing the timeseries export path would put hPa in a `time` column -- the
  // concrete reason `profile` is a payload type of its own (T56 D2).
  const chart = {
    type: 'profile', variable: 'o3', units: 'DU',
    layers: [0], values: [1], default_axis: 'pressure',
    vertical: { pressure: { units: 'hPa', values: [900], spread: [0] } },
  }

  const [row] = resolveCsvExport(chart).rows

  assert.equal('time' in row, false)
  assert.equal(row.pressure, 900)
})

const HARNESS = { run_id: 'run_' + 'a'.repeat(32), mode: { kind: 'exploratory' }, handle: 'obs_1' }

test('a harness heatmap is not offered a server CSV the backend refuses', () => {
  const chart = {
    type: 'heatmap', chart_id: 'h1', export: { type: 'heatmap' },
    metadata: { source_handles: ['obs_1'], harness: HARNESS }, lats: [1], lons: [2], values: [[3]],
  }
  const resolved = resolveCsvExport(chart)
  assert.equal(resolved.kind, 'unavailable')
  assert.match(resolved.message, /no CSV export/)
  assert.match(resolved.message, new RegExp(`/result/${HARNESS.run_id}/export.zip`))
  // The live frame names the run at the top level instead.
  const live = { ...chart, metadata: { source_handles: ['obs_1'] }, run_id: HARNESS.run_id }
  assert.equal(resolveCsvExport(live).kind, 'unavailable')
})

test('a harness time series, profile and ranking keep their server CSV', () => {
  for (const type of ['timeseries', 'profile', 'ranked']) {
    const chart = { type, chart_id: 't1', export: { type }, metadata: { harness: HARNESS } }
    assert.deepEqual(resolveCsvExport(chart), { kind: 'server', url: '/api/chart/t1/export.csv' })
  }
})

test('a harness chart drawn from a derived handle is not offered NetCDF; one from a retrieval is', () => {
  const derived = 'series_' + '1'.repeat(32)
  const fromDerived = { type: 'timeseries', chart_id: 'c1', metadata: { source_handles: [derived], harness: HARNESS } }
  const refused = resolveNetcdfExport(fromDerived)
  assert.equal(refused.kind, 'unavailable')
  assert.match(refused.message, /derived/)

  const fromRetrieval = { type: 'heatmap', chart_id: 'c2', metadata: { source_handles: ['obs_1'], harness: HARNESS } }
  assert.deepEqual(resolveNetcdfExport(fromRetrieval), { kind: 'server', url: '/api/chart/c2/export.nc' })
  // A chart no harness run drew is unchanged, whatever its handle looks like.
  const plain = { type: 'heatmap', chart_id: 'c3', metadata: { source_handles: [derived] } }
  assert.equal(resolveNetcdfExport(plain).kind, 'server')
})

test('ranked days export in full, tied days sharing a rank', () => {
  const { kind, rows } = resolveCsvExport({
    type: 'ranked', units: 'ppm', values: [0.09, 0.07, 0.07, 0.05], dates: ['2023-06-07', '2022-06-01', '2023-07-01', '2021-05-01'],
    highlighted: [{ date: '2023-06-07', value: 0.09, position: 1 }],
  })
  assert.equal(kind, 'client')
  assert.deepEqual(rows.map(r => r.rank), [1, 2, 2, 4])
  assert.deepEqual(rows[0], { rank: 1, date: '2023-06-07', value: 0.09, units: 'ppm', 'event day': 'yes' })
  assert.equal(rows[1]['event day'], 'no')
})
