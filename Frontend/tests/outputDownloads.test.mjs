import assert from 'node:assert/strict'
import test from 'node:test'
import { downloadForOutput, downloadsWithoutCard } from '../src/utils/outputList.js'

const RUN_A = 'a'.repeat(32)
const RUN_B = 'b'.repeat(32)
const downloads = [
  { runId: RUN_A, filename: 'result-1.zip' },
  { runId: RUN_B, filename: 'result-2.zip' },
]
const chartOfA = { type: 'heatmap', metadata: { harness: { run_id: RUN_A } } }
const tableOfB = { type: 'table', run_id: RUN_B }

test('an output finds the download of the result that made it', () => {
  assert.equal(downloadForOutput(downloads, chartOfA), downloads[0])
  assert.equal(downloadForOutput(downloads, tableOfB), downloads[1])
})

test('an output with no run, or a run with no download, has none', () => {
  assert.equal(downloadForOutput(downloads, { type: 'timeseries' }), null)
  assert.equal(downloadForOutput(downloads, { type: 'table', run_id: 'c'.repeat(32) }), null)
  assert.equal(downloadForOutput([], chartOfA), null)
})

test('a download no card carries stays under the reply', () => {
  assert.deepEqual(downloadsWithoutCard(downloads, [chartOfA]), [downloads[1]])
  assert.deepEqual(downloadsWithoutCard(downloads, [chartOfA, tableOfB]), [])
  assert.deepEqual(downloadsWithoutCard(downloads, []), downloads)
})
