import test from 'node:test'
import assert from 'node:assert/strict'

import { cardPreview } from '../src/utils/cardPreview.js'
import { imageCorners, satelliteImageFilename } from '../src/utils/satelliteImage.js'

test('corners run clockwise from the top left', () => {
  assert.deepEqual(imageCorners([-80, 38, -72, 44]), [[-80, 44], [-72, 44], [-72, 38], [-80, 38]])
})

test('the download is named for its satellite and date', () => {
  assert.equal(satelliteImageFilename({ satellite: 'NOAA-20 VIIRS', date: '2023-06-07' }), 'noaa-20-viirs-true-color-2023-06-07.png')
  assert.equal(satelliteImageFilename({}), 'satellite-true-color.png')
})

test('the chat card previews the image', () => {
  const preview = cardPreview({ kind: 'chart', data: { type: 'satellite_image', overlay: { url: '/chart/a/overlay.png' } } })
  assert.deepEqual(preview, { kind: 'map', overlayUrl: '/chart/a/overlay.png?thumb=96' })
})
