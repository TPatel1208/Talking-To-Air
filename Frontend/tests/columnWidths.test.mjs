import assert from 'node:assert/strict'
import test from 'node:test'
import { PANE_MIN_WIDTH } from '../src/utils/artifactPaneSize.js'
import {
  CHAT_MIN_WIDTH, RIGHT_PANEL_WIDTH, RIGHT_RAIL_WIDTH, SIDEBAR_COLLAPSED_WIDTH, SIDEBAR_WIDTH, paneFitsBeside,
} from '../src/utils/columnWidths.js'

const floors = SIDEBAR_WIDTH + CHAT_MIN_WIDTH + PANE_MIN_WIDTH + RIGHT_RAIL_WIDTH

test('the pane fits exactly when every column gets its floor', () => {
  assert.equal(paneFitsBeside({ rowWidth: floors }), true)
  assert.equal(paneFitsBeside({ rowWidth: floors - 1 }), false)
  assert.equal(paneFitsBeside({ rowWidth: 1440 }), true)
})

test('a collapsed sidebar leaves room, an open right panel takes it', () => {
  const collapsedGain = SIDEBAR_WIDTH - SIDEBAR_COLLAPSED_WIDTH
  assert.equal(paneFitsBeside({ rowWidth: floors - collapsedGain, sidebarCollapsed: true }), true)
  assert.equal(paneFitsBeside({ rowWidth: floors - collapsedGain - 1, sidebarCollapsed: true }), false)
  const panelCost = RIGHT_PANEL_WIDTH - RIGHT_RAIL_WIDTH
  assert.equal(paneFitsBeside({ rowWidth: floors + panelCost, rightPanelOpen: true }), true)
  assert.equal(paneFitsBeside({ rowWidth: floors + panelCost - 1, rightPanelOpen: true }), false)
})
