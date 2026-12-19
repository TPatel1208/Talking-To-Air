import assert from 'node:assert/strict'
import test from 'node:test'
import { FOLD_RIGHT_PANEL_WHEN_PANE_OPENS, isPaneOpen, rightTabWhenPaneOpens } from '../src/utils/rightSideLayout.js'

test('opening the pane folds the right panel by default', () => {
  assert.equal(FOLD_RIGHT_PANEL_WHEN_PANE_OPENS, true)
  assert.equal(rightTabWhenPaneOpens('jobs'), null)
  assert.equal(rightTabWhenPaneOpens(null), null)
})

test('with folding off the right panel keeps its tab', () => {
  assert.equal(rightTabWhenPaneOpens('discover', false), 'discover')
})

test('the pane is open for a focused output or an active compare', () => {
  assert.equal(isPaneOpen(null, 'off'), false)
  assert.equal(isPaneOpen(null, 'choosing-count'), false)
  assert.equal(isPaneOpen(null, 'active'), true)
  assert.equal(isPaneOpen({ kind: 'chart', data: {} }, 'off'), true)
})
