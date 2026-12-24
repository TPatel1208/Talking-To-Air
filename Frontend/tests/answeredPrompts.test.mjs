import assert from 'node:assert/strict'
import test from 'node:test'
import { visiblePrompts } from '../src/utils/answeredPrompts.js'

const RUN = 'run_' + 'a'.repeat(32)
const NONE = { question: null, followups: false }
const question = { kind: 'pick_one', text: 'Which area?' }
const reply = { role: 'assistant', suggestedFollowups: ['Compare with June'] }
const reloaded = { role: 'assistant', results: [{ run_id: RUN, status: 'needs_input', connector: null }] }
const run = {
  run_id: RUN, status: 'needs_input', reason: 'Which area?',
  question: { run_id: RUN, step: 'area', kind: 'pick_one', question: 'Which area?', options: ['Houston', 'Dallas'] },
}

test('the newest reply offers its follow-ups', () => {
  assert.deepEqual(visiblePrompts(reply, true), { question: null, followups: true })
})

test('a waiting question holds the follow-ups back', () => {
  assert.deepEqual(visiblePrompts({ ...reply, question }, true), { question, followups: false })
})

test('a later message hides every prompt of an earlier reply', () => {
  assert.deepEqual(visiblePrompts({ ...reply, question }, false), NONE)
  assert.deepEqual(visiblePrompts(reloaded, false, [run]), NONE)
})

test('user and loading messages offer nothing', () => {
  assert.deepEqual(visiblePrompts({ ...reply, role: 'user' }, true), NONE)
  assert.deepEqual(visiblePrompts({ ...reply, isLoading: true }, true), NONE)
  assert.deepEqual(visiblePrompts(undefined, true), NONE)
})

test('a choice that ended its run is a question answered by its prompts', () => {
  const variableChoice = { message: 'Pick one', candidates: [{ name: 'NO2', reasons: ['column'], prompt: 'Use NO2' }] }
  const asked = visiblePrompts({ ...reply, variableChoice }, true).question
  assert.equal(asked.kind, 'reply')
  assert.deepEqual(asked.options, [{ label: 'NO2', detail: 'column', message: 'Use NO2' }])
})

test('a reloaded reply asks the question its run still waits on', () => {
  const asked = visiblePrompts(reloaded, true, [run]).question
  assert.equal(asked.runId, RUN)
  assert.deepEqual(asked.options, ['Houston', 'Dallas'])
  // Answered or cancelled runs are no longer listed.
  assert.equal(visiblePrompts(reloaded, true, []).question, null)
  // Another reply's run stays in the runs panel.
  assert.equal(visiblePrompts({ ...reloaded, results: [] }, true, [run]).question, null)
})

test('a run that ended on a question asks for a reply; one stopped for a connector does not', () => {
  const ended = { ...run, question: null, reason: 'Where should this look?' }
  const asked = visiblePrompts(reloaded, true, [ended]).question
  assert.deepEqual([asked.kind, asked.text], ['reply', 'Where should this look?'])
  const stopped = { ...reloaded, results: [{ ...reloaded.results[0], connector: 'airnow' }] }
  assert.equal(visiblePrompts(stopped, true, [ended]).question, null)
})
