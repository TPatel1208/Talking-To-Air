import assert from 'node:assert/strict'
import test from 'node:test'
import { visiblePrompts } from '../src/utils/answeredPrompts.js'

const reply = {
  role: 'assistant',
  variableChoice: { candidates: [] },
  suggestedFollowups: ['Compare with June'],
}

test('the newest reply offers its variable choice and follow-ups', () => {
  assert.deepEqual(visiblePrompts(reply, true), { question: false, variableChoice: true, followups: true })
})

test('a later message hides every prompt of an earlier reply', () => {
  assert.deepEqual(visiblePrompts({ ...reply, question: { kind: 'confirm' } }, false),
    { question: false, variableChoice: false, followups: false })
})

test('a waiting question replaces the variable choice', () => {
  assert.deepEqual(visiblePrompts({ ...reply, question: { kind: 'confirm' } }, true),
    { question: true, variableChoice: false, followups: true })
})

test('user and loading messages offer nothing', () => {
  const none = { question: false, variableChoice: false, followups: false }
  assert.deepEqual(visiblePrompts({ ...reply, role: 'user' }, true), none)
  assert.deepEqual(visiblePrompts({ ...reply, isLoading: true }, true), none)
  assert.deepEqual(visiblePrompts({ role: 'assistant', suggestedFollowups: [] }, true), none)
})
