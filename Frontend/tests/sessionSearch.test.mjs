import test from 'node:test'
import assert from 'node:assert/strict'
import { filterSessions } from '../src/utils/sessionSearch.js'

const sessions = [
  { id: 'a', title: 'PM2.5 over Texas' },
  { id: 'b', title: 'Ozone in California' },
  'c',
]

test('blank query keeps everything', () => {
  assert.equal(filterSessions(sessions, '').length, 3)
  assert.equal(filterSessions(sessions, '   ').length, 3)
  assert.equal(filterSessions(sessions, null).length, 3)
})

test('matches case-insensitively and trimmed', () => {
  assert.deepEqual(filterSessions(sessions, '  OZONE ').map(s => s.id), ['b'])
})

test('every word must match', () => {
  assert.deepEqual(filterSessions(sessions, 'texas pm2').map(s => s.id), ['a'])
  assert.deepEqual(filterSessions(sessions, 'texas ozone'), [])
})

test('string sessions match the Session N fallback', () => {
  assert.deepEqual(filterSessions(sessions, 'session 3'), ['c'])
})

test('handles a missing list', () => {
  assert.deepEqual(filterSessions(undefined, 'x'), [])
})
