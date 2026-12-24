import assert from 'node:assert/strict'
import test from 'node:test'
import { extractVariableChoice } from '../src/utils/variableChoice.js'

function candidate(name, over = {}) {
  return {
    name,
    category: 'distinct',
    units: '1',
    valid_fraction: 0.8,
    reasons: ['geophysical quantity'],
    prompt: `plot AOD over New Jersey using ${name}`,
    ...over,
  }
}

test('extracts and normalizes a variable_choice off a done event', () => {
  const done = {
    thread_id: 'a',
    variable_choice: {
      message: 'This dataset has 2 candidate variables — pick one:',
      candidates: [candidate('DT_AOD_550_AVG'), candidate('COMBINE_AOD_550_AVG')],
    },
  }
  const vc = extractVariableChoice(done)
  assert.equal(vc.message, 'This dataset has 2 candidate variables — pick one:')
  assert.equal(vc.candidates.length, 2)
  assert.equal(vc.candidates[0].name, 'DT_AOD_550_AVG')
  assert.equal(vc.candidates[0].prompt, 'plot AOD over New Jersey using DT_AOD_550_AVG')
  assert.equal(vc.candidates[0].validFraction, 0.8)
})

test('returns null when the done event omits the field or has no candidates', () => {
  assert.equal(extractVariableChoice({ thread_id: 'a' }), null)
  assert.equal(extractVariableChoice(null), null)
  assert.equal(extractVariableChoice({ variable_choice: { message: 'x', candidates: [] } }), null)
})

test('drops candidates missing a name or prompt rather than rendering an unclickable row', () => {
  const done = {
    variable_choice: {
      message: 'm',
      candidates: [candidate('good'), { category: 'distinct' }, candidate('no_prompt', { prompt: '' })],
    },
  }
  const vc = extractVariableChoice(done)
  assert.deepEqual(vc.candidates.map(c => c.name), ['good'])
})
