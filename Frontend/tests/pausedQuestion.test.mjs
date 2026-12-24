import assert from 'node:assert/strict'
import test from 'node:test'
import {
  extractQuestion, normalizeQuestion, optionText, pickOneChoices, filterChoices, replyQuestion,
  typedReply, typedReplyRequest, withoutQuestion,
  togglePick, pickManyRequest, isIsoDate, itemType, addItem, removeItem,
  confirmListMessage, confirmListRequest, textRequest,
} from '../src/utils/pausedQuestion.js'

const RUN = 'run_' + 'a'.repeat(32)

function question(over) {
  return { run_id: RUN, step: 'data', kind: 'pick_one', question: 'Go ahead?', options: ['confirm', 'narrow'], ...over }
}

test('a done event carries the question or none', () => {
  const q = extractQuestion({ question: question() })
  assert.deepEqual(
    { runId: q.runId, step: q.step, kind: q.kind, text: q.text, options: q.options },
    { runId: RUN, step: 'data', kind: 'pick_one', text: 'Go ahead?', options: ['confirm', 'narrow'] },
  )
  assert.equal(extractQuestion({}), null)
  assert.equal(extractQuestion(null), null)
})

test('a question the app cannot answer is not normalised', () => {
  for (const bad of [
    question({ kind: 'inputs' }), question({ run_id: '' }), question({ step: undefined }),
    question({ options: [] }), question({ options: undefined }),
    question({ kind: 'confirm_list', items: undefined, options: undefined }), 'text', [],
  ]) {
    assert.equal(normalizeQuestion(bad), null, JSON.stringify(bad))
  }
  assert.notEqual(normalizeQuestion(question({ kind: 'text', options: undefined })), null)
  assert.notEqual(normalizeQuestion(question({ kind: 'confirm_list', items: [], options: undefined })), null)
})

test('an option reads by its label, name or value', () => {
  assert.equal(optionText('confirm'), 'confirm')
  assert.equal(optionText({ label: 'L', name: 'N' }), 'L')
  assert.equal(optionText({ value: 'V' }), 'V')
  assert.equal(optionText({ id: 1 }), '{"id":1}')
})

test('pick_one answers with the option itself and its text as the message', () => {
  const q = normalizeQuestion(question({ options: ['TEMPO', { label: 'OMI', id: 2 }, 'TEMPO'] }))
  const choices = pickOneChoices(q)
  assert.deepEqual(choices.map(c => c.label), ['TEMPO', 'OMI'])
  assert.deepEqual(choices[0].request, { message: 'TEMPO', answer: { run_id: RUN, step: 'data', value: 'TEMPO' } })
  assert.deepEqual(choices[1].request.answer.value, { label: 'OMI', id: 2 })
  assert.deepEqual(filterChoices(choices, ' omi ').map(c => c.label), ['OMI'])
  assert.equal(filterChoices(choices, '').length, 2)
})

test('a size check says what each choice does and still answers with the option', () => {
  const [go, stop] = pickOneChoices(normalizeQuestion(question()))
  assert.equal(go.label, 'Go ahead')
  assert.deepEqual(go.request, { message: 'Go ahead', answer: { run_id: RUN, step: 'data', value: 'confirm' } })
  assert.equal(stop.request.answer.value, 'narrow')
  assert.ok(go.detail && stop.detail)
  // The same word among other options is only a word.
  assert.equal(pickOneChoices(normalizeQuestion(question({ options: ['confirm', 'later'] })))[0].label, 'confirm')
})

const OUTLINE = {
  title: 'Ozone in July',
  sections: [{ title: 'Summary', run_ids: [RUN], guidance: 'Main points' }, { title: 'Wind', run_ids: [] }],
}

test('a report outline is kept, and changes to it go into the run', () => {
  const q = normalizeQuestion(question({ step: 'document.outline', options: ['Write it'], outline: OUTLINE }))
  assert.deepEqual(q.outline.sections, [
    { title: 'Summary', guidance: 'Main points', results: 1 }, { title: 'Wind', guidance: '', results: 0 },
  ])
  assert.equal(pickOneChoices(q)[0].label, 'Write the report')
  assert.equal(pickOneChoices(q)[0].request.answer.value, 'Write it')
  const reply = typedReply(q, false)
  assert.deepEqual(typedReplyRequest(q, reply, ' Drop wind '), {
    message: 'Drop wind', answer: { run_id: RUN, step: 'document.outline', value: 'Drop wind' },
  })
  assert.equal(normalizeQuestion(question({ outline: { sections: [] } })).outline, null)
})

test('a typed reply to any other question is an ordinary message, where one can be sent', () => {
  const q = normalizeQuestion(question())
  assert.deepEqual(typedReplyRequest(q, typedReply(q, true), 'Only Houston'), { message: 'Only Houston' })
  assert.equal(typedReplyRequest(q, typedReply(q, true), '  '), null)
  assert.equal(typedReply(q, false), null)
  assert.equal(typedReply(normalizeQuestion(question({ kind: 'text' })), true), null)
  assert.notEqual(typedReply(replyQuestion('Where?'), true), null)
})

test('the question an answer ends with is left out beside its card', () => {
  const q = normalizeQuestion(question({ question: 'Go  ahead?' }))
  const asked = 'Question: Go ahead?\nOptions: confirm | narrow'
  assert.equal(withoutQuestion(`It is large.\n\n${asked}`, q), 'It is large.')
  assert.equal(withoutQuestion(asked, q), '')
  assert.equal(withoutQuestion(`Here.\n\nOutline: Ozone\n1. Summary (1 result)\n${asked}`, q), 'Here.')
  for (const kept of [
    'It is large.', `It is large.\n\n${asked}\nQuestion: Which days?`, 'Lead.\n\nQuestion: Another?',
    `Lead.\n\nMore prose.\n${asked}`,
  ]) {
    assert.equal(withoutQuestion(kept, q), kept)
  }
  assert.equal(withoutQuestion(asked, null), asked)
})

test('pick_many toggles picks in option order and answers with the picked options', () => {
  const q = normalizeQuestion(question({ kind: 'pick_many', options: ['no2', 'o3', 'pm25'] }))
  let picked = []
  picked = togglePick(picked, 2)
  picked = togglePick(picked, 0)
  assert.deepEqual(picked, [0, 2])
  assert.deepEqual(pickManyRequest(q, picked), {
    message: 'no2, pm25', answer: { run_id: RUN, step: 'data', value: ['no2', 'pm25'] },
  })
  assert.deepEqual(togglePick(picked, 0), [2])
  assert.equal(pickManyRequest(q, []), null)
  assert.equal(pickManyRequest(q, [7]), null)
})

test('ISO dates are checked as calendar dates', () => {
  assert.equal(isIsoDate('2024-02-29'), true)
  assert.equal(isIsoDate('2023-02-29'), false)
  assert.equal(isIsoDate('2024-6-1'), false)
  assert.equal(isIsoDate('2024-13-01'), false)
  assert.equal(isIsoDate(20240601), false)
})

test('the offered items give the type an added item must have', () => {
  assert.equal(itemType(['2024-06-01', '2024-06-02']), 'date')
  assert.equal(itemType([1, 2.5]), 'number')
  assert.equal(itemType(['a', '2024-06-01']), 'text')
  assert.equal(itemType([true]), 'fixed')
  assert.equal(itemType([{ a: 1 }]), 'fixed')
  assert.equal(itemType([]), 'text')
})

test('a date is added in order, and a bad or repeated one is refused', () => {
  const items = ['2024-06-01', '2024-06-03']
  assert.deepEqual(addItem(items, 'date', '2024-06-02'), { items: ['2024-06-01', '2024-06-02', '2024-06-03'] })
  assert.deepEqual(addItem(items, 'date', ' 2024-06-05 '), { items: [...items, '2024-06-05'] })
  assert.ok(addItem(items, 'date', '2024-06-03').error)
  assert.ok(addItem(items, 'date', '2024-02-30').error)
  assert.ok(addItem(items, 'date', '').error)
  assert.deepEqual(items, ['2024-06-01', '2024-06-03'])
})

test('numbers and texts are added once; fixed items only come out', () => {
  assert.deepEqual(addItem([1, 2], 'number', '3.5'), { items: [1, 2, 3.5] })
  assert.ok(addItem([1, 2], 'number', 'x').error)
  assert.ok(addItem([1, 2], 'number', '2').error)
  assert.deepEqual(addItem(['a'], 'text', 'b'), { items: ['a', 'b'] })
  assert.ok(addItem(['a'], 'text', ' A ').error)
  assert.ok(addItem([true], 'fixed', 'x').error)
})

test('removing an item leaves the others in order', () => {
  assert.deepEqual(removeItem(['a', 'b', 'c'], 1), ['a', 'c'])
})

test('confirm_list sends the list and says how many days were confirmed', () => {
  const q = normalizeQuestion(question({
    kind: 'confirm_list', options: undefined, items: ['2024-06-01', '2024-06-02', '2024-06-03'],
  }))
  const items = ['2024-06-01', '2024-06-03']
  assert.deepEqual(confirmListRequest(q, items), {
    message: 'Confirmed 2 days: 2024-06-01, 2024-06-03',
    answer: { run_id: RUN, step: 'data', value: items },
  })
  assert.equal(confirmListMessage(['2024-06-01'], 'date'), 'Confirmed 1 day: 2024-06-01')
  assert.equal(confirmListMessage([1, 2], 'number'), 'Confirmed 2 values: 1, 2')
  assert.equal(confirmListRequest(q, []), null)
})

test('a long list is clipped in the message but sent whole', () => {
  const days = Array.from({ length: 366 }, (_, i) => new Date(Date.UTC(2024, 0, 1 + i)).toISOString().slice(0, 10))
  const q = normalizeQuestion(question({ kind: 'confirm_list', options: undefined, items: days }))
  const request = confirmListRequest(q, days)
  assert.ok(request.message.length <= 2000)
  assert.equal(request.answer.value.length, 366)
})

test('text answers are trimmed, and empty or too long ones are not sent', () => {
  const q = normalizeQuestion(question({ kind: 'text', options: undefined }))
  assert.deepEqual(textRequest(q, '  New Jersey  '), {
    message: 'New Jersey', answer: { run_id: RUN, step: 'data', value: 'New Jersey' },
  })
  assert.equal(textRequest(q, '   '), null)
  assert.equal(textRequest(q, 'x'.repeat(1001)), null)
  assert.equal(textRequest(q, undefined), null)
})
