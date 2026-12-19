import assert from 'node:assert/strict'
import test from 'node:test'
import {
  fetchEditable,
  findingKey,
  fromEditorDoc,
  normalizeEditable,
  saveEdit,
  toEditorDoc,
} from '../src/utils/documentEdit.js'

const RUN = 'run_' + 'a'.repeat(32)

const BODY = {
  type: 'doc',
  content: [
    { type: 'heading', attrs: { level: 2 }, content: [{ type: 'text', text: 'Peak' }] },
    {
      type: 'paragraph', attrs: { edited: true },
      content: [
        { type: 'text', text: 'We found ' },
        { type: 'findingRef', attrs: { run_id: RUN, name: 'monitors_found' } },
        { type: 'text', text: ' and 7 more', marks: [{ type: 'unverified' }, { type: 'bold' }] },
        { type: 'text', text: ', see ' },
        { type: 'sectionRef', attrs: { key: 'later' } },
        { type: 'text', text: '.' },
      ],
    },
    { type: 'bulletList', content: [{ type: 'listItem', content: [{ type: 'paragraph', content: [{ type: 'text', text: 'One' }] }] }] },
    { type: 'figureRef', attrs: { charts: ['chart_1', 'chart_2'], caption: 'AQI colours.' } },
    { type: 'tableRef', attrs: { table: 'tbl_000000000003', caption: null } },
    { type: 'gap', attrs: { missing: 'Satellite NO2', reason: 'No granules' } },
  ],
}

const RAW = {
  section_id: 'sec_1', title: 'Evidence', guidance: 'Where ozone peaked.', version: 3, body: BODY,
  findings: [{ run_id: RUN, name: 'monitors_found', text: '12 monitors', found: true }],
  sections: { later: 'Section 2' },
  blocks: [null, null, null, 'Figure 1. Ozone', 'Table 1. Days', 'Missing: Satellite NO2. No granules.'],
}

function reply(body, { ok = true, status = 200 } = {}) {
  return { ok, status, json: async () => body }
}

test('the editor opens the stored body with each locked part labelled', () => {
  const editable = normalizeEditable(RAW)
  assert.equal(editable.version, 3)
  assert.equal(editable.guidance, 'Where ozone peaked.')
  assert.deepEqual(editable.labels.findings[findingKey(RUN, 'monitors_found')], { text: '12 monitors', found: true })
  const doc = toEditorDoc(editable.body, editable.labels)
  const [heading, paragraph, bullets, figure, table, gap] = doc.content
  assert.deepEqual(heading, { type: 'heading', attrs: { level: 2 }, content: [{ type: 'text', text: 'Peak' }] })
  assert.equal(paragraph.attrs, undefined)
  assert.deepEqual(paragraph.content[1], {
    type: 'findingRef', attrs: { run_id: RUN, name: 'monitors_found', label: '12 monitors', found: true },
  })
  assert.deepEqual(paragraph.content[4], { type: 'sectionRef', attrs: { key: 'later', label: 'Section 2' } })
  assert.equal(bullets.content[0].type, 'listItem')
  assert.equal(figure.attrs.label, 'Figure 1. Ozone')
  assert.deepEqual(figure.attrs.charts, ['chart_1', 'chart_2'])
  assert.equal(table.attrs.label, 'Table 1. Days')
  assert.equal(gap.attrs.label, 'Missing: Satellite NO2. No granules.')
})

test('an empty body opens as one empty paragraph', () => {
  assert.deepEqual(toEditorDoc({ type: 'doc', content: [] }, normalizeEditable({}).labels), {
    type: 'doc', content: [{ type: 'paragraph' }],
  })
})

test('the editor document goes back as the body without labels or edited marks', () => {
  const editable = normalizeEditable(RAW)
  const body = fromEditorDoc(toEditorDoc(editable.body, editable.labels))
  const expected = structuredClone(BODY)
  delete expected.content[1].attrs
  assert.deepEqual(body, expected)
})

test('empty paragraphs, headings and list items are left out, and unknown nodes dropped', () => {
  const body = fromEditorDoc({
    type: 'doc',
    content: [
      { type: 'paragraph' },
      { type: 'paragraph', content: [{ type: 'text', text: '   ' }] },
      { type: 'heading', attrs: { level: 1 }, content: [{ type: 'text', text: 'Too high' }] },
      { type: 'heading', attrs: { level: 3 } },
      { type: 'orderedList', content: [{ type: 'listItem', content: [{ type: 'paragraph' }] }] },
      { type: 'blockquote', content: [] },
      { type: 'paragraph', content: [{ type: 'text', text: 'Kept', marks: [{ type: 'underline' }, { type: 'italic' }] }] },
    ],
  })
  assert.deepEqual(body, {
    type: 'doc',
    content: [
      { type: 'heading', attrs: { level: 2 }, content: [{ type: 'text', text: 'Too high' }] },
      { type: 'paragraph', content: [{ type: 'text', text: 'Kept', marks: [{ type: 'italic' }] }] },
    ],
  })
})

test('opening and saving reach the section routes, and a changed section says so', async () => {
  const sent = []
  const fetcher = async (url, options) => {
    sent.push([url, options?.method || 'GET', options?.body ? JSON.parse(options.body) : null])
    if (url.endsWith('/edit')) return reply(RAW)
    if (sent.length === 2) return reply({ id: 'rev_1', version: 4, flagged: 1 })
    return reply({ detail: 'The section changed while you were editing.' }, { ok: false, status: 409 })
  }
  const base = { apiBase: '/api', documentId: 'd 1', sectionId: 's/1', fetcher }
  assert.equal((await fetchEditable(base)).version, 3)
  assert.deepEqual(await saveEdit({ ...base, baseVersion: 3, body: { type: 'doc', content: [] } }), { version: 4, flagged: 1 })
  await assert.rejects(saveEdit({ ...base, baseVersion: 3, body: { type: 'doc', content: [] } }), error => {
    assert.equal(error.status, 409)
    assert.match(error.message, /changed while you were editing/)
    return true
  })
  assert.deepEqual(sent.map(([url, method]) => [url, method]), [
    ['/api/documents/d%201/sections/s%2F1/edit', 'GET'],
    ['/api/documents/d%201/sections/s%2F1/body', 'PUT'],
    ['/api/documents/d%201/sections/s%2F1/body', 'PUT'],
  ])
  assert.deepEqual(sent[1][2], { base_version: 3, body: { type: 'doc', content: [] } })
})
