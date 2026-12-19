import assert from 'node:assert/strict'
import test from 'node:test'
import {
  documentFigureUrl,
  documentViewUrl,
  fetchDocumentFigure,
  fetchDocumentList,
  fetchDocumentView,
  findingSource,
  normalizeDocumentView,
  normalizeFigure,
  updatedLabel,
} from '../src/utils/documentView.js'

const PNG = 'data:image/png;base64,iVBORw0KGgo='

function reply(body, { ok = true, status = 200 } = {}) {
  return { ok, status, json: async () => body }
}

test('the urls name the document, section and figure', () => {
  assert.equal(documentViewUrl('/api', 'doc 1'), '/api/documents/doc%201/view')
  assert.equal(documentFigureUrl('/api', 'd', 'sec_1', 2), '/api/documents/d/sections/sec_1/figures/2')
  assert.equal(documentFigureUrl('/api', 'd', 'sec_1', 2, 3), '/api/documents/d/sections/sec_1/figures/2?version=3')
})

test('a view keeps its sections and blocks and drops what is malformed', () => {
  const shown = normalizeDocumentView({
    id: 'doc_1', title: '  ', updated_at: '2026-12-18T10:00:00Z',
    sections: [
      {
        id: 'sec_1', number: 1, title: 'Overview', written: true, notice: null, version: 4,
        blocks: [
          { type: 'paragraph', content: [
            { type: 'text', text: 'Found ', bold: true },
            { type: 'finding', text: '12 monitors', found: true, run_id: 'run_1', name: 'monitors_found' },
            { type: 'text', text: '7', unverified: true },
            { type: 'section_ref', text: 'Section 2', found: true },
            { type: 'mystery' },
          ] },
          { type: 'heading', level: 9, content: [{ type: 'text', text: 'Deep' }] },
          { type: 'list', ordered: true, items: [[[{ type: 'text', text: 'one' }]]] },
          { type: 'figure', number: 1, index: 0, caption: 'Figure 1. Map.', panels: [{ label: null, title: 'Map', problem: null }] },
          { type: 'table', number: 1, caption: 'Table 1.', headers: ['Date'], units: null,
            rows: [[{ text: '2026-07-15', emphasis: true }]], notice: 'Cut.', problem: null },
          { type: 'gap', missing: 'NO2.', reason: 'No data.' },
          { type: 'unknown' },
        ],
      },
      { id: 'sec_2', number: 2, title: 'Later', written: false, notice: 'This section has not been written.', blocks: [] },
      { title: 'no id' },
    ],
  })
  assert.equal(shown.title, 'Report')
  assert.equal(shown.sections.length, 2)
  const [paragraph, heading, items, figure, table, gap] = shown.sections[0].blocks
  assert.equal(shown.sections[0].blocks.length, 6)
  assert.deepEqual(paragraph.content.map(n => n.type), ['text', 'finding', 'text', 'section_ref'])
  assert.deepEqual(paragraph.content[1], { type: 'finding', text: '12 monitors', found: true, runId: 'run_1', name: 'monitors_found' })
  assert.equal(paragraph.content[2].unverified, true)
  assert.equal(heading.level, 4)
  assert.deepEqual(items.items, [[[{ type: 'text', text: 'one', bold: false, italic: false, unverified: false }]]])
  assert.equal(figure.index, 0)
  assert.deepEqual(table.rows, [[{ text: '2026-07-15', emphasis: true, numeric: false }]])
  assert.equal(gap.reason, 'No data.')
  assert.equal(shown.sections[1].notice, 'This section has not been written.')
  assert.deepEqual(shown.sections.map(s => s.version), [4, null])
})

test('a figure panel keeps only a png data url, else says why it has none', () => {
  const figure = normalizeFigure({ panels: [
    { label: '(a)', title: 'Day 1', image: PNG, problem: null },
    { label: '(b)', title: 'Day 2', image: 'javascript:alert(1)', problem: null },
    { label: '(c)', image: null, problem: 'Figure not available: tbl_9 was not found.' },
  ] })
  assert.deepEqual(figure.panels.map(p => p.image), [PNG, null, null])
  assert.deepEqual(figure.panels.map(p => p.problem), [null, 'Figure not drawn.', 'Figure not available: tbl_9 was not found.'])
})

test('fetches go through the given fetcher and surface the server detail on failure', async () => {
  const urls = []
  const fetcher = async url => {
    urls.push(url)
    if (url.endsWith('/figures/0')) return reply({ panels: [{ image: PNG }] })
    if (url.endsWith('/documents')) return reply([{ id: 'd1', title: 'A', updated_at: 'x' }, { title: 'no id' }])
    return reply({ detail: 'Document not found' }, { ok: false, status: 404 })
  }
  const figure = await fetchDocumentFigure({ apiBase: '/api', documentId: 'd1', sectionId: 's1', index: 0, fetcher })
  assert.equal(figure.panels[0].image, PNG)
  assert.deepEqual(await fetchDocumentList({ apiBase: '/api', fetcher }), [{ id: 'd1', title: 'A', updatedAt: 'x' }])
  await assert.rejects(fetchDocumentView({ apiBase: '/api', documentId: 'gone', fetcher }), /Document not found/)
  assert.deepEqual(urls, ['/api/documents/d1/sections/s1/figures/0', '/api/documents', '/api/documents/gone/view'])
})

test('a failure without a detail names what failed and its status', async () => {
  const fetcher = async () => ({ ok: false, status: 500, json: async () => { throw new Error('not json') } })
  await assert.rejects(fetchDocumentView({ apiBase: '/api', documentId: 'd', fetcher }), /Loading the document failed with status 500/)
})

test('hovering a finding names its source, or says it is missing', () => {
  assert.equal(findingSource({ found: true, name: 'reading_max', runId: 'run_1' }), 'Finding "reading_max" from run run_1')
  assert.match(findingSource({ found: false, name: 'x', runId: 'run_1' }), /not in the run/)
})

test('the updated label is empty for a bad date', () => {
  assert.equal(updatedLabel('', 'en-GB'), '')
  assert.equal(updatedLabel('not a date', 'en-GB'), '')
  assert.match(updatedLabel('2026-12-18T14:05:00Z', 'en-GB'), /^Updated 18 Dec 2026/)
})
