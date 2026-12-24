import assert from 'node:assert/strict'
import test from 'node:test'
import {
  COMMENT_CATEGORIES,
  addComment,
  cancelReview,
  normalizeReview,
  reviewDisagreements,
  reviewSummary,
  startReview,
  answerRewrite,
  cancelRewrite,
  categoryLabel,
  decideSuggestion,
  documentContents,
  documentTextKey,
  documentFigureUrl,
  documentViewUrl,
  fetchDocumentFigure,
  fetchDocumentList,
  fetchDocumentView,
  findingSource,
  normalizeDocumentView,
  normalizeFigure,
  normalizeMethods,
  normalizePages,
  resolveComment,
  rewriteFromComment,
  rewriteRunning,
  rewriteStatusText,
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
          { type: 'table', number: 1, caption: 'Table 1.', headers: ['Value (ppm)'],
            rows: [[{ text: '0.075', emphasis: true, numeric: true }]], notice: 'Cut.', problem: null },
          { type: 'gap', missing: 'NO2.', reason: 'No data.' },
          { type: 'note', text: 'Table left out of the Word file: it has no rows.' },
          { type: 'unknown' },
        ],
      },
      { id: 'sec_2', number: 2, title: 'Later', written: false, notice: 'This section has not been written.', blocks: [] },
      { title: 'no id' },
    ],
  })
  assert.equal(shown.title, 'Report')
  assert.equal(shown.sections.length, 2)
  const [paragraph, heading, items, figure, table, gap, note] = shown.sections[0].blocks
  assert.equal(shown.sections[0].blocks.length, 7)
  assert.deepEqual(paragraph.content.map(n => n.type), ['text', 'finding', 'text', 'section_ref'])
  assert.deepEqual(paragraph.content[1], { type: 'finding', text: '12 monitors', found: true, runId: 'run_1', name: 'monitors_found' })
  assert.equal(paragraph.content[2].unverified, true)
  assert.equal(heading.level, 4)
  assert.deepEqual(items.items, [[[{ type: 'text', text: 'one', bold: false, italic: false, unverified: false }]]])
  assert.equal(figure.index, 0)
  assert.deepEqual(table.headers, ['Value (ppm)'])
  assert.deepEqual(table.rows, [[{ text: '0.075', emphasis: true, numeric: true }]])
  assert.equal(gap.reason, 'No data.')
  assert.deepEqual(note, { type: 'note', text: 'Table left out of the Word file: it has no rows.' })
  assert.equal(shown.appendix, null)
  assert.equal(shown.sections[1].notice, 'This section has not been written.')
  assert.deepEqual(shown.sections.map(s => s.version), [4, null])
})

const headingBlock = (level, text) => ({ type: 'heading', level, content: [{ type: 'text', text }] })
const METHODS = {
  references: { title: 'References', items: [{ number: 1, text: 'EPA.' }, { number: 2 }], notice: null },
  methods: { title: 'Appendix B. Methods', blocks: [headingBlock(2, 'Data sources'), { type: 'unknown' }] },
}

test('the contents and lists follow the Word file, each entry with its place on the page', () => {
  const view = normalizeDocumentView({
    id: 'doc_1',
    sections: [
      { id: 's1', number: 1, title: 'Results', blocks: [
        headingBlock(2, 'Ozone'), headingBlock(4, 'Too deep'),
        { type: 'figure', index: 0, number: 1, entry: 'Figure 1. Map.', panels: [] },
        { type: 'table', number: 1, entry: 'Table 1. Days.' },
      ] },
      { id: 's2', number: null, title: 'Only gaps', blocks: [headingBlock(2, 'Hidden')] },
    ],
    appendix: { title: 'Appendix A. Daily values', tables: [
      { type: 'table', entry: 'Table A1. Daily values for Table 1.' }, { type: 'table', entry: null },
    ] },
  })
  const texts = entries => entries.map(e => e.text)
  assert.deepEqual(texts(documentContents(view).contents), ['1 Results', 'Ozone', 'Appendix A. Daily values'])
  const { contents, figures, tables } = documentContents(view, normalizeMethods(METHODS))
  assert.deepEqual(texts(contents), [
    '1 Results', 'Ozone', 'References', 'Appendix A. Daily values', 'Appendix B. Methods', 'Data sources',
  ])
  assert.deepEqual(contents[1], { level: 2, text: 'Ozone', anchor: 'document-section-s1-block-0', page: null })
  assert.deepEqual(figures, [{ level: 1, text: 'Figure 1. Map.', anchor: 'document-section-s1-block-2', page: null }])
  assert.deepEqual(texts(tables), ['Table 1. Days.', 'Table A1. Daily values for Table 1.'])
})

test('an entry has its page only where the Word file has the same entry', () => {
  const view = normalizeDocumentView({ id: 'd', sections: [
    { id: 'a', number: 1, title: 'One' }, { id: 'b', number: 2, title: 'Two' }, { id: 'c', number: 3, title: 'Three' },
  ] })
  const pages = normalizePages({ contents: [{ text: '1 One', page: 2 }, { text: '2 Older title', page: 3 }, { text: '3 Three', page: null }] })
  assert.deepEqual(documentContents(view, null, pages).contents.map(e => e.page), [2, null, null])
  assert.deepEqual(normalizePages(null), { contents: [], figures: [], tables: [] })
})

test('methods drop what is malformed and are null without content', () => {
  const found = normalizeMethods(METHODS)
  assert.deepEqual(found.references.items, [{ number: 1, text: 'EPA.' }])
  assert.equal(found.appendix.blocks.length, 1)
  assert.deepEqual(normalizeMethods({ references: null, methods: null }), { references: null, appendix: null })
})

test('the text key changes with a section version or number and not with a review', () => {
  const view = (version, review = null) => normalizeDocumentView({ id: 'd', sections: [{ id: 's', version, number: 1 }], review })
  assert.equal(documentTextKey(view(1)), documentTextKey(view(1, { id: 'r', status: 'reviewing' })))
  assert.notEqual(documentTextKey(view(1)), documentTextKey(view(2)))
  assert.equal(documentTextKey(null), '')
})

test('the appendix keeps its title and table parts and is null without them', () => {
  const part = { type: 'table', number: null, label: 'Table A1', caption: 'Table A1. Daily values for Table 1, in ppm.',
    headers: ['Date', '34-021-0005'], rows: [[{ text: 'Jun 1, 2024' }, { text: '0.080', emphasis: true, numeric: true }]] }
  const shown = normalizeDocumentView({
    id: 'doc_1', sections: [], appendix: { title: 'Appendix A. Daily values', tables: [part, { type: 'paragraph' }] },
  })
  assert.equal(shown.appendix.title, 'Appendix A. Daily values')
  assert.equal(shown.appendix.tables.length, 1)
  assert.equal(shown.appendix.tables[0].caption, 'Table A1. Daily values for Table 1, in ppm.')
  assert.deepEqual(shown.appendix.tables[0].rows[0][1], { text: '0.080', emphasis: true, numeric: true })
  assert.equal(normalizeDocumentView({ id: 'doc_1', appendix: { title: 'Appendix A.', tables: [] } }).appendix, null)
})

test('a figure panel keeps only a png data url, else says why it has none', () => {
  const figure = normalizeFigure({ panels: [
    { label: '(a)', title: 'Day 1', image: PNG, problem: null },
    { label: '(b)', title: 'Day 2', image: 'javascript:alert(1)', problem: null },
    { label: '(c)', image: null, problem: 'Figure not available: tbl_9 was not found.' },
  ] })
  assert.deepEqual(figure.panels.map(p => p.image), [PNG, null, null])
  assert.deepEqual(figure.panels.map(p => p.problem), [null, 'Figure not drawn.', 'Figure not available: tbl_9 was not found.'])
  assert.equal(figure.key, null)
})

test('a figure keeps the key its maps share, or says why it has none', () => {
  assert.deepEqual(normalizeFigure({ panels: [], key: { image: PNG } }).key, { image: PNG, problem: null })
  assert.deepEqual(normalizeFigure({ panels: [], key: { image: 'x', problem: null } }).key, { image: null, problem: 'Key not drawn.' })
})

test('a section the Word file leaves out has no number', () => {
  const shown = normalizeDocumentView({ id: 'doc_1', sections: [
    { id: 'sec_1', number: 1, title: 'Kept' },
    { id: 'sec_2', number: null, title: 'Only gaps', notice: 'Left out of the Word file.' },
  ] })
  assert.deepEqual(shown.sections.map(s => s.number), [1, null])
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


test('a figure of a suggestion is asked for by the suggestion, not the version', () => {
  assert.equal(documentFigureUrl('/api', 'd', 's', 0, 3, 'rev 1'), '/api/documents/d/sections/s/figures/0?suggestion=rev%201')
})

test('a section keeps its comments and suggestions and drops what is malformed', () => {
  const [section] = normalizeDocumentView({
    id: 'd', sections: [{
      id: 's1',
      comments: [
        { id: 'c1', body: 'Too thin.', quote: 'peak', category: 'missing-evidence', status: 'open', created_at: 'x' },
        { id: 'c2', body: 'Done.', quote: '', category: 'rude', status: 'resolved' },
        { body: 'no id' },
      ],
      suggestions: [
        { id: 'r1', comment_id: 'c1', stale: true, flagged: 2, blocks: [{ type: 'paragraph', content: [{ type: 'text', text: 'New.' }] }, { type: 'mystery' }] },
        null,
      ],
    }],
  }).sections
  assert.deepEqual(section.comments, [
    { id: 'c1', body: 'Too thin.', quote: 'peak', category: 'missing-evidence', status: 'open', byReviewer: false, createdAt: 'x' },
    { id: 'c2', body: 'Done.', quote: null, category: null, status: 'resolved', byReviewer: false, createdAt: '' },
  ])
  assert.equal(section.suggestions.length, 1)
  const [suggestion] = section.suggestions
  assert.deepEqual([suggestion.id, suggestion.commentId, suggestion.stale, suggestion.flagged], ['r1', 'c1', true, 2])
  assert.equal(suggestion.blocks.length, 1)
  assert.equal(categoryLabel('wording'), 'Wording')
  assert.equal(categoryLabel('rude'), '')
  assert.deepEqual(normalizeDocumentView({ sections: [{ id: 's' }] }).sections[0].comments, [])
})

test('comments, rewrites and decisions post to their routes', async () => {
  const sent = []
  const fetcher = async (url, options) => {
    sent.push([url, options?.method, options?.body ? JSON.parse(options.body) : undefined])
    if (url.endsWith('/rewrite') || url.endsWith('/answer') || url.endsWith('/cancel')) return reply({ id: 'rwr_1', comment_id: 'c1', status: 'fetching', runs: 0 })
    if (url.endsWith('/accept')) return reply({ detail: 'The section has changed' }, { ok: false, status: 409 })
    return reply({ id: 'c1', status: 'open' })
  }
  const base = { apiBase: '/api', documentId: 'd', fetcher }
  assert.equal((await addComment({ ...base, sectionId: 's', body: 'Fix it', quote: 'peak', category: 'wording' })).id, 'c1')
  await addComment({ ...base, sectionId: 's', body: 'Plain' })
  await resolveComment({ ...base, commentId: 'c1' })
  assert.deepEqual(await rewriteFromComment({ ...base, commentId: 'c1' }), {
    id: 'rwr_1', commentId: 'c1', status: 'fetching', active: true, question: null, reason: null, suggestionId: null, runs: 0,
  })
  await answerRewrite({ ...base, rewriteId: 'rwr_1', answer: { run_id: 'run_1', step: 'pick', value: 'All' } })
  await cancelRewrite({ ...base, rewriteId: 'rwr_1' })
  await decideSuggestion({ ...base, suggestionId: 'r1', accept: false })
  await assert.rejects(decideSuggestion({ ...base, suggestionId: 'r1', accept: true }), /The section has changed/)
  assert.deepEqual(sent, [
    ['/api/documents/d/sections/s/comments', 'POST', { body: 'Fix it', quote: 'peak', category: 'wording' }],
    ['/api/documents/d/sections/s/comments', 'POST', { body: 'Plain' }],
    ['/api/documents/d/comments/c1/resolve', 'POST', undefined],
    ['/api/documents/d/comments/c1/rewrite', 'POST', undefined],
    ['/api/documents/d/rewrites/rwr_1/answer', 'POST', { run_id: 'run_1', step: 'pick', value: 'All' }],
    ['/api/documents/d/rewrites/rwr_1/cancel', 'POST', undefined],
    ['/api/documents/d/suggestions/r1/reject', 'POST', undefined],
    ['/api/documents/d/suggestions/r1/accept', 'POST', undefined],
  ])
})

test('a section keeps its latest rewrite; the page reloads itself only while one works without the person', () => {
  const question = { run_id: 'run_1', step: 'pick', kind: 'pick_one', question: 'Which monitors?', options: ['All', 'Urban'] }
  const view = normalizeDocumentView({
    id: 'd', sections: [
      { id: 's1', rewrite: { id: 'rwr_1', comment_id: 'c1', status: 'asking', question, runs: 1 } },
      { id: 's2', rewrite: { id: 'rwr_2', status: 'done', reason: 'Still downloading.', suggestion_id: 'rev_1', question } },
      { id: 's3', rewrite: { id: 'rwr_3', status: 'lost' } },
    ],
  })
  const [asking, done, unknown] = view.sections.map(s => s.rewrite)
  assert.deepEqual(asking.question, { runId: 'run_1', step: 'pick', kind: 'pick_one', text: 'Which monitors?', options: ['All', 'Urban'], items: [], outline: null })
  assert.equal(asking.active, true)
  assert.deepEqual([done.active, done.question, done.reason, done.suggestionId], [false, null, 'Still downloading.', 'rev_1'])
  assert.equal(unknown, null)
  assert.equal(rewriteRunning(view), false)
  view.sections[0].rewrite = { ...asking, status: 'waiting' }
  assert.equal(rewriteRunning(view), true)
  assert.match(rewriteStatusText(view.sections[0].rewrite), /^Waiting on downloads for 1 run…/)
  assert.equal(rewriteStatusText(done), '')
})

const conflictRaw = (overrides = {}) => ({
  section_id: 's1', other_section_id: 's2', quote: 'on June 7', other_quote: 'on June 6',
  reason: 'Different arrival dates.', comment_id: 'c1', rewrite_id: 'rwr_1', note: null, ...overrides,
})

test('a review keeps its status and conflicts and drops what is malformed', () => {
  const view = normalizeDocumentView({ id: 'd', sections: [], review: {
    id: 'rvw_1', status: 'reviewing', reason: '', conflicts: [conflictRaw(), { quote: 'no section' }, null],
  } })
  assert.deepEqual(view.review, {
    id: 'rvw_1', status: 'reviewing', active: true, reason: null,
    conflicts: [{
      sectionId: 's1', otherSectionId: 's2', quote: 'on June 7', otherQuote: 'on June 6', reason: 'Different arrival dates.',
      commentId: 'c1', rewriteId: 'rwr_1', note: null,
    }],
  })
  assert.equal(normalizeDocumentView({ sections: [] }).review, null)
  assert.equal(normalizeReview({ id: 'rvw_1', status: 'thinking' }), null)
  assert.equal(normalizeReview({ id: 'rvw_1', status: 'done' }).active, false)
})

test('a disagreement raised on both its sections counts once', () => {
  const review = normalizeReview({ id: 'rvw_1', status: 'done', conflicts: [
    conflictRaw({ note: 'Not sure' }),
    conflictRaw({ section_id: 's2', other_section_id: 's1', quote: 'on June 6', other_quote: 'on June 7', note: 'Not sure' }),
    conflictRaw({ quote: 'PM2.5 exceeded', other_quote: 'stayed below' }),
  ] })
  assert.equal(reviewDisagreements(review).length, 2)
  assert.equal(reviewSummary(review), "Review found 2 disagreements; the reviewer's comments are on the sections below.")
})

test('the review summary says how it went', () => {
  const summary = (status, extra = {}) => reviewSummary(normalizeReview({ id: 'rvw_1', status, ...extra }))
  assert.match(summary('reviewing'), /^Reviewing the sections/)
  assert.equal(summary('done'), 'Review finished: no statements disagree.')
  assert.equal(summary('done', { reason: '1 disagreement was already raised by an earlier review.' }), 'Review finished: no new disagreements raised.')
  assert.equal(summary('done', { conflicts: [conflictRaw()] }), "Review found 1 disagreement; the reviewer's comments are on the sections below.")
  assert.equal(summary('failed', { reason: 'The reviewer could not be reached.' }), 'The reviewer could not be reached.')
  assert.equal(summary('cancelled'), 'Review stopped. Any comments it left stay.')
  assert.equal(reviewSummary(null), '')
})

test('reviewer comments are marked and labelled, and people cannot pick the review category', () => {
  const [section] = normalizeDocumentView({ sections: [{ id: 's', comments: [
    { id: 'c1', body: 'Disagrees.', category: 'inconsistent', author_kind: 'reviewer', status: 'open' },
  ] }] }).sections
  assert.equal(section.comments[0].byReviewer, true)
  assert.equal(section.comments[0].category, 'inconsistent')
  assert.equal(categoryLabel('inconsistent'), 'Disagrees with another section')
  assert.ok(!COMMENT_CATEGORIES.some(([value]) => value === 'inconsistent'))
})

test('a review is started and stopped at its routes', async () => {
  const sent = []
  const fetcher = async (url, options) => {
    sent.push([url, options?.method])
    if (url.endsWith('/review')) return reply({ detail: 'This document already has a review under way.' }, { ok: false, status: 409 })
    return reply({ id: 'rvw_1', status: 'cancelled', conflicts: [] })
  }
  await assert.rejects(startReview({ apiBase: '/api', documentId: 'd 1', fetcher }), /already has a review under way/)
  const stopped = await cancelReview({ apiBase: '/api', documentId: 'd 1', reviewId: 'rvw_1', fetcher })
  assert.equal(stopped.status, 'cancelled')
  assert.deepEqual(sent, [['/api/documents/d%201/review', 'POST'], ['/api/documents/d%201/reviews/rvw_1/cancel', 'POST']])
})
