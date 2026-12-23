// The document view's data: the document as sections of blocks, each figure
// fetched on its own as it nears the screen, and the user's list of documents.
// Everything from the server is checked here, so the components only render.

import { normalizeQuestion } from './pausedQuestion.js'

export function documentViewUrl(apiBase, documentId) {
  return `${apiBase}/documents/${encodeURIComponent(documentId)}/view`
}

export function documentMethodsUrl(apiBase, documentId) {
  return `${apiBase}/documents/${encodeURIComponent(documentId)}/methods`
}

// `version` is the section's version the page shows, so a figure is never drawn from a later text.
// `suggestion` asks for a figure of that pending suggestion instead of the section's text.
export function documentFigureUrl(apiBase, documentId, sectionId, index, version = null, suggestion = null) {
  const url = `${apiBase}/documents/${encodeURIComponent(documentId)}/sections/${encodeURIComponent(sectionId)}/figures/${index}`
  if (suggestion) return `${url}?suggestion=${encodeURIComponent(suggestion)}`
  return Number.isInteger(version) ? `${url}?version=${version}` : url
}

export function documentListUrl(apiBase) {
  return `${apiBase}/documents`
}

async function fetchJson(fetcher, url, what, options = undefined) {
  const response = await (options ? fetcher(url, options) : fetcher(url))
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(body?.detail || `${what} failed with status ${response.status}`)
  }
  return response.json()
}

const text = value => (typeof value === 'string' ? value : '')
const list = value => (Array.isArray(value) ? value : [])

function normalizeInline(node) {
  if (!node || typeof node !== 'object') return null
  if (node.type === 'finding') {
    return { type: 'finding', text: text(node.text), found: node.found === true, runId: text(node.run_id), name: text(node.name) }
  }
  if (node.type === 'section_ref') {
    return { type: 'section_ref', text: text(node.text), found: node.found === true }
  }
  if (node.type === 'text') {
    return { type: 'text', text: text(node.text), bold: node.bold === true, italic: node.italic === true, unverified: node.unverified === true }
  }
  return null
}

const inlines = nodes => list(nodes).map(normalizeInline).filter(Boolean)

function normalizePanel(panel) {
  return {
    label: typeof panel?.label === 'string' ? panel.label : null,
    title: typeof panel?.title === 'string' ? panel.title : null,
    problem: typeof panel?.problem === 'string' ? panel.problem : null,
  }
}

function normalizeBlock(block) {
  switch (block?.type) {
    case 'heading':
      return { type: 'heading', level: Math.min(Math.max(Number(block.level) || 2, 1), 4), content: inlines(block.content) }
    case 'paragraph':
      return { type: 'paragraph', content: inlines(block.content) }
    case 'list':
      return { type: 'list', ordered: block.ordered === true, items: list(block.items).map(item => list(item).map(inlines)) }
    case 'figure':
      return {
        type: 'figure', number: Number(block.number) || 0, index: Number.isInteger(block.index) ? block.index : -1,
        caption: text(block.caption), entry: text(block.entry), panels: list(block.panels).map(normalizePanel),
      }
    case 'table':
      return {
        type: 'table', number: Number(block.number) || 0, caption: text(block.caption), entry: text(block.entry),
        problem: typeof block.problem === 'string' ? block.problem : null,
        notice: typeof block.notice === 'string' ? block.notice : null,
        headers: list(block.headers).map(String),
        rows: list(block.rows).map(row => list(row).map(cell => ({
          text: text(cell?.text), emphasis: cell?.emphasis === true, numeric: cell?.numeric === true,
        }))),
      }
    case 'gap':
      return { type: 'gap', missing: text(block.missing), reason: text(block.reason) }
    case 'notice':
      return { type: 'notice', text: text(block.text) }
    // A line for the reader of the page only, such as a table the Word file leaves out.
    case 'note':
      return { type: 'note', text: text(block.text) }
    default:
      return null
  }
}

// The categories a comment may carry, as the server names them, with their labels.
export const COMMENT_CATEGORIES = [
  ['wrong-number', 'Wrong number'],
  ['wrong-method', 'Wrong method'],
  ['missing-evidence', 'Missing evidence'],
  ['wording', 'Wording'],
  ['other', 'Other'],
]
// Only a review raises this one, so it is not offered when a person comments.
const REVIEW_CATEGORY = ['inconsistent', 'Disagrees with another section']
const CATEGORY_LABELS = Object.fromEntries([...COMMENT_CATEGORIES, REVIEW_CATEGORY])

export function categoryLabel(category) {
  return CATEGORY_LABELS[category] || ''
}

function normalizeComment(comment) {
  return {
    id: comment.id,
    body: text(comment.body),
    quote: typeof comment.quote === 'string' && comment.quote ? comment.quote : null,
    category: CATEGORY_LABELS[comment.category] ? comment.category : null,
    status: comment.status === 'resolved' ? 'resolved' : 'open',
    byReviewer: comment.author_kind === 'reviewer',
    createdAt: text(comment.created_at),
  }
}

const CHANGE_KINDS = ['add', 'remove', 'move', 'rename']

function normalizeSection(section) {
  return {
    id: section.id,
    key: text(section.key),
    // Null for a section the Word file leaves out, or one not in the document yet.
    number: Number.isInteger(section.number) && section.number > 0 ? section.number : null,
    title: text(section.title),
    version: Number.isInteger(section.version) ? section.version : null,
    written: section.written === true,
    notice: typeof section.notice === 'string' ? section.notice : null,
    blocks: list(section.blocks).map(normalizeBlock).filter(Boolean),
    comments: list(section.comments).filter(withId).map(normalizeComment),
    suggestions: list(section.suggestions).filter(withId).map(normalizeSuggestion),
    rewrite: normalizeRewrite(section.rewrite),
  }
}

// A pending structural change; an add carries the hidden section it would put in the document.
function normalizeChange(change) {
  const optional = value => (typeof value === 'string' ? value : null)
  return {
    id: change.id,
    kind: change.kind,
    sectionKey: text(change.section_key),
    sectionTitle: text(change.section_title),
    afterKey: optional(change.after_key),
    afterTitle: optional(change.after_title),
    title: optional(change.title),
    request: text(change.request),
    createdAt: text(change.created_at),
    section: change.kind === 'add' && change.section && typeof change.section.id === 'string' ? normalizeSection(change.section) : null,
  }
}

function normalizeSuggestion(suggestion) {
  return {
    id: suggestion.id,
    commentId: typeof suggestion.comment_id === 'string' ? suggestion.comment_id : null,
    stale: suggestion.stale === true,
    flagged: Number(suggestion.flagged) || 0,
    createdAt: text(suggestion.created_at),
    blocks: list(suggestion.blocks).map(normalizeBlock).filter(Boolean),
  }
}

const withId = item => item && typeof item.id === 'string' && item.id

const REWRITE_STATUSES = ['fetching', 'waiting', 'asking', 'writing', 'done', 'failed', 'cancelled']
const ACTIVE_REWRITE = ['fetching', 'waiting', 'asking', 'writing']

// A section's latest rewrite, or null. `question` is set only while it asks one the page can answer.
export function normalizeRewrite(raw) {
  if (!withId(raw) || !REWRITE_STATUSES.includes(raw.status)) return null
  return {
    id: raw.id,
    commentId: typeof raw.comment_id === 'string' ? raw.comment_id : null,
    status: raw.status,
    active: ACTIVE_REWRITE.includes(raw.status),
    question: raw.status === 'asking' ? normalizeQuestion(raw.question) : null,
    reason: typeof raw.reason === 'string' && raw.reason ? raw.reason : null,
    suggestionId: typeof raw.suggestion_id === 'string' ? raw.suggestion_id : null,
    runs: Number(raw.runs) || 0,
  }
}

// How often the page reloads while a rewrite works without the person.
export const REWRITE_POLL_MS = 15000

// Whether the page should reload on its own: a rewrite is under way and not waiting on the person.
export function rewriteRunning(view) {
  return list(view?.sections).some(s => s.rewrite?.active && s.rewrite.status !== 'asking')
}

// The line a rewrite under way shows, or '' once it has ended.
export function rewriteStatusText(rewrite) {
  if (!rewrite) return ''
  const runs = rewrite.runs === 1 ? '1 run' : `${rewrite.runs} runs`
  switch (rewrite.status) {
    case 'fetching': return 'Getting the data this comment needs…'
    case 'waiting': return `Waiting on downloads for ${runs}… this can take several minutes; you can leave this page.`
    case 'asking': return 'A run started for this comment needs an answer before the rewrite can go on.'
    case 'writing': return 'Writing the suggested rewrite…'
    default: return ''
  }
}

const REVIEW_STATUSES = ['reviewing', 'done', 'failed', 'cancelled']
const orNull = value => (typeof value === 'string' && value ? value : null)

// The document's latest consistency review, or null.
export function normalizeReview(raw) {
  if (!withId(raw) || !REVIEW_STATUSES.includes(raw.status)) return null
  return {
    id: raw.id,
    status: raw.status,
    active: raw.status === 'reviewing',
    reason: orNull(raw.reason),
    conflicts: list(raw.conflicts).filter(c => c && typeof c.section_id === 'string').map(c => ({
      sectionId: c.section_id,
      otherSectionId: text(c.other_section_id),
      quote: text(c.quote),
      otherQuote: text(c.other_quote),
      reason: text(c.reason),
      commentId: orNull(c.comment_id),
      rewriteId: orNull(c.rewrite_id),
      note: orNull(c.note),
    })),
  }
}

// How often the page reloads while a review is under way; it is one model call, so it ends within a minute or two.
export const REVIEW_POLL_MS = 5000

// The review's disagreements, each once: one the reviewer could not settle is raised on both of its sections.
export function reviewDisagreements(review) {
  const seen = new Set()
  return list(review?.conflicts).filter(c => {
    const sides = [[c.sectionId, c.quote], [c.otherSectionId, c.otherQuote]].map(side => JSON.stringify(side)).sort()
    const key = sides.join('|')
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

// The line the review banner leads with.
export function reviewSummary(review) {
  if (!review) return ''
  if (review.status === 'reviewing') return 'Reviewing the sections for statements that disagree… this takes a minute or two; you can leave this page.'
  if (review.status === 'cancelled') return 'Review stopped. Any comments it left stay.'
  if (review.status === 'failed') return review.reason || 'The review failed.'
  const count = reviewDisagreements(review).length
  // With nothing raised, a reason says what the reviewer pointed to that was left out.
  if (count === 0) return review.reason ? 'Review finished: no new disagreements raised.' : 'Review finished: no statements disagree.'
  return `Review found ${count === 1 ? '1 disagreement' : `${count} disagreements`}; the reviewer's comments are on the sections below.`
}

// The daily values of wide tables, shown after the sections as the Word file prints them; null when none.
function normalizeAppendix(appendix) {
  const tables = list(appendix?.tables).map(normalizeBlock).filter(block => block?.type === 'table')
  return tables.length ? { title: text(appendix.title), tables } : null
}

// The /view response as the viewer renders it; anything malformed is dropped.
export function normalizeDocumentView(raw) {
  return {
    id: text(raw?.id),
    title: text(raw?.title).trim() || 'Report',
    updatedAt: text(raw?.updated_at),
    sections: list(raw?.sections).filter(s => s && typeof s.id === 'string').map(normalizeSection),
    changes: list(raw?.changes)
      .filter(c => c && withId(c) && CHANGE_KINDS.includes(c.kind))
      .map(normalizeChange)
      .filter(c => c.kind !== 'add' || c.section),
    appendix: normalizeAppendix(raw?.appendix),
    review: normalizeReview(raw?.review),
  }
}

// The /methods response: the references and the methods appendix the Word file ends with, each null when it has none.
export function normalizeMethods(raw) {
  const items = list(raw?.references?.items)
    .filter(r => r && typeof r.text === 'string')
    .map(r => ({ number: Number(r.number) || 0, text: r.text }))
  const blocks = list(raw?.methods?.blocks).map(normalizeBlock).filter(Boolean)
  return {
    references: items.length ? { title: text(raw.references.title), items, notice: orNull(raw.references.notice) } : null,
    appendix: blocks.length ? { title: text(raw.methods.title), blocks } : null,
  }
}

export async function fetchDocumentMethods({ apiBase, documentId, fetcher }) {
  return normalizeMethods(await fetchJson(fetcher, documentMethodsUrl(apiBase, documentId), 'Loading the references and methods'))
}

export function documentContentsUrl(apiBase, documentId) {
  return `${apiBase}/documents/${encodeURIComponent(documentId)}/contents`
}

const pageEntries = entries => list(entries).map(e => ({
  text: text(e?.text), page: Number.isInteger(e?.page) && e.page > 0 ? e.page : null,
}))

// The Word file's contents and lists with the page each entry is on there, null for one with no known page.
export function normalizePages(raw) {
  return { contents: pageEntries(raw?.contents), figures: pageEntries(raw?.figures), tables: pageEntries(raw?.tables) }
}

export async function fetchDocumentPages({ apiBase, documentId, fetcher }) {
  return normalizePages(await fetchJson(fetcher, documentContentsUrl(apiBase, documentId), 'Loading the page numbers'))
}

// Which text the page shows: the references, methods and page numbers are read again when it changes.
export function documentTextKey(view) {
  return view ? JSON.stringify([view.id, view.title, ...view.sections.map(s => [s.id, s.version, s.number, s.title])]) : ''
}

// The element ids the contents lead to.
export const sectionAnchor = sectionId => `document-section-${sectionId}`
export const blockAnchor = (part, index) => `${part}-block-${index}`
export const REFERENCES_ANCHOR = 'document-references'
export const APPENDIX_ANCHOR = 'document-appendix'
export const METHODS_ANCHOR = 'document-methods'

// The heading levels the Word file's contents hold.
const CONTENTS_LEVELS = 3

// The Word file's contents and lists of figures and tables, each entry with the element it leads to. Sections the
// Word file leaves out are not listed. `methods` and `pages` are null until they have loaded; an entry has its page
// only where the Word file has the same entry in the same place.
export function documentContents(view, methods = null, pages = null) {
  const contents = []
  const figures = []
  const tables = []
  const blocks = (part, items) => items.forEach((block, index) => {
    const anchor = blockAnchor(part, index)
    if (block.type === 'heading' && block.level <= CONTENTS_LEVELS) {
      contents.push({ level: block.level, text: block.content.map(node => node.text).join(''), anchor })
    }
    if (block.type === 'figure' && block.entry) figures.push({ level: 1, text: block.entry, anchor })
    if (block.type === 'table' && block.entry) tables.push({ level: 1, text: block.entry, anchor })
  })
  for (const section of view.sections) {
    if (!section.number) continue
    const anchor = sectionAnchor(section.id)
    contents.push({ level: 1, text: `${section.number} ${section.title}`, anchor })
    blocks(anchor, section.blocks)
  }
  if (methods?.references) contents.push({ level: 1, text: methods.references.title, anchor: REFERENCES_ANCHOR })
  if (view.appendix) {
    contents.push({ level: 1, text: view.appendix.title, anchor: APPENDIX_ANCHOR })
    blocks(APPENDIX_ANCHOR, view.appendix.tables)
  }
  if (methods?.appendix) {
    contents.push({ level: 1, text: methods.appendix.title, anchor: METHODS_ANCHOR })
    blocks(METHODS_ANCHOR, methods.appendix.blocks)
  }
  const paged = (entries, known) => entries.map((entry, i) => ({
    ...entry, page: known?.[i]?.text === entry.text ? known[i].page : null,
  }))
  return {
    contents: paged(contents, pages?.contents), figures: paged(figures, pages?.figures), tables: paged(tables, pages?.tables),
  }
}

function pngUrl(value) {
  return typeof value === 'string' && value.startsWith('data:image/png;base64,') ? value : null
}

// One figure's panels, each with its picture as a data URL or the reason it has none, and the key its maps
// share, null when each panel keeps its own legend.
export function normalizeFigure(raw) {
  const key = raw?.key && typeof raw.key === 'object' ? raw.key : null
  const keyImage = pngUrl(key?.image)
  return {
    panels: list(raw?.panels).map(panel => {
      const image = pngUrl(panel?.image)
      return {
        ...normalizePanel(panel),
        image,
        problem: image ? null : (typeof panel?.problem === 'string' ? panel.problem : 'Figure not drawn.'),
      }
    }),
    key: key ? { image: keyImage, problem: keyImage ? null : (typeof key.problem === 'string' ? key.problem : 'Key not drawn.') } : null,
  }
}

export async function fetchDocumentView({ apiBase, documentId, fetcher }) {
  return normalizeDocumentView(await fetchJson(fetcher, documentViewUrl(apiBase, documentId), 'Loading the document'))
}

export async function fetchDocumentFigure({ apiBase, documentId, sectionId, index, version = null, suggestion = null, fetcher }) {
  const url = documentFigureUrl(apiBase, documentId, sectionId, index, version, suggestion)
  return normalizeFigure(await fetchJson(fetcher, url, 'Drawing the figure'))
}

function post(body) {
  return body === undefined
    ? { method: 'POST' }
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

const documentPath = (apiBase, documentId) => `${apiBase}/documents/${encodeURIComponent(documentId)}`

// A comment on a section; `quote` is the text it is about, `category` one of COMMENT_CATEGORIES or null.
export async function addComment({ apiBase, documentId, sectionId, body, quote = null, category = null, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/sections/${encodeURIComponent(sectionId)}/comments`
  const sent = { body }
  if (quote) sent.quote = quote
  if (category) sent.category = category
  return fetchJson(fetcher, url, 'Saving the comment', post(sent))
}

export async function resolveComment({ apiBase, documentId, commentId, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/comments/${encodeURIComponent(commentId)}/resolve`
  return fetchJson(fetcher, url, 'Resolving the comment', post())
}

// Starts rewriting the comment's section in the background; the rewrite as normalizeRewrite gives it.
// A rewrite that is not taken throws its reason.
export async function rewriteFromComment({ apiBase, documentId, commentId, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/comments/${encodeURIComponent(commentId)}/rewrite`
  return normalizeRewrite(await fetchJson(fetcher, url, 'Starting the rewrite', post()))
}

// Answers the question a rewrite stopped on; `answer` is {run_id, step, value}, as the question picker makes it.
export async function answerRewrite({ apiBase, documentId, rewriteId, answer, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/rewrites/${encodeURIComponent(rewriteId)}/answer`
  const sent = { run_id: answer.run_id, step: answer.step, value: answer.value }
  return normalizeRewrite(await fetchJson(fetcher, url, 'Sending the answer', post(sent)))
}

export async function cancelRewrite({ apiBase, documentId, rewriteId, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/rewrites/${encodeURIComponent(rewriteId)}/cancel`
  return normalizeRewrite(await fetchJson(fetcher, url, 'Stopping the rewrite', post()))
}

export async function decideSuggestion({ apiBase, documentId, suggestionId, accept, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/suggestions/${encodeURIComponent(suggestionId)}/${accept ? 'accept' : 'reject'}`
  return fetchJson(fetcher, url, accept ? 'Accepting the suggestion' : 'Rejecting the suggestion', post())
}

// Accepts or rejects a pending structural change; a 409 throws with the server's reason.
export async function decideChange({ apiBase, documentId, changeId, accept, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/changes/${encodeURIComponent(changeId)}/${accept ? 'accept' : 'reject'}`
  return fetchJson(fetcher, url, accept ? 'Accepting the change' : 'Rejecting the change', post())
}

// Starts a consistency review in the background; the review as normalizeReview gives it.
export async function startReview({ apiBase, documentId, fetcher }) {
  return normalizeReview(await fetchJson(fetcher, `${documentPath(apiBase, documentId)}/review`, 'Starting the review', post()))
}

export async function cancelReview({ apiBase, documentId, reviewId, fetcher }) {
  const url = `${documentPath(apiBase, documentId)}/reviews/${encodeURIComponent(reviewId)}/cancel`
  return normalizeReview(await fetchJson(fetcher, url, 'Stopping the review', post()))
}

// The user's documents, newest first, as {id, title, updatedAt} rows.
export async function fetchDocumentList({ apiBase, fetcher }) {
  const rows = await fetchJson(fetcher, documentListUrl(apiBase), 'Loading documents')
  return list(rows)
    .filter(d => d && typeof d.id === 'string' && d.id)
    .map(d => ({ id: d.id, title: text(d.title).trim() || 'Report', updatedAt: text(d.updated_at) }))
}

// What hovering a finding's value says: where the number came from.
export function findingSource(inline) {
  if (!inline.found) return 'This finding is not in the run it names, so it could not be shown.'
  return `Finding "${inline.name}" from run ${inline.runId}`
}

// "Updated 18 Dec 2026, 14:05" in the reader's locale, or '' for a bad date.
export function updatedLabel(iso, locale) {
  const when = new Date(iso)
  if (!iso || Number.isNaN(when.getTime())) return ''
  return `Updated ${when.toLocaleString(locale, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })}`
}

// How far beyond the visible pane a figure starts loading: about a screen ahead.
export const FIGURE_LOAD_MARGIN = '100% 0px'
