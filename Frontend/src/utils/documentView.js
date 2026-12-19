// The document view's data: the document as sections of blocks, each figure
// fetched on its own as it nears the screen, and the user's list of documents.
// Everything from the server is checked here, so the components only render.

export function documentViewUrl(apiBase, documentId) {
  return `${apiBase}/documents/${encodeURIComponent(documentId)}/view`
}

// `version` is the section's version the page shows, so a figure is never drawn from a later text.
export function documentFigureUrl(apiBase, documentId, sectionId, index, version = null) {
  const url = `${apiBase}/documents/${encodeURIComponent(documentId)}/sections/${encodeURIComponent(sectionId)}/figures/${index}`
  return Number.isInteger(version) ? `${url}?version=${version}` : url
}

export function documentListUrl(apiBase) {
  return `${apiBase}/documents`
}

async function fetchJson(fetcher, url, what) {
  const response = await fetcher(url)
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
        caption: text(block.caption), panels: list(block.panels).map(normalizePanel),
      }
    case 'table':
      return {
        type: 'table', number: Number(block.number) || 0, caption: text(block.caption),
        problem: typeof block.problem === 'string' ? block.problem : null,
        notice: typeof block.notice === 'string' ? block.notice : null,
        headers: list(block.headers).map(String),
        units: Array.isArray(block.units) ? block.units.map(String) : null,
        rows: list(block.rows).map(row => list(row).map(cell => ({
          text: text(cell?.text), emphasis: cell?.emphasis === true, numeric: cell?.numeric === true,
        }))),
      }
    case 'gap':
      return { type: 'gap', missing: text(block.missing), reason: text(block.reason) }
    case 'notice':
      return { type: 'notice', text: text(block.text) }
    default:
      return null
  }
}

// The /view response as the viewer renders it; anything malformed is dropped.
export function normalizeDocumentView(raw) {
  return {
    id: text(raw?.id),
    title: text(raw?.title).trim() || 'Report',
    updatedAt: text(raw?.updated_at),
    sections: list(raw?.sections).filter(s => s && typeof s.id === 'string').map(section => ({
      id: section.id,
      number: Number(section.number) || 0,
      title: text(section.title),
      version: Number.isInteger(section.version) ? section.version : null,
      written: section.written === true,
      notice: typeof section.notice === 'string' ? section.notice : null,
      blocks: list(section.blocks).map(normalizeBlock).filter(Boolean),
    })),
  }
}

// One figure's panels: each with its picture as a data URL, or the reason it has none.
export function normalizeFigure(raw) {
  return {
    panels: list(raw?.panels).map(panel => {
      const image = typeof panel?.image === 'string' && panel.image.startsWith('data:image/png;base64,') ? panel.image : null
      return {
        ...normalizePanel(panel),
        image,
        problem: image ? null : (typeof panel?.problem === 'string' ? panel.problem : 'Figure not drawn.'),
      }
    }),
  }
}

export async function fetchDocumentView({ apiBase, documentId, fetcher }) {
  return normalizeDocumentView(await fetchJson(fetcher, documentViewUrl(apiBase, documentId), 'Loading the document'))
}

export async function fetchDocumentFigure({ apiBase, documentId, sectionId, index, version = null, fetcher }) {
  const url = documentFigureUrl(apiBase, documentId, sectionId, index, version)
  return normalizeFigure(await fetchJson(fetcher, url, 'Drawing the figure'))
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
