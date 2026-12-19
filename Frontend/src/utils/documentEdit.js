// The hand editor's data: a section's stored body turned into the editor's document and back.
// Findings, section references, figures, tables and gaps are locked parts: the editor shows each with the
// wording the server gave and sends back only what the body stores.

const MARKS = new Set(['bold', 'italic', 'unverified'])
const BLOCK_REFS = new Set(['figureRef', 'tableRef', 'externalFigure', 'gap'])

const text = value => (typeof value === 'string' ? value : '')
const list = value => (Array.isArray(value) ? value : [])

export function findingKey(runId, name) {
  return `${runId}\u0000${name}`
}

function documentPath(apiBase, documentId, sectionId) {
  return `${apiBase}/documents/${encodeURIComponent(documentId)}/sections/${encodeURIComponent(sectionId)}`
}

async function readJson(response, what) {
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const error = new Error(typeof body?.detail === 'string' ? body.detail : `${what} failed with status ${response.status}`)
    error.status = response.status
    throw error
  }
  return response.json()
}

// The section as the editor opens it: its stored body, the version a save is checked against, and the wording
// of each locked part.
export function normalizeEditable(raw) {
  const findings = {}
  for (const f of list(raw?.findings)) {
    findings[findingKey(text(f?.run_id), text(f?.name))] = { text: text(f?.text), found: f?.found === true }
  }
  const sections = {}
  for (const [key, value] of Object.entries(raw?.sections && typeof raw.sections === 'object' ? raw.sections : {})) {
    sections[key] = text(value)
  }
  return {
    sectionId: text(raw?.section_id),
    title: text(raw?.title),
    guidance: text(raw?.guidance),
    version: Number.isInteger(raw?.version) ? raw.version : 0,
    body: raw?.body && typeof raw.body === 'object' ? raw.body : { type: 'doc', content: [] },
    labels: { findings, sections, blocks: list(raw?.blocks).map(b => (typeof b === 'string' ? b : null)) },
  }
}

export async function fetchEditable({ apiBase, documentId, sectionId, fetcher }) {
  const response = await fetcher(`${documentPath(apiBase, documentId, sectionId)}/edit`)
  return normalizeEditable(await readJson(response, 'Opening the section'))
}

// Saves straight into the section; an error carries `status` 409 when the section changed meanwhile.
export async function saveEdit({ apiBase, documentId, sectionId, baseVersion, body, fetcher }) {
  const response = await fetcher(`${documentPath(apiBase, documentId, sectionId)}/body`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ base_version: baseVersion, body }),
  })
  const saved = await readJson(response, 'Saving the section')
  return { version: Number(saved?.version) || 0, flagged: Number(saved?.flagged) || 0 }
}

function editorMarks(marks) {
  const kept = list(marks).filter(m => MARKS.has(m?.type)).map(m => ({ type: m.type }))
  return kept.length ? kept : undefined
}

function editorInline(node, labels) {
  if (node?.type === 'text' && text(node.text)) {
    const out = { type: 'text', text: node.text }
    const marks = editorMarks(node.marks)
    if (marks) out.marks = marks
    return out
  }
  if (node?.type === 'findingRef') {
    const runId = text(node.attrs?.run_id)
    const name = text(node.attrs?.name)
    const shown = labels.findings[findingKey(runId, name)]
    return {
      type: 'findingRef',
      attrs: { run_id: runId, name, label: shown?.text || `[finding: ${name}]`, found: shown?.found === true },
    }
  }
  if (node?.type === 'sectionRef') {
    const key = text(node.attrs?.key)
    return { type: 'sectionRef', attrs: { key, label: labels.sections[key] || `[section: ${key}]` } }
  }
  return null
}

function editorInlines(nodes, labels) {
  return list(nodes).map(n => editorInline(n, labels)).filter(Boolean)
}

function editorParagraph(nodes, labels) {
  const content = editorInlines(nodes, labels)
  return content.length ? { type: 'paragraph', content } : { type: 'paragraph' }
}

function editorBlock(block, index, labels) {
  switch (block?.type) {
    case 'paragraph':
      return editorParagraph(block.content, labels)
    case 'heading': {
      const level = Math.min(Math.max(Number(block.attrs?.level) || 2, 2), 4)
      return { type: 'heading', attrs: { level }, content: editorInlines(block.content, labels) }
    }
    case 'bulletList':
    case 'orderedList':
      return {
        type: block.type,
        content: list(block.content).map(item => ({
          type: 'listItem',
          content: list(item?.content).map(p => editorParagraph(p?.content, labels)),
        })).filter(item => item.content.length),
      }
    default:
      if (BLOCK_REFS.has(block?.type)) {
        return { type: block.type, attrs: { ...(block.attrs || {}), label: labels.blocks[index] || '' } }
      }
      return null
  }
}

// The stored body as the editor's document; an empty body opens as one empty paragraph.
export function toEditorDoc(body, labels) {
  const content = list(body?.content).map((block, i) => editorBlock(block, i, labels)).filter(Boolean)
  return { type: 'doc', content: content.length ? content : [{ type: 'paragraph' }] }
}

function bodyInline(node) {
  if (node?.type === 'text' && text(node.text)) {
    const out = { type: 'text', text: node.text }
    const marks = list(node.marks).filter(m => MARKS.has(m?.type)).map(m => ({ type: m.type }))
    if (marks.length) out.marks = marks
    return out
  }
  if (node?.type === 'findingRef') {
    return { type: 'findingRef', attrs: { run_id: text(node.attrs?.run_id), name: text(node.attrs?.name) } }
  }
  if (node?.type === 'sectionRef') return { type: 'sectionRef', attrs: { key: text(node.attrs?.key) } }
  return null
}

const bodyInlines = nodes => list(nodes).map(bodyInline).filter(Boolean)

// Whether inline content holds anything but blank text.
const hasContent = content => content.some(n => n.type !== 'text' || n.text.trim())

function bodyRef(block) {
  const a = block.attrs || {}
  const caption = text(a.caption) || null
  switch (block.type) {
    case 'figureRef':
      return { type: 'figureRef', attrs: { charts: list(a.charts).map(String), caption } }
    case 'tableRef':
      return { type: 'tableRef', attrs: { table: text(a.table), caption } }
    case 'externalFigure':
      return { type: 'externalFigure', attrs: { asset: text(a.asset), source: text(a.source), caption } }
    default:
      return { type: 'gap', attrs: { missing: text(a.missing), reason: text(a.reason) } }
  }
}

function bodyBlock(block) {
  switch (block?.type) {
    case 'paragraph': {
      const content = bodyInlines(block.content)
      return hasContent(content) ? { type: 'paragraph', content } : null
    }
    case 'heading': {
      const content = bodyInlines(block.content)
      if (!hasContent(content)) return null
      return { type: 'heading', attrs: { level: Math.min(Math.max(Number(block.attrs?.level) || 2, 2), 4) }, content }
    }
    case 'bulletList':
    case 'orderedList': {
      const items = list(block.content).map(item => {
        const paragraphs = list(item?.content)
          .filter(p => p?.type === 'paragraph')
          .map(p => ({ type: 'paragraph', content: bodyInlines(p.content) }))
          .filter(p => hasContent(p.content))
        return paragraphs.length ? { type: 'listItem', content: paragraphs } : null
      }).filter(Boolean)
      return items.length ? { type: block.type, content: items } : null
    }
    default:
      return BLOCK_REFS.has(block?.type) ? bodyRef(block) : null
  }
}

// The editor's document as the body the server stores: labels dropped, empty paragraphs, headings and list
// items left out. Which paragraphs a person changed, and which numbers are unverified, the server works out.
export function fromEditorDoc(doc) {
  return { type: 'doc', content: list(doc?.content).map(bodyBlock).filter(Boolean) }
}

export const HEADING_LEVELS = [
  [0, 'Paragraph'],
  [2, 'Heading'],
  [3, 'Subheading'],
  [4, 'Minor heading'],
]
