import { useEffect, useMemo, useState } from 'react'
import { EditorContent, useEditor, useEditorState } from '@tiptap/react'
import { Mark, Node, mergeAttributes } from '@tiptap/core'
import StarterKit from '@tiptap/starter-kit'
import { ListItem } from '@tiptap/extension-list'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { HEADING_LEVELS, fetchEditable, fromEditorDoc, saveEdit, toEditorDoc } from '../utils/documentEdit.js'
import { smallButtonStyle } from '../utils/metadataUiHelpers.js'

// A locked part keeps what the body stores in data-ref, so cutting and pasting it inside the editor keeps it.
function refAttributes(names) {
  return Object.fromEntries([...names, 'label', 'found'].map(name => [name, { default: null, rendered: false }]))
}

function stored(node, names) {
  return JSON.stringify(Object.fromEntries(names.map(name => [name, node.attrs[name]])))
}

function parsedRef(tag) {
  return [{
    tag,
    getAttrs: element => {
      try {
        return { ...JSON.parse(element.getAttribute('data-ref') || '{}'), label: element.textContent }
      } catch {
        return false
      }
    },
  }]
}

function inlineRef(name, names, title) {
  return Node.create({
    name,
    group: 'inline',
    inline: true,
    atom: true,
    selectable: true,
    addAttributes: () => refAttributes(names),
    parseHTML: () => parsedRef(`span[data-${name}]`),
    renderHTML: ({ node }) => ['span', {
      [`data-${name}`]: '', 'data-ref': stored(node, names), contenteditable: 'false',
      class: node.attrs.found === false ? 'doc-chip doc-chip-missing' : 'doc-chip', title: title(node),
    }, node.attrs.label || ''],
  })
}

function blockRef(name, names) {
  return Node.create({
    name,
    group: 'block',
    atom: true,
    draggable: true,
    selectable: true,
    addAttributes: () => refAttributes(names),
    parseHTML: () => parsedRef(`div[data-${name}]`),
    renderHTML: ({ node }) => ['div', {
      [`data-${name}`]: '', 'data-ref': stored(node, names), contenteditable: 'false', class: 'doc-chip-block',
      title: 'Locked: drag to move it, or select it and press Delete to remove it',
    }, node.attrs.label || ''],
  })
}

const FindingRef = inlineRef('findingRef', ['run_id', 'name'], node => `Locked value from finding ${node.attrs.name}`)
const SectionRef = inlineRef('sectionRef', ['key'], () => 'Locked reference to another section')
const FigureRef = blockRef('figureRef', ['charts', 'caption'])
const TableRef = blockRef('tableRef', ['table', 'caption'])
const ExternalFigure = blockRef('externalFigure', ['asset', 'source', 'caption'])
const Gap = blockRef('gap', ['missing', 'reason'])

// Typed numbers the server marked; shown as in the page, worked out again on every save.
const Unverified = Mark.create({
  name: 'unverified',
  inclusive: false,
  parseHTML: () => [{ tag: 'mark[data-unverified]' }],
  renderHTML: ({ HTMLAttributes }) => ['mark', mergeAttributes(HTMLAttributes, {
    'data-unverified': '', title: 'Typed, not drawn from a finding',
  }), 0],
})

const EXTENSIONS = [
  StarterKit.configure({
    blockquote: false, code: false, codeBlock: false, hardBreak: false, horizontalRule: false,
    link: false, strike: false, underline: false, listItem: false,
    heading: { levels: [2, 3, 4] },
  }),
  // A list item holds paragraphs only, as a section body does.
  ListItem.extend({ content: 'paragraph+' }),
  Unverified, FindingRef, SectionRef, FigureRef, TableRef, ExternalFigure, Gap,
]

const EDITOR_CSS = `
.section-editor .tiptap { outline: none; min-height: 120px; }
.section-editor .tiptap p { margin: 0 0 10px; }
.section-editor .tiptap h2 { font-size: 15.5px; margin: 18px 0 6px; }
.section-editor .tiptap h3 { font-size: 14.5px; margin: 16px 0 6px; }
.section-editor .tiptap h4 { font-size: 14px; margin: 14px 0 6px; font-style: italic; }
.section-editor .tiptap ul, .section-editor .tiptap ol { padding-left: 22px; margin: 0 0 10px; }
.section-editor .tiptap li p { margin: 0; }
.section-editor .tiptap mark[data-unverified] { background: #FFF59D; color: inherit; padding: 0 1px; }
.section-editor .doc-chip {
  background: #E6F4F1; border: 1px solid #8CCFC3; border-radius: 4px; padding: 0 3px; white-space: nowrap; cursor: default;
}
.section-editor .doc-chip-missing { background: #F2F2F2; border-color: #BFBFBF; color: #7f7f7f; font-style: italic; }
.section-editor .doc-chip-block {
  background: #F6F8FA; border: 1px dashed #8CCFC3; border-radius: 6px; padding: 8px 12px; margin: 10px 0;
  font-size: 12.5px; color: #404040; cursor: grab;
}
.section-editor .ProseMirror-selectednode { outline: 2px solid #0f766e; outline-offset: 1px; }
`

const toolStyle = active => ({
  ...smallButtonStyle, minWidth: '30px',
  ...(active ? { background: '#E6F4F1', borderColor: '#0f766e', color: '#0f766e' } : {}),
})

function Toolbar({ editor, disabled }) {
  const state = useEditorState({
    editor,
    selector: ({ editor: e }) => ({
      bold: e.isActive('bold'),
      italic: e.isActive('italic'),
      bullets: e.isActive('bulletList'),
      numbers: e.isActive('orderedList'),
      level: [2, 3, 4].find(level => e.isActive('heading', { level })) || 0,
      undo: e.can().undo(),
      redo: e.can().redo(),
    }),
  })
  const run = command => () => command(editor.chain().focus()).run()
  return (
    <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', alignItems: 'center', marginBottom: '8px' }}>
      <select
        aria-label="Text style" value={state.level} disabled={disabled} style={{ ...smallButtonStyle, fontWeight: 400 }}
        onChange={e => {
          const level = Number(e.target.value)
          const chain = editor.chain().focus()
          ;(level ? chain.setHeading({ level }) : chain.setParagraph()).run()
        }}
      >
        {HEADING_LEVELS.map(([level, label]) => <option key={level} value={level}>{label}</option>)}
      </select>
      <button type="button" title="Bold" aria-pressed={state.bold} disabled={disabled} style={{ ...toolStyle(state.bold), fontWeight: 700 }} onClick={run(c => c.toggleBold())}>B</button>
      <button type="button" title="Italic" aria-pressed={state.italic} disabled={disabled} style={{ ...toolStyle(state.italic), fontStyle: 'italic' }} onClick={run(c => c.toggleItalic())}>I</button>
      <button type="button" title="Bulleted list" aria-pressed={state.bullets} disabled={disabled} style={toolStyle(state.bullets)} onClick={run(c => c.toggleBulletList())}>• List</button>
      <button type="button" title="Numbered list" aria-pressed={state.numbers} disabled={disabled} style={toolStyle(state.numbers)} onClick={run(c => c.toggleOrderedList())}>1. List</button>
      <span style={{ flex: 1 }} />
      <button type="button" title="Undo" disabled={disabled || !state.undo} style={toolStyle(false)} onClick={run(c => c.undo())}>Undo</button>
      <button type="button" title="Redo" disabled={disabled || !state.redo} style={toolStyle(false)} onClick={run(c => c.redo())}>Redo</button>
    </div>
  )
}

const primaryButtonStyle = {
  ...smallButtonStyle,
  background: 'var(--teal)', borderColor: 'var(--teal)', color: '#fff', fontWeight: 700,
}
const hintStyle = { fontSize: '12px', color: '#57606a', margin: '0 0 8px', lineHeight: 1.5 }

function LoadedEditor({ documentId, editable, onSaved, onCancel, onReload }) {
  const content = useMemo(() => toEditorDoc(editable.body, editable.labels), [editable])
  const editor = useEditor({ extensions: EXTENSIONS, content, autofocus: 'end' })
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState(null)

  async function save() {
    setSaving(true)
    setError(null)
    try {
      const saved = await saveEdit({
        apiBase: API_BASE, documentId, sectionId: editable.sectionId, baseVersion: editable.version,
        body: fromEditorDoc(editor.getJSON()), fetcher: apiFetch,
      })
      onSaved(saved)
    } catch (failure) {
      setSaving(false)
      setError({ text: failure.message || 'Saving the section failed', changed: failure.status === 409 })
    }
  }

  if (!editor) return null
  return (
    <div>
      <Toolbar editor={editor} disabled={saving} />
      <div style={{ border: '1px solid #8CCFC3', borderRadius: '6px', padding: '10px 12px', background: '#fff' }}>
        <EditorContent editor={editor} />
      </div>
      {error && (
        <div role="alert" style={{ fontSize: '12px', color: 'var(--error)', marginTop: '6px' }}>
          {error.text}
          {error.changed && (
            <button
              type="button" onClick={onReload} style={{ ...smallButtonStyle, marginLeft: '8px' }}
              title="Open the section's current text; what you typed here is replaced"
            >Reload the section</button>
          )}
        </div>
      )}
      <div style={{ display: 'flex', gap: '8px', justifyContent: 'flex-end', marginTop: '8px' }}>
        <button type="button" onClick={onCancel} disabled={saving} style={smallButtonStyle}>Cancel</button>
        <button type="button" onClick={save} disabled={saving} style={primaryButtonStyle}>{saving ? 'Saving…' : 'Save'}</button>
      </div>
    </div>
  )
}

/* A section's text, editable in place. Values, section references, figures, tables and gaps are locked parts:
   they can be moved or removed but not changed. Save puts the text straight into the section; numbers typed in
   it are highlighted as unverified. */
export default function SectionEditor({ documentId, sectionId, onSaved, onCancel }) {
  const [state, setState] = useState({ editable: null, error: null })
  // Bumped to open the section's text afresh, after a save found it changed.
  const [opened, setOpened] = useState(0)

  useEffect(() => {
    let alive = true
    fetchEditable({ apiBase: API_BASE, documentId, sectionId, fetcher: apiFetch })
      .then(editable => { if (alive) setState({ editable, error: null }) })
      .catch(error => { if (alive) setState({ editable: null, error: error.message || 'Opening the section failed' }) })
    return () => { alive = false }
  }, [documentId, sectionId, opened])

  const reload = () => {
    setState({ editable: null, error: null })
    setOpened(n => n + 1)
  }

  return (
    <div className="section-editor" style={{ margin: '4px 0 12px' }}>
      <style>{EDITOR_CSS}</style>
      {state.editable?.guidance && <p style={hintStyle}><strong>Purpose:</strong> {state.editable.guidance}</p>}
      <p style={hintStyle}>
        Values, figures, tables and gaps are locked: drag or delete them, but they cannot be changed here.
        Numbers you type are highlighted as unverified.
      </p>
      {state.error && (
        <div role="alert" style={{ fontSize: '12px', color: 'var(--error)', margin: '6px 0' }}>
          {state.error} <button type="button" onClick={onCancel} style={smallButtonStyle}>Close</button>
        </div>
      )}
      {!state.editable && !state.error && <div style={hintStyle}>Opening…</div>}
      {state.editable && (
        <LoadedEditor
          key={`${state.editable.version}:${opened}`} documentId={documentId} editable={state.editable}
          onSaved={onSaved} onCancel={onCancel} onReload={reload}
        />
      )}
    </div>
  )
}
