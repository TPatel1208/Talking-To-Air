import { Fragment, Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react'
import QuestionPicker from './QuestionPicker'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { fetchDocumentDocx } from '../utils/documentDownload.js'
import {
  APPENDIX_ANCHOR,
  COMMENT_CATEGORIES,
  FIGURE_LOAD_MARGIN,
  METHODS_ANCHOR,
  REFERENCES_ANCHOR,
  REVIEW_POLL_MS,
  REWRITE_POLL_MS,
  addComment,
  answerRewrite,
  blockAnchor,
  cancelReview,
  cancelRewrite,
  categoryLabel,
  decideChange,
  decideSuggestion,
  documentContents,
  documentTextKey,
  fetchDocumentFigure,
  fetchDocumentMethods,
  fetchDocumentPages,
  fetchDocumentView,
  findingSource,
  resolveComment,
  reviewDisagreements,
  reviewSummary,
  rewriteFromComment,
  rewriteRunning,
  rewriteStatusText,
  sectionAnchor,
  startReview,
  updatedLabel,
} from '../utils/documentView.js'
import { saveBlob } from '../utils/saveBlob.js'
import { smallButtonStyle } from '../utils/metadataUiHelpers.js'

// The editor is a large bundle, fetched the first time a section is edited.
const SectionEditor = lazy(() => import('./SectionEditor.jsx'))

const primaryButtonStyle = {
  ...smallButtonStyle,
  background: 'var(--teal)', borderColor: 'var(--teal)', color: '#fff', fontWeight: 700,
}

// The Word file's heading colour and typeface, or a font of the same widths.
const ACCENT = '#1F3864'
const sectionHeadingStyle = { fontSize: '21px', lineHeight: 1.3, color: ACCENT }

const paperStyle = {
  maxWidth: '816px', margin: '0 auto', background: '#fff', color: '#1f2328', fontFamily: 'Calibri, Carlito, "Segoe UI", sans-serif',
  border: '1px solid var(--border)', borderRadius: '3px', boxShadow: 'var(--shadow-md)',
  padding: 'clamp(24px, 8%, 72px)', fontSize: '15.5px', lineHeight: 1.5,
  // The app font turns "(c)" into a copyright sign; panel labels must stay as written.
  fontVariantLigatures: 'none', fontFeatureSettings: '"calt" 0, "liga" 0',
}

const noticeStyle = {
  background: '#F2F2F2', border: '1px solid #BFBFBF', borderRadius: '6px',
  padding: '8px 12px', margin: '10px 0', fontSize: '13px', color: '#404040',
}

// A line for the page's reader only, quieter than a notice.
const noteStyle = { fontSize: '12.5px', color: '#7f7f7f', fontStyle: 'italic', margin: '8px 0' }

const captionStyle = { fontSize: '13px', color: '#595959', margin: '6px 0 18px', lineHeight: 1.5 }

// Typed numbers and findings, in the Word file's yellow and as a dotted underline.
const unverifiedStyle = { background: '#FFF59D', color: 'inherit', padding: '0 1px' }
const findingStyle = { borderBottom: '1px dotted #0f766e', cursor: 'help' }
const missingStyle = { color: '#7f7f7f', fontStyle: 'italic' }

function Inlines({ nodes }) {
  return nodes.map((node, i) => {
    if (node.type === 'finding') {
      return (
        <span key={i} title={findingSource(node)} style={node.found ? findingStyle : missingStyle}>{node.text}</span>
      )
    }
    if (node.type === 'section_ref') {
      return <span key={i} style={node.found ? undefined : missingStyle}>{node.text}</span>
    }
    let content = node.text
    if (node.bold) content = <strong>{content}</strong>
    if (node.italic) content = <em>{content}</em>
    if (node.unverified) {
      content = <mark title="Typed, not drawn from a finding" style={unverifiedStyle}>{content}</mark>
    }
    return <span key={i}>{content}</span>
  })
}

// A section's number and title; a section the Word file leaves out has no number.
function sectionHeading(section) {
  return section.number ? `${section.number} ${section.title}` : section.title
}

function FigurePanels({ figure, panels, keyed }) {
  const many = figure.panels.length > 1
  return (
    <div style={{ display: 'grid', gridTemplateColumns: many ? '1fr 1fr' : '1fr', gap: '10px 14px' }}>
      {figure.panels.map((planned, i) => {
        const drawn = panels?.[i]
        return (
          <div key={i}>
            {planned.label && <div style={{ fontWeight: 700, fontSize: '12.5px', marginBottom: '2px' }}>{planned.label}</div>}
            {drawn?.image ? (
              <img src={drawn.image} alt={planned.title || `Figure ${figure.number}`} style={{ width: '100%', display: 'block' }} />
            ) : (
              <div style={{ ...noticeStyle, margin: 0, fontStyle: drawn ? 'italic' : 'normal' }}>
                {drawn?.problem || planned.problem || 'Drawing figure…'}
              </div>
            )}
          </div>
        )
      })}
      {keyed && (
        <div style={{ gridColumn: '1 / -1' }}>
          {keyed.image
            ? <img src={keyed.image} alt={`Key to figure ${figure.number}`} style={{ width: '100%', display: 'block' }} />
            : <div style={{ ...noticeStyle, margin: 0, fontStyle: 'italic' }}>{keyed.problem}</div>}
        </div>
      )}
    </div>
  )
}

// A figure's pictures are fetched once, when it comes within about a screen of the visible pane; Retry asks again.
function FigureBlock({ id, documentId, sectionId, version, suggestion, figure, scrollRoot }) {
  const ref = useRef(null)
  const [attempt, setAttempt] = useState(0)
  const [state, setState] = useState({ attempt: -1, panels: null, key: null, error: null })
  const drawable = figure.index >= 0 && figure.panels.some(p => !p.problem)

  useEffect(() => {
    const element = ref.current
    if (!element || !drawable) return undefined
    let alive = true
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return
      observer.disconnect()
      fetchDocumentFigure({ apiBase: API_BASE, documentId, sectionId, index: figure.index, version, suggestion, fetcher: apiFetch })
        .then(found => { if (alive) setState({ attempt, panels: found.panels, key: found.key, error: null }) })
        .catch(error => { if (alive) setState({ attempt, panels: null, key: null, error: error.message || 'Drawing the figure failed' }) })
    }, { root: scrollRoot?.current || null, rootMargin: FIGURE_LOAD_MARGIN })
    observer.observe(element)
    return () => { alive = false; observer.disconnect() }
  }, [documentId, sectionId, version, suggestion, figure.index, drawable, scrollRoot, attempt])

  const settled = state.attempt === attempt
  const error = settled ? state.error : null
  const placeholder = !state.panels && drawable && !error
  return (
    <figure ref={ref} id={id} style={{ margin: '18px 0 0' }}>
      {error
        ? (
          <div style={{ ...noticeStyle, display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ flex: 1 }}>{error}</span>
            <button type="button" onClick={() => setAttempt(n => n + 1)} style={smallButtonStyle}>Retry</button>
          </div>
        )
        : (
          <div style={placeholder ? { minHeight: '240px' } : undefined}>
            <FigurePanels figure={figure} panels={state.panels} keyed={state.key} />
          </div>
        )}
      <figcaption style={captionStyle}>{figure.caption}</figcaption>
    </figure>
  )
}

function TableBlock({ id, table }) {
  const cell = { border: '1px solid #A6A6A6', padding: '3px 7px', fontSize: '12.5px', whiteSpace: 'nowrap' }
  // A header may hold a site's name over its id, on two lines.
  const head = { ...cell, background: '#DCE3EE', position: 'sticky', top: 0, whiteSpace: 'pre' }
  return (
    <div id={id} style={{ margin: '18px 0' }}>
      <div style={{ ...captionStyle, margin: '0 0 6px' }}>{table.caption}</div>
      {table.problem ? <div style={noticeStyle}>{table.problem}</div> : (
        <div style={{ maxHeight: '420px', overflow: 'auto', border: '1px solid var(--border)' }}>
          <table style={{ borderCollapse: 'collapse', width: '100%' }}>
            <thead>
              <tr>{table.headers.map((h, i) => <th key={i} style={{ ...head, fontWeight: 700 }}>{h}</th>)}</tr>
            </thead>
            <tbody>
              {table.rows.map((row, r) => (
                <tr key={r}>
                  {row.map((c, i) => (
                    <td key={i} style={{
                      ...cell, textAlign: c.numeric ? 'right' : 'left',
                      fontWeight: c.emphasis ? 700 : 400, background: c.emphasis ? '#F4B183' : undefined,
                    }}>{c.text}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {table.notice && <div style={noticeStyle}>{table.notice}</div>}
    </div>
  )
}

// `id` is where the contents lead; a suggestion's blocks have none.
function Block({ block, id, documentId, sectionId, version, suggestion = null, scrollRoot }) {
  switch (block.type) {
    case 'heading': {
      const Tag = `h${Math.min(block.level + 2, 6)}`
      return <Tag id={id} style={{ margin: '18px 0 6px', fontSize: block.level <= 1 ? '18px' : '16.5px', lineHeight: 1.3, color: ACCENT }}><Inlines nodes={block.content} /></Tag>
    }
    case 'paragraph':
      return <p style={{ margin: '0 0 10px' }}><Inlines nodes={block.content} /></p>
    case 'list': {
      const Tag = block.ordered ? 'ol' : 'ul'
      return (
        <Tag style={{ margin: '0 0 10px', paddingLeft: '22px' }}>
          {block.items.map((item, i) => (
            <li key={i}>{item.map((paragraph, j) => <div key={j}><Inlines nodes={paragraph} /></div>)}</li>
          ))}
        </Tag>
      )
    }
    case 'figure':
      return <FigureBlock id={id} documentId={documentId} sectionId={sectionId} version={version} suggestion={suggestion} figure={block} scrollRoot={scrollRoot} />
    case 'table':
      return <TableBlock id={id} table={block} />
    case 'gap':
      return (
        <div style={{ ...noticeStyle, background: '#FFF2CC', borderColor: '#E0C46C' }}>
          <strong>Missing: </strong>{block.missing} <em>{block.reason}</em>
        </div>
      )
    case 'notice':
      return <div style={noticeStyle}>{block.text}</div>
    case 'note':
      return <div style={noteStyle}>{block.text}</div>
    default:
      return null
  }
}

const reviewStyle = {
  margin: '12px 0 0', padding: '10px 12px', borderRadius: '8px', fontSize: '13px', lineHeight: 1.5,
  background: '#F6F8FA', border: '1px solid #D0D7DE',
}
const suggestionStyle = { ...reviewStyle, background: '#F0FAF8', border: '1px solid #8CCFC3' }
const quoteStyle = { borderLeft: '3px solid #8CCFC3', padding: '0 8px', margin: '4px 0', color: '#57606a', fontStyle: 'italic' }
const chipStyle = {
  display: 'inline-block', fontSize: '11px', padding: '0 6px', borderRadius: '9px', marginRight: '6px',
  background: '#E7ECF0', color: '#404040',
}
const rowStyle = { display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap', marginTop: '6px' }
const alertStyle = { fontSize: '12px', color: 'var(--error)' }
const STARTED = 'Rewrite started. It gets any data the comment needs first, so it can take a few minutes; you can leave this page.'
const MAX_QUOTE = 1000

// The text selected inside `element`, as a comment's quote; '' when the selection is elsewhere or empty.
function selectedIn(element) {
  const selection = window.getSelection?.()
  if (!element || !selection || selection.isCollapsed || selection.rangeCount === 0) return ''
  if (!element.contains(selection.anchorNode) || !element.contains(selection.focusNode)) return ''
  return selection.toString().replace(/\s+/g, ' ').trim().slice(0, MAX_QUOTE)
}

async function startRewrite(documentId, commentId) {
  await rewriteFromComment({ apiBase: API_BASE, documentId, commentId, fetcher: apiFetch })
  return { text: STARTED, error: false }
}

function CommentForm({ documentId, sectionId, quote, rewriting, onChanged, onCancel }) {
  const [body, setBody] = useState('')
  const [category, setCategory] = useState('')
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)

  async function save(rewrite) {
    setBusy(rewrite ? 'rewrite' : 'save')
    setError(null)
    let made
    try {
      made = await addComment({
        apiBase: API_BASE, documentId, sectionId, body: body.trim(), quote, category: category || null, fetcher: apiFetch,
      })
    } catch (failure) {
      setBusy(null)
      setError(failure.message || 'Saving the comment failed')
      return
    }
    if (!rewrite) return onChanged(sectionId, null)
    try {
      onChanged(sectionId, await startRewrite(documentId, made.id))
    } catch (failure) {
      // The comment is kept; say why the rewrite did not start.
      onChanged(sectionId, { text: failure.message || 'Rewriting the section failed', error: true })
    }
  }

  return (
    <div style={reviewStyle}>
      {quote && <div style={quoteStyle}>“{quote}”</div>}
      <textarea
        value={body} onChange={e => setBody(e.target.value)} rows={3} maxLength={2000} autoFocus disabled={!!busy}
        placeholder="What should change in this section?"
        style={{ width: '100%', boxSizing: 'border-box', font: 'inherit', padding: '6px 8px', borderRadius: '6px', border: '1px solid #D0D7DE', resize: 'vertical' }}
      />
      <div style={rowStyle}>
        <select value={category} onChange={e => setCategory(e.target.value)} disabled={!!busy} style={{ ...smallButtonStyle, fontWeight: 400 }}>
          <option value="">No category</option>
          {COMMENT_CATEGORIES.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
        <span style={{ flex: 1 }} />
        <button type="button" onClick={onCancel} disabled={!!busy} style={smallButtonStyle}>Cancel</button>
        <button type="button" onClick={() => save(false)} disabled={!!busy || !body.trim()} style={smallButtonStyle}>Save comment</button>
        <button
          type="button" onClick={() => save(true)} disabled={!!busy || !body.trim() || rewriting} style={primaryButtonStyle}
          title={rewriting ? 'This section already has a rewrite under way' : undefined}
        >
          {busy === 'rewrite' ? 'Starting…' : 'Save and rewrite'}
        </button>
      </div>
      {error && <div role="alert" style={alertStyle}>{error}</div>}
    </div>
  )
}

function CommentItem({ documentId, sectionId, comment, rewriting, onChanged }) {
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)

  async function act(kind) {
    setBusy(kind)
    setError(null)
    try {
      if (kind === 'rewrite') {
        onChanged(sectionId, await startRewrite(documentId, comment.id))
      } else {
        await resolveComment({ apiBase: API_BASE, documentId, commentId: comment.id, fetcher: apiFetch })
        onChanged(sectionId, null)
      }
    } catch (failure) {
      setError(failure.message || 'That failed')
    }
    setBusy(null)
  }

  const resolved = comment.status === 'resolved'
  return (
    <div style={{ padding: '6px 0', borderTop: '1px solid #E1E4E8', opacity: resolved ? 0.7 : 1 }}>
      {comment.byReviewer && <span style={{ ...chipStyle, background: '#DDF4FF', color: '#0a3069' }}>Reviewer</span>}
      {comment.category && <span style={chipStyle}>{categoryLabel(comment.category)}</span>}
      {resolved && <span style={chipStyle}>Resolved</span>}
      {comment.quote && <div style={quoteStyle}>“{comment.quote}”</div>}
      <div style={{ whiteSpace: 'pre-wrap' }}>{comment.body}</div>
      {!resolved && (
        <div style={rowStyle}>
          <span style={{ flex: 1 }} />
          <button type="button" onClick={() => act('resolve')} disabled={!!busy} style={smallButtonStyle}>Resolve</button>
          <button
            type="button" onClick={() => act('rewrite')} disabled={!!busy || rewriting} style={primaryButtonStyle}
            title={rewriting ? 'This section already has a rewrite under way' : undefined}
          >
            {busy === 'rewrite' ? 'Starting…' : 'Rewrite section'}
          </button>
        </div>
      )}
      {error && <div role="alert" style={alertStyle}>{error}</div>}
    </div>
  )
}

// A rewrite under way: what it is doing, the question it stopped on, and Stop. An ended one says why it made no
// suggestion, or what it could not fetch while its suggestion waits.
function RewritePanel({ documentId, section, rewrite, comment, onChanged }) {
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)

  async function act(kind, answer) {
    setBusy(kind)
    setError(null)
    try {
      if (kind === 'answer') {
        await answerRewrite({ apiBase: API_BASE, documentId, rewriteId: rewrite.id, answer, fetcher: apiFetch })
      } else {
        await cancelRewrite({ apiBase: API_BASE, documentId, rewriteId: rewrite.id, fetcher: apiFetch })
      }
      onChanged(section.id, kind === 'cancel' ? { text: 'Rewrite stopped. Runs it started stay in the chat.', error: false } : null)
    } catch (failure) {
      setError(failure.message || 'That failed')
    }
    setBusy(null)
  }

  const pending = rewrite.suggestionId && section.suggestions.some(s => s.id === rewrite.suggestionId)
  if (!rewrite.active) {
    if (rewrite.status === 'failed' && rewrite.reason && comment?.status === 'open') {
      return <div role="alert" style={{ ...reviewStyle, color: 'var(--error)' }}>The last rewrite made no suggestion: {rewrite.reason}</div>
    }
    if (rewrite.status === 'done' && rewrite.reason && pending) {
      return <div style={{ ...noticeStyle, background: '#FFF2CC', borderColor: '#E0C46C' }}>Not all the data could be fetched: {rewrite.reason}</div>
    }
    return null
  }
  return (
    <div role="status" style={suggestionStyle}>
      <div style={{ ...rowStyle, marginTop: 0 }}>
        <strong style={{ color: '#0f766e' }}>Rewriting</strong>
        <span style={{ flex: 1, minWidth: 0, color: '#57606a', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {comment ? `for “${comment.body}”` : ''}
        </span>
        <button type="button" onClick={() => act('cancel')} disabled={!!busy} style={smallButtonStyle}>Stop</button>
      </div>
      <div style={{ marginTop: '4px' }}>{rewriteStatusText(rewrite)}</div>
      {rewrite.status === 'asking' && rewrite.reason && <div role="alert" style={alertStyle}>{rewrite.reason}</div>}
      {rewrite.question && (
        <div style={{ marginTop: '8px' }}>
          {busy === 'answer'
            ? <div style={{ color: '#57606a' }}>Sending…</div>
            : <QuestionPicker key={`${rewrite.question.runId}:${rewrite.question.step}`} question={rewrite.question} onAnswer={request => act('answer', request.answer)} />}
        </div>
      )}
      {rewrite.status === 'asking' && !rewrite.question && (
        <div style={{ marginTop: '6px' }}>This question can only be answered in the chat; stop the rewrite, answer it there, then rewrite again.</div>
      )}
      {error && <div role="alert" style={alertStyle}>{error}</div>}
    </div>
  )
}

function SuggestionPanel({ documentId, section, suggestion, comment, scrollRoot, onChanged }) {
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)

  async function decide(accept) {
    setBusy(accept ? 'accept' : 'reject')
    setError(null)
    try {
      await decideSuggestion({ apiBase: API_BASE, documentId, suggestionId: suggestion.id, accept, fetcher: apiFetch })
      onChanged(section.id, accept ? { text: 'The suggestion is now the section’s text.', error: false } : null)
    } catch (failure) {
      setBusy(null)
      setError(failure.message || 'That failed')
    }
  }

  return (
    <div style={suggestionStyle}>
      <div style={{ ...rowStyle, marginTop: 0 }}>
        <strong style={{ color: '#0f766e' }}>Suggested rewrite</strong>
        <span style={{ flex: 1, minWidth: 0, color: '#57606a', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {comment ? `for “${comment.body}”` : ''}
        </span>
        <button type="button" onClick={() => decide(false)} disabled={!!busy} style={smallButtonStyle}>Reject</button>
        {!suggestion.stale && (
          <button type="button" onClick={() => decide(true)} disabled={!!busy} style={primaryButtonStyle}>Accept</button>
        )}
      </div>
      {suggestion.stale && <div style={noticeStyle}>The section changed after this was written, so it can only be rejected.</div>}
      {suggestion.flagged > 0 && (
        <div style={noticeStyle}>Highlighted numbers were typed by the writer, not drawn from a finding; check them before accepting.</div>
      )}
      {error && <div role="alert" style={alertStyle}>{error}</div>}
      <div style={{ background: '#fff', borderRadius: '6px', padding: '8px 12px', marginTop: '8px', fontSize: '14px', lineHeight: 1.6 }}>
        {suggestion.blocks.map((block, i) => (
          <Block key={i} block={block} documentId={documentId} sectionId={section.id} suggestion={suggestion.id} scrollRoot={scrollRoot} />
        ))}
      </div>
    </div>
  )
}

function SectionReview({ documentId, section, textRef, scrollRoot, note, onChanged, editing, onEdit }) {
  const [quote, setQuote] = useState(null)
  const [showResolved, setShowResolved] = useState(false)
  const open = section.comments.filter(c => c.status === 'open')
  const resolved = section.comments.filter(c => c.status === 'resolved')
  const byId = Object.fromEntries(section.comments.map(c => [c.id, c]))
  const rewrite = section.rewrite
  const rewriting = !!rewrite?.active
  // The form closes once its comment is saved; the page stays mounted across the reload that follows.
  const saved = (sectionId, note) => {
    setQuote(null)
    onChanged(sectionId, note)
  }
  return (
    <div>
      {section.suggestions.map(suggestion => (
        <SuggestionPanel
          key={suggestion.id} documentId={documentId} section={section} suggestion={suggestion}
          comment={suggestion.commentId ? byId[suggestion.commentId] : null} scrollRoot={scrollRoot} onChanged={onChanged}
        />
      ))}
      {rewrite && (
        <RewritePanel
          documentId={documentId} section={section} rewrite={rewrite}
          comment={rewrite.commentId ? byId[rewrite.commentId] : null} onChanged={onChanged}
        />
      )}
      {note && !(rewrite && note.text === STARTED) && <div role={note.error ? 'alert' : 'status'} style={{ ...reviewStyle, color: note.error ? 'var(--error)' : '#0f766e' }}>{note.text}</div>}
      {(open.length > 0 || (showResolved && resolved.length > 0)) && (
        <div style={reviewStyle}>
          <strong style={{ fontSize: '12px' }}>Comments</strong>
          {open.map(c => <CommentItem key={c.id} documentId={documentId} sectionId={section.id} comment={c} rewriting={rewriting} onChanged={onChanged} />)}
          {showResolved && resolved.map(c => <CommentItem key={c.id} documentId={documentId} sectionId={section.id} comment={c} rewriting={rewriting} onChanged={onChanged} />)}
        </div>
      )}
      {editing ? null : quote !== null
        ? <CommentForm documentId={documentId} sectionId={section.id} quote={quote} rewriting={rewriting} onChanged={saved} onCancel={() => setQuote(null)} />
        : (
          <div style={{ ...rowStyle, justifyContent: 'flex-end' }}>
            {resolved.length > 0 && (
              <button type="button" onClick={() => setShowResolved(v => !v)} style={{ ...smallButtonStyle, border: 'none', background: 'none' }}>
                {showResolved ? 'Hide resolved' : `${resolved.length} resolved`}
              </button>
            )}
            <button
              type="button" style={smallButtonStyle} title="Select text in the section first to comment on that part"
              // Read on mouse down, before the click can move the selection.
              onMouseDown={() => setQuote(selectedIn(textRef.current))}
              onClick={() => setQuote(q => q ?? selectedIn(textRef.current))}
            >Comment</button>
            <button type="button" style={smallButtonStyle} onClick={onEdit} title="Edit this section's text yourself">Edit</button>
          </div>
        )}
    </div>
  )
}

function changeLabel(change) {
  switch (change.kind) {
    case 'remove': return 'Proposed: remove this section'
    case 'move': return change.afterKey === null ? 'Proposed: move to the top' : `Proposed: move after ${change.afterTitle || 'another section'}`
    case 'rename': return `Proposed title: ${change.title}`
    default: return 'Proposed new section'
  }
}

// A pending structural change, with Accept and Reject. The chat request it came from shows on hover; a refusal
// from the server (the change can no longer be applied) shows next to the buttons.
function ChangePanel({ documentId, change, scrollRoot, onChanged }) {
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)

  async function decide(accept) {
    setBusy(accept ? 'accept' : 'reject')
    setError(null)
    try {
      await decideChange({ apiBase: API_BASE, documentId, changeId: change.id, accept, fetcher: apiFetch })
      onChanged(change.section?.id || change.sectionKey, null)
    } catch (failure) {
      setBusy(null)
      setError(failure.message || 'That failed')
    }
  }

  const section = change.section
  return (
    <div style={suggestionStyle} title={change.request || undefined}>
      <div style={{ ...rowStyle, marginTop: 0 }}>
        <strong style={{ color: '#0f766e', flex: 1, minWidth: 0 }}>{changeLabel(change)}</strong>
        <button type="button" onClick={() => decide(false)} disabled={!!busy} style={smallButtonStyle}>Reject</button>
        <button type="button" onClick={() => decide(true)} disabled={!!busy} style={primaryButtonStyle}>Accept</button>
      </div>
      {error && <div role="alert" style={alertStyle}>{error}</div>}
      {section && (
        <div style={{ background: '#fff', borderRadius: '6px', padding: '8px 12px', marginTop: '8px', fontSize: '14px', lineHeight: 1.6 }}>
          <h2 style={{ fontSize: '18px', margin: '4px 0 10px' }}>{section.title}</h2>
          {section.blocks.map((block, i) => (
            <Block key={`${section.version}:${i}`} block={block} documentId={documentId} sectionId={section.id} version={section.version} scrollRoot={scrollRoot} />
          ))}
          {section.notice && <div style={noticeStyle}>{section.notice}</div>}
        </div>
      )}
    </div>
  )
}

function savedNote(saved) {
  const text = saved.flagged > 0
    ? 'Saved. Highlighted numbers are typed rather than drawn from a finding; check them before sharing.'
    : 'Saved.'
  return { text, error: false }
}

function DocumentSection({ documentId, section, changes, scrollRoot, note, onChanged, loading }) {
  const textRef = useRef(null)
  const [editing, setEditing] = useState(false)
  // The version a save made; the old text is not shown again while the page reloads to it.
  const [savedVersion, setSavedVersion] = useState(0)
  const reloading = !editing && loading && savedVersion > (section.version ?? 0)
  return (
    <section id={sectionAnchor(section.id)} style={{ marginBottom: '22px' }}>
      <div ref={textRef}>
        <h2 style={{ ...sectionHeadingStyle, margin: '28px 0 12px' }}>{sectionHeading(section)}</h2>
        {changes.map(change => <ChangePanel key={change.id} documentId={documentId} change={change} scrollRoot={scrollRoot} onChanged={onChanged} />)}
        {editing
          ? (
            <Suspense fallback={<div style={noticeStyle}>Opening the editor…</div>}>
              <SectionEditor
                documentId={documentId} sectionId={section.id} onCancel={() => setEditing(false)}
                onSaved={saved => { setSavedVersion(saved.version); setEditing(false); onChanged(section.id, savedNote(saved)) }}
              />
            </Suspense>
          )
          : reloading
            ? <div style={noticeStyle}>Loading the saved text…</div>
            : section.blocks.map((block, i) => (
            // Keyed by version too, so a rewritten section's figures start afresh.
            <Block key={`${section.version}:${i}`} id={blockAnchor(sectionAnchor(section.id), i)} block={block} documentId={documentId} sectionId={section.id} version={section.version} scrollRoot={scrollRoot} />
          ))}
        {!editing && !reloading && section.notice && <div style={noticeStyle}>{section.notice}</div>}
      </div>
      <SectionReview
        documentId={documentId} section={section} textRef={textRef} scrollRoot={scrollRoot} note={note} onChanged={onChanged}
        editing={editing} onEdit={() => setEditing(true)}
      />
    </section>
  )
}

// Where each pending change shows: on its section, or for a new section after the one it follows (the top when none).
function placeChanges(view) {
  const keys = new Set(view.sections.map(s => s.key))
  const onSection = {}
  const added = { top: [] }
  for (const change of view.changes) {
    if (change.kind === 'add') {
      const place = change.afterKey === null ? 'top' : keys.has(change.afterKey) ? change.afterKey : 'end'
      ;(added[place] ||= []).push(change)
    } else if (keys.has(change.sectionKey)) {
      ;(onSection[change.sectionKey] ||= []).push(change)
    }
  }
  return { onSection, added }
}

// At once: a smooth scroll passes figures that load and change height on the way, and so misses its target.
// A section being edited has no blocks on the page, so an entry within it goes to the section.
function scrollToAnchor(anchor) {
  const target = document.getElementById(anchor) || document.getElementById(anchor.replace(/-block-\d+$/, ''))
  target?.scrollIntoView({ block: 'start' })
}

// An entry's text, a dotted leader and its page in the Word file, as Word sets a contents page.
function Listing({ title, entries, contents = false }) {
  if (!entries.length) return null
  return (
    <nav aria-label={title} style={{ marginBottom: '26px' }}>
      <h2 style={{ fontSize: '19px', margin: '0 0 10px', color: ACCENT }}>{title}</h2>
      <ul style={{ listStyle: 'none', margin: 0, padding: 0 }}>
        {entries.map(entry => {
          const main = contents && entry.level === 1
          return (
            <li key={entry.anchor} style={{ paddingLeft: `${(entry.level - 1) * 22}px`, marginTop: main ? '7px' : '2px' }}>
              <button
                type="button" className="document-contents-entry" onClick={() => scrollToAnchor(entry.anchor)}
                style={{ fontSize: main ? '15px' : '14px', fontWeight: main ? 700 : 400 }}
              >
                <span className="document-contents-text">{entry.text}</span>
                <span className="document-contents-leader" aria-hidden="true" />
                <span className="document-contents-page" title={entry.page ? `Page ${entry.page} of the Word file` : undefined}>{entry.page}</span>
              </button>
            </li>
          )
        })}
      </ul>
    </nav>
  )
}

// The contents and the lists of figures and tables the Word file opens with, each left out when empty.
function FrontMatter({ view, methods, pages }) {
  const { contents, figures, tables } = documentContents(view, methods, pages)
  if (!contents.length) return null
  return (
    <div style={{ borderBottom: '1px solid #D0D7DE', marginBottom: '30px', paddingBottom: '6px' }}>
      <Listing title="Contents" entries={contents} contents />
      <Listing title="List of figures" entries={figures} />
      <Listing title="List of tables" entries={tables} />
    </div>
  )
}

const partHeadingStyle = { ...sectionHeadingStyle, margin: '34px 0 12px' }

function References({ references }) {
  return (
    <section id={REFERENCES_ANCHOR}>
      <h2 style={partHeadingStyle}>{references.title}</h2>
      {references.items.map(reference => (
        <div key={reference.number} style={{ display: 'flex', margin: '0 0 8px' }}>
          <span style={{ flex: '0 0 34px' }}>[{reference.number}]</span>
          <span style={{ minWidth: 0, overflowWrap: 'anywhere' }}>{reference.text}</span>
        </div>
      ))}
      {references.notice && <div style={noticeStyle}>{references.notice}</div>}
    </section>
  )
}

function DocumentBody({ view, methods, pages, scrollRoot, notes, onChanged, loading }) {
  const { onSection, added } = placeChanges(view)
  const ghosts = list => (list || []).map(change => (
    <ChangePanel key={change.id} documentId={view.id} change={change} scrollRoot={scrollRoot} onChanged={onChanged} />
  ))
  return (
    <article style={paperStyle}>
      <h1 style={{ fontSize: '32px', margin: '0 0 26px', padding: '0 0 10px', lineHeight: 1.2, color: ACCENT, borderBottom: `1px solid ${ACCENT}` }}>{view.title}</h1>
      <FrontMatter view={view} methods={methods.found} pages={pages} />
      {ghosts(added.top)}
      {view.sections.map(section => (
        <Fragment key={section.id}>
          <DocumentSection
            documentId={view.id} section={section} changes={onSection[section.key] || []} scrollRoot={scrollRoot}
            note={notes[section.id]} onChanged={onChanged} loading={loading}
          />
          {ghosts(added[section.key])}
        </Fragment>
      ))}
      {ghosts(added.end)}
      {methods.found?.references && <References references={methods.found.references} />}
      {view.appendix && (
        <section id={APPENDIX_ANCHOR}>
          <h2 style={partHeadingStyle}>{view.appendix.title}</h2>
          {view.appendix.tables.map((table, i) => <TableBlock key={i} id={blockAnchor(APPENDIX_ANCHOR, i)} table={table} />)}
        </section>
      )}
      {methods.found?.appendix && (
        <section id={METHODS_ANCHOR}>
          <h2 style={partHeadingStyle}>{methods.found.appendix.title}</h2>
          {methods.found.appendix.blocks.map((block, i) => <Block key={i} id={blockAnchor(METHODS_ANCHOR, i)} block={block} />)}
        </section>
      )}
      {methods.error
        ? (
          <div role="alert" style={{ ...noticeStyle, display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ flex: 1 }}>{methods.error}</span>
            <button type="button" onClick={methods.retry} style={smallButtonStyle}>Retry</button>
          </div>
        )
        : !methods.found && <div style={noteStyle}>Loading the references and methods…</div>}
    </article>
  )
}

function SectionLink({ section }) {
  if (!section) return <span>a removed section</span>
  return (
    <button
      type="button" onClick={() => scrollToAnchor(sectionAnchor(section.id))}
      style={{ border: 'none', background: 'none', padding: 0, font: 'inherit', fontWeight: 700, color: '#0f766e', cursor: 'pointer' }}
    >{sectionHeading(section)}</button>
  )
}

// The latest consistency review: under way with Stop, or how it ended and the disagreements it found.
function ReviewBanner({ view, onChanged, onDismiss }) {
  const review = view.review
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const sections = Object.fromEntries(view.sections.map(s => [s.id, s]))
  const found = review.status === 'done' ? reviewDisagreements(review) : []

  async function stop() {
    setBusy(true)
    setError(null)
    try {
      await cancelReview({ apiBase: API_BASE, documentId: view.id, reviewId: review.id, fetcher: apiFetch })
      onChanged()
    } catch (failure) {
      setError(failure.message || 'Stopping the review failed')
    }
    setBusy(false)
  }

  const failed = review.status === 'failed'
  return (
    <div role={failed ? 'alert' : 'status'} style={{
      ...(review.active || found.length ? suggestionStyle : reviewStyle), maxWidth: '780px', margin: '0 auto 12px', boxSizing: 'border-box',
      color: failed ? 'var(--error)' : undefined,
    }}>
      <div style={{ ...rowStyle, marginTop: 0, alignItems: 'flex-start' }}>
        <span style={{ flex: 1, minWidth: 0 }}>{reviewSummary(review)}</span>
        {review.active
          ? <button type="button" onClick={stop} disabled={busy} style={smallButtonStyle}>{busy ? 'Stopping…' : 'Stop'}</button>
          : <button type="button" onClick={onDismiss} aria-label="Hide the review" title="Hide" style={{ ...smallButtonStyle, border: 'none', background: 'none' }}>✕</button>}
      </div>
      {review.status === 'done' && review.reason && <div style={{ marginTop: '4px', color: '#57606a' }}>{review.reason}</div>}
      {found.length > 0 && (
        <ul style={{ margin: '8px 0 0', paddingLeft: '18px' }}>
          {found.map((c, i) => (
            <li key={i} style={{ marginTop: i ? '6px' : 0 }}>
              {c.sectionId === c.otherSectionId
                ? <><SectionLink section={sections[c.sectionId]} /> says “{c.quote}” but also “{c.otherQuote}”.</>
                : <><SectionLink section={sections[c.sectionId]} /> says “{c.quote}”; <SectionLink section={sections[c.otherSectionId]} /> says “{c.otherQuote}”.</>}
              {c.reason && <span style={{ color: '#57606a' }}> {c.reason}</span>}
            </li>
          ))}
        </ul>
      )}
      {error && <div role="alert" style={alertStyle}>{error}</div>}
    </div>
  )
}

// Starts a review of every section for statements that disagree; its progress shows in the banner.
function ReviewButton({ documentId, review, disabled, onStarted }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  async function start() {
    setBusy(true)
    setError(null)
    try {
      await startReview({ apiBase: API_BASE, documentId, fetcher: apiFetch })
      onStarted()
    } catch (failure) {
      setError(failure.message || 'Starting the review failed')
    }
    setBusy(false)
  }
  const active = !!review?.active
  return (
    <>
      {error && <span role="alert" style={{ fontSize: '11px', color: 'var(--error)', maxWidth: '320px' }}>{error}</span>}
      <button
        type="button" onClick={start} disabled={disabled || busy || active} style={smallButtonStyle}
        title="Check every section for statements that disagree with another section"
      >{busy ? 'Starting…' : active ? 'Reviewing…' : 'Review'}</button>
    </>
  )
}

function DownloadButton({ documentId, title }) {
  const [state, setState] = useState('')
  async function download() {
    setState('downloading')
    try {
      const { blob, filename } = await fetchDocumentDocx({ apiBase: API_BASE, documentId, title, fetcher: apiFetch })
      saveBlob(filename, blob)
      setState('')
    } catch (error) {
      setState(error.message || 'Download failed')
    }
  }
  return (
    <>
      {state && state !== 'downloading' && <span role="alert" style={{ fontSize: '11px', color: 'var(--error)' }}>{state}</span>}
      <button type="button" onClick={download} disabled={state === 'downloading'} style={primaryButtonStyle}>
        {state === 'downloading' ? 'Preparing…' : 'Download Word'}
      </button>
    </>
  )
}

// The references and methods of the text shown. They come after the page, since citations are looked up in NASA's
// catalogue, and are read again when the text changes or `asked` does; the last ones stay until then, and after a failed read of the
// same text.
function useDocumentMethods(documentId, view, asked) {
  const [state, setState] = useState({ documentId: null, textKey: null, found: null, error: null })
  const [attempt, setAttempt] = useState(0)
  const textKey = documentTextKey(view)
  useEffect(() => {
    if (!textKey) return undefined
    let alive = true
    fetchDocumentMethods({ apiBase: API_BASE, documentId, fetcher: apiFetch })
      .then(found => { if (alive) setState({ documentId, textKey, found, error: null }) })
      .catch(error => {
        if (!alive) return
        const message = error.message || 'Loading the references and methods failed'
        setState(prev => ({ documentId, textKey, found: prev.textKey === textKey ? prev.found : null, error: message }))
      })
    return () => { alive = false }
  }, [documentId, textKey, asked, attempt])
  const mine = state.documentId === documentId
  return { found: mine ? state.found : null, error: mine ? state.error : null, retry: () => setAttempt(n => n + 1) }
}

// The page each contents entry is on in the Word file, or null. The server lays that file out to find them, so they
// come last, once the references and methods are shown; without them the contents have no numbers.
function useDocumentPages(documentId, view, asked, ready) {
  const [state, setState] = useState({ key: null, pages: null })
  const textKey = documentTextKey(view)
  useEffect(() => {
    if (!textKey || !ready) return undefined
    let alive = true
    fetchDocumentPages({ apiBase: API_BASE, documentId, fetcher: apiFetch })
      .then(pages => { if (alive) setState({ key: textKey, pages }) })
      .catch(() => { if (alive) setState({ key: textKey, pages: null }) })
    return () => { alive = false }
  }, [documentId, textKey, asked, ready])
  // Numbers of an earlier text are not shown: its pages may have moved.
  return state.key === textKey ? state.pages : null
}

/* A document in the centre pane: a bar with Refresh, Review and Download Word over the scrolling page. Review checks
   the sections for statements that disagree, leaving reviewer comments and drafting fixes; each section
   takes comments, can be rewritten from one in the background (fetching any data the comment needs, asking here
   when a run has a question), and shows suggested rewrites to accept or reject. */
export default function DocumentViewer({ documentId, title, mentions = 0 }) {
  const scrollRoot = useRef(null)
  const [nonce, setNonce] = useState(0)
  // A line per section saying how its last comment or rewrite went, kept across reloads.
  const [notes, setNotes] = useState({})
  const changed = useCallback((sectionId, note) => {
    setNotes(prev => ({ ...prev, [sectionId]: note }))
    setNonce(n => n + 1)
  }, [])
  const [loaded, setLoaded] = useState({ key: null, view: null, error: null, refreshes: 0 })
  const [refreshes, setRefreshes] = useState(0)
  // A chat reply naming this document, such as a revision, changes `mentions` and so reloads it.
  const key = `${documentId}:${nonce}:${mentions}`
  const loading = loaded.key !== key

  useEffect(() => {
    let alive = true
    fetchDocumentView({ apiBase: API_BASE, documentId, fetcher: apiFetch })
      .then(view => { if (alive) setLoaded({ key, view, error: null, refreshes }) })
      .catch(error => { if (alive) setLoaded(prev => ({ ...prev, key, error: error.message || 'Loading the document failed' })) })
    return () => { alive = false }
  }, [documentId, key, refreshes])

  const view = loaded.view?.id === documentId ? loaded.view : null
  // The refresh the page shown came from, so a refresh reads the rest once, for the text it brought.
  const methods = useDocumentMethods(documentId, view, loaded.refreshes)
  const pages = useDocumentPages(documentId, view, loaded.refreshes, !!methods.found)
  const reviewing = !loading && !!view?.review?.active
  const running = !loading && rewriteRunning(view)
  // The review whose banner the person hid; a newer review shows again.
  const [hiddenReview, setHiddenReview] = useState(null)
  const review = view?.review && view.review.id !== hiddenReview ? view.review : null

  // While a review or rewrite works on its own, the page reloads every so often to show how it is going.
  useEffect(() => {
    if (!running && !reviewing) return undefined
    const timer = setTimeout(() => setNonce(n => n + 1), reviewing ? REVIEW_POLL_MS : REWRITE_POLL_MS)
    return () => clearTimeout(timer)
  }, [running, reviewing, key])

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: '10px', padding: '8px 22px',
        borderBottom: '1px solid var(--border)', flexShrink: 0, background: 'var(--bg-card)',
      }}>
        <span style={{ fontSize: '11.5px', color: 'var(--text-muted)', flex: 1, minWidth: 0 }}>
          {loading ? 'Loading…' : updatedLabel(view?.updatedAt)}
        </span>
        <button type="button" onClick={() => { setNonce(n => n + 1); setRefreshes(n => n + 1) }} disabled={loading} style={smallButtonStyle}>Refresh</button>
        <ReviewButton documentId={documentId} review={view?.review} disabled={!view} onStarted={() => setNonce(n => n + 1)} />
        <DownloadButton documentId={documentId} title={view?.title || title} />
      </div>
      <div ref={scrollRoot} style={{ flex: 1, minHeight: 0, overflow: 'auto', padding: '22px', background: 'var(--bg-secondary)' }}>
        {loaded.error && !loading && <div role="alert" style={{ ...noticeStyle, maxWidth: '780px', margin: '0 auto 12px' }}>{loaded.error}</div>}
        {view && review && (
          <ReviewBanner key={review.id} view={view} onChanged={() => setNonce(n => n + 1)} onDismiss={() => setHiddenReview(review.id)} />
        )}
        {view && <DocumentBody view={view} methods={methods} pages={pages} scrollRoot={scrollRoot} notes={notes} onChanged={changed} loading={loading} />}
      </div>
    </div>
  )
}
