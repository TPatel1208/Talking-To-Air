import { useEffect, useRef, useState } from 'react'
import { apiFetch } from '../utils/apiFetch.js'
import { API_BASE } from '../config.js'
import { fetchDocumentDocx } from '../utils/documentDownload.js'
import {
  FIGURE_LOAD_MARGIN,
  fetchDocumentFigure,
  fetchDocumentView,
  findingSource,
  updatedLabel,
} from '../utils/documentView.js'
import { saveBlob } from '../utils/saveBlob.js'
import { smallButtonStyle } from '../utils/metadataUiHelpers.js'

const primaryButtonStyle = {
  ...smallButtonStyle,
  background: 'var(--teal)', borderColor: 'var(--teal)', color: '#fff', fontWeight: 700,
}

const paperStyle = {
  maxWidth: '780px', margin: '0 auto', background: '#fff', color: '#1f2328',
  border: '1px solid var(--border)', borderRadius: '10px', boxShadow: 'var(--shadow-sm)',
  padding: '36px 44px 48px', fontSize: '14px', lineHeight: 1.6,
  // The app font turns "(c)" into a copyright sign; panel labels must stay as written.
  fontVariantLigatures: 'none', fontFeatureSettings: '"calt" 0, "liga" 0',
}

const noticeStyle = {
  background: '#F2F2F2', border: '1px solid #BFBFBF', borderRadius: '6px',
  padding: '8px 12px', margin: '10px 0', fontSize: '13px', color: '#404040',
}

const captionStyle = { fontSize: '12.5px', color: '#404040', margin: '6px 0 18px', lineHeight: 1.5 }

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
      content = <mark title="Typed by the writer, not drawn from a finding" style={unverifiedStyle}>{content}</mark>
    }
    return <span key={i}>{content}</span>
  })
}

function FigurePanels({ figure, panels }) {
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
    </div>
  )
}

// A figure's pictures are fetched once, when it comes within about a screen of the visible pane; Retry asks again.
function FigureBlock({ documentId, sectionId, version, figure, scrollRoot }) {
  const ref = useRef(null)
  const [attempt, setAttempt] = useState(0)
  const [state, setState] = useState({ attempt: -1, panels: null, error: null })
  const drawable = figure.index >= 0 && figure.panels.some(p => !p.problem)

  useEffect(() => {
    const element = ref.current
    if (!element || !drawable) return undefined
    let alive = true
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return
      observer.disconnect()
      fetchDocumentFigure({ apiBase: API_BASE, documentId, sectionId, index: figure.index, version, fetcher: apiFetch })
        .then(found => { if (alive) setState({ attempt, panels: found.panels, error: null }) })
        .catch(error => { if (alive) setState({ attempt, panels: null, error: error.message || 'Drawing the figure failed' }) })
    }, { root: scrollRoot?.current || null, rootMargin: FIGURE_LOAD_MARGIN })
    observer.observe(element)
    return () => { alive = false; observer.disconnect() }
  }, [documentId, sectionId, version, figure.index, drawable, scrollRoot, attempt])

  const settled = state.attempt === attempt
  const error = settled ? state.error : null
  const placeholder = !state.panels && drawable && !error
  return (
    <figure ref={ref} style={{ margin: '18px 0 0' }}>
      {error
        ? (
          <div style={{ ...noticeStyle, display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ flex: 1 }}>{error}</span>
            <button type="button" onClick={() => setAttempt(n => n + 1)} style={smallButtonStyle}>Retry</button>
          </div>
        )
        : (
          <div style={placeholder ? { minHeight: '240px' } : undefined}>
            <FigurePanels figure={figure} panels={state.panels} />
          </div>
        )}
      <figcaption style={captionStyle}>{figure.caption}</figcaption>
    </figure>
  )
}

function TableBlock({ table }) {
  const cell = { border: '1px solid #7f7f7f', padding: '3px 6px', fontSize: '11.5px', whiteSpace: 'nowrap' }
  const head = { ...cell, background: '#D9D9D9', position: 'sticky', top: 0 }
  return (
    <div style={{ margin: '18px 0' }}>
      <div style={{ ...captionStyle, margin: '0 0 6px' }}>{table.caption}</div>
      {table.problem ? <div style={noticeStyle}>{table.problem}</div> : (
        <div style={{ maxHeight: '420px', overflow: 'auto', border: '1px solid var(--border)' }}>
          <table style={{ borderCollapse: 'collapse', width: '100%' }}>
            <thead>
              <tr>{table.headers.map((h, i) => <th key={i} style={{ ...head, fontWeight: 700 }}>{h}</th>)}</tr>
              {table.units && (
                <tr>{table.units.map((u, i) => <th key={i} style={{ ...head, top: '22px', fontWeight: 400, fontStyle: 'italic' }}>{u}</th>)}</tr>
              )}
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

function Block({ block, documentId, sectionId, version, scrollRoot }) {
  switch (block.type) {
    case 'heading': {
      const Tag = `h${Math.min(block.level + 2, 6)}`
      return <Tag style={{ margin: '18px 0 6px', fontSize: block.level <= 1 ? '16px' : '14.5px' }}><Inlines nodes={block.content} /></Tag>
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
      return <FigureBlock documentId={documentId} sectionId={sectionId} version={version} figure={block} scrollRoot={scrollRoot} />
    case 'table':
      return <TableBlock table={block} />
    case 'gap':
      return (
        <div style={{ ...noticeStyle, background: '#FFF2CC', borderColor: '#E0C46C' }}>
          <strong>Missing: </strong>{block.missing} <em>{block.reason}</em>
        </div>
      )
    case 'notice':
      return <div style={noticeStyle}>{block.text}</div>
    default:
      return null
  }
}

function DocumentBody({ view, scrollRoot }) {
  return (
    <article style={paperStyle}>
      <h1 style={{ fontSize: '24px', margin: '0 0 22px', lineHeight: 1.25 }}>{view.title}</h1>
      {view.sections.map(section => (
        <section key={section.id} style={{ marginBottom: '22px' }}>
          <h2 style={{ fontSize: '18px', margin: '22px 0 10px' }}>{section.number} {section.title}</h2>
          {section.blocks.map((block, i) => (
            <Block key={i} block={block} documentId={view.id} sectionId={section.id} version={section.version} scrollRoot={scrollRoot} />
          ))}
          {section.notice && <div style={noticeStyle}>{section.notice}</div>}
        </section>
      ))}
    </article>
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

/* A document read-only in the centre pane: a bar with Refresh and Download Word over the scrolling page. */
export default function DocumentViewer({ documentId, title }) {
  const scrollRoot = useRef(null)
  const [nonce, setNonce] = useState(0)
  const [loaded, setLoaded] = useState({ key: null, view: null, error: null })
  const key = `${documentId}:${nonce}`
  const loading = loaded.key !== key

  useEffect(() => {
    let alive = true
    fetchDocumentView({ apiBase: API_BASE, documentId, fetcher: apiFetch })
      .then(view => { if (alive) setLoaded({ key, view, error: null }) })
      .catch(error => { if (alive) setLoaded(prev => ({ key, view: prev.view, error: error.message || 'Loading the document failed' })) })
    return () => { alive = false }
  }, [documentId, key])

  const view = loaded.view?.id === documentId ? loaded.view : null
  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: '10px', padding: '8px 22px',
        borderBottom: '1px solid var(--border)', flexShrink: 0, background: 'var(--bg-card)',
      }}>
        <span style={{ fontSize: '11.5px', color: 'var(--text-muted)', flex: 1, minWidth: 0 }}>
          {loading ? 'Loading…' : updatedLabel(view?.updatedAt)}
        </span>
        <button type="button" onClick={() => setNonce(n => n + 1)} disabled={loading} style={smallButtonStyle}>Refresh</button>
        <DownloadButton documentId={documentId} title={view?.title || title} />
      </div>
      <div ref={scrollRoot} style={{ flex: 1, minHeight: 0, overflow: 'auto', padding: '22px', background: 'var(--bg-secondary)' }}>
        {loaded.error && !loading && <div role="alert" style={{ ...noticeStyle, maxWidth: '780px', margin: '0 auto 12px' }}>{loaded.error}</div>}
        {view && <DocumentBody key={loaded.key} view={view} scrollRoot={scrollRoot} />}
      </div>
    </div>
  )
}
