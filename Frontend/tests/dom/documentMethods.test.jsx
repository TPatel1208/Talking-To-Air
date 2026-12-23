import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// The document view with /view and /methods answered locally; `state.failing` makes /methods fail.
const state = vi.hoisted(() => ({ failing: false, methods: 0, pages: 0, view: null }))
const words = text => [{ type: 'text', text }]
const VIEW = {
  id: 'doc_1', title: 'Ozone report', updated_at: '2026-12-23T10:00:00Z',
  sections: [{
    id: 's1', number: 1, title: 'Results', version: 1, written: true, comments: [], suggestions: [], rewrite: null,
    blocks: [{ type: 'table', number: 1, caption: 'Table 1. Days above, in full.', entry: 'Table 1. Days above.', headers: [], rows: [] }],
  }],
}
const METHODS = {
  references: { title: 'References', items: [{ number: 1, text: 'US EPA. Air Quality System.' }], notice: null },
  methods: { title: 'Appendix A. Methods', blocks: [
    { type: 'heading', level: 2, content: words('Data sources') },
    { type: 'list', ordered: false, items: [[words('EPA AQS [1].')]] },
  ] },
}
const PAGES = {
  contents: [{ text: '1 Results', page: 2 }, { text: 'References', page: 3 }, { text: 'Appendix A. Methods', page: 4 }, { text: 'Data sources', page: 4 }],
  figures: [], tables: [{ text: 'Table 1. Days above.', page: 2 }],
}
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

vi.mock('../../src/utils/apiFetch.js', async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: vi.fn(async url => {
    if (String(url).endsWith('/contents')) { state.pages += 1; return state.failing ? json({}, 500) : json(state.numbers) }
    if (!String(url).endsWith('/methods')) return json(state.view)
    state.methods += 1
    return state.failing ? json({ detail: 'Methods are down' }, 500) : json(METHODS)
  }),
}))

const { default: DocumentViewer } = await import('../../src/components/DocumentViewer.jsx')

describe('the parts the Word file adds round the sections', () => {
  beforeEach(() => { Object.assign(state, { failing: false, methods: 0, pages: 0, view: VIEW, numbers: PAGES }) })

  it('shows the contents, lists, references and methods, and goes to an entry', async () => {
    render(<DocumentViewer documentId="doc_1" title="Ozone report" />)
    expect(await screen.findByText('US EPA. Air Quality System.')).toBeInTheDocument()
    expect(screen.getByText('EPA AQS [1].')).toBeInTheDocument()
    const contents = screen.getByRole('navigation', { name: 'Contents' })
    await waitFor(() => expect(within(contents).getAllByRole('button').map(b => b.textContent)).toEqual([
      '1 Results2', 'References3', 'Appendix A. Methods4', 'Data sources4',
    ]))
    expect(within(screen.getByRole('navigation', { name: 'List of tables' })).getByRole('button')).toHaveTextContent('Table 1. Days above.')
    expect(screen.queryByRole('navigation', { name: 'List of figures' })).not.toBeInTheDocument()

    const target = screen.getByRole('heading', { name: 'Data sources' })
    target.scrollIntoView = vi.fn()
    await userEvent.setup().click(within(contents).getByRole('button', { name: /Data sources/ }))
    expect(target.scrollIntoView).toHaveBeenCalled()
    expect(state.methods).toBe(1)
  })

  it('reads the numbers once more for a refresh that brings a new title', async () => {
    render(<DocumentViewer documentId="doc_1" title="Ozone report" />)
    await screen.findByRole('button', { name: /1 Results.*2/ })
    state.view = { ...VIEW, sections: [{ ...VIEW.sections[0], title: 'Findings' }] }
    state.numbers = { ...PAGES, contents: [{ text: '1 Findings', page: 5 }, ...PAGES.contents.slice(1)] }
    await userEvent.setup().click(screen.getByRole('button', { name: 'Refresh' }))
    expect(await screen.findByRole('button', { name: /1 Findings.*5/ })).toBeInTheDocument()
    expect([state.methods, state.pages]).toEqual([2, 2])
  })

  it('keeps the references shown when reading them again fails', async () => {
    render(<DocumentViewer documentId="doc_1" title="Ozone report" />)
    await screen.findByText('US EPA. Air Quality System.')
    state.failing = true
    await userEvent.setup().click(screen.getByRole('button', { name: 'Refresh' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Methods are down')
    expect(screen.getByText('US EPA. Air Quality System.')).toBeInTheDocument()
  })

  it('keeps the document when they fail, and tries again when asked', async () => {
    state.failing = true
    render(<DocumentViewer documentId="doc_1" title="Ozone report" />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Methods are down')
    expect(screen.getByText('Table 1. Days above, in full.')).toBeInTheDocument()
    state.failing = false
    await userEvent.setup().click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByText('US EPA. Air Quality System.')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })
})
