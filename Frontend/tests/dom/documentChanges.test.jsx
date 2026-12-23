import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// The document view with pending structural changes: `state.changes` is what /view reports, and `state.refuse`
// makes the next accept answer 409.
const state = vi.hoisted(() => ({ changes: [], sent: [], refuse: null }))

const paragraph = text => ({ type: 'paragraph', content: [{ type: 'text', text }] })
const section = (id, key, number, title, body) => ({
  id, key, number, title, version: 1, written: true, blocks: [paragraph(body)], comments: [], suggestions: [], rewrite: null,
})
const change = (id, kind, extra) => ({
  id, kind, section_key: 's1', section_title: 'Introduction', after_key: null, after_title: null, title: null,
  request: 'tidy the report', created_at: '2026-12-19T10:00:00Z', ...extra,
})

function view() {
  return {
    id: 'doc_1', title: 'Smoke report', updated_at: '2026-12-19T10:00:00Z',
    sections: [section('a', 's1', 1, 'Introduction', 'First text.'), section('b', 's2', 2, 'Results', 'Second text.')],
    changes: state.changes, review: null,
  }
}

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

vi.mock('../../src/utils/apiFetch.js', async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: vi.fn(async (url, options) => {
    const path = String(url)
    state.sent.push([options?.method || 'GET', path])
    if (path.endsWith('/accept') && state.refuse) return json({ detail: state.refuse }, 409)
    if (path.endsWith('/accept') || path.endsWith('/reject')) {
      state.changes = state.changes.filter(c => !path.includes(`/changes/${c.id}/`))
      return json({})
    }
    return json(view())
  }),
}))

const { default: DocumentViewer } = await import('../../src/components/DocumentViewer.jsx')

describe('pending structural changes', () => {
  beforeEach(() => {
    state.changes = []
    state.sent = []
    state.refuse = null
  })

  it('shows a banner for each kind of change on its section', async () => {
    state.changes = [
      change('c1', 'remove'),
      change('c2', 'rename', { title: 'Overview' }),
      change('c3', 'move', { section_key: 's2', section_title: 'Results', after_key: 's1', after_title: 'Introduction' }),
      change('c4', 'move', { section_key: 's1', after_key: null }),
    ]
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)
    expect(await screen.findByText('Proposed: remove this section')).toBeInTheDocument()
    expect(screen.getByText('Proposed title: Overview')).toBeInTheDocument()
    expect(screen.getByText('Proposed: move after Introduction')).toBeInTheDocument()
    expect(screen.getByText('Proposed: move to the top')).toBeInTheDocument()
    expect(screen.getByText('Proposed: remove this section').closest('[title]')).toHaveAttribute('title', 'tidy the report')
  })

  it('reloads when a chat reply names the open document again', async () => {
    const { rerender } = render(<DocumentViewer documentId="doc_1" title="Smoke report" mentions={1} />)
    await screen.findByText('First text.')
    expect(screen.queryByText('Proposed: remove this section')).not.toBeInTheDocument()
    state.changes = [change('c1', 'remove')]
    rerender(<DocumentViewer documentId="doc_1" title="Smoke report" mentions={2} />)
    expect(await screen.findByText('Proposed: remove this section')).toBeInTheDocument()
  })

  it('shows a new section after its anchor and accepts it, then reloads', async () => {
    state.changes = [change('c1', 'add', {
      section_key: 's3', section_title: 'Monitoring', after_key: 's1', after_title: 'Introduction',
      section: section('c', 's3', 0, 'Monitoring', 'Draft monitoring text.'),
    })]
    const user = userEvent.setup()
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)
    const label = await screen.findByText('Proposed new section')
    const panel = label.closest('[title]')
    expect(within(panel).getByText('Draft monitoring text.')).toBeInTheDocument()
    const order = screen.getAllByRole('heading', { level: 2 }).map(h => h.textContent)
    expect(order).toEqual(['Contents', '1 Introduction', 'Monitoring', '2 Results'])

    await user.click(within(panel).getByRole('button', { name: 'Accept' }))
    expect(state.sent).toContainEqual(['POST', expect.stringMatching(/\/documents\/doc_1\/changes\/c1\/accept$/)])
    await waitFor(() => expect(screen.queryByText('Proposed new section')).not.toBeInTheDocument())
  })

  it('rejects a change and shows a refusal inline', async () => {
    state.changes = [change('c1', 'remove')]
    const user = userEvent.setup()
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)
    const banner = (await screen.findByText('Proposed: remove this section')).closest('[title]')

    state.refuse = 'That section is being edited; try again when done.'
    await user.click(within(banner).getByRole('button', { name: 'Accept' }))
    expect(await within(banner).findByRole('alert')).toHaveTextContent('being edited')

    await user.click(within(banner).getByRole('button', { name: 'Reject' }))
    expect(state.sent).toContainEqual(['POST', expect.stringMatching(/\/changes\/c1\/reject$/)])
    await waitFor(() => expect(screen.queryByText('Proposed: remove this section')).not.toBeInTheDocument())
  })
})
