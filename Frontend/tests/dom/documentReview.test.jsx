import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// The document view with every request answered locally: `state.review` is what /view reports as the latest
// review, and POST /review starts one.
const state = vi.hoisted(() => ({ review: null, sent: [] }))

const paragraph = text => ({ type: 'paragraph', content: [{ type: 'text', text }] })
const conflict = {
  section_id: 's1', other_section_id: 's2', quote: 'on June 7', other_quote: 'on June 6',
  reason: 'The two sections give different arrival dates.', comment_id: 'c1', rewrite_id: null, note: null,
}

function view() {
  return {
    id: 'doc_1', title: 'Smoke report', updated_at: '2026-12-19T10:00:00Z',
    sections: [
      {
        id: 's1', number: 1, title: 'Introduction', version: 1, written: true, blocks: [paragraph('Smoke arrived on June 7.')],
        comments: state.review?.status === 'done'
          ? [{ id: 'c1', body: 'This section says "on June 7".', category: 'inconsistent', author_kind: 'reviewer', status: 'open' }]
          : [],
        suggestions: [], rewrite: null,
      },
      {
        id: 's2', number: 2, title: 'Results', version: 1, written: true, blocks: [paragraph('Smoke arrived on June 6.')],
        comments: [], suggestions: [], rewrite: null,
      },
    ],
    review: state.review,
  }
}

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

vi.mock('../../src/utils/apiFetch.js', async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: vi.fn(async (url, options) => {
    const path = String(url)
    state.sent.push([options?.method || 'GET', path])
    if (path.endsWith('/review')) {
      state.review = { id: 'rvw_1', status: 'reviewing', reason: null, conflicts: [] }
      return json(state.review, 202)
    }
    if (path.endsWith('/cancel')) {
      state.review = { ...state.review, status: 'cancelled' }
      return json(state.review)
    }
    return json(view())
  }),
}))

const { default: DocumentViewer } = await import('../../src/components/DocumentViewer.jsx')

describe('reviewing a document', () => {
  beforeEach(() => {
    state.review = null
    state.sent = []
  })

  it('starts a review from the bar, shows it under way, and stops it', async () => {
    const user = userEvent.setup()
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)
    await user.click(await screen.findByRole('button', { name: 'Review' }))

    expect(state.sent).toContainEqual(['POST', expect.stringMatching(/\/documents\/doc_1\/review$/)])
    expect(await screen.findByText(/Reviewing the sections for statements that disagree/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reviewing…' })).toBeDisabled()

    await user.click(screen.getByRole('button', { name: 'Stop' }))
    expect(state.sent).toContainEqual(['POST', expect.stringMatching(/\/documents\/doc_1\/reviews\/rvw_1\/cancel$/)])
    expect(await screen.findByText('Review stopped. Any comments it left stay.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Review' })).toBeEnabled()
  })

  it('lists what a finished review found and marks its comments, until hidden', async () => {
    state.review = { id: 'rvw_1', status: 'done', reason: null, conflicts: [conflict] }
    const user = userEvent.setup()
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)

    const banner = (await screen.findByText(/Review found 1 disagreement/)).closest('[role="status"]')
    expect(within(banner).getByRole('button', { name: '1 Introduction' })).toBeInTheDocument()
    expect(within(banner).getByRole('button', { name: '2 Results' })).toBeInTheDocument()
    expect(banner).toHaveTextContent('says “on June 7”')
    expect(screen.getByText('Reviewer')).toBeInTheDocument()
    expect(screen.getByText('Disagrees with another section')).toBeInTheDocument()

    await user.click(within(banner).getByRole('button', { name: 'Hide the review' }))
    await waitFor(() => expect(screen.queryByText(/Review found 1 disagreement/)).not.toBeInTheDocument())
    expect(screen.getByText('Reviewer')).toBeInTheDocument()
  })

  it('shows a disagreement within one section, and why others were left out', async () => {
    state.review = {
      id: 'rvw_1', status: 'done', reason: '1 disagreement was left out because the reviewer\'s quotes could not be matched to the text.',
      conflicts: [{ ...conflict, other_section_id: 's1', other_quote: 'on July 17' }],
    }
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)
    const banner = (await screen.findByText(/Review found 1 disagreement/)).closest('[role="status"]')
    expect(banner).toHaveTextContent('1 Introduction says “on June 7” but also “on July 17”.')
    expect(banner).toHaveTextContent('could not be matched to the text')
  })

  it('says when nothing new was raised', async () => {
    state.review = { id: 'rvw_1', status: 'done', reason: '1 disagreement was already raised by an earlier review.', conflicts: [] }
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)
    expect(await screen.findByText('Review finished: no new disagreements raised.')).toBeInTheDocument()
    expect(screen.getByText('1 disagreement was already raised by an earlier review.')).toBeInTheDocument()
  })

  it('says why a review failed', async () => {
    state.review = { id: 'rvw_1', status: 'failed', reason: 'The reviewer could not be reached, so nothing was checked.', conflicts: [] }
    render(<DocumentViewer documentId="doc_1" title="Smoke report" />)
    expect(await screen.findByRole('alert')).toHaveTextContent('The reviewer could not be reached')
  })
})
