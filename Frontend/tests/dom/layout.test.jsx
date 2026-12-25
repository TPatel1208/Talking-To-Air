import { act, render, screen, within } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigate } from 'react-router'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// The shell renders with its data hooks stubbed and every request answered
// locally, so nothing reaches a server or a model.
const fixtures = vi.hoisted(() => {
  const table = { id: 'a1', type: 'table', title: 'Monitor readings, Houston', columns: [], rows: [] }
  return {
    table,
    loading: false,
    switchSession: vi.fn(),
    newSession: vi.fn(),
    documents: [{ id: 'd1', title: 'July NO2 report', updated_at: '2026-12-01T00:00:00Z' }],
    messages: [
      { role: 'user', content: 'Show NO2 over Houston and list the monitors.' },
      { role: 'assistant', content: 'Here is the monitor table.', charts: [], artifacts: [table] },
    ],
  }
})

vi.mock('../../src/hooks/useChat', () => ({
  useChat: () => ({
    messages: fixtures.messages,
    loading: fixtures.loading,
    error: null,
    historyError: null,
    threadId: 't1',
    sessions: [{ id: 't1', title: 'NO2 over Houston' }, { id: 't2', title: 'Smoke extent' }],
    hasMoreSessions: false,
    loadMoreSessions: vi.fn(),
    turnStatus: {},
    turnsDone: 0,
    sendMessage: vi.fn(),
    newSession: fixtures.newSession,
    switchSession: fixtures.switchSession,
    reloadSession: vi.fn(),
    retryHistory: vi.fn(),
    deleteSession: vi.fn(),
    stopTurn: vi.fn(),
    detach: vi.fn(),
    clearError: vi.fn(),
  }),
}))
vi.mock('../../src/hooks/useJobs', () => ({
  useJobs: () => ({ jobs: [], error: null, fetchJobs: vi.fn(), applyJobProgress: vi.fn(), cancelJob: vi.fn() }),
}))
vi.mock('../../src/hooks/useRuns', () => ({
  useRuns: () => ({ runs: [], error: null, fetchRuns: vi.fn(), cancelRun: vi.fn() }),
}))
vi.mock('../../src/hooks/useDiscovery', () => ({
  useDiscovery: () => ({
    query: '', setQuery: vi.fn(), location: '', setLocation: vi.fn(), timeRange: {}, setTimeRange: vi.fn(),
    results: [], loading: false, error: null, previews: {}, coverages: {}, granules: {}, inventories: {},
    search: vi.fn(), preview: vi.fn(), checkCoverage: vi.fn(), inspectGranules: vi.fn(), inspectVariables: vi.fn(),
  }),
}))
vi.mock('../../src/utils/apiFetch.js', async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: vi.fn(async (url) => {
    const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
    if (String(url).endsWith('/documents')) return json(fixtures.documents)
    return json({ detail: 'Not found' }, 404)
  }),
}))

const { AuthenticatedApp } = await import('../../src/App.jsx')

// Shows the router's current path, so tests can read what a link points at.
function CurrentPath() {
  return <output aria-label="Current path">{useLocation().pathname}</output>
}

function renderShell(path = '/chat/t1') {
  const user = userEvent.setup()
  render(
    <MemoryRouter initialEntries={[path]}>
      <AuthenticatedApp user={{ email: 'tester@example.test' }} onLogout={vi.fn()} />
      <CurrentPath />
    </MemoryRouter>,
  )
  return user
}

const currentPath = () => screen.getByRole('status', { name: 'Current path' }).textContent

beforeEach(() => {
  fixtures.loading = false
  window.localStorage.clear()
  fixtures.switchSession.mockClear()
  fixtures.newSession.mockClear()
})

const composer = () => screen.queryByPlaceholderText(/ask about air quality data/i)
const pane = () => screen.queryByRole('button', { name: 'Close panel' })

describe('artifact pane', () => {

  it('opens from an output card in the chat and closes with X', async () => {
    const user = renderShell()
    expect(pane()).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Open Monitor readings, Houston' }))
    expect(pane()).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Open Monitor readings, Houston' })).toHaveAttribute('aria-pressed', 'true')

    await user.click(pane())
    expect(pane()).not.toBeInTheDocument()
  })

  it('opens from the sidebar Artifacts tab', async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Artifacts' }))

    const rows = screen.getAllByRole('button', { name: 'Open Monitor readings, Houston' })
    expect(rows).toHaveLength(2)
    await user.click(rows[0])
    expect(pane()).toBeInTheDocument()
    for (const row of screen.getAllByRole('button', { name: 'Open Monitor readings, Houston' })) {
      expect(row).toHaveAttribute('aria-pressed', 'true')
    }
  })

  it('opens a document from the Documents tab and widens over the chat', async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Documents' }))
    await screen.findByText('July NO2 report')
    await user.click(screen.getByRole('button', { name: 'Open July NO2 report' }))

    expect(pane()).toBeInTheDocument()
    expect(composer()).toBeVisible()

    await user.click(screen.getByRole('button', { name: 'Widen panel' }))
    expect(composer()).not.toBeVisible()
    expect(screen.getByRole('button', { name: 'Narrow panel' })).toHaveAttribute('aria-pressed', 'true')

    await user.click(screen.getByRole('button', { name: 'Narrow panel' }))
    expect(composer()).toBeVisible()
  })

  it('keeps the chat draft while widened', async () => {
    const user = renderShell()
    await user.type(composer(), 'compare with June')
    await user.click(screen.getByRole('button', { name: 'Open Monitor readings, Houston' }))
    await user.click(screen.getByRole('button', { name: 'Widen panel' }))
    await user.click(screen.getByRole('button', { name: 'Narrow panel' }))
    expect(composer()).toHaveValue('compare with June')
  })
})

describe('right panel', () => {

  it('shows one of Discover and Jobs at a time', async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Jobs' }))
    expect(screen.getByText('No retrievals yet')).toBeInTheDocument()
    expect(screen.queryByText('Discover datasets')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Discover' }))
    expect(screen.getByText('Discover datasets')).toBeInTheDocument()
    expect(screen.queryByText('No retrievals yet')).not.toBeInTheDocument()
  })

  it('folds to its rail when the artifact pane opens', async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Jobs' }))
    expect(screen.queryByRole('button', { name: 'Open Jobs' })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Open Monitor readings, Houston' }))
    expect(pane()).toBeInTheDocument()
    expect(screen.queryByText('No retrievals yet')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Open Jobs' })).toBeInTheDocument()

    // Reopened by hand, it stays beside the pane.
    await user.click(screen.getByRole('button', { name: 'Open Jobs' }))
    expect(screen.getByText('No retrievals yet')).toBeInTheDocument()
    expect(pane()).toBeInTheDocument()
  })
})

describe('chat search', () => {
  it('filters the chat list by title', async () => {
    const user = renderShell()
    const search = screen.getByRole('searchbox', { name: 'Search chats' })
    const sidebar = search.parentElement
    await user.type(search, 'smoke')
    expect(within(sidebar).getByText('Smoke extent')).toBeInTheDocument()
    expect(within(sidebar).queryByText('NO2 over Houston')).not.toBeInTheDocument()
  })
})

describe('links', () => {
  it('a chat link becomes the chat restored on load', () => {
    renderShell('/chat/t2')
    expect(window.localStorage.getItem('tta.activeThreadId')).toBe('t2')
  })

  it('picking a chat in the sidebar follows its link', async () => {
    const user = renderShell('/chat/t1')
    await user.click(screen.getByText('Smoke extent'))
    expect(currentPath()).toBe('/chat/t2')
    expect(fixtures.switchSession).toHaveBeenCalledWith('t2')
  })

  it('a document link opens that document in the pane', async () => {
    const user = renderShell('/chat/t1/document/d1')
    expect(pane()).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Documents' }))
    await screen.findByText('July NO2 report')
    expect(screen.getByRole('button', { name: 'Open July NO2 report' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('opening and closing a document moves the link with it', async () => {
    const user = renderShell('/chat/t1')
    await user.click(screen.getByRole('button', { name: 'Documents' }))
    await screen.findByText('July NO2 report')
    await user.click(screen.getByRole('button', { name: 'Open July NO2 report' }))
    expect(currentPath()).toBe('/chat/t1/document/d1')
    expect(screen.getByRole('button', { name: 'Open July NO2 report' })).toHaveAttribute('aria-pressed', 'true')

    await user.click(pane())
    expect(pane()).not.toBeInTheDocument()
    expect(currentPath()).toBe('/chat/t1')
  })

  it('opening a chart while a document is linked drops the document from the link', async () => {
    const user = renderShell('/chat/t1/document/d1')
    await user.click(screen.getByRole('button', { name: 'Open Monitor readings, Houston' }))
    expect(currentPath()).toBe('/chat/t1')
    expect(pane()).toBeInTheDocument()
  })

  it('New chat goes to the empty link', async () => {
    const user = renderShell('/chat/t1')
    await user.click(screen.getByRole('button', { name: /new chat/i }))
    expect(currentPath()).toBe('/')
    expect(fixtures.newSession).toHaveBeenCalled()
  })
})

describe('history', () => {
  it('Back after closing a document opens it again, and Back once more closes it', async () => {
    const user = userEvent.setup()
    let navigateTo
    function Grab() {
      navigateTo = useNavigate()
      return null
    }
    render(
      <MemoryRouter initialEntries={['/chat/t1']}>
        <AuthenticatedApp user={{ email: 'tester@example.test' }} onLogout={vi.fn()} />
        <CurrentPath />
        <Grab />
      </MemoryRouter>,
    )
    await user.click(screen.getByRole('button', { name: 'Documents' }))
    await screen.findByText('July NO2 report')
    await user.click(screen.getByRole('button', { name: 'Open July NO2 report' }))
    await user.click(pane())
    expect(currentPath()).toBe('/chat/t1')

    await act(() => navigateTo(-1))
    expect(currentPath()).toBe('/chat/t1/document/d1')
    expect(pane()).toBeInTheDocument()

    await act(() => navigateTo(-1))
    expect(currentPath()).toBe('/chat/t1')
    expect(pane()).not.toBeInTheDocument()
  })
})

describe('narrow window', () => {
  // Too narrow for the sidebar, the chat and the pane side by side.
  const narrow = () => vi.spyOn(window, 'innerWidth', 'get').mockReturnValue(800)

  it('an output the user opens takes the centre, and Narrow brings the chat back', async () => {
    narrow()
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Monitor readings, Houston' }))
    expect(pane()).toBeInTheDocument()
    expect(composer()).not.toBeVisible()

    await user.click(screen.getByRole('button', { name: 'Narrow panel' }))
    expect(composer()).toBeVisible()
  })

  it('an output a finishing turn opens stays beside the chat', () => {
    narrow()
    fixtures.loading = true
    const onLogout = vi.fn()
    const app = () => (
      <MemoryRouter initialEntries={['/chat/t1']}>
        <AuthenticatedApp user={{ email: 'tester@example.test' }} onLogout={onLogout} />
      </MemoryRouter>
    )
    const { rerender } = render(app())
    expect(pane()).not.toBeInTheDocument()

    fixtures.loading = false
    rerender(app())
    expect(pane()).toBeInTheDocument()
    expect(composer()).toBeVisible()
  })

  it('a wide window keeps the chat beside the pane', async () => {
    vi.spyOn(window, 'innerWidth', 'get').mockReturnValue(1440)
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Monitor readings, Houston' }))
    expect(composer()).toBeVisible()
  })
})
