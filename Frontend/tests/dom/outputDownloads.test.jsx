import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { MemoryRouter } from 'react-router'

// The shell renders with its data hooks stubbed and every request answered
// locally; the archive route fails, to show its error.
const fixtures = vi.hoisted(() => {
  const RUN_A = 'a'.repeat(32)
  const RUN_B = 'b'.repeat(32)
  const RUN_C = 'c'.repeat(32)
  const table = (id, title, runId) => ({ id, type: 'table', title, columns: [], rows: [], run_id: runId })
  return {
    RUN_A,
    fetched: [],
    messages: [],
    reply: {
      role: 'assistant',
      content: 'Here are the monitors.',
      charts: [],
      artifacts: [table('t1', 'Houston monitors', RUN_A), table('t2', 'Dallas monitors', RUN_B)],
      results: [
        { run_id: RUN_A, status: 'done' },
        { run_id: RUN_B, status: 'failed' },
        { run_id: RUN_C, status: 'done' },
      ],
    },
  }
})

vi.mock('../../src/hooks/useChat', () => ({
  useChat: () => ({
    messages: fixtures.messages, loading: false, error: null, historyError: null, threadId: 't1',
    sessions: [{ id: 't1', title: 'Monitors' }], hasMoreSessions: false, loadMoreSessions: vi.fn(),
    turnStatus: {}, turnsDone: 0, sendMessage: vi.fn(), newSession: vi.fn(), switchSession: vi.fn(),
    reloadSession: vi.fn(), retryHistory: vi.fn(), deleteSession: vi.fn(), stopTurn: vi.fn(),
    detach: vi.fn(), clearError: vi.fn(),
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
    fixtures.fetched.push(String(url))
    const status = String(url).endsWith('/documents') ? 200 : 410
    const body = status === 200 ? [] : { detail: 'This result has expired.' }
    return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
  }),
}))

const { AuthenticatedApp } = await import('../../src/App.jsx')

function renderShell() {
  const user = userEvent.setup()
  render(
    <MemoryRouter initialEntries={['/chat/t1']}>
      <AuthenticatedApp user={{ email: 'tester@example.test' }} onLogout={vi.fn()} />
    </MemoryRouter>,
  )
  return user
}

const paneDownload = () => screen.getByRole('button', { name: 'Download' })

beforeEach(() => {
  window.localStorage.clear()
  fixtures.fetched.length = 0
  fixtures.messages.splice(0, fixtures.messages.length, { role: 'user', content: 'Show the monitors.' }, fixtures.reply)
})

describe('result downloads', () => {
  it('a result with a card downloads from the pane once that card is open, not from the chat', async () => {
    const user = renderShell()
    // Only the result no card shows has a card of its own under the reply.
    expect(screen.getAllByRole('button', { name: 'Download Full result' })).toHaveLength(1)

    await user.click(screen.getByRole('button', { name: 'Open Houston monitors' }))
    await user.click(paneDownload())
    expect(screen.getAllByRole('menuitem').map(item => item.getAttribute('aria-label'))).toEqual(['CSV', 'Full result'])
    expect(screen.getAllByRole('button', { name: 'Download Full result' })).toHaveLength(1)
  })

  it("fetches the open output's archive and shows a failure in the pane", async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Houston monitors' }))
    await user.click(paneDownload())
    await user.click(screen.getByRole('menuitem', { name: 'Full result' }))
    expect(fixtures.fetched.at(-1)).toContain(`/result/${fixtures.RUN_A}/export.zip`)
    expect(await screen.findByRole('alert')).toHaveTextContent('This result has expired.')
  })

  it('an output whose result did not finish offers only its own file, saved in one click', async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Dallas monitors' }))
    await user.click(paneDownload())
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
    expect(fixtures.fetched.at(-1)).toContain('/artifacts/t2/csv')
  })
})
