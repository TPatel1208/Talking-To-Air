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

const paneDownload = () => screen.queryByRole('button', { name: 'Download result' })

beforeEach(() => {
  window.localStorage.clear()
  fixtures.fetched.length = 0
  fixtures.messages.splice(0, fixtures.messages.length, { role: 'user', content: 'Show the monitors.' }, fixtures.reply)
})

describe('result downloads', () => {
  it('a result with a card downloads from the pane once that card is open, not from the chat', async () => {
    const user = renderShell()
    // Only the result no card shows is listed under the reply.
    expect(screen.getAllByRole('button', { name: 'Download result' })).toHaveLength(1)

    await user.click(screen.getByRole('button', { name: 'Open Houston monitors' }))
    const header = screen.getByRole('button', { name: 'Close panel' }).parentElement
    expect(header).toContainElement(screen.getAllByRole('button', { name: 'Download result' }).at(-1))
    expect(screen.getAllByRole('button', { name: 'Download result' })).toHaveLength(2)
  })

  it("fetches the open output's archive and shows a failure in the pane", async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Houston monitors' }))
    const header = screen.getByRole('button', { name: 'Close panel' }).parentElement
    await user.click(screen.getAllByRole('button', { name: 'Download result' }).find(button => header.contains(button)))
    expect(fixtures.fetched.at(-1)).toContain(`/result/${fixtures.RUN_A}/export.zip`)
    expect(await screen.findByRole('alert')).toHaveTextContent('This result has expired.')
  })

  it('an output whose result did not finish has no download in the pane', async () => {
    const user = renderShell()
    await user.click(screen.getByRole('button', { name: 'Open Dallas monitors' }))
    const header = screen.getByRole('button', { name: 'Close panel' }).parentElement
    expect(screen.getAllByRole('button', { name: 'Download result' }).some(button => header.contains(button))).toBe(false)
    expect(paneDownload()).toBeInTheDocument()
  })
})
