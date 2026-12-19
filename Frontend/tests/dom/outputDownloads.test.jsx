import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

// Every request is answered locally; the archive route fails, to show its error.
const fetched = vi.hoisted(() => [])
vi.mock('../../src/utils/apiFetch.js', async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: vi.fn(async (url) => {
    fetched.push(String(url))
    return new Response(JSON.stringify({ detail: 'This result has expired.' }), {
      status: 410, headers: { 'Content-Type': 'application/json' },
    })
  }),
}))

const { default: Chat } = await import('../../src/components/Chat.jsx')

const RUN_A = 'a'.repeat(32)
const RUN_B = 'b'.repeat(32)
const table = (id, title, runId) => ({ id, type: 'table', title, columns: [], rows: [], run_id: runId })

function renderReply(reply) {
  render(
    <Chat
      messages={[{ role: 'user', content: 'Show the monitors.' }, { role: 'assistant', content: 'Here they are.', ...reply }]}
      loading={false} error={null} onSend={vi.fn()} onAbort={vi.fn()} onClearError={vi.fn()}
    />,
  )
}

describe('result downloads', () => {
  it('sit beside the card each result made, not in a list under the reply', () => {
    renderReply({
      artifacts: [table('t1', 'Houston monitors', RUN_A), table('t2', 'Dallas monitors', RUN_B)],
      results: [{ run_id: RUN_A, status: 'done' }, { run_id: RUN_B, status: 'done' }],
    })
    const houston = screen.getByRole('button', { name: 'Open Houston monitors' })
    const houstonDownload = screen.getByRole('button', { name: 'Download the result for Houston monitors' })
    expect(houston.parentElement.parentElement).toContainElement(houstonDownload)
    expect(screen.getByRole('button', { name: 'Download the result for Dallas monitors' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Download result' })).not.toBeInTheDocument()
  })

  it('a result no card shows keeps its link under the reply', () => {
    renderReply({
      artifacts: [table('t1', 'Houston monitors', RUN_A)],
      results: [{ run_id: RUN_A, status: 'done' }, { run_id: RUN_B, status: 'done' }],
    })
    expect(screen.getAllByRole('button', { name: /^Download the result for/ })).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Download result' })).toBeInTheDocument()
  })

  it("fetches that result's archive and shows a failure beside its card", async () => {
    renderReply({
      artifacts: [table('t1', 'Houston monitors', RUN_A)],
      results: [{ run_id: RUN_A, status: 'done' }],
    })
    const download = screen.getByRole('button', { name: 'Download the result for Houston monitors' })
    await userEvent.setup().click(download)
    expect(fetched.at(-1)).toContain(`/result/${RUN_A}/export.zip`)
    const row = download.parentElement.parentElement
    expect(await within(row).findByRole('alert')).toHaveTextContent('This result has expired.')
  })

  it('a card whose result is not finished has no download', () => {
    renderReply({
      artifacts: [table('t1', 'Houston monitors', RUN_A)],
      results: [{ run_id: RUN_A, status: 'failed' }],
    })
    expect(screen.queryByRole('button', { name: /Download/ })).not.toBeInTheDocument()
  })
})
