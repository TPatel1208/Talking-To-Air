import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { apiFetch } = vi.hoisted(() => ({ apiFetch: vi.fn() }))
vi.mock('../../src/utils/apiFetch.js', () => ({ apiFetch }))

import { useChat } from '../../src/hooks/useChat.js'

const json = (body, status = 200) => new Response(JSON.stringify(body), { status })

// One turn on thread A whose stream the test ends by hand.
let stream
let terminal

function fakeServer(url, options = {}) {
  if (url.endsWith('/chat') && options.method === 'POST') {
    return json({ turn_id: 'turn-1', thread_id: 'A' }, 202)
  }
  if (url.includes('/chat/A/stream')) {
    const body = new ReadableStream({
      start(controller) {
        stream = controller
        options.signal?.addEventListener('abort', () => controller.error(new DOMException('Aborted', 'AbortError')))
      },
    })
    return new Response(body)
  }
  if (url.includes('/chat/A/status')) return json({ terminal })
  if (url.includes('/stream')) return json({}, 404)
  if (url.includes('/history')) return json({ messages: [] })
  return json({ sessions: [{ id: 'A' }, { id: 'B' }], next_cursor: null })
}

function endTurn(event, data) {
  terminal = event
  stream.enqueue(new TextEncoder().encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`))
  stream.close()
}

async function startTurnOnA() {
  const { result } = renderHook(() => useChat())
  await waitFor(() => expect(result.current.sessions).toHaveLength(2))
  act(() => { result.current.sendMessage('hello') })
  await waitFor(() => expect(stream).toBeTruthy())
  expect(result.current.turnStatus.A).toBe('running')
  return result
}

const nextPoll = () => act(() => vi.advanceTimersByTimeAsync(3100))

describe('the sidebar badge for a finished turn', () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    window.localStorage.clear()
    stream = null
    terminal = null
    apiFetch.mockImplementation(async (url, options) => fakeServer(url, options))
  })
  afterEach(() => { vi.useRealTimers() })

  it.each([
    ['done', { thread_id: 'A', response: 'hi' }],
    ['error', { detail: 'boom' }],
  ])('stays off after leaving a thread whose turn ended on screen (%s)', async (event, data) => {
    const result = await startTurnOnA()
    await act(async () => endTurn(event, data))
    await waitFor(() => expect(result.current.loading).toBe(false))
    await act(() => result.current.switchSession('B'))
    await nextPoll()
    expect(result.current.turnStatus.A).toBeUndefined()
  })

  it('shows when the turn ends while another thread is open, and clears on opening', async () => {
    const result = await startTurnOnA()
    await act(() => result.current.switchSession('B'))
    terminal = 'done'
    await nextPoll()
    expect(result.current.turnStatus.A).toBe('done')

    act(() => { result.current.switchSession('A') })
    expect(result.current.turnStatus.A).toBeUndefined()
  })
})
