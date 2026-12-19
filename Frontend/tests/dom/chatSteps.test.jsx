import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import Chat from '../../src/components/Chat.jsx'
import { applyWorkflowEvent, INITIAL_WORKFLOW_STATE } from '../../src/utils/workflowStage.js'
import { activitySnapshot } from '../../src/utils/agentActivity.js'

// The turn's progress frames, folded by the same reducer the stream uses.
function foldFrames(frames) {
  return frames.reduce((state, data, index) => applyWorkflowEvent(state, 'status', data, (index + 1) * 1000), INITIAL_WORKFLOW_STATE)
}

const explore = (stage, message) => ({ stage, message, run_id: 'run-ex-1', detail: { objective: 'Ozone near the coast' } })
const frames = [
  explore('explore', 'Exploring'),
  explore('sources.areas.resolve', 'Resolving the area'),
  explore('sources.satellite.search', 'Searching datasets'),
  explore('render.map', 'Drawing a map'),
]

function renderChat(messages, loading = false) {
  render(<Chat messages={messages} loading={loading} error={null} onSend={vi.fn()} onAbort={vi.fn()} onClearError={vi.fn()} />)
}

describe('agent steps in the chat', () => {
  it("a finished reply keeps its exploration's steps behind a dropdown", async () => {
    renderChat([
      { role: 'user', content: 'Ozone near the coast?' },
      { role: 'assistant', content: 'Ozone peaks inland.', activity: activitySnapshot(foldFrames(frames), 'done', 9000) },
    ])
    const toggle = screen.getByRole('button', { name: /Exploration: Ozone near the coast.*3 steps/ })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')

    await userEvent.setup().click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const steps = within(document.getElementById(toggle.getAttribute('aria-controls'))).getAllByRole('listitem')
    expect(steps.map(step => step.textContent)).toEqual([
      expect.stringContaining('sources.areas.resolve'),
      expect.stringContaining('sources.satellite.search'),
      expect.stringContaining('render.map'),
    ])
  })

  it('a running turn lists its steps open as they happen', () => {
    renderChat([
      { role: 'user', content: 'Ozone near the coast?' },
      { role: 'assistant', content: '', isLoading: true, workflowStage: foldFrames(frames.slice(0, 3)) },
    ], true)
    const toggle = screen.getByRole('button', { name: /Exploration: Ozone near the coast.*2 steps.*running/ })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
  })

  it('a reply with no recorded steps shows no dropdown', () => {
    renderChat([
      { role: 'user', content: 'Hi' },
      { role: 'assistant', content: 'Hello.' },
    ])
    expect(screen.queryByRole('button', { name: /steps/ })).not.toBeInTheDocument()
  })
})
