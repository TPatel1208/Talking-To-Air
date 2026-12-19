import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import Chat from '../../src/components/Chat.jsx'

const candidate = (name) => ({ name, category: 'distinct', units: null, validFraction: null, reasons: [], prompt: `Use ${name}` })

const choiceReply = {
  role: 'assistant',
  content: 'Which variable did you mean?',
  variableChoice: { message: 'Pick a variable', candidates: [candidate('NO2 column'), candidate('NO2 surface')] },
  suggestedFollowups: ['Show June instead'],
}
const questionReply = {
  role: 'assistant',
  content: 'The retrieval is paused.',
  question: { runId: 'r1', step: 'confirm_area', kind: 'pick_one', text: 'Which area?', options: ['Houston', 'Dallas'], items: [] },
  suggestedFollowups: ['Cancel the run'],
}

function renderChat(messages, onSend = vi.fn()) {
  render(<Chat messages={messages} loading={false} error={null} onSend={onSend} onAbort={vi.fn()} onClearError={vi.fn()} />)
  return onSend
}

describe('answered prompts', () => {
  it('the newest reply offers its variable choice and follow-ups', async () => {
    const onSend = renderChat([{ role: 'user', content: 'Show NO2' }, choiceReply])
    expect(screen.getByText('Pick a variable')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /NO2 column/ })).toBeInTheDocument()
    await userEvent.setup().click(screen.getByRole('button', { name: 'Show June instead' }))
    expect(onSend).toHaveBeenCalledWith('Show June instead')
  })

  it('a later message removes the variable choice and follow-ups', () => {
    renderChat([
      { role: 'user', content: 'Show NO2' },
      choiceReply,
      { role: 'user', content: 'Use NO2 column' },
      { role: 'assistant', content: 'Here is the NO2 column.' },
    ])
    expect(screen.queryByText('Pick a variable')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /NO2 column/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Show June instead' })).not.toBeInTheDocument()
  })

  it('a waiting question is offered, then gone once answered', () => {
    const asked = [{ role: 'user', content: 'Retrieve NO2' }, questionReply]
    const { unmount } = render(<Chat messages={asked} loading={false} onSend={vi.fn()} onAbort={vi.fn()} />)
    expect(screen.getByRole('button', { name: /Houston/ })).toBeInTheDocument()
    unmount()

    renderChat([...asked, { role: 'user', content: 'Houston' }, { role: 'assistant', isLoading: true, content: '' }])
    expect(screen.queryByText('Which area?')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Dallas/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Cancel the run' })).not.toBeInTheDocument()
  })
})
