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
  it('the newest reply offers its variable choice, and no follow-ups until it is made', async () => {
    const onSend = renderChat([{ role: 'user', content: 'Show NO2' }, choiceReply])
    expect(screen.getByRole('region', { name: 'Pick a variable' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Show June instead' })).not.toBeInTheDocument()
    await userEvent.setup().click(screen.getByRole('button', { name: /NO2 column/ }))
    expect(onSend).toHaveBeenCalledWith('Use NO2 column', null)
  })

  it('a follow-up is sent as a message', async () => {
    const onSend = renderChat([{ role: 'assistant', content: 'Done.', suggestedFollowups: ['Show June instead'] }])
    await userEvent.setup().click(screen.getByRole('button', { name: 'Show June instead' }))
    expect(onSend).toHaveBeenCalledWith('Show June instead')
  })

  it('a pick goes into the run, and a typed reply goes as a message', async () => {
    const onSend = renderChat([questionReply])
    const user = userEvent.setup()
    await user.type(screen.getByLabelText('Or reply in your own words'), 'Austin instead{Enter}')
    expect(onSend).toHaveBeenLastCalledWith('Austin instead', null)
    await user.click(screen.getByRole('button', { name: 'Dallas' }))
    expect(onSend).toHaveBeenLastCalledWith('Dallas', {
      answer: { run_id: 'r1', step: 'confirm_area', value: 'Dallas' },
    })
  })

  it('a reloaded report outline is shown once, in the card, and can be changed there', async () => {
    const onSend = vi.fn()
    const asked = 'Write the report with this outline?'
    const runs = [{
      run_id: 'r1', status: 'needs_input', reason: asked,
      question: {
        run_id: 'r1', step: 'document.outline', kind: 'pick_one', question: asked, options: ['Write it'],
        outline: { title: 'Ozone in July', sections: [{ title: 'Summary', run_ids: ['r0'], guidance: 'Main points' }] },
      },
    }]
    const reply = {
      role: 'assistant', results: [{ run_id: 'r1', status: 'needs_input', connector: null }],
      content: `Here is a plan.\n\nOutline: Ozone in July\n1. Summary (1 result)\nQuestion: ${asked}\nOptions: Write it`,
    }
    render(<Chat messages={[reply]} runs={runs} loading={false} onSend={onSend} onAbort={vi.fn()} />)
    expect(screen.getByText('Here is a plan.')).toBeInTheDocument()
    expect(screen.getAllByText(asked)).toHaveLength(1)
    expect(screen.queryByText(/Options:/)).not.toBeInTheDocument()
    expect(screen.getByText('Main points')).toBeInTheDocument()
    await userEvent.setup().type(screen.getByLabelText('Or change the outline'), 'Add wind{Enter}')
    expect(onSend).toHaveBeenCalledWith('Add wind', {
      answer: { run_id: 'r1', step: 'document.outline', value: 'Add wind' },
    })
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
