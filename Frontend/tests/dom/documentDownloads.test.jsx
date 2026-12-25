import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({ urls: [], saved: [], failing: false }))
vi.mock('../../src/utils/apiFetch.js', async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: vi.fn(async url => {
    if (!/\/(docx|pdf)$/.test(String(url))) return new Response('{}', { status: 500 })
    state.urls.push(String(url).split('/documents/')[1])
    return state.failing ? new Response(JSON.stringify({ detail: 'The PDF could not be made.' }), { status: 503 }) : new Response('file')
  }),
}))
vi.mock('../../src/utils/saveBlob.js', () => ({ saveBlob: name => state.saved.push(name) }))

const { default: DocumentActions } = await import('../../src/components/DocumentActions.jsx')
const { default: OutputPanel } = await import('../../src/components/OutputPanel.jsx')

const doc = { id: 'doc_1', title: 'Ozone' }

describe.each([
  ['under an answer', 'Download Ozone', () => <DocumentActions documents={[doc]} />],
  ['in the reader', 'Download', () => <OutputPanel focusedOutput={{ kind: 'document', data: doc }} />],
])('downloading a document %s', (_, control, shown) => {
  beforeEach(() => { Object.assign(state, { urls: [], saved: [], failing: false }) })

  async function pick(user, format) {
    await user.click(screen.getByRole('button', { name: control }))
    await user.click(screen.getByRole('menuitem', { name: format }))
  }

  it('saves it as Word or as a PDF', async () => {
    const user = userEvent.setup()
    render(shown())
    await pick(user, 'Word')
    await vi.waitFor(() => expect(state.saved).toEqual(['Ozone.docx']))
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
    await pick(user, 'PDF')
    await vi.waitFor(() => expect(state.saved).toEqual(['Ozone.docx', 'Ozone.pdf']))
    expect(state.urls).toEqual(['doc_1/docx', 'doc_1/pdf'])
  })

  it('says why a PDF failed', async () => {
    state.failing = true
    render(shown())
    await pick(userEvent.setup(), 'PDF')
    expect(await screen.findByText('The PDF could not be made.')).toBeInTheDocument()
    expect(state.saved).toEqual([])
  })

  it('works from the keyboard, and Escape closes the menu', async () => {
    const user = userEvent.setup()
    render(shown())
    const button = screen.getByRole('button', { name: control })
    button.focus()
    await user.keyboard('{Enter}')
    expect(screen.getByRole('menuitem', { name: 'Word' })).toHaveFocus()
    await user.keyboard('{ArrowDown}')
    expect(screen.getByRole('menuitem', { name: 'PDF' })).toHaveFocus()
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
    expect(button).toHaveFocus()
  })
})

it("a card's download does not open it", async () => {
  const onOpen = vi.fn()
  const user = userEvent.setup()
  render(<DocumentActions documents={[doc]} onOpen={onOpen} />)
  await user.click(screen.getByRole('button', { name: 'Download Ozone' }))
  expect(onOpen).not.toHaveBeenCalled()
  await user.click(screen.getByRole('button', { name: 'Open Ozone' }))
  expect(onOpen).toHaveBeenCalledWith(doc)
})
