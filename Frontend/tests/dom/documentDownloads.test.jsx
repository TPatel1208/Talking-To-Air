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
const { default: DocumentViewer } = await import('../../src/components/DocumentViewer.jsx')

describe.each([
  ['under an answer', () => <DocumentActions documents={[{ id: 'doc_1', title: 'Ozone' }]} />],
  ['in the reader', () => <DocumentViewer documentId="doc_1" title="Ozone" />],
])('downloading a document %s', (_, shown) => {
  beforeEach(() => { Object.assign(state, { urls: [], saved: [], failing: false }) })

  it('saves it as Word or as a PDF', async () => {
    const user = userEvent.setup()
    render(shown())
    await user.click(screen.getByRole('button', { name: 'Download Word' }))
    await user.click(await screen.findByRole('button', { name: 'Download PDF' }))
    await vi.waitFor(() => expect(state.saved).toEqual(['Ozone.docx', 'Ozone.pdf']))
    expect(state.urls).toEqual(['doc_1/docx', 'doc_1/pdf'])
  })

  it('says why a PDF failed', async () => {
    state.failing = true
    render(shown())
    await userEvent.setup().click(screen.getByRole('button', { name: 'Download PDF' }))
    expect(await screen.findByText('The PDF could not be made.')).toBeInTheDocument()
    expect(state.saved).toEqual([])
  })
})
