import assert from 'node:assert/strict'
import test from 'node:test'
import { documentDocxUrl, fetchDocumentDocx, normalizeDocuments } from '../src/utils/documentDownload.js'
import { hydrateHistoryMessage } from '../src/utils/resultMode.js'
import { extractSuggestedFollowups } from '../src/utils/followups.js'

function reply({ ok = true, status = 200, disposition = null, body = null } = {}) {
  return {
    ok,
    status,
    headers: { get: name => (name === 'content-disposition' ? disposition : null) },
    blob: async () => 'BLOB',
    json: async () => { if (body === null) throw new Error('no json'); return body },
  }
}

test('normalizeDocuments keeps id and title rows and drops the rest', () => {
  assert.deepEqual(normalizeDocuments(undefined), [])
  assert.deepEqual(
    normalizeDocuments([{ id: 'd1', title: ' Report A ' }, null, { title: 'no id' }, { id: 'd2' }, { id: 7 }]),
    [{ id: 'd1', title: 'Report A' }, { id: 'd2', title: 'Report' }],
  )
})

test('the docx url names the document', () => {
  assert.equal(documentDocxUrl('http://api', 'd 1'), 'http://api/documents/d%201/docx')
})

test('the filename comes from Content-Disposition', async () => {
  const urls = []
  const out = await fetchDocumentDocx({
    apiBase: 'http://api', documentId: 'd1', title: 'Ignored',
    fetcher: async url => { urls.push(url); return reply({ disposition: 'attachment; filename="NO2 Summary.docx"' }) },
  })
  assert.deepEqual(urls, ['http://api/documents/d1/docx'])
  assert.equal(out.filename, 'NO2 Summary.docx')
  assert.equal(out.blob, 'BLOB')
})

test('without a header the filename comes from the title', async () => {
  const out = await fetchDocumentDocx({
    apiBase: 'http://api', documentId: 'd1', title: 'NO2: a/b report',
    fetcher: async () => reply(),
  })
  assert.equal(out.filename, 'NO2 a b report.docx')
})

test('a failed fetch throws the server detail, else the status', async () => {
  await assert.rejects(
    fetchDocumentDocx({ apiBase: 'a', documentId: 'd', title: 't', fetcher: async () => reply({ ok: false, status: 404, body: { detail: 'Not found' } }) }),
    /Not found/,
  )
  await assert.rejects(
    fetchDocumentDocx({ apiBase: 'a', documentId: 'd', title: 't', fetcher: async () => reply({ ok: false, status: 500 }) }),
    /status 500/,
  )
})

test('history turns carry their documents', () => {
  const turn = hydrateHistoryMessage({ role: 'assistant', content: 'x', documents: [{ id: 'd1', title: 'T' }] }, extractSuggestedFollowups)
  assert.deepEqual(turn.documents, [{ id: 'd1', title: 'T' }])
  assert.deepEqual(hydrateHistoryMessage({ role: 'user', content: 'hi' }, extractSuggestedFollowups).documents, [])
})
