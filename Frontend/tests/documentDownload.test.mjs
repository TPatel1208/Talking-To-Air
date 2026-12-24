import assert from 'node:assert/strict'
import test from 'node:test'
import { documentFileUrl, fetchDocumentFile, normalizeDocuments } from '../src/utils/documentDownload.js'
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

test('a file url names the document and the format', () => {
  assert.equal(documentFileUrl('http://api', 'd 1', 'docx'), 'http://api/documents/d%201/docx')
  assert.equal(documentFileUrl('http://api', 'd 1', 'pdf'), 'http://api/documents/d%201/pdf')
})

test('the filename comes from Content-Disposition', async () => {
  const urls = []
  const out = await fetchDocumentFile({
    apiBase: 'http://api', documentId: 'd1', title: 'Ignored', format: 'docx',
    fetcher: async url => { urls.push(url); return reply({ disposition: 'attachment; filename="NO2 Summary.docx"' }) },
  })
  assert.deepEqual(urls, ['http://api/documents/d1/docx'])
  assert.equal(out.filename, 'NO2 Summary.docx')
  assert.equal(out.blob, 'BLOB')
})

test('without a header the filename comes from the title', async () => {
  for (const format of ['docx', 'pdf']) {
    const out = await fetchDocumentFile({
      apiBase: 'http://api', documentId: 'd1', title: 'NO2: a/b report', format,
      fetcher: async () => reply(),
    })
    assert.equal(out.filename, `NO2 a b report.${format}`)
  }
})

test('a failed fetch throws the server detail, else the status', async () => {
  await assert.rejects(
    fetchDocumentFile({ apiBase: 'a', documentId: 'd', title: 't', format: 'docx', fetcher: async () => reply({ ok: false, status: 404, body: { detail: 'Not found' } }) }),
    /Not found/,
  )
  await assert.rejects(
    fetchDocumentFile({ apiBase: 'a', documentId: 'd', title: 't', format: 'docx', fetcher: async () => reply({ ok: false, status: 500 }) }),
    /status 500/,
  )
})

test('history turns carry their documents', () => {
  const turn = hydrateHistoryMessage({ role: 'assistant', content: 'x', documents: [{ id: 'd1', title: 'T' }] }, extractSuggestedFollowups)
  assert.deepEqual(turn.documents, [{ id: 'd1', title: 'T' }])
  assert.deepEqual(hydrateHistoryMessage({ role: 'user', content: 'hi' }, extractSuggestedFollowups).documents, [])
})
