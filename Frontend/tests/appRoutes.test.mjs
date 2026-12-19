import assert from 'node:assert/strict'
import test from 'node:test'
import { chatPath, documentPath, parseAppPath } from '../src/utils/appRoutes.js'

test('paths name a chat, a document, both, or neither', () => {
  assert.deepEqual(parseAppPath('/'), { threadId: null, documentId: null })
  assert.deepEqual(parseAppPath(''), { threadId: null, documentId: null })
  assert.deepEqual(parseAppPath('/chat/t1'), { threadId: 't1', documentId: null })
  assert.deepEqual(parseAppPath('/chat/t1/document/d9'), { threadId: 't1', documentId: 'd9' })
  assert.deepEqual(parseAppPath('/document/d9'), { threadId: null, documentId: 'd9' })
})

test('an unknown path names nothing', () => {
  assert.deepEqual(parseAppPath('/settings'), { threadId: null, documentId: null })
  assert.deepEqual(parseAppPath('/chat/t1/extra'), { threadId: null, documentId: null })
})

test('built paths read back to what built them', () => {
  assert.equal(chatPath(null), '/')
  assert.equal(chatPath('t1'), '/chat/t1')
  assert.equal(documentPath('d9'), '/document/d9')
  assert.equal(documentPath('d9', 't1'), '/chat/t1/document/d9')
  assert.deepEqual(parseAppPath(documentPath('d 9', 't/1')), { threadId: 't/1', documentId: 'd 9' })
})
