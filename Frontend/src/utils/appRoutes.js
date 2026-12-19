// The app's links, carried in the URL hash by HashRouter:
//   #/                                  a new chat
//   #/chat/:threadId                    a chat
//   #/chat/:threadId/document/:docId    a document open beside its chat
//   #/document/:docId                   a document with no chat behind it
import { generatePath, matchPath } from 'react-router'

const CHAT = '/chat/:threadId'
const CHAT_DOCUMENT = '/chat/:threadId/document/:documentId'
const DOCUMENT = '/document/:documentId'

// matchPath leaves some escapes in place, so params are decoded here once more.
function decoded(value) {
  if (value == null) return null
  try {
    return decodeURIComponent(value)
  } catch {
    return value
  }
}

// { threadId, documentId } named by a path; null for whatever it leaves out.
export function parseAppPath(pathname) {
  const path = pathname || '/'
  for (const pattern of [CHAT_DOCUMENT, CHAT, DOCUMENT]) {
    const match = matchPath({ path: pattern, end: true }, path)
    if (match) {
      return { threadId: decoded(match.params.threadId), documentId: decoded(match.params.documentId) }
    }
  }
  return { threadId: null, documentId: null }
}

export function chatPath(threadId) {
  return threadId ? generatePath(CHAT, { threadId }) : '/'
}

export function documentPath(documentId, threadId = null) {
  return threadId
    ? generatePath(CHAT_DOCUMENT, { threadId, documentId })
    : generatePath(DOCUMENT, { documentId })
}
