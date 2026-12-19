// Title filter for the Chats tab.

export function sessionTitle(session, index) {
  if (session && typeof session === 'object' && session.title) return session.title
  return `Session ${index + 1}`
}

// Keeps sessions whose title contains every whitespace-separated word of the
// query, ignoring case. A blank query keeps everything. Titles fall back to
// "Session N" by position in the full list, as the sidebar shows them.
export function filterSessions(sessions, query) {
  const list = sessions || []
  const words = String(query ?? '').trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return list
  return list.filter((session, index) => {
    const title = sessionTitle(session, index).toLowerCase()
    return words.every(word => title.includes(word))
  })
}
