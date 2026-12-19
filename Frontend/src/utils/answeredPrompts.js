// Which of a reply's prompts still offer a choice. Any later message answers
// them (or moves past them), so only the newest finished assistant message
// shows its variable choice, its waiting question and its follow-ups; a
// waiting question replaces the variable choice it would otherwise sit beside.
export function visiblePrompts(msg, isLatest) {
  const live = Boolean(msg) && msg.role !== 'user' && !msg.isLoading && isLatest
  const question = live && Boolean(msg.question)
  return {
    question,
    variableChoice: live && !question && Boolean(msg.variableChoice),
    followups: live && Array.isArray(msg.suggestedFollowups) && msg.suggestedFollowups.length > 0,
  }
}
