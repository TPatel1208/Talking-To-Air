import { replyQuestion } from './pausedQuestion.js'
import { runQuestion } from './pausedRuns.js'

// What a reply still asks or offers. Any later message answers it (or moves
// past it), so only the newest finished assistant message shows its question
// and its follow-ups. Follow-ups wait until the question is answered.
export function visiblePrompts(msg, isLatest, runs = []) {
  const live = Boolean(msg) && msg.role !== 'user' && !msg.isLoading && isLatest
  const question = live ? waitingQuestion(msg, runs) : null
  return {
    question,
    followups: live && !question && Array.isArray(msg.suggestedFollowups) && msg.suggestedFollowups.length > 0,
  }
}

// The question a reply asks. A reloaded reply has only its results, so its
// question comes from the conversation's paused runs (`GET /runs`).
function waitingQuestion(msg, runs) {
  if (msg.question) return msg.question
  if (msg.variableChoice) return choiceQuestion(msg.variableChoice)

  // A result that stopped for a connector has its own notice.
  const asking = (msg.results || []).filter(r => r.status === 'needs_input' && r.run_id && !r.connector)
  for (const result of asking) {
    const run = runs.find(r => r.run_id === result.run_id && r.status === 'needs_input')
    const question = run && runQuestion(run)
    if (question) return question
    if (run?.reason) return replyQuestion(run.reason)
  }
  return null
}

function choiceQuestion({ message, candidates }) {
  return replyQuestion(message, candidates.map(c => ({ label: c.name, detail: c.reasons?.[0] || '', message: c.prompt })))
}
