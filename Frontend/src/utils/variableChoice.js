// The options of a question that ended its run, off a chat `done` event. Each
// candidate carries the prompt that picking it sends; utils/answeredPrompts.js
// turns them into the question card's rows.
export function extractVariableChoice(doneData) {
  const vc = doneData?.variable_choice
  if (!vc || !Array.isArray(vc.candidates)) return null
  const candidates = vc.candidates
    .filter(c => c && typeof c.name === 'string' && typeof c.prompt === 'string' && c.prompt)
    .map(c => ({
      name: c.name,
      category: typeof c.category === 'string' ? c.category : 'distinct',
      units: c.units == null ? null : String(c.units),
      validFraction: typeof c.valid_fraction === 'number' ? c.valid_fraction : null,
      reasons: Array.isArray(c.reasons) ? c.reasons.filter(r => typeof r === 'string') : [],
      prompt: c.prompt,
    }))
  if (candidates.length === 0) return null
  return { message: typeof vc.message === 'string' ? vc.message : '', candidates }
}
