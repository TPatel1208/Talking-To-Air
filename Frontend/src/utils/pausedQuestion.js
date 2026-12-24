// The question a paused run waits on, and the answer the app sends for it.
//
// The chat `done` event and a row of `GET /runs` carry the same payload:
// {run_id, step, kind, question, options | items}. Four kinds exist. This is
// the pure core of QuestionCard.jsx: it normalises the payload, builds the
// `answer` ({run_id, step, value}) and the short `message` the transcript
// records, and edits a confirm_list's items. The backend checks every answer
// again in code, so nothing here is the only guard.
//
// A question that ended its run has no run to answer into. It becomes a
// `reply` question: its answer is sent as an ordinary message.

export const QUESTION_KINDS = ['pick_one', 'pick_many', 'confirm_list', 'text']

// The most message text one answer sends; the request allows far more.
const MAX_MESSAGE_CHARS = 2000
// The longest text a text question takes, as the backend checks it.
export const MAX_TEXT_ANSWER_CHARS = 1000

const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/

// An option as the user reads it: a string as it is, an object by its label,
// name or value.
export function optionText(option) {
  if (typeof option === 'string') return option
  if (option && typeof option === 'object') {
    for (const key of ['label', 'name', 'value']) {
      if (typeof option[key] === 'string') return option[key]
    }
  }
  return JSON.stringify(option)
}

// The question as the picker reads it, or null for anything the app cannot
// answer: an unknown kind, no run or step, or nothing to pick from.
export function normalizeQuestion(raw) {
  if (!raw || typeof raw !== 'object') return null
  if (!QUESTION_KINDS.includes(raw.kind)) return null
  if (typeof raw.run_id !== 'string' || !raw.run_id) return null
  if (typeof raw.step !== 'string' || !raw.step) return null
  const question = {
    runId: raw.run_id,
    step: raw.step,
    kind: raw.kind,
    text: typeof raw.question === 'string' ? raw.question : '',
    options: [],
    items: [],
    outline: normalizeOutline(raw.outline),
  }
  if (raw.kind === 'pick_one' || raw.kind === 'pick_many') {
    if (!Array.isArray(raw.options) || raw.options.length === 0) return null
    question.options = raw.options
  } else if (raw.kind === 'confirm_list') {
    if (!Array.isArray(raw.items)) return null
    question.items = raw.items
  }
  return question
}

// A report's proposed outline: its title, and each section with how many results it draws on.
function normalizeOutline(raw) {
  if (!raw || typeof raw !== 'object' || !Array.isArray(raw.sections)) return null
  const sections = raw.sections
    .filter(s => s && typeof s.title === 'string' && s.title)
    .map(s => ({
      title: s.title,
      guidance: typeof s.guidance === 'string' ? s.guidance : '',
      results: Array.isArray(s.run_ids) ? s.run_ids.length : 0,
    }))
  if (sections.length === 0) return null
  return { title: typeof raw.title === 'string' ? raw.title : '', sections }
}

// A question answered by an ordinary message. Each option is {label, detail, message}.
export function replyQuestion(text, options = []) {
  return { runId: null, step: null, kind: 'reply', text, options, items: [], outline: null }
}

export function extractQuestion(doneData) {
  return normalizeQuestion(doneData?.question)
}

// The answer request for `value`: the body fields POST /chat takes beside the message.
export function answerRequest(question, value, message) {
  return {
    message: clip(message),
    answer: { run_id: question.runId, step: question.step, value },
  }
}

function clip(text) {
  const clean = String(text).trim()
  return clean.length <= MAX_MESSAGE_CHARS ? clean : `${clean.slice(0, MAX_MESSAGE_CHARS - 1)}…`
}

// pick_one

// What the backend's fixed options say on the card. `confirm` and `narrow`
// always come as a pair, for the size of a download.
const SIZE_CHECK_WORDING = {
  confirm: { label: 'Go ahead', detail: 'Download the data at this size.' },
  narrow: { label: "Don't download it", detail: 'Stop here, then ask for a smaller area or fewer dates.' },
}
const WRITE_IT = 'Write it'

function optionWording(question, option) {
  const sizeCheck = question.options.length === 2
    && question.options.every(o => typeof o === 'string' && Object.hasOwn(SIZE_CHECK_WORDING, o))
  if (sizeCheck) return SIZE_CHECK_WORDING[option]
  if (question.outline && option === WRITE_IT) return { label: 'Write the report', detail: 'Use the outline as shown.' }
  return { label: optionText(option), detail: '' }
}

// The rows the card offers: {label, detail, request}. A repeated label is shown once.
export function pickOneChoices(question) {
  const seen = new Set()
  const choices = []
  for (const option of question.options) {
    const { label, detail } = question.kind === 'reply' ? option : optionWording(question, option)
    if (seen.has(label)) continue
    seen.add(label)
    const request = question.kind === 'reply' ? { message: option.message } : answerRequest(question, option, label)
    choices.push({ label, detail, request })
  }
  return choices
}

// More rows than this get a search box.
export const SEARCHABLE_CHOICES = 6

export function filterChoices(choices, query) {
  const wanted = query.trim().toLowerCase()
  return wanted ? choices.filter(c => `${c.label} ${c.detail}`.toLowerCase().includes(wanted)) : choices
}

// pick_many

// The picks after toggling the option at `index`, kept in the options' order.
export function togglePick(picked, index) {
  const next = new Set(picked)
  if (next.has(index)) next.delete(index)
  else next.add(index)
  return [...next].sort((a, b) => a - b)
}

export function pickManyRequest(question, picked) {
  const chosen = [...new Set(picked)].sort((a, b) => a - b)
    .filter(i => Number.isInteger(i) && i >= 0 && i < question.options.length)
    .map(i => question.options[i])
  if (chosen.length === 0) return null
  return answerRequest(question, chosen, chosen.map(optionText).join(', '))
}

// confirm_list

export function isIsoDate(value) {
  if (typeof value !== 'string' || !ISO_DATE.test(value)) return false
  const [year, month, day] = value.split('-').map(Number)
  const date = new Date(Date.UTC(year, month - 1, day))
  return date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day
}

// The type every offered item has, which an added item must have too: 'date'
// (ISO dates), 'number', 'text', or 'fixed' for items that can only be
// removed (booleans, objects, mixed).
export function itemType(items) {
  if (!items.length) return 'text'
  if (items.every(isIsoDate)) return 'date'
  if (items.every(i => typeof i === 'number' && Number.isFinite(i))) return 'number'
  if (items.every(i => typeof i === 'string')) return 'text'
  return 'fixed'
}

export const ITEM_NOUNS = { date: ['day', 'days'], number: ['value', 'values'], text: ['item', 'items'] }

function noun(type, count) {
  const [one, many] = ITEM_NOUNS[type] || ITEM_NOUNS.text
  return count === 1 ? one : many
}

export function itemLabel(item) {
  return typeof item === 'string' ? item : optionText(item)
}

export function removeItem(items, index) {
  return items.filter((_, i) => i !== index)
}

function sameItem(type, a, b) {
  if (type === 'text') return String(a).trim().toLowerCase() === String(b).trim().toLowerCase()
  return a === b
}

// `items` with `raw` added, or the reason it was not: {items} or {error}.
// Dates must be ISO dates and a repeat of any item is refused.
export function addItem(items, type, raw) {
  const text = String(raw ?? '').trim()
  if (!text) return { error: 'Enter a value to add.' }
  let value = text
  if (type === 'date') {
    if (!isIsoDate(text)) return { error: 'Enter a valid date.' }
  } else if (type === 'number') {
    value = Number(text)
    if (!Number.isFinite(value)) return { error: 'Enter a number.' }
  } else if (type !== 'text') {
    return { error: 'Items of this question can only be removed.' }
  }
  if (items.some(item => sameItem(type, item, value))) return { error: 'That one is already in the list.' }
  return { items: type === 'date' ? [...items, value].sort() : [...items, value] }
}

// "Confirmed 3 days: 2024-06-01, 2024-06-02, 2024-06-03"
export function confirmListMessage(items, type) {
  return `Confirmed ${items.length} ${noun(type, items.length)}: ${items.map(itemLabel).join(', ')}`
}

export function confirmListRequest(question, items) {
  if (!items.length) return null
  return answerRequest(question, items, confirmListMessage(items, itemType(question.items)))
}

// text

export function textRequest(question, text) {
  const value = String(text ?? '').trim()
  if (!value || value.length > MAX_TEXT_ANSWER_CHARS) return null
  return answerRequest(question, value, value)
}

// Any question answered in the user's own words

// How the card takes a typed reply, or null when it only takes its own
// control's answer. Changes to an outline go into the run; other replies are
// ordinary messages, which need `canReply`.
export function typedReply(question, canReply) {
  if (question.outline) {
    return { label: 'Or change the outline', placeholder: 'For example: add a section on wind', toRun: true }
  }
  if (question.kind === 'text' || !canReply) return null
  if (question.kind === 'reply' && question.options.length === 0) {
    return { label: '', placeholder: 'Type your answer', toRun: false }
  }
  return { label: 'Or reply in your own words', placeholder: 'Type something else', toRun: false }
}

export function typedReplyRequest(question, reply, text) {
  if (reply.toRun) return textRequest(question, text)
  const message = String(text ?? '').trim()
  return message ? { message } : null
}

// The answer text without the question it ends with, for when the card beside
// it shows the same question. The backend writes that question as the last
// paragraph, in fixed lines. Text ending any other way, or on more than one
// question, is returned as it is.
const ASKED_LINE = /^(Outline: |Question: |Options: |Items: |\d+\. )/
const PROMPT = 'Question: '

export function withoutQuestion(content, question) {
  if (typeof content !== 'string' || !question) return content
  const start = content.lastIndexOf('\n\n')
  const lines = content.slice(start === -1 ? 0 : start + 2).trim().split('\n')
  const asked = lines.filter(line => line.startsWith(PROMPT))
  const same = asked.length === 1 && oneLine(asked[0].slice(PROMPT.length)) === oneLine(question.text)
  if (!same || !lines.every(line => ASKED_LINE.test(line))) return content
  return start === -1 ? '' : content.slice(0, start)
}

function oneLine(text) {
  return text.split(/\s+/).filter(Boolean).join(' ')
}
