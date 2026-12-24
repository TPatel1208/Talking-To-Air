import { useId, useState } from 'react'
import {
  addItem, confirmListRequest, filterChoices, itemLabel, itemType, optionText, pickManyRequest, pickOneChoices,
  removeItem, textRequest, togglePick, typedReply, typedReplyRequest, MAX_TEXT_ANSWER_CHARS, SEARCHABLE_CHOICES,
} from '../utils/pausedQuestion'

// The card for a question the agent is waiting on. `question` is the
// normalised payload (utils/pausedQuestion.js); `onAnswer` receives the
// request to send: {message, answer}, or {message} alone for a reply sent as
// an ordinary message, which is offered only with `canReply`. The logic for
// each kind lives in the util; the styles are in index.css.

function Choices({ question, onAnswer }) {
  const [query, setQuery] = useState('')
  const choices = pickOneChoices(question)
  const shown = filterChoices(choices, query)
  return (
    <>
      {choices.length > SEARCHABLE_CHOICES && (
        <input
          type="search"
          value={query}
          onChange={e => setQuery(e.target.value)}
          placeholder={`Search ${choices.length} options`}
          aria-label="Search the options"
          className="question-input"
        />
      )}
      <div className="question-choices">
        {shown.map(choice => (
          <button key={choice.label} type="button" className={`question-choice${choices.length === 1 ? ' question-choice-only' : ''}`} onClick={() => onAnswer(choice.request)}>
            <span className="question-choice-label">{choice.label}</span>
            {choice.detail && <span className="question-choice-detail">{choice.detail}</span>}
          </button>
        ))}
        {shown.length === 0 && <span className="question-empty">No options match “{query}”.</span>}
      </div>
    </>
  )
}

function PickMany({ question, onAnswer }) {
  const [picked, setPicked] = useState([])
  const request = pickManyRequest(question, picked)
  return (
    <>
      <div className="question-choices">
        {question.options.map((option, index) => (
          <label key={index} className="question-choice question-choice-check">
            <input
              type="checkbox"
              checked={picked.includes(index)}
              onChange={() => setPicked(prev => togglePick(prev, index))}
            />
            <span className="question-choice-label">{optionText(option)}</span>
          </label>
        ))}
      </div>
      <button type="button" disabled={!request} onClick={() => onAnswer(request)} className="question-submit">
        {picked.length > 0 ? `Confirm ${picked.length}` : 'Confirm'}
      </button>
    </>
  )
}

function ConfirmList({ question, onAnswer }) {
  const type = itemType(question.items)
  const [items, setItems] = useState(question.items)
  const [draft, setDraft] = useState('')
  const [problem, setProblem] = useState('')
  const request = confirmListRequest(question, items)

  const add = () => {
    const next = addItem(items, type, draft)
    if (next.error) {
      setProblem(next.error)
      return
    }
    setItems(next.items)
    setDraft('')
    setProblem('')
  }

  return (
    <>
      <div className="question-items">
        {items.map((item, index) => (
          <span key={`${itemLabel(item)}-${index}`} className="question-item">
            {itemLabel(item)}
            <button
              type="button"
              onClick={() => setItems(prev => removeItem(prev, index))}
              aria-label={`Remove ${itemLabel(item)}`}
            >
              ×
            </button>
          </span>
        ))}
        {items.length === 0 && <span className="question-empty">Nothing left to confirm.</span>}
      </div>
      {type !== 'fixed' && (
        <div className="question-row">
          <input
            type={type === 'date' ? 'date' : type === 'number' ? 'number' : 'text'}
            value={draft}
            onChange={e => { setDraft(e.target.value); setProblem('') }}
            onKeyDown={e => { if (e.key === 'Enter') add() }}
            aria-label="Add an item"
            className="question-input"
          />
          <button type="button" onClick={add} className="question-secondary">Add</button>
        </div>
      )}
      {problem && <span role="alert" className="question-problem">{problem}</span>}
      <button type="button" disabled={!request} onClick={() => onAnswer(request)} className="question-submit">
        Confirm {items.length}
      </button>
    </>
  )
}

function TypedAnswer({ label, placeholder, maxLength, requestFor, onAnswer }) {
  const [text, setText] = useState('')
  const inputId = useId()
  const request = requestFor(text)
  return (
    <form
      className="question-typed"
      onSubmit={e => {
        e.preventDefault()
        if (request) onAnswer(request)
      }}
    >
      {label && <label htmlFor={inputId}>{label}</label>}
      <div className="question-row">
        <input
          id={inputId}
          value={text}
          maxLength={maxLength}
          onChange={e => setText(e.target.value)}
          placeholder={placeholder}
          aria-label={label ? undefined : 'Your answer'}
          autoComplete="off"
          className="question-input"
        />
        <button type="submit" disabled={!request} className="question-secondary">Send</button>
      </div>
    </form>
  )
}

function Outline({ outline }) {
  return (
    <div className="question-outline">
      {outline.title && <div className="question-outline-title">{outline.title}</div>}
      <ol>
        {outline.sections.map((section, index) => (
          <li key={index}>
            <span className="question-outline-section">{section.title}</span>
            {section.results === 0 && <span className="question-outline-gap">No results yet</span>}
            {section.guidance && <span className="question-outline-guidance">{section.guidance}</span>}
          </li>
        ))}
      </ol>
    </div>
  )
}

export default function QuestionCard({ question, onAnswer, canReply = false }) {
  const titleId = useId()
  if (!question || !onAnswer) return null

  const reply = typedReply(question, canReply)
  return (
    <section className="question-card" aria-labelledby={titleId}>
      <header className="question-header">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>
        </svg>
        Needs your answer
      </header>
      <div className="question-body">
        <p id={titleId} className="question-text">{question.text || 'How should this continue?'}</p>
        {question.outline && <Outline outline={question.outline} />}
        {(question.kind === 'pick_one' || question.kind === 'reply') && question.options.length > 0 && (
          <Choices question={question} onAnswer={onAnswer} />
        )}
        {question.kind === 'pick_many' && <PickMany question={question} onAnswer={onAnswer} />}
        {question.kind === 'confirm_list' && <ConfirmList question={question} onAnswer={onAnswer} />}
        {question.kind === 'text' && (
          <TypedAnswer
            placeholder="Type your answer"
            maxLength={MAX_TEXT_ANSWER_CHARS}
            requestFor={text => textRequest(question, text)}
            onAnswer={onAnswer}
          />
        )}
        {reply && (
          <TypedAnswer
            label={reply.label}
            placeholder={reply.placeholder}
            maxLength={MAX_TEXT_ANSWER_CHARS}
            requestFor={text => typedReplyRequest(question, reply, text)}
            onAnswer={onAnswer}
          />
        )}
      </div>
    </section>
  )
}
