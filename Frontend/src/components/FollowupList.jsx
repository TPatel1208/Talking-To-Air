import { useId } from 'react'

// Next questions suggested by an answer. Picking one sends it as a message.
export default function FollowupList({ suggestions, onSend }) {
  const titleId = useId()
  return (
    <section className="followups" aria-labelledby={titleId}>
      <h3 id={titleId}>Ask next</h3>
      <ul>
        {suggestions.map((text, i) => (
          <li key={i}>
            <button type="button" onClick={() => onSend(text)}>
              <span>{text}</span>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M5 12h14M13 6l6 6-6 6"/>
              </svg>
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
