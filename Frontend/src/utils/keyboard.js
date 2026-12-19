// Keyboard activation for a clickable element that cannot be a <button>
// (it holds a button of its own): Enter or Space on the element itself.
export function activateOnKey(handler) {
  return (event) => {
    if (!handler || event.target !== event.currentTarget) return
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      handler(event)
    }
  }
}
