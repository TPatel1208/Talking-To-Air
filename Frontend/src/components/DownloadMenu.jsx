import { useEffect, useId, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

const MENU_WIDTH = 250
const ITEM_HEIGHT = 52
const EDGE = 8

function DownloadIcon() {
  return (
    <svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 3v12M7 10l5 5 5-5M5 21h14" />
    </svg>
  )
}

// Under the button, or above it where the window has no room below.
function placeMenu(button, count) {
  const rect = button.getBoundingClientRect()
  const left = Math.max(EDGE, Math.min(rect.right - MENU_WIDTH, window.innerWidth - MENU_WIDTH - EDGE))
  const below = window.innerHeight - rect.bottom >= count * ITEM_HEIGHT + 2 * EDGE
  return below ? { left, top: rect.bottom + 4 } : { left, bottom: window.innerHeight - rect.top + 4 }
}

/* The one download control: an icon on a card (`compact`), or a labelled button in the pane's header. Several files open a
   menu of formats; a single one saves straight away. Drawn in the body, so a scrolling list cannot clip it. */
export default function DownloadMenu({ title, options, busy = null, onPick, compact = false }) {
  const [place, setPlace] = useState(null)
  const button = useRef(null)
  const menu = useRef(null)
  const menuId = useId()
  const single = options.length === 1 && !options[0].unavailable
  const open = place !== null

  useEffect(() => {
    if (!open) return undefined
    menu.current?.querySelector('[role="menuitem"]:not(:disabled)')?.focus({ preventScroll: true })
    const close = () => setPlace(null)
    const closeOutside = event => {
      if (!menu.current?.contains(event.target) && !button.current?.contains(event.target)) close()
    }
    document.addEventListener('pointerdown', closeOutside)
    window.addEventListener('scroll', close, true)
    window.addEventListener('resize', close)
    return () => {
      document.removeEventListener('pointerdown', closeOutside)
      window.removeEventListener('scroll', close, true)
      window.removeEventListener('resize', close)
    }
  }, [open])

  if (!options.length) return null

  function closeToButton() {
    setPlace(null)
    button.current?.focus({ preventScroll: true })
  }

  function handleClick() {
    if (busy) return
    if (single) onPick(options[0])
    else setPlace(open ? null : placeMenu(button.current, options.length))
  }

  function handleKeys(event) {
    if (event.key === 'Escape') {
      event.stopPropagation()
      closeToButton()
    } else if (event.key === 'Tab') {
      closeToButton()
    } else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
      event.preventDefault()
      const items = [...menu.current.querySelectorAll('[role="menuitem"]:not(:disabled)')]
      const at = items.indexOf(document.activeElement)
      const next = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: items.length - 1 }[event.key]
      items.at(next % items.length)?.focus()
    }
  }

  return (
    <>
      <button
        ref={button}
        type="button"
        className={compact ? 'download-icon' : 'download-button'}
        onClick={handleClick}
        aria-disabled={busy ? true : undefined}
        aria-label={compact ? `Download ${title}` : undefined}
        title={single ? `Download ${options[0].label}` : 'Download'}
        {...(single ? {} : { 'aria-haspopup': 'menu', 'aria-expanded': open, 'aria-controls': open ? menuId : undefined })}
      >
        <DownloadIcon />
        {!compact && (busy ? 'Preparing…' : 'Download')}
      </button>
      {open && createPortal(
        <div
          ref={menu} id={menuId} role="menu" aria-label={`Download ${title}`} className="download-menu"
          style={{ ...place, width: MENU_WIDTH }} onKeyDown={handleKeys}
        >
          {options.map(option => (
            <button
              key={option.key} type="button" role="menuitem" tabIndex={-1} disabled={option.unavailable} aria-label={option.label}
              onClick={() => { closeToButton(); onPick(option) }}
            >
              <span className="download-menu-label">{option.label}</span>
              <span className="download-menu-detail">{option.detail}</span>
            </button>
          ))}
        </div>,
        document.body,
      )}
    </>
  )
}
