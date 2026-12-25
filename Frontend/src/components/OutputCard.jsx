import CardPreview from './CardPreview.jsx'
import DownloadMenu from './DownloadMenu.jsx'
import { useDownload } from '../hooks/useDownload.js'
import { availableDownloads } from '../utils/downloadOptions.js'
import { outputLabel } from '../utils/outputList.js'

/* The card of anything the agent made: a chart, table, document or result archive, in the chat and in the sidebar
   (`small`). The whole card opens it; the icon on the right downloads it. `inert` cards cannot be picked while
   comparing. */
export default function OutputCard({ item, active = false, inert = false, small = false, onOpen, downloads = [], badges = null }) {
  const { title, subtitle } = outputLabel(item)
  const { busy, error, start } = useDownload()
  return (
    <div className="output-card" data-active={active || undefined} data-inert={inert || undefined} data-small={small || undefined}>
      <CardPreview item={item} small={small} />
      <div className="output-card-text">
        {onOpen ? (
          // Its ::after covers the card, so a click anywhere but the download opens it.
          <button
            type="button" className="output-card-title output-card-open" title={title} aria-label={`Open ${title}`}
            aria-pressed={active} disabled={inert} onClick={onOpen}
          >
            {title}
          </button>
        ) : <div className="output-card-title" title={title}>{title}</div>}
        {error
          ? <div role="alert" className="output-card-error">{error}</div>
          : <div className="output-card-subtitle">{busy ? `Preparing ${busy}…` : subtitle}</div>}
        {badges && <div className="output-card-badges">{badges}</div>}
      </div>
      <DownloadMenu compact title={title} options={availableDownloads(downloads)} busy={busy} onPick={start} />
    </div>
  )
}
