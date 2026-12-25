import { documentDownloads } from '../utils/downloadOptions.js'
import { normalizeDocuments } from '../utils/documentDownload.js'
import OutputCard from './OutputCard.jsx'

/* A card for each document: those a turn wrote, under its answer, or with `listed` the rows of the Documents tab. */
export default function DocumentActions({ documents, onOpen, openId = null, listed = false }) {
  const items = listed ? documents : normalizeDocuments(documents)
  if (!items.length) return null
  return (
    <div className="output-list">
      {items.map(doc => {
        const open = doc.id === openId
        return (
          <OutputCard
            key={doc.id} item={{ kind: 'document', data: doc }} active={open} small={listed}
            // An open document stays as it is, rather than adding a history entry.
            onOpen={onOpen && (() => { if (!open) onOpen(doc) })}
            downloads={documentDownloads(doc)}
          />
        )
      })}
    </div>
  )
}
