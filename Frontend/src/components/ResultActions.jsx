import { connectorNotices, downloadableResults, offersConnect } from '../utils/resultMode.js'
import { resultDownloads } from '../utils/downloadOptions.js'
import { smallButtonStyle } from '../utils/metadataUiHelpers.js'
import { downloadsWithoutCard } from '../utils/outputList.js'
import ModeBadge from './ModeBadge'
import OutputCard from './OutputCard.jsx'

/* Under an answer: why a run stopped on a missing connector, with a way to
 * connect it (none when the service is down), and a card for each finished
 * result no output card carries. */
export default function ResultActions({ results, onOpenConnectors, carriedOutputs = [] }) {
  const notices = connectorNotices(results)
  const downloads = downloadsWithoutCard(downloadableResults(results), carriedOutputs)
  if (!notices.length && !downloads.length) return null

  return (
    <div className="output-list">
      {notices.map((notice, i) => (
        <div
          key={notice.runId || i}
          style={{
            display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '10px',
            fontSize: '12px', lineHeight: 1.5, color: 'var(--text-secondary)',
            background: 'var(--attention-bg)', border: '1px solid var(--attention-border)',
            borderRadius: '10px', padding: '10px',
          }}
        >
          <span>{notice.reason}</span>
          {onOpenConnectors && offersConnect(notice) && (
            <button
              type="button" onClick={() => onOpenConnectors(notice.connector)}
              style={{ ...smallButtonStyle, flexShrink: 0, color: 'var(--teal-text)', fontWeight: 700, fontSize: '12px', padding: '6px 10px' }}
            >
              Connect {notice.connectorName}
            </button>
          )}
        </div>
      ))}
      {downloads.map(result => (
        <OutputCard
          key={result.runId} item={{ kind: 'result', data: result }} downloads={resultDownloads(result)}
          badges={downloads.length > 1 ? <ModeBadge badge={result.badge} /> : null}
        />
      ))}
    </div>
  )
}
