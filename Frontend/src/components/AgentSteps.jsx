import { useId, useState } from 'react'
import { activityGroups, formatCallDuration } from '../utils/agentActivity'

const STATUS = {
  done: { icon: '✓', text: 'Done', color: 'var(--teal)' },
  failed: { icon: '✕', text: 'Failed', color: 'var(--error, #c0392b)' },
  running: { icon: '•', text: 'Running', color: 'var(--text-muted)' },
}

function CallRow({ call }) {
  const status = STATUS[call.status] || STATUS.running
  const duration = formatCallDuration(call)
  return (
    <li style={{ display: 'flex', alignItems: 'baseline', gap: '8px', padding: '2px 0' }}>
      <span role="img" aria-label={status.text} title={status.text}
        style={{ width: '12px', flexShrink: 0, textAlign: 'center', color: status.color, fontSize: '11px' }}>
        {status.icon}
      </span>
      <span style={{ color: call.status === 'failed' ? status.color : 'var(--text-secondary)' }}>{call.label}</span>
      <span style={{
        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
        fontSize: '10.5px', color: 'var(--text-muted)', opacity: 0.85,
      }}>
        {call.stage}
      </span>
      {duration && <span style={{ marginLeft: 'auto', color: 'var(--text-muted)', flexShrink: 0 }}>{duration}</span>}
    </li>
  )
}

function StepsDisclosure({ title, calls, live }) {
  const [open, setOpen] = useState(live)
  const panelId = useId()
  const failed = calls.some(call => call.status === 'failed')
  const running = calls.some(call => call.status === 'running')
  const count = `${calls.length} ${calls.length === 1 ? 'step' : 'steps'}`
  return (
    <div style={{ border: '1px solid var(--border)', borderRadius: '6px', background: 'var(--bg-card)' }}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen(value => !value)}
        style={{
          display: 'flex', alignItems: 'center', gap: '6px', width: '100%',
          padding: '4px 8px', background: 'none', border: 'none', cursor: 'pointer',
          font: 'inherit', fontSize: '12px', color: 'var(--text-muted)', textAlign: 'left',
        }}
      >
        <span aria-hidden="true" style={{ fontSize: '9px', width: '10px' }}>{open ? '▾' : '▸'}</span>
        <span style={{ fontWeight: 600, color: 'var(--text-secondary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {title}
        </span>
        <span>· {count}</span>
        {failed && <span style={{ color: 'var(--error, #c0392b)' }}>· failed</span>}
        {!failed && running && <span style={{ color: 'var(--teal)' }}>· running</span>}
      </button>
      <ol
        id={panelId}
        hidden={!open}
        style={{ listStyle: 'none', margin: 0, padding: '0 8px 6px 8px', fontSize: '12px', lineHeight: 1.4 }}
      >
        {calls.map((call, index) => <CallRow key={`${call.stage}-${call.startedAt}-${index}`} call={call} />)}
      </ol>
    </div>
  )
}

/* The tool calls a turn made, one collapsible list per run, lane and the
 * turn's own calls. Renders nothing when no calls were recorded; open by
 * default while the turn is live. */
export default function AgentSteps({ activity, live = false }) {
  const groups = activityGroups(activity)
  if (!groups.length) return null
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', margin: '4px 0' }}>
      {groups.map(group => (
        <StepsDisclosure key={group.key} title={group.title} calls={group.calls} live={live} />
      ))}
    </div>
  )
}
