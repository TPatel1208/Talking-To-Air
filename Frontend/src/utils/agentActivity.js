// The tool calls a turn made, read off the live workflow state into the shape
// a message keeps and AgentSteps renders:
//
//   { runs:  [{ runId, kind, title, name, objective, status, calls }],
//     lanes: [{ lane, title, calls }],
//     calls: [...] }            // the turn's own calls
//
// Calls are the reducer's call records (see recordCall in workflowStage.js).
// Only rows with at least one call are kept; with none anywhere the activity
// is undefined.

import { closeRunningCalls, humanize } from './workflowStage.js'

function runTitle(row) {
  if (row.kind === 'workflow') return humanize(row.name) || 'Workflow'
  if (row.kind === 'explore') return row.objective ? `Exploration: ${row.objective}` : 'Exploration'
  return 'Task'
}

function build(workflowStage, closeCalls) {
  if (!workflowStage) return undefined
  const runs = (workflowStage.runs || [])
    .filter(row => row.calls?.length)
    .map(row => ({
      runId: row.runId,
      kind: row.kind,
      title: runTitle(row),
      name: row.name ?? null,
      objective: row.objective ?? null,
      status: row.status ?? (row.done ? 'done' : null),
      calls: closeCalls(row.calls),
    }))
  const laneCalls = workflowStage.laneCalls || {}
  const lanes = (workflowStage.lanes || [])
    .filter(row => laneCalls[row.lane]?.length)
    .map(row => ({
      lane: row.lane,
      title: row.label || `Lane ${row.lane}`,
      calls: closeCalls(laneCalls[row.lane]),
    }))
  const calls = closeCalls(workflowStage.calls || [])
  if (!runs.length && !lanes.length && !calls.length) return undefined
  return { runs, lanes, calls }
}

function deepFreeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value)
    Object.values(value).forEach(deepFreeze)
  }
  return value
}

// The activity as it stands mid-turn, running calls left running.
export function liveActivity(workflowStage) {
  return build(workflowStage, calls => calls)
}

// The frozen activity a finished message keeps. A call still running when
// the turn ended closes as failed when it ended by `error`, else as done.
export function activitySnapshot(workflowStage, endedBy, now = Date.now()) {
  const status = endedBy === 'error' ? 'failed' : 'done'
  return deepFreeze(build(workflowStage, calls => closeRunningCalls(calls, status, now)))
}

// Every disclosure AgentSteps shows, in order: runs, lanes, then the turn's own.
export function activityGroups(activity) {
  if (!activity) return []
  const groups = [
    ...(activity.runs || []).map(run => ({ key: `run:${run.runId}`, title: run.title, calls: run.calls })),
    ...(activity.lanes || []).map(lane => ({ key: `lane:${lane.lane}`, title: lane.title, calls: lane.calls })),
  ]
  if (activity.calls?.length) groups.push({ key: 'turn', title: 'Agent steps', calls: activity.calls })
  return groups.filter(group => group.calls?.length)
}

// "0.4 s", "12.0 s", "2 m 5 s"; null while the call is still running.
export function formatCallDuration(call) {
  if (call?.endedAt == null || call.startedAt == null) return null
  const ms = Math.max(0, call.endedAt - call.startedAt)
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`
  const seconds = Math.round(ms / 1000)
  return `${Math.floor(seconds / 60)} m ${seconds % 60} s`
}
