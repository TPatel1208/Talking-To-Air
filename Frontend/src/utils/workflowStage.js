// Pure state machine driving the chat's workflow strip. Takes the same
// SSE vocabulary useChat.js already switches on (status/job_progress/text/
// error/done) — no new event names — and folds each event into the small
// bit of state the strip renders: current stage, its human label, an
// optional detail (granule count / percent), whether the strip is active,
// and the stage a failure happened at (frozen once set, until the next
// turn's 'done'/new message resets it). The turn, each run and each lane
// also keep an ordered history of the tool calls they made (`calls`).

export const INITIAL_WORKFLOW_STATE = {
  stage: null,
  label: '',
  detail: null,
  failedStage: null,
  // The lane label that was running when a laned turn failed.
  failedLane: null,
  active: false,
  // One row per sub-agent the supervisor runs in parallel,
  // in order of first appearance. Events carrying a `lane` land here.
  lanes: [],
  // One row per workflow run or exploration task, keyed by run_id, in order
  // of first appearance.
  runs: [],
  // The turn's own tool calls, in order (see recordCall for a call's shape).
  calls: [],
  // Each lane's tool calls, keyed by lane id, kept beside the lane rows.
  laneCalls: {},
}

const STAGE_LABELS = {
  search: 'Searching',
  aoi: 'Resolving area',
  coverage: 'Checking coverage',
  estimate: 'Estimating size',
  submit: 'Submitting retrieval',
  progress: 'Retrieving data',
  open: 'Opening data',
  render: 'Rendering',
  working: 'Still working',
  queued: 'Waiting for a free slot',
  running: 'Running',
  finished: 'Done',
  explore: 'Exploring',
  'sources.areas.resolve': 'Resolving the area',
  'sources.monitors.find': 'Finding monitors',
  'sources.monitors.choose': 'Choosing the monitors',
  'sources.monitors.annual_highs': 'Fetching the 4th highs EPA publishes',
  'sources.monitors.local_hours': 'Fetching hourly monitor readings',
  'sources.monitors.site_days': 'Fetching daily monitor readings',
  'sources.monitors.readings': 'Fetching monitor readings',
  'sources.monitors.exceedance_days': 'Finding exceedance days',
  'sources.satellite.search': 'Searching datasets',
  'sources.satellite.describe': 'Describing a product',
  'sources.satellite.check_availability': 'Checking availability',
  'sources.satellite.get_data': 'Retrieving satellite data',
  'sources.satellite.get_point_series': 'Retrieving a point series',
  'sources.smoke.get_extent': 'Retrieving smoke extent',
  'sources.fires.detections': 'Finding active fire detections',
  'sources.ember.at_monitors': 'Retrieving EPA EMBER modelled ozone',
  'sources.ember.fire_ozone_map': 'Retrieving EPA EMBER modelled ozone',
  'sources.imagery.true_color': 'Getting a satellite image',
  'sources.spc.upper_air_chart': 'Getting the 850 mb weather chart',
  'operations.aggregate_time': 'Reducing over time',
  'operations.daily_peak': 'Finding daily peaks',
  'operations.day_ranks': 'Ranking the chosen days',
  'operations.design_value_days': "Working out each day's effect",
  'operations.design_values': 'Working out design values',
  'operations.difference': 'Differencing two grids',
  'operations.match_fire_days': 'Matching fires and readings by day',
  'operations.match_fire_ozone': 'Matching modelled fire ozone and readings',
  'operations.ratio': 'Computing a column ratio',
  'operations.regional_series': 'Computing a regional series',
  'operations.season_days': "Keeping the season's days",
  'operations.statistic': 'Computing a statistic',
  'operations.threshold': 'Checking against a threshold',
  'render.map': 'Drawing a map',
  'render.monitor_map': 'Drawing a monitor map',
  'render.polygon_map': 'Drawing a polygon map',
  'render.profile': 'Drawing a vertical profile',
  'render.ranked': 'Drawing the ranked days',
  'render.table': 'Preparing a table',
  'render.timeseries': 'Drawing a time series',
  'render.upper_air_map': 'Drawing an 850 hPa weather chart',
  'explain.citations': 'Looking up citations',
  'explain.lineage': 'Tracing how results were made',
  'explain.reliability': 'Reading reliability facts',
}

const WORKFLOW_PREFIX = 'workflow.'

export function humanize(name) {
  const text = String(name || '').replace(/[_-]+/g, ' ').trim()
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : ''
}

// A short readable label for a stage name, or null when it is not one we know.
export function stageLabel(stage) {
  if (!stage || typeof stage !== 'string') return null
  if (STAGE_LABELS[stage]) return STAGE_LABELS[stage]
  if (stage.startsWith(WORKFLOW_PREFIX)) return `Workflow: ${humanize(stage.slice(WORKFLOW_PREFIX.length))}`
  const summary = /^sources\.monitors\.(\w+)_summary$/.exec(stage)
  if (summary) return `Fetching ${summary[1]} monitor summaries`
  return null
}

// The run a status frame belongs to; null on the turn's own frames.
export function runIdOf(data) {
  if (typeof data?.run_id === 'string' && data.run_id) return data.run_id
  const nested = data?.detail && typeof data.detail === 'object' ? data.detail.run_id : null
  return typeof nested === 'string' && nested ? nested : null
}

const FINISHED = 'finished'

// Heartbeats and run announcements: they say a row is alive or name it, not
// which tool it is calling.
const NON_CALL_STAGES = new Set(['working', 'queued', 'running', FINISHED, 'explore'])

// Whether a status frame's stage names a tool call.
function isCallStage(stage) {
  return typeof stage === 'string' && stage !== ''
    && !NON_CALL_STAGES.has(stage) && !stage.startsWith(WORKFLOW_PREFIX)
}

// A readable label for a call's stage, falling back to its last name segment.
function callLabel(stage) {
  return stageLabel(stage) || humanize(String(stage || '').split('.').pop()) || String(stage || '')
}

function numericDetail(detail) {
  if (typeof detail === 'number' && Number.isFinite(detail)) return detail
  const progress = detail && typeof detail === 'object' ? detail.progress : null
  return typeof progress === 'number' && Number.isFinite(progress) ? progress : null
}

// A `finished` frame reports failure in detail.status, or for lanes in its message.
function finishedFailed(data) {
  const status = data?.detail && typeof data.detail === 'object' ? data.detail.status : null
  if (typeof status === 'string') return status === 'failed'
  return typeof data?.message === 'string' && /^failed\b/i.test(data.message.trim())
}

function closeCall(call, status, now) {
  return call.status === 'running' ? { ...call, status, endedAt: now } : call
}

// The calls with any still running closed as `status` at `now`.
export function closeRunningCalls(calls, status, now) {
  return (calls || []).map(call => closeCall(call, status, now))
}

function replaceLast(calls, call) {
  return [...calls.slice(0, -1), call]
}

// Folds one status frame into a row's ordered call history. A call is
// { stage, label, message, detail, step, status, startedAt, endedAt }:
// status is running | done | failed, detail a number or null, step the
// workflow step it ran under or null, times in ms (endedAt null while
// running). A new call starts when the stage (or workflow step) changes and
// the previous one closes as done; heartbeat frames are skipped.
function recordCall(calls = [], data, now) {
  const stage = data?.stage
  const last = calls[calls.length - 1]
  const running = last?.status === 'running' ? last : null
  if (stage === FINISHED) {
    return running ? replaceLast(calls, closeCall(running, finishedFailed(data) ? 'failed' : 'done', now)) : calls
  }
  if (stage != null && !isCallStage(stage)) return calls
  const message = cleanStatusMessage(data?.message)
  const detail = numericDetail(data?.detail)
  const step = data?.detail && typeof data.detail.step === 'string' ? data.detail.step : null
  if (running && (stage == null || stage === running.stage) && (step == null || step === running.step)) {
    return replaceLast(calls, { ...running, message: message || running.message, detail: detail ?? running.detail })
  }
  if (stage == null) return calls
  const closed = running ? replaceLast(calls, closeCall(running, 'done', now)) : calls
  return [...closed, {
    stage, label: callLabel(stage), message, detail, step,
    status: 'running', startedAt: now, endedAt: null,
  }]
}

// Sets the running call's progress from a job_progress frame.
function progressCall(calls = [], progress) {
  const last = calls[calls.length - 1]
  return last?.status === 'running' ? replaceLast(calls, { ...last, detail: progress }) : calls
}

function updateRun(runs, data, now) {
  const runId = runIdOf(data)
  const existing = runs.find(row => row.runId === runId)
  const row = existing || {
    runId, kind: 'task', name: null, version: null, mode: null, objective: null,
    steps: [], step: null, stage: null, message: '', done: false,
    // The run's tool calls in order; `steps` holds the workflow's declared step names.
    calls: [],
    // Set while an exploration task waits for a free slot.
    queued: false,
    // The order the run started in, once it has; a queued task has not.
    started: null,
    // The status the run's `finished` frame named.
    status: null,
  }
  const detail = data.detail && typeof data.detail === 'object' ? data.detail : {}
  const next = { ...row, calls: recordCall(row.calls, data, now) }
  if (data.stage === FINISHED) {
    // The run's closing frame: the row is done and keeps what it was last doing.
    next.done = true
    next.status = typeof detail.status === 'string' ? detail.status : row.status
    next.queued = false
    return existing ? runs.map(r => (r === existing ? next : r)) : [...runs, next]
  }
  if (typeof data.stage === 'string' && data.stage.startsWith(WORKFLOW_PREFIX)) {
    next.kind = 'workflow'
    next.name = detail.workflow ?? data.stage.slice(WORKFLOW_PREFIX.length)
    next.version = detail.version ?? row.version
    next.mode = detail.mode ?? row.mode
    next.steps = Array.isArray(detail.steps) ? detail.steps : row.steps
  } else if (data.stage === 'explore') {
    next.kind = 'explore'
    next.objective = detail.objective ?? row.objective
  }
  next.queued = data.stage === 'explore' && detail.queued === true
  if (!next.queued && next.started == null) {
    next.started = runs.reduce((most, r) => Math.max(most, r.started ?? -1), -1) + 1
  }
  if (typeof detail.step === 'string') next.step = detail.step
  next.stage = data.stage ?? row.stage
  next.message = data.message ?? row.message
  return existing ? runs.map(r => (r === existing ? next : r)) : [...runs, next]
}

// The run a failed turn failed at: the one its results or its own closing frame
// say failed, else the most recently started run still going.
function failedRun(runs, data) {
  const results = Array.isArray(data?.results) ? data.results : []
  const named = results.find(result => result?.status === 'failed' && result.run_id
    && runs.some(row => row.runId === result.run_id))
  if (named) return runs.find(row => row.runId === named.run_id)
  const closedFailed = runs.find(row => row.done && row.status === 'failed')
  if (closedFailed) return closedFailed
  const going = runs.filter(row => !row.done)
  if (!going.length) return null
  const started = going.filter(row => row.started != null)
  if (!started.length) return going[going.length - 1]
  return started.reduce((latest, row) => (row.started > latest.started ? row : latest))
}

// What a run row shows: a title, where it is, and what it is doing now.
export function runRowView(row) {
  const current = stageLabel(row.stage)
  const ended = !row.status || row.status === 'done' ? 'Done' : humanize(row.status)
  const activity = row.done ? ended : (current || cleanStatusMessage(row.message) || '')
  if (row.kind === 'workflow') {
    const total = row.steps.length
    const index = row.step == null ? -1 : row.steps.indexOf(row.step)
    let position = ''
    if (index >= 0) position = `Step ${index + 1} of ${total}`
    else if (total) position = `${total} steps`
    return { title: humanize(row.name), position, activity: row.stage?.startsWith(WORKFLOW_PREFIX) ? '' : activity }
  }
  if (row.kind === 'explore') {
    if (row.queued) {
      return { title: `Waiting to explore: ${row.objective || ''}`.trim(), position: '', activity: '', current: '' }
    }
    return { title: 'Exploring', position: '', activity: row.objective || activity, current: row.stage === 'explore' ? '' : activity }
  }
  return { title: activity || stageLabel(row.stage) || row.stage || '', position: '', activity: '' }
}

// The row for `data.lane`, updated by `change`, appended if it is new.
function updateLane(lanes, data, change) {
  const existing = lanes.find(row => row.lane === data.lane)
  const row = existing || {
    lane: data.lane, label: data.lane_label || '', stage: null, message: '', detail: null, done: false,
  }
  const updated = { ...row, ...change(row) }
  return existing ? lanes.map(r => (r === existing ? updated : r)) : [...lanes, updated]
}

export function cleanStatusMessage(msg) {
  if (!msg || typeof msg !== 'string') return ''
  return msg
    .replace(/\s*[([]?\s*[-—–]?\s*\d+\s*(?:seconds?|secs?|s)\s*elapsed\s*[)\]]?(?:\.\.\.)?\s*/gi, '')
    .trim()
}

// Every running call, on the turn, its runs and its lanes, closed as failed.
function failRunningCalls(state, now) {
  const laneCalls = {}
  for (const [lane, calls] of Object.entries(state.laneCalls || {})) {
    laneCalls[lane] = closeRunningCalls(calls, 'failed', now)
  }
  return {
    ...state,
    calls: closeRunningCalls(state.calls, 'failed', now),
    runs: (state.runs || []).map(row => ({ ...row, calls: closeRunningCalls(row.calls, 'failed', now) })),
    laneCalls,
  }
}

// `now` stamps the calls a frame starts or ends; tests pass a fixed clock.
export function applyWorkflowEvent(state, event, data, now = Date.now()) {
  switch (event) {
    case 'status': {
      if (runIdOf(data) && !data?.lane) {
        return { ...state, runs: updateRun(state.runs || [], data, now), active: true }
      }
      if (data?.lane) {
        const lanes = updateLane(state.lanes || [], data, row => ({
          stage: data.stage ?? row.stage,
          message: data.message ?? row.message,
          detail: 'detail' in data && data.detail != null ? data.detail : row.detail,
          // The executor closes every lane with stage 'finished' (message
          // "Done" or "Failed"); the row stays, so the other lanes still read.
          done: data.stage === 'finished' || row.done,
        }))
        const laneCalls = {
          ...(state.laneCalls || {}),
          [data.lane]: recordCall(state.laneCalls?.[data.lane], data, now),
        }
        return { ...state, lanes, laneCalls, active: true }
      }
      const message = cleanStatusMessage(data?.message ?? state.label)
      const stage = data?.stage ?? state.stage
      const isNewStage = data?.stage != null && data.stage !== state.stage
      const rawDetail = data && 'detail' in data ? data.detail : null
      const detail = stage === 'working'
        ? null
        : (rawDetail != null ? rawDetail : (isNewStage ? null : state.detail))
      return { ...state, stage, label: message, detail, calls: recordCall(state.calls, data, now), active: true }
    }
    case 'job_progress': {
      if (data?.lane && typeof data.progress === 'number') {
        const laneCalls = {
          ...(state.laneCalls || {}),
          [data.lane]: progressCall(state.laneCalls?.[data.lane], data.progress),
        }
        const lanes = updateLane(state.lanes || [], data, () => ({ detail: data.progress }))
        return { ...state, lanes, laneCalls, active: true }
      }
      if (data && typeof data.progress === 'number') {
        const runId = runIdOf(data)
        if (runId && (state.runs || []).some(row => row.runId === runId)) {
          const runs = state.runs.map(row => (
            row.runId === runId ? { ...row, calls: progressCall(row.calls, data.progress) } : row
          ))
          return { ...state, runs, detail: data.progress, active: true }
        }
        return { ...state, detail: data.progress, calls: progressCall(state.calls, data.progress), active: true }
      }
      return state
    }
    case 'text':
      // Collapses cleanly the moment the first answer token arrives — the
      // last stage/label are preserved (not cleared) so a strip that
      // re-expands later (e.g. a second tool call) has context, but
      // `active: false` is what the strip actually reads to hide itself.
      return { ...state, active: false }
    case 'error': {
      const failed = failRunningCalls(state, now)
      // On a laned turn the single-strip stage is only the outer heartbeat;
      // what failed is the lane still running.
      const running = (state.lanes || []).find(row => !row.done)
      if (running) {
        return { ...failed, failedStage: running.stage, failedLane: running.label, active: false }
      }
      const runningRun = failedRun(state.runs || [], data)
      if (runningRun) {
        const { title } = runRowView({ ...runningRun, done: false, queued: false })
        return { ...failed, failedStage: runningRun.stage, failedLane: title, active: false }
      }
      return { ...failed, failedStage: state.stage, active: false }
    }
    case 'done':
      return { ...INITIAL_WORKFLOW_STATE }
    default:
      return state
  }
}
