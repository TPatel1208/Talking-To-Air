import assert from 'node:assert/strict'
import test from 'node:test'
import { applyWorkflowEvent, INITIAL_WORKFLOW_STATE } from '../src/utils/workflowStage.js'
import {
  activityGroups, activitySnapshot, formatCallDuration, liveActivity,
} from '../src/utils/agentActivity.js'

// Folds [event, data, now] triples; a bare object is a status frame.
function fold(frames, state = INITIAL_WORKFLOW_STATE) {
  return frames.reduce((acc, frame, index) => {
    const [event, data, now] = Array.isArray(frame) ? frame : ['status', frame, (index + 1) * 1000]
    return applyWorkflowEvent(acc, event, data, now)
  }, state)
}

const EXPLORE = {
  message: 'Exploring', stage: 'explore', run_id: 'run-ex-1',
  detail: { objective: 'Compare ozone and NO2 near the coast' },
}
const WORKFLOW = {
  message: 'Starting no2_regional_trend', stage: 'workflow.no2_regional_trend', run_id: 'run-wf-1',
  detail: { workflow: 'no2_regional_trend', steps: ['area', 'fetch'] },
}
const NJ = { lane: '1.0', lane_label: 'Satellite · NO2 · the OTC' }

test('a new stage starts a call and closes the previous one as done', () => {
  const state = fold([
    { message: 'Searching datasets...', stage: 'sources.satellite.search' },
    { message: 'Checking availability', stage: 'sources.satellite.check_availability' },
  ])

  assert.deepEqual(state.calls, [
    {
      stage: 'sources.satellite.search', label: 'Searching datasets', message: 'Searching datasets...',
      detail: null, step: null, status: 'done', startedAt: 1000, endedAt: 2000,
    },
    {
      stage: 'sources.satellite.check_availability', label: 'Checking availability', message: 'Checking availability',
      detail: null, step: null, status: 'running', startedAt: 2000, endedAt: null,
    },
  ])
})

test('the same stage updates the running call\'s message and numeric detail', () => {
  const state = fold([
    { message: 'Checking coverage...', stage: 'coverage' },
    { message: 'Checking coverage — 14 granules (10s elapsed)', stage: 'coverage', detail: 14 },
    { message: 'Still checking', stage: 'coverage', detail: 'not a number' },
  ])

  assert.equal(state.calls.length, 1)
  assert.equal(state.calls[0].message, 'Still checking')
  assert.equal(state.calls[0].detail, 14)
  assert.equal(state.calls[0].status, 'running')
})

test('heartbeat and run-announcing stages never start a call', () => {
  const state = fold([
    { message: 'Searching', stage: 'search' },
    { message: 'Still working — 10s elapsed', stage: 'working', detail: 10 },
    { message: 'Waiting', stage: 'queued' },
    { message: 'Running', stage: 'running' },
    { message: 'Searching more', stage: 'search' },
  ])

  assert.deepEqual(state.calls.map(call => call.stage), ['search'])
  assert.equal(state.calls[0].message, 'Searching more')
  // The strip still reads the heartbeat as its current stage.
  assert.equal(state.stage, 'search')

  const run = fold([EXPLORE, WORKFLOW]).runs
  assert.deepEqual(run.map(row => row.calls), [[], []])
})

test('job progress sets the running call\'s detail', () => {
  const state = fold([
    { message: 'Retrieving data...', stage: 'progress' },
    ['job_progress', { job_handle: 'j1', progress: 40 }, 1500],
  ])
  assert.equal(state.calls[0].detail, 40)
  assert.equal(state.detail, 40)
})

test('run rows keep their own calls and the finished frame closes the last one', () => {
  const state = fold([
    EXPLORE,
    { message: 'Searching', stage: 'sources.satellite.search', run_id: 'run-ex-1' },
    { message: 'Fetching', stage: 'sources.satellite.get_data', run_id: 'run-ex-1' },
    { message: 'Failed', stage: 'finished', run_id: 'run-ex-1', detail: { status: 'failed' } },
  ])

  const [row] = state.runs
  assert.deepEqual(row.calls.map(call => [call.stage, call.status, call.endedAt]), [
    ['sources.satellite.search', 'done', 3000],
    ['sources.satellite.get_data', 'failed', 4000],
  ])
  assert.deepEqual(state.calls, [])
})

test('a workflow keeps its declared steps apart from its calls, and a step change starts a call', () => {
  const state = fold([
    WORKFLOW,
    { message: 'Resolving', stage: 'sources.areas.resolve', run_id: 'run-wf-1', detail: { step: 'area' } },
    { message: 'Resolving again', stage: 'sources.areas.resolve', run_id: 'run-wf-1', detail: { step: 'fetch' } },
    { message: 'Done', stage: 'finished', run_id: 'run-wf-1', detail: { status: 'done' } },
  ])

  const [row] = state.runs
  assert.deepEqual(row.steps, ['area', 'fetch'])
  assert.deepEqual(row.calls.map(call => [call.step, call.status]), [['area', 'done'], ['fetch', 'done']])
})

test('lanes keep calls beside their rows and close on their finished frame', () => {
  const state = fold([
    { message: 'Running', stage: 'running', ...NJ },
    { message: 'Searching', stage: 'search', ...NJ },
    ['job_progress', { progress: 25, ...NJ }, 2500],
    { message: 'Opening', stage: 'open', ...NJ },
    { message: 'Failed', stage: 'finished', ...NJ },
  ])

  assert.deepEqual(state.laneCalls['1.0'].map(call => [call.stage, call.status, call.detail]), [
    ['search', 'done', 25],
    ['open', 'failed', null],
  ])
  // The lane row keeps the shape the strip reads.
  assert.deepEqual(Object.keys(state.lanes[0]).sort(), ['detail', 'done', 'label', 'lane', 'message', 'stage'])
})

test('an error fails every running call on the turn, its runs and its lanes', () => {
  const state = fold([
    { message: 'Searching', stage: 'search' },
    { message: 'Opening', stage: 'open', ...NJ },
    EXPLORE,
    { message: 'Fetching', stage: 'sources.satellite.get_data', run_id: 'run-ex-1' },
    ['error', { detail: 'boom' }, 9000],
  ])

  assert.deepEqual(state.calls.map(call => [call.status, call.endedAt]), [['failed', 9000]])
  assert.deepEqual(state.laneCalls['1.0'].map(call => call.status), ['failed'])
  assert.deepEqual(state.runs[0].calls.map(call => call.status), ['failed'])
  assert.equal(state.failedLane, 'Satellite · NO2 · the OTC')
})

test('done still resets the live state to its initial value', () => {
  const state = fold([{ message: 'Searching', stage: 'search' }])
  assert.deepEqual(applyWorkflowEvent(state, 'done', {}), INITIAL_WORKFLOW_STATE)
})

test('the snapshot keeps rows with calls, closes running calls as done and freezes', () => {
  const state = fold([
    EXPLORE,
    { message: 'Searching', stage: 'sources.satellite.search', run_id: 'run-ex-1' },
    WORKFLOW,
    { message: 'Running', stage: 'running', ...NJ },
    { message: 'Searching', stage: 'search' },
  ])

  const activity = activitySnapshot(state, 'done', 10000)
  assert.deepEqual(activity.runs.map(run => [run.runId, run.kind, run.title]), [
    ['run-ex-1', 'explore', 'Exploration: Compare ozone and NO2 near the coast'],
  ])
  assert.deepEqual(activity.lanes, [])
  assert.deepEqual(activity.calls.map(call => [call.stage, call.status, call.endedAt]), [['search', 'done', 10000]])
  assert.equal(activity.runs[0].calls[0].status, 'done')
  assert.equal(activity.runs[0].calls[0].endedAt, 10000)
  assert.ok(Object.isFrozen(activity))
  assert.ok(Object.isFrozen(activity.runs[0].calls[0]))
  // The live state is left as it was.
  assert.equal(state.calls[0].status, 'running')
})

test('the snapshot closes running calls as failed when the turn errored', () => {
  const state = fold([{ message: 'Opening', stage: 'open', ...NJ }])
  const activity = activitySnapshot(state, 'error', 5000)
  assert.deepEqual(activity.lanes, [{
    lane: '1.0', title: 'Satellite · NO2 · the OTC',
    calls: [{ ...state.laneCalls['1.0'][0], status: 'failed', endedAt: 5000 }],
  }])
  for (const endedBy of ['stopped', 'interrupted']) {
    assert.equal(activitySnapshot(state, endedBy, 5000).lanes[0].calls[0].status, 'done')
  }
})

test('nothing recorded leaves the activity undefined', () => {
  assert.equal(activitySnapshot(INITIAL_WORKFLOW_STATE, 'done', 1), undefined)
  assert.equal(activitySnapshot(undefined, 'done', 1), undefined)
  assert.equal(activitySnapshot(fold([{ message: 'Still working', stage: 'working' }, EXPLORE]), 'done', 1), undefined)
  assert.equal(liveActivity(INITIAL_WORKFLOW_STATE), undefined)
})

test('the live activity leaves running calls running', () => {
  const activity = liveActivity(fold([{ message: 'Searching', stage: 'search' }]))
  assert.equal(activity.calls[0].status, 'running')
  assert.equal(Object.isFrozen(activity), false)
})

test('groups list runs, then lanes, then the turn\'s own calls', () => {
  const activity = activitySnapshot(fold([
    { message: 'Searching', stage: 'search' },
    { message: 'Opening', stage: 'open', ...NJ },
    WORKFLOW,
    { message: 'Resolving', stage: 'sources.areas.resolve', run_id: 'run-wf-1' },
    { message: 'Working', stage: 'render.map', run_id: 'run-task' },
  ]), 'done', 9000)

  assert.deepEqual(activityGroups(activity).map(group => group.title), [
    'No2 regional trend', 'Task', 'Satellite · NO2 · the OTC', 'Agent steps',
  ])
  assert.deepEqual(activityGroups(undefined), [])
})

test('durations read in seconds, then minutes', () => {
  assert.equal(formatCallDuration({ startedAt: 1000, endedAt: 2200 }), '1.2 s')
  assert.equal(formatCallDuration({ startedAt: 0, endedAt: 125000 }), '2 m 5 s')
  assert.equal(formatCallDuration({ startedAt: 0, endedAt: null }), null)
})
