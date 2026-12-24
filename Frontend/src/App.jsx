import Chat from './components/Chat'
import CompareControl from './components/CompareControl'
import OutputPanel from './components/OutputPanel'
import RightPanel from './components/RightPanel'
import RightRail from './components/RightRail'
import SessionSidebar from './components/SessionSidebar'
import { useChat } from './hooks/useChat'
import { useDiscovery } from './hooks/useDiscovery'
import { useJobs } from './hooks/useJobs'
import { useRuns } from './hooks/useRuns'
import { createEmptySelection, filledCharts, toggleSlot } from './utils/compareMode'
import { PANE_MIN_WIDTH, paneWidth } from './utils/artifactPaneSize'
import { isPaneOpen, rightTabWhenPaneOpens } from './utils/rightSideLayout'
import { authTransition } from './utils/sessionExpiry'
import { turnCompletionFocus } from './utils/turnFocus'
import { ensureSupabaseClient, getSupabaseClient } from './utils/supabaseClient'
import { configureApiFetch, noteSession } from './utils/apiFetch'
import { continueRequest } from './utils/pausedRuns'
import {
  authReducer,
  authView,
  describeAuthError,
  initialAuthState,
  isUnreachable,
  readAuthConfig,
  showReauthModal,
  userIdOf,
} from './utils/authSession'
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'
import { chatPath, documentPath, parseAppPath } from './utils/appRoutes'
import { CHAT_MIN_WIDTH, paneFitsBeside } from './utils/columnWidths'
import { downloadForOutput } from './utils/outputList'
import { downloadableResults } from './utils/resultMode'
import { API_BASE } from './config.js'
import { windowPhrase } from './utils/dateWindow.js'

// The chat column's floor; the artifact pane and side panels take the rest.

// There is deliberately no token key here. supabase-js owns session
// persistence and refresh; a second copy of the token in our own
// storage would be a rival source of truth, and the stale one wins on reload.
const ACTIVE_THREAD_STORAGE_KEY = 'tta.activeThreadId'

const FIELD_STYLE = {
  height: '38px',
  border: '1px solid var(--border)',
  borderRadius: '6px',
  background: 'var(--bg-primary)',
  color: 'var(--text-primary)',
  padding: '0 10px',
}

// Sign-in only. There is no register tab: signup is invite-only and disabled
// in the Supabase project, so a register button could produce nothing but a
// rejection. Sign-in is by email.
function LoginForm({ onSubmit, heading = 'Talking to Air', subtitle = 'Sign in to continue.' }) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  const submit = async (event) => {
    event.preventDefault()
    setLoading(true)
    setError(null)
    try {
      await onSubmit(email, password)
      // No setLoading(false) here: a successful sign-in unmounts this form,
      // either into the app or by closing the re-auth modal over it.
    } catch (err) {
      setError(describeAuthError(err))
      setLoading(false)
    }
  }

  return (
    <form onSubmit={submit} style={{
      width: 'min(100%, 360px)',
      display: 'flex',
      flexDirection: 'column',
      gap: '14px',
      padding: '22px',
      border: '1px solid var(--border)',
      borderRadius: '8px',
      background: 'var(--bg-card)',
    }}>
      <div>
        <h1 style={{ margin: '0 0 6px', fontSize: '22px', letterSpacing: 0 }}>{heading}</h1>
        <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '13px' }}>{subtitle}</p>
      </div>

      <label style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '12px', color: 'var(--text-muted)' }}>
        Email
        <input
          value={email}
          onChange={event => setEmail(event.target.value)}
          type="email"
          autoComplete="email"
          required
          style={FIELD_STYLE}
        />
      </label>

      <label style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '12px', color: 'var(--text-muted)' }}>
        Password
        <input
          value={password}
          onChange={event => setPassword(event.target.value)}
          type="password"
          autoComplete="current-password"
          required
          style={FIELD_STYLE}
        />
      </label>

      {error && <div style={{ color: 'var(--danger, #b42318)', fontSize: '13px' }}>{error}</div>}

      <button
        type="submit"
        disabled={loading}
        style={{
          height: '38px',
          border: 0,
          borderRadius: '6px',
          background: 'var(--teal)',
          color: 'white',
          cursor: loading ? 'not-allowed' : 'pointer',
          opacity: loading ? 0.75 : 1,
        }}
      >
        {loading ? 'Signing in...' : 'Sign in'}
      </button>
    </form>
  )
}

// Shown before there is an app to show: while the runtime auth config is in
// flight, while supabase-js restores a stored session, and when the config
// could not be fetched at all.
function Splash({ heading, message, actionLabel, onAction }) {
  return (
    <div style={{
      minHeight: '100%',
      display: 'grid',
      placeItems: 'center',
      background: 'var(--bg-primary)',
      color: 'var(--text-primary)',
      padding: '24px',
    }}>
      <div style={{ textAlign: 'center', maxWidth: '420px' }}>
        {heading && <h1 style={{ margin: '0 0 8px', fontSize: '20px' }}>{heading}</h1>}
        <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '13px' }}>{message}</p>
        {onAction && (
          <button
            type="button"
            onClick={onAction}
            style={{
              marginTop: '16px', height: '34px', padding: '0 16px',
              border: '1px solid var(--border)', borderRadius: '6px',
              background: 'transparent', color: 'var(--text-primary)', cursor: 'pointer',
            }}
          >
            {actionLabel}
          </button>
        )}
      </div>
    </div>
  )
}

// Full-screen sign-in shown when there's no session at all.
function AuthScreen({ onSignIn }) {
  return (
    <div style={{
      minHeight: '100%',
      display: 'grid',
      placeItems: 'center',
      background: 'var(--bg-primary)',
      color: 'var(--text-primary)',
      padding: '24px',
    }}>
      <LoginForm onSubmit={onSignIn} />
    </div>
  )
}

// An auth failure mid-analysis raises this over the preserved view rather
// than dropping the researcher to a blank login screen. Re-login resumes the
// same thread in place (the active thread id is deliberately not cleared), so
// a 40-minute session survives a lapsed token.
//
// It fires rarely: a 401 means the *refresh* token lapsed, not the access
// token, which supabase-js renews on its own.
function SessionExpiredModal({ onSignIn }) {
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Session expired"
      style={{
        position: 'fixed',
        inset: 0,
        display: 'grid',
        placeItems: 'center',
        background: 'rgba(0, 0, 0, 0.55)',
        backdropFilter: 'blur(2px)',
        padding: '24px',
        zIndex: 1000,
      }}
    >
      <LoginForm
        onSubmit={onSignIn}
        heading="Session expired"
        subtitle="Sign in to continue — your work is right where you left it."
      />
    </div>
  )
}

// Exported for component tests, which render it with its data hooks stubbed.
export function AuthenticatedApp({ user, onLogout }) {
  const location = useLocation()
  const navigate = useNavigate()
  const route = parseAppPath(location.pathname)
  // A chat named by the link on first load becomes the stored active chat,
  // which useChat restores on mount. Seeded before useChat runs.
  useState(() => {
    if (route.threadId) {
      try {
        window.localStorage.setItem(ACTIVE_THREAD_STORAGE_KEY, route.threadId)
      } catch {
        // Storage blocked: the chat link is ignored and the last chat restores instead.
      }
    }
    return null
  })

  const {
    jobs,
    error: jobsError,
    fetchJobs,
    applyJobProgress,
    cancelJob,
  } = useJobs()
  const hasRunningJobs = jobs.some(job => !['ready', 'failed', 'expired', 'cancelled'].includes(job.status))

  const {
    messages,
    loading,
    error,
    historyError,
    threadId,
    sessions,
    hasMoreSessions,
    loadMoreSessions,
    turnStatus,
    turnsDone,
    sendMessage,
    newSession,
    switchSession,
    reloadSession,
    retryHistory,
    deleteSession,
    stopTurn,
    detach,
    clearError,
  } = useChat(applyJobProgress)

  const { runs, error: runsError, fetchRuns, cancelRun } = useRuns(threadId, turnsDone)

  // A paused run's Continue goes through the normal chat stream, so its
  // progress shows as for any turn; an answer from the panel the same way.
  const handleContinueRun = useCallback((run) => {
    const { message, resume } = continueRequest(run)
    sendMessage(message, { resume })
  }, [sendMessage])
  const handleAnswerRun = useCallback((request) => {
    return sendMessage(request.message, { answer: request.answer })
  }, [sendMessage])
  const handleRefreshJobs = useCallback(() => {
    fetchJobs()
    fetchRuns()
  }, [fetchJobs, fetchRuns])

  const discovery = useDiscovery()
  // Declared before handleRetrieve, which opens the Jobs tab.
  const [rightPanelTab, setRightPanelTab] = useState(null)

  // The card's retrieve action hands off to the standard agent flow (safe_retrieve
  // gates included) rather than bypassing it — one retrieval pipeline, two entry points.
  const handleRetrieve = useCallback((dataset, location, timeRange) => {
    const label = dataset.summary || dataset.dataset_handle
    const parts = [`Retrieve ${label} (${dataset.dataset_handle})`]
    if (location.trim()) parts.push(`over ${location.trim()}`)
    const when = windowPhrase(timeRange)
    if (when) parts.push(when)
    sendMessage(`${parts.join(' ')}.`)
    setRightPanelTab('jobs')
  }, [sendMessage])

  // A job card's "View result" action hands off to the agent rather than
  // rendering the obs_handle itself — same one-pipeline principle as
  // handleRetrieve, and no new backend surface for opening a handle.
  const handleViewResult = useCallback((job) => {
    if (!job.obs_handle) return
    const label = job.short_name || job.dataset_handle || 'this retrieval'
    sendMessage(`Show me the result of ${label} (${job.obs_handle}).`)
  }, [sendMessage])

  // The artifact pane shows whichever chart/artifact is "focused" —
  // the newest one from a completed reply, or whatever the user clicked in
  // the chat history. A document link opens with its document showing.
  const [focusedOutput, setFocusedOutput] = useState(() => (
    route.documentId ? { kind: 'document', data: { id: route.documentId, title: null } } : null
  ))

  // Focus follows the newest output of a turn the moment that turn settles,
  // but a chart the user clicked in the history keeps focus until the *next*
  // turn settles. That is a transition in React's own state, not a
  // synchronization with anything outside it, so it belongs in the render
  // pass (react.dev, "adjusting state when a prop changes") rather than in an
  // effect: `prevLoading` carries the previous render's value, the comparison
  // is only ever true on the transition render, and the re-render React does
  // in response happens before this one is committed -- no cascading render,
  // and no frame painted with the stale focus.
  const [prevLoading, setPrevLoading] = useState(loading)
  // Whether the pane's current output came from a settling turn, not the user.
  const [focusFromTurn, setFocusFromTurn] = useState(false)
  if (prevLoading !== loading) {
    const settledFocus = turnCompletionFocus(prevLoading, loading, messages)
    setPrevLoading(loading)
    // A null result means "leave focus alone" -- see turnFocus.js.
    if (settledFocus) {
      setFocusedOutput(settledFocus)
      setFocusFromTurn(true)
    }
  }

  // Compare mode: off | choosing-count | active. Pure in-memory state,
  // owned here alongside focusedOutput -- no new store, no persistence, and
  // it resets on reload or session switch exactly like focusedOutput does.
  const [compareMode, setCompareMode] = useState('off')
  const [compareCount, setCompareCount] = useState(2)
  const [compareSelection, setCompareSelection] = useState([])

  // The URL names the chat and the open document. When it changes, the pane
  // follows in the render pass: another chat clears it, a document link opens
  // that document, and leaving a document link closes it. The chat itself is
  // switched by the effect below, since that fetches.
  const [seenRoute, setSeenRoute] = useState(route)
  if (seenRoute.threadId !== route.threadId || seenRoute.documentId !== route.documentId) {
    setSeenRoute(route)
    if (seenRoute.threadId !== route.threadId && route.threadId !== threadId) {
      setFocusedOutput(null)
      setCompareMode('off')
      setCompareSelection([])
    }
    if (seenRoute.documentId !== route.documentId) {
      const showing = focusedOutput?.kind === 'document' && focusedOutput.data.id === route.documentId
      if (route.documentId && !showing) {
        setCompareMode('off')
        setCompareSelection([])
        setFocusedOutput({
          kind: 'document',
          data: { id: route.documentId, title: location.state?.documentTitle ?? null },
        })
      } else if (!route.documentId && focusedOutput?.kind === 'document') {
        setFocusedOutput(null)
      }
    }
  }

  // The latest route and chat, for effects that must not re-run when they change.
  const routeRef = useRef(route)
  const threadIdRef = useRef(threadId)
  useEffect(() => {
    routeRef.current = route
    threadIdRef.current = threadId
  })

  // A chat link followed after load switches to that chat ('/' starts a new one).
  // Only a change of the URL acts here; URL changes this app makes to follow
  // its own chat are marked handled first.
  const handledRouteThread = useRef(route.threadId)
  useEffect(() => {
    if (route.threadId === handledRouteThread.current) return
    handledRouteThread.current = route.threadId
    if (route.threadId === threadIdRef.current) return
    if (route.threadId) switchSession(route.threadId)
    else newSession()
  }, [route.threadId, switchSession, newSession])

  // The chat changing on its own (restored, created by a first message,
  // deleted) rewrites the URL in place, keeping any open document.
  const syncedThread = useRef(threadId)
  useEffect(() => {
    if (threadId === syncedThread.current) return
    syncedThread.current = threadId
    const shown = routeRef.current
    if ((threadId ?? null) === shown.threadId) return
    handledRouteThread.current = threadId ?? null
    navigate(shown.documentId ? documentPath(shown.documentId, threadId) : chatPath(threadId), { replace: true })
  }, [threadId, navigate])

  // Anything but the linked document taking the pane drops the document from
  // the URL, as a history entry, so Back brings the document back.
  useEffect(() => {
    const shown = routeRef.current
    if (!shown.documentId) return
    if (focusedOutput?.kind === 'document' && focusedOutput.data.id === shown.documentId) return
    navigate(chatPath(threadIdRef.current))
  }, [focusedOutput, navigate])

  // The sidebar collapses only on explicit user action.
  const [sessionsCollapsed, setSessionsCollapsed] = useState(false)
  const toggleSessionsCollapsed = useCallback(() => setSessionsCollapsed(v => !v), [])
  // A request from the chat to show a connector's card in the sidebar.
  const [connectorsRequest, setConnectorsRequest] = useState(null)
  const openConnectors = useCallback((connectorType) => {
    setSessionsCollapsed(false)
    setConnectorsRequest(prev => ({ connectorType, nonce: (prev?.nonce || 0) + 1 }))
  }, [])

  // The artifact pane shows beside the chat while an output is focused or compare is on.
  // Opening it folds the right panel to its rail (see rightSideLayout.js); closing it drops Widen.
  // Opened by the user in a window too narrow for the chat and the pane side by
  // side, it opens widened. One a turn opened stays beside the chat, which
  // holds the reply. Resizing alone never changes either.
  const paneOpen = isPaneOpen(focusedOutput, compareMode)
  const opensWidened = (rightTab) => !paneFitsBeside({
    rowWidth: window.innerWidth,
    sidebarCollapsed: sessionsCollapsed,
    rightPanelOpen: rightTab !== null,
  })
  const [paneWidened, setPaneWidened] = useState(() => paneOpen && opensWidened(rightTabWhenPaneOpens(rightPanelTab)))
  const [prevPaneOpen, setPrevPaneOpen] = useState(paneOpen)
  if (prevPaneOpen !== paneOpen) {
    setPrevPaneOpen(paneOpen)
    if (paneOpen) {
      const rightTab = rightTabWhenPaneOpens(rightPanelTab)
      setRightPanelTab(rightTab)
      if (!focusFromTurn && opensWidened(rightTab)) setPaneWidened(true)
    } else {
      setPaneWidened(false)
      setFocusFromTurn(false)
    }
  }
  const togglePaneWidened = useCallback(() => setPaneWidened(v => !v), [])

  const resetCompare = useCallback(() => {
    setCompareMode('off')
    setCompareSelection([])
  }, [])

  const closePane = useCallback(() => {
    setFocusedOutput(null)
    resetCompare()
  }, [resetCompare])

  const startChoosingCompare = useCallback(() => setCompareMode('choosing-count'), [])
  const cancelChoosingCompare = useCallback(() => setCompareMode('off'), [])

  const enterCompare = useCallback((count) => {
    setCompareCount(count)
    setCompareSelection(createEmptySelection(count))
    setCompareMode('active')
  }, [])

  const exitCompare = useCallback(() => resetCompare(), [resetCompare])

  // A document opened from the Documents tab replaces whatever the pane shows, compare included.
  // Each one is a history entry, so Back closes it.
  const openDocument = useCallback((item) => {
    resetCompare()
    setFocusedOutput({ kind: 'document', data: item })
    navigate(documentPath(item.id, threadIdRef.current), { state: { documentTitle: item.title } })
  }, [resetCompare, navigate])

  // A document opened from the chat goes through openDocument, so it gets a link too.
  const focusOutput = useCallback((item) => {
    if (item?.kind === 'document') openDocument(item.data)
    else setFocusedOutput(item)
  }, [openDocument])

  const toggleCompareSlot = useCallback((chart) => {
    setCompareSelection(prev => toggleSlot(prev, chart).selection)
  }, [])

  // Chats change through the URL, so each is a history entry; the route
  // effect above does the switching.
  const handleNewSession = useCallback(() => {
    setFocusedOutput(null)
    resetCompare()
    const shown = routeRef.current
    if (shown.threadId) {
      navigate(chatPath(null))
    } else {
      newSession()
      if (shown.documentId) navigate(chatPath(null))
    }
  }, [newSession, resetCompare, navigate])

  const handleSwitchSession = useCallback((id) => {
    setFocusedOutput(null)
    resetCompare()
    if (id === routeRef.current.threadId) switchSession(id)
    else navigate(chatPath(id))
  }, [switchSession, resetCompare, navigate])

  const chatTitle = useMemo(() => {
    const active = sessions.find(session => (typeof session === 'string' ? session : session?.id) === threadId)
    return (active && typeof active === 'object' ? active.title : null) || (messages.length ? 'Chat' : 'New analysis')
  }, [sessions, threadId, messages.length])

  // Detach, don't stop. Logging out is going away, not "abandon this work":
  // the turn keeps running, finishes, and its answer is in history at the
  // next sign-in. Stopping would also race the session revocation below --
  // the stop endpoint needs the credential we are about to throw away -- and
  // would cancel provider retrievals the user has already paid for.
  const handleLogout = useCallback(() => {
    detach()
    onLogout()
  }, [detach, onLogout])

  const compareControlProps = {
    compareMode, compareCount, filledCount: filledCharts(compareSelection).length,
    onStart: startChoosingCompare, onCancelChoosing: cancelChoosingCompare,
    onPickCount: enterCompare, onExit: exitCompare,
  }
  const openDocumentId = focusedOutput?.kind === 'document' ? focusedOutput.data.id : null
  // How many chat replies name the open document; a new one, such as a revision from chat, reloads it.
  const openDocumentMentions = openDocumentId
    ? messages.reduce((n, msg) => n + (msg.documents || []).filter(d => d.id === openDocumentId).length, 0)
    : 0
  // The download of the result that made the chart or table the pane shows.
  const resultDownload = focusedOutput && focusedOutput.kind !== 'document'
    ? downloadForOutput(messages.flatMap(msg => downloadableResults(msg.results)), focusedOutput.data)
    : null
  const paneSize = paneWidth({
    kind: focusedOutput?.kind,
    chartType: focusedOutput?.kind === 'chart' ? focusedOutput.data?.type : undefined,
    compareActive: compareMode === 'active',
    widened: paneWidened,
  })

  return (
    // Horizontally scrollable, not clipped. The sidebar, the chat's floor, the
    // pane's floor and the right panel are all fixed, so a narrow viewport can
    // have more content than width; scrolling keeps every column reachable,
    // where `overflow: hidden` would make one invisible. Nothing collapses at a
    // breakpoint: the layout only moves when the user opens or toggles something.
    <div style={{
      display:    'flex',
      height:     '100%',
      width:      '100%',
      overflowX:  'auto',
      overflowY:  'hidden',
      background: 'var(--bg-primary)',
    }}>
      <SessionSidebar
        sessions={sessions}
        hasMoreSessions={hasMoreSessions}
        onLoadMoreSessions={loadMoreSessions}
        threadId={threadId}
        turnStatus={turnStatus}
        onSwitch={handleSwitchSession}
        onNew={handleNewSession}
        onDelete={deleteSession}
        onLogout={handleLogout}
        user={user}
        messages={messages}
        focusedOutput={focusedOutput}
        onFocusOutput={focusOutput}
        onOpenDocument={openDocument}
        openDocumentId={openDocumentId}
        collapsed={sessionsCollapsed}
        connectorsRequest={connectorsRequest}
        onCollapse={toggleSessionsCollapsed}
        onExpand={toggleSessionsCollapsed}
      />

      {/* Hidden, not unmounted, while the pane is widened, so the draft and scroll position survive. */}
      <div style={{
        flex: 1, minWidth: `${CHAT_MIN_WIDTH}px`, flexDirection: 'column', overflow: 'hidden',
        display: paneOpen && paneWidened ? 'none' : 'flex',
      }}>
        <Chat
          messages={messages}
          runs={runs}
          loading={loading}
          error={error}
          historyError={historyError}
          onRetryHistory={retryHistory}
          onReloadSession={reloadSession}
          chatTitle={chatTitle}
          onSend={sendMessage}
          onAbort={stopTurn}
          onClearError={clearError}
          focusedOutput={focusedOutput}
          onFocusOutput={focusOutput}
          compareMode={compareMode}
          compareSelection={compareSelection}
          onToggleCompareSlot={toggleCompareSlot}
          headerActions={paneOpen ? null : <CompareControl {...compareControlProps} />}
          onOpenConnectors={openConnectors}
        />
      </div>

      {paneOpen && (
        <div style={{
          // Starts at its preset share and gives way, down to its floor, before the row overflows.
          flex: `0 1 ${paneSize}`,
          minWidth: `${PANE_MIN_WIDTH}px`,
          display: 'flex',
          borderLeft: '1px solid var(--border)',
          overflow: 'hidden',
        }}>
          <OutputPanel
            focusedOutput={focusedOutput}
            documentMentions={openDocumentMentions}
            onFocusOutput={focusOutput}
            onSend={sendMessage}
            compareMode={compareMode}
            compareCount={compareCount}
            compareSelection={compareSelection}
            onStartCompare={startChoosingCompare}
            onCancelChooseCompare={cancelChoosingCompare}
            onEnterCompare={enterCompare}
            onExitCompare={exitCompare}
            widened={paneWidened}
            onToggleWiden={togglePaneWidened}
            onClose={closePane}
            resultDownload={resultDownload}
          />
        </div>
      )}

      {rightPanelTab !== null ? (
        <RightPanel
          tab={rightPanelTab}
          onSelectTab={setRightPanelTab}
          discovery={discovery}
          jobs={jobs}
          jobsError={jobsError}
          onCancelJob={cancelJob}
          onRefreshJobs={handleRefreshJobs}
          onRetrieve={handleRetrieve}
          onViewResult={handleViewResult}
          runs={runs}
          runsError={runsError}
          busy={loading}
          onCancelRun={cancelRun}
          onContinueRun={handleContinueRun}
          onAnswerRun={handleAnswerRun}
        />
      ) : (
        <RightRail onSelectTab={setRightPanelTab} hasRunningJobs={hasRunningJobs} />
      )}
    </div>
  )
}

export default function App() {
  const [state, dispatch] = useReducer(authReducer, initialAuthState)
  // Bumped by the retry button on the config-error screen.
  const [configAttempt, setConfigAttempt] = useState(0)
  const navigate = useNavigate()

  // A 401 during an active session raises the re-auth modal instead of
  // wiping the session and dumping the user to the login screen.
  const handleUnauthorized = useCallback(() => dispatch({ type: 'unauthorized' }), [])

  // The app's first request, and everything waits behind it: the identity
  // provider's coordinates are served at runtime rather than baked into this
  // bundle, so one image runs against either project. Failure is a screen
  // with a retry rather than a blank page.
  useEffect(() => {
    let cancelled = false
    fetch(`${API_BASE}/config/auth`)
      .then(res => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((body) => {
        const config = readAuthConfig(body)
        // Built here, before anything reports success, so a backend serving a
        // blank key surfaces as the config-error screen naming the missing
        // variable instead of throwing during a later render.
        ensureSupabaseClient(config)
        // Wired here rather than in an effect of its own, and deliberately
        // before config-loaded is dispatched. React runs child effects before
        // parent effects, so an effect in App could lose the race to a hook
        // inside a freshly mounted AuthenticatedApp. Configuring before the
        // dispatch that can first produce a view means no authenticated tree
        // can exist un-wired, whatever React batches together.
        configureApiFetch({ auth: getSupabaseClient().auth, onUnauthorized: handleUnauthorized })
        if (!cancelled) dispatch({ type: 'config-loaded', config })
      })
      .catch((err) => {
        if (!cancelled) dispatch({ type: 'config-failed', error: err.message || 'unreachable' })
      })
    return () => { cancelled = true }
  }, [configAttempt, handleUnauthorized])

  // supabase-js announces the restored session, every refresh, and every
  // sign-out through this one callback. It is the only writer of session state.
  useEffect(() => {
    if (!state.config) return undefined
    const { data } = getSupabaseClient().auth.onAuthStateChange((event, session) => {
      // Nothing may be awaited in here. Awaiting a Supabase call inside this
      // callback deadlocks every later call on the client -- documented in
      // Supabase's own troubleshooting guide. Both of these are synchronous.
      //
      // noteSession keeps apiFetch's snapshot -- the one maplibre's synchronous
      // transformRequest reads -- level with the live session. Requests alone
      // cannot: a rotation happens on supabase-js's timer, 90 seconds before
      // expiry, and an idle app may issue no request for hours.
      noteSession(session)
      dispatch({ type: 'auth-event', event, session })
    })
    return () => data.subscription.unsubscribe()
  }, [state.config])

  // supabase-js cannot say why a restore came back empty: it swallows an
  // unreachable service into the same null INITIAL_SESSION it emits for a
  // genuinely absent session. So ask again, where the reason survives -- a
  // status-0 AuthRetryableFetchError is a blip worth retrying, anything else
  // (a missing session is status 400) is a real sign-out. Without this a wifi
  // blip on reload reads as a sign-out, and the sign-in that follows clears
  // the active thread.
  useEffect(() => {
    if (!state.restoreUnresolved) return undefined
    let cancelled = false
    getSupabaseClient().auth.refreshSession()
      // A session recovered here arrives on its own through onAuthStateChange;
      // this only has to report whether the question got an answer.
      .then(({ error }) => (isUnreachable(error) ? 'the sign-in service is unreachable' : null))
      .catch(() => 'the sign-in service is unreachable')
      .then((error) => { if (!cancelled) dispatch({ type: 'restore-settled', error }) })
    return () => { cancelled = true }
  }, [state.restoreUnresolved])

  const signIn = useCallback(async (email, password, kind) => {
    // Cleared BEFORE the sign-in, not after. onAuthStateChange fires as soon
    // as the session lands and mounts the authenticated tree, whose useChat
    // reads this key on mount -- clearing afterwards is a race the previous
    // user's thread can win. A re-auth deliberately keeps it, which is what
    // resumes the exact conversation the researcher was in.
    if (authTransition(kind).clearActiveThread) {
      window.localStorage.removeItem(ACTIVE_THREAD_STORAGE_KEY)
    }
    const { error } = await getSupabaseClient().auth.signInWithPassword({ email, password })
    if (error) throw error
    // Only an explicit re-login closes the modal. supabase-js re-emits
    // SIGNED_IN when a backgrounded tab regains focus, so the event itself
    // cannot be read as "the user just signed in".
    if (kind === 'reauth') dispatch({ type: 'reauthenticated' })
  }, [])

  const handleSignIn = useCallback((email, password) => signIn(email, password, 'login'), [signIn])
  const handleReauth = useCallback((email, password) => signIn(email, password, 'reauth'), [signIn])

  const handleLogout = useCallback(() => {
    // Cleared eagerly, so signing out is instant and unconditional even when
    // the call revoking the refresh token upstream never lands.
    dispatch({ type: 'logout-requested' })
    window.localStorage.removeItem(ACTIVE_THREAD_STORAGE_KEY)
    // The next person to sign in here starts from a new chat, not this one's link.
    navigate(chatPath(null), { replace: true })
    getSupabaseClient()?.auth.signOut().catch(() => {})
  }, [navigate])

  const retryConfig = useCallback(() => setConfigAttempt(n => n + 1), [])
  const retryRestore = useCallback(() => dispatch({ type: 'restore-retry' }), [])

  const view = authView(state)
  if (view === 'config-loading') return <Splash message="Starting up..." />
  if (view === 'config-error') {
    return (
      <Splash
        heading="Cannot reach the server"
        message={`Sign-in is unavailable until the app can load its configuration (${state.configError}).`}
        actionLabel="Try again"
        onAction={retryConfig}
      />
    )
  }
  // Not the same as signed out: supabase-js reads its stored session
  // asynchronously, and showing the login form in this window is what makes an
  // already-signed-in user watch it flash by on every single reload.
  if (view === 'restoring') return <Splash message="Restoring your session..." />
  // Not signed out -- unasked. Dropping to the login form here would clear the
  // active thread on the sign-in that follows, losing the researcher's place.
  if (view === 'restore-error') {
    return (
      <Splash
        heading="Could not restore your session"
        message={`Your saved session could not be restored because ${state.restoreError}. Check your connection and try again.`}
        actionLabel="Try again"
        onAction={retryRestore}
      />
    )
  }
  if (view === 'login') return <AuthScreen onSignIn={handleSignIn} />

  return (
    <>
      <AuthenticatedApp
        // Keyed on the user, never on the access token. A token key would
        // change on every auto-refresh (every 45 minutes) and
        // React would discard this entire tree mid-analysis.
        key={userIdOf(state)}
        user={state.session?.user}
        onLogout={handleLogout}
      />
      {showReauthModal(state) && <SessionExpiredModal onSignIn={handleReauth} />}
    </>
  )
}
