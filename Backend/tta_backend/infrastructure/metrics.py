"""Prometheus metrics and legacy in-process counters."""
from __future__ import annotations

import ctypes
from collections import Counter as LegacyCounter
from collections.abc import Iterable
from threading import Lock
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest


_LEGACY_COUNTERS: LegacyCounter[str] = LegacyCounter()
_LOCK = Lock()

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Completed HTTP requests.",
    ["method", "path", "status_code"],
)
# prometheus_client's default buckets end at 10 s, which would flatten every
# percentile of a turn, a retrieval or a model call at 10 s. These histograms
# keep the default's fine low end and extend to the timeouts they can reach.
_SECONDS_TO_TEN_MINUTES = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, float("inf"),
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request wall-clock duration in seconds.",
    ["method", "path"],
    buckets=_SECONDS_TO_TEN_MINUTES,
)
HARMONY_FETCH_DURATION_SECONDS = Histogram(
    "harmony_fetch_duration_seconds",
    "Retrieval job duration, from the start of the backend-side await through "
    "the job reaching 'ready'. Ready jobs only -- a failed or cancelled job "
    "downloaded nothing, and folding those in would make these percentiles "
    "describe a different population than the name claims.",
    buckets=(1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200, 1800, float("inf")),
)
HARMONY_TIMEOUTS_TOTAL = Counter(
    "harmony_timeouts_total",
    "Harmony processing timeouts.",
)
CACHE_HITS_TOTAL = Counter(
    "cache_hits_total",
    "Cache hits by cache level.",
    ["cache_level"],
)
CACHE_MISSES_TOTAL = Counter(
    "cache_misses_total",
    "Cache misses that require a remote fetch.",
)
DB_POOL_CONNECTIONS_ACTIVE = Gauge(
    "db_pool_connections_active",
    "Current active PostgreSQL pool connections.",
)
# Admission control (services/admission.py). These exist to make N -- how many
# heavy reductions may hold memory at once -- a measured number rather than the
# extrapolation it currently is: it was derived by arithmetic from an 8 GiB
# ceiling, while every other memory constant in this codebase was measured on
# real data.
ADMISSION_IN_FLIGHT = Gauge(
    "admission_in_flight",
    "Heavy reductions currently holding a memory permit.",
)
ADMISSION_QUEUED = Gauge(
    "admission_queued",
    "Callers waiting for a memory permit.",
)
# Labelled by surface because the two outcomes differ in cost, not just in
# origin: a shed export is a retry the user barely notices, while a shed chat
# turn is a lost turn that has already spent its LLM tokens. A single total
# would average the urgent case into the routine one.
ADMISSION_SHED_TOTAL = Counter(
    "admission_shed_total",
    "Requests refused because the admission queue was full.",
    ["surface"],
)
ADMISSION_WAIT_SECONDS = Histogram(
    "admission_wait_seconds",
    "Time spent waiting for a memory permit, including admissions that did not wait.",
    buckets=_SECONDS_TO_TEN_MINUTES,
)
# A permit whose worker thread outlived the caller that asked for it. Python
# cannot interrupt a running thread, so a cancelled reduction keeps its
# intermediates resident; the permit is held until the thread stops rather than
# returned when the await unwinds (services/admission.py run_heavy). A rising
# count is capacity spent on work nobody is waiting for. Labelled by surface for
# the same reason the shed counter is.
ADMISSION_ORPHANED_TOTAL = Counter(
    "admission_orphaned_total",
    "Heavy sections whose worker thread outlived the cancelled caller.",
    ["surface"],
)
# The measurement that would let N be re-derived. Sampled per section rather
# than at scrape time (see current_process_rss_bytes) and bucketed generously:
# the interesting range spans an idle 200 MiB floor to the 1,342 MB largest
# admitted reduction, and the question a reader asks is which order of
# magnitude the process is sitting at while N are resident, not its exact
# bytes.
ADMISSION_RSS_BYTES = Histogram(
    "admission_rss_bytes",
    "Process RSS observed at the end of a heavy section (a lower bound on its peak).",
    buckets=(
        256 * 1024 ** 2, 512 * 1024 ** 2, 768 * 1024 ** 2,
        1024 * 1024 ** 2, 1536 * 1024 ** 2, 2048 * 1024 ** 2,
        3072 * 1024 ** 2, 4096 * 1024 ** 2, 6144 * 1024 ** 2,
        8192 * 1024 ** 2, float("inf"),
    ),
)
PROCESS_RSS_BYTES = Gauge(
    "process_rss_bytes",
    "Resident set size of the backend process in bytes.",
)
BUNDLE_EXTRACT_CACHE_BYTES = Gauge(
    "bundle_extract_cache_bytes",
    "Total on-disk size of the bundle-extract TTL cache in bytes.",
)
CUBE_STORE_BYTES = Gauge(
    "cube_store_bytes",
    "Total on-disk size of the Zarr cube cache in bytes.",
)
CUBE_EVICTIONS_TOTAL = Counter(
    "cube_evictions_total",
    "Cubes evicted from the cube store to stay under CUBE_STORE_MAX_BYTES.",
)
# Counted separately from cube_hits/cube_misses: a cube hit saved the open
# pipeline, an *index* hit also saved the MCP round-trip. Different wins.
CUBE_INDEX_HITS_TOTAL = Counter(
    "cube_index_hits_total",
    "Cubes served straight from the handle index, with no export_result round-trip.",
)
CUBE_INDEX_MISSES_TOTAL = Counter(
    "cube_index_misses_total",
    "Handle-index lookups that fell through to the verify-first path.",
)
CUBE_INDEX_INVALIDATIONS_TOTAL = Counter(
    "cube_index_invalidations_total",
    "Indexed cubes dropped because a verified export delivered different content.",
)
# Tokens per provider chat completion (utils/llm_timing.py). ``kind`` is one of:
#   input           -- prompt tokens billed for the call
#   output          -- completion tokens, thinking tokens included
#   cache_read      -- the part of ``input`` read from the provider's prompt cache
#   cache_creation  -- the part of ``input`` written to it
# The two cache kinds are parts of input, not additions, so summing every kind
# double-counts. ``agent_type`` is the role the model was built for;
# ``feature`` and ``step`` are what the call was charged to
# (infrastructure/llm_usage.py). Not pre-declared: ``model`` comes from
# configuration, and a model with no series has never been called.
LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Provider tokens billed for chat completions, by model, agent_type, feature, step and kind. "
    "'cache_read' and 'cache_creation' are parts of 'input', not additions to it.",
    ["model", "agent_type", "feature", "step", "kind"],
)
LLM_USAGE_ROWS_DROPPED_TOTAL = Counter(
    "llm_usage_rows_dropped_total",
    "Model-call usage rows lost before reaching the llm_usage table because its buffer was full.",
)
PIPELINE_PHASE_DURATION_SECONDS = Histogram(
    "pipeline_phase_duration_seconds",
    "Wall-clock duration of one retrieval/visualization pipeline phase in seconds.",
    ["phase"],
    buckets=_SECONDS_TO_TEN_MINUTES,
)

# The closed vocabulary of phases, kept here (not in infrastructure.phase_timing) with
# the other labelsets this module pre-declares. Deliberately NOT the same
# vocabulary as config.workflow_stages.ALL_STAGES: that one is a user-facing
# narration contract the frontend's workflow strip and the eval's stage-
# sequence assertions key off, and its ``stage_reached`` events carry
# *cumulative* elapsed since turn start rather than a phase's own span.
PIPELINE_PHASES = (
    "export", "extract", "open", "crop", "mask", "aggregate", "render",
    # The QA pass-rate counting inside the masking path. Its own phase,
    # not folded into "mask", because it adds an eager reduction to a
    # lazily-opened bundle and what it costs is exactly what must stay visible.
    "qa_pass_rate",
    # The two phases above the data pipeline, added after a 2026-08-07 trace
    # of a 372s plot turn left 107s (29%) attributable to nothing: every
    # phase here is data work, so model latency and graph overhead had no
    # series to land in and the gap read as a hole in the timeline.
    #
    # "llm_call" is one provider request as LangChain sees it, from
    # on_chat_model_start to on_llm_end. Provider-side retries live *inside*
    # that span (ChatGoogleGenerativeAI defaults to max_retries=6 with
    # backoff, and retries beneath the LangChain seam raise no callback), so
    # a retry storm shows up here as one long call rather than many -- which
    # is exactly the shape that was invisible before.
    "llm_call",
    # "llm_retry_sleep" is the cumulative backoff a LangChain-driven retry
    # has slept when it fires. Separate from "llm_call" because it is a
    # component *of* one: a long call with retry sleep is rate limiting, a
    # long call without it is the provider genuinely taking that long.
    "llm_retry_sleep",
    # The provenance build, split out 2026-08-07 after llm_call
    # narrowed a 870s turn's unexplained 303s (34.8%) to the window between the
    # "render" timer closing and the tool returning. The only work there is
    # _attach_reproducibility, and nothing separated its two expensive halves.
    #
    # "provenance" is that whole span; "evidence" and "related_variables" are
    # the two passes inside it that read the *unaggregated* Dataset -- every
    # granule, every band -- rather than the reduced array the chart was drawn
    # from. Timed separately because the fix differs: evidence computes
    # per-band area-weighted stats, related_variables only classifies an
    # inventory, and which one dominates decides which to change.
    "provenance",
    "evidence",
    "related_variables",
    # "frames" is the bucketed reduction behind a map's scrubber. Its own
    # phase because it's a whole extra graph walk (~9 s against a 12-15 s
    # open+mask on a regional TEMPO bundle), and that cost should be visible
    # rather than smeared across "aggregate".
    "frames",
)

# The label value for a harness step with no capability or no failure category.
NO_LABEL = "none"

# Harness steps, counted from the entry StepRecorder builds for every way a step
# ends, so the metric agrees with the trace. ``capability`` is a registered
# capability name or "none", which keeps the label set bounded by the registry.
HARNESS_STEPS_TOTAL = Counter(
    "harness_steps_total",
    "Harness steps by kind, capability, status and failure category.",
    ["kind", "capability", "status", "failure_category"],
)
# From milliseconds (render.table) to minutes (a satellite retrieval). A
# workflow step's time includes the steps inside it, so compare within a kind.
HARNESS_STEP_DURATION_SECONDS = Histogram(
    "harness_step_duration_seconds",
    "Wall-clock duration of one harness step in seconds.",
    ["kind", "capability", "status"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, float("inf")),
)
# One count per finish_run call, pauses included as their own statuses.
# ``nested`` separates child runs so a request is not counted twice.
HARNESS_RUNS_TOTAL = Counter(
    "harness_runs_total",
    "Harness runs by mode kind, nesting and the status they finished or paused in.",
    ["mode_kind", "nested", "status"],
)
HARNESS_RUN_DURATION_SECONDS = Histogram(
    "harness_run_duration_seconds",
    "Seconds from a run's start to the status it finished or paused in.",
    ["mode_kind", "nested", "status"],
    buckets=(1, 5, 10, 30, 60, 120, 300, 600, 1200, 1800, 3600, float("inf")),
)
# One MCP round trip. ``ok`` means the transport answered; an error the service
# put in its reply is classified later, by parse_tool_result.
MCP_TOOL_CALL_DURATION_SECONDS = Histogram(
    "mcp_tool_call_duration_seconds",
    "Wall-clock duration of one MCP tool call in seconds, by tool and outcome.",
    ["tool", "outcome"],
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, float("inf")),
)

# The document job worker (document_jobs/worker.py). It moves every few seconds
# while the worker is well, busy or not. One that stands still means the loop
# ended or its claims fail; 0 means this process has not looked, as when its
# worker is off.
DOCUMENT_JOBS_LAST_LOOK = Gauge(
    "document_jobs_last_look_timestamp_seconds",
    "Unix time the document job worker last asked for a ready step and was answered, or had no free slot to ask for.",
)
DOCUMENT_JOB_STEPS_IN_PROGRESS = Gauge(
    "document_job_steps_in_progress",
    "Document job steps this process is working on, by kind.",
    ["kind"],
)
# One count per saved outcome, so a step that waits is counted at every check.
DOCUMENT_JOB_STEPS_LEFT_TOTAL = Counter(
    "document_job_steps_left_total",
    "Document job steps left by the worker, by kind and the status they were left in.",
    ["kind", "status"],
)
DOCUMENT_JOB_CLAIMS_AFTER_DEATH_TOTAL = Counter(
    "document_job_claims_after_death_total",
    "Document job steps claimed because the claim before had lapsed: a worker died, or a step failed or ran too long.",
    ["kind"],
)

_PROMETHEUS_COUNTER_ALIASES = {
    "harmony_jobs_timed_out": HARMONY_TIMEOUTS_TOTAL,
}


def increment_metric(name: str, amount: int = 1) -> None:
    """Increment a named compatibility counter."""
    if amount <= 0:
        return
    with _LOCK:
        _LEGACY_COUNTERS[name] += amount
    collector = _PROMETHEUS_COUNTER_ALIASES.get(name)
    if collector is not None:
        collector.inc(amount)


def get_metric(name: str) -> int:
    """Return the current value for a named compatibility counter."""
    with _LOCK:
        return _LEGACY_COUNTERS[name]


def snapshot_metrics() -> dict[str, int]:
    """Return a copy of compatibility counters."""
    with _LOCK:
        return dict(_LEGACY_COUNTERS)


def reset_metrics() -> None:
    """Clear compatibility counters. Intended for tests."""
    with _LOCK:
        _LEGACY_COUNTERS.clear()


def render_prometheus_metrics() -> bytes:
    return generate_latest()


def prometheus_content_type() -> str:
    return CONTENT_TYPE_LATEST


def observe_http_request(method: str, path: str, status_code: int, duration_seconds: float) -> None:
    HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status_code=str(status_code)).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration_seconds)


def observe_harmony_fetch(duration_seconds: float) -> None:
    HARMONY_FETCH_DURATION_SECONDS.observe(duration_seconds)


def observe_phase_duration(phase: str, duration_seconds: float) -> None:
    PIPELINE_PHASE_DURATION_SECONDS.labels(phase=phase).observe(duration_seconds)


def record_llm_tokens(model: str, agent_type: str, feature: str, step: str, kind: str, tokens: int) -> None:
    """Add ``tokens`` to one series; called only for a count the provider reported."""
    LLM_TOKENS_TOTAL.labels(model=model, agent_type=agent_type, feature=feature, step=step, kind=kind).inc(tokens)


def record_harness_step(
    kind: str, capability: str | None, status: str, failure_category: str | None, seconds: float
) -> None:
    capability_label = capability or NO_LABEL
    HARNESS_STEPS_TOTAL.labels(
        kind=kind, capability=capability_label, status=status,
        failure_category=str(failure_category) if failure_category else NO_LABEL,
    ).inc()
    HARNESS_STEP_DURATION_SECONDS.labels(kind=kind, capability=capability_label, status=status).observe(seconds)


def record_harness_run(mode_kind: str, nested: bool, status: str, seconds: float | None) -> None:
    """Count a run reaching ``status``; ``seconds`` is None when it has no end time."""
    labels = {"mode_kind": mode_kind, "nested": "true" if nested else "false", "status": status}
    HARNESS_RUNS_TOTAL.labels(**labels).inc()
    if seconds is not None:
        HARNESS_RUN_DURATION_SECONDS.labels(**labels).observe(seconds)


def observe_mcp_tool_call(tool: str, outcome: str, seconds: float) -> None:
    MCP_TOOL_CALL_DURATION_SECONDS.labels(tool=tool, outcome=outcome).observe(seconds)


def record_document_jobs_look() -> None:
    DOCUMENT_JOBS_LAST_LOOK.set_to_current_time()


def record_document_job_step_begun(kind: str, *, after_death: bool) -> None:
    DOCUMENT_JOB_STEPS_IN_PROGRESS.labels(kind=kind).inc()
    if after_death:
        DOCUMENT_JOB_CLAIMS_AFTER_DEATH_TOTAL.labels(kind=kind).inc()


def record_document_job_step_ended(kind: str) -> None:
    DOCUMENT_JOB_STEPS_IN_PROGRESS.labels(kind=kind).dec()


def record_document_job_step_left(kind: str, status: str) -> None:
    DOCUMENT_JOB_STEPS_LEFT_TOTAL.labels(kind=kind, status=status).inc()


def initialize_document_job_labelsets(kinds: Iterable[str]) -> None:
    """Create zero-valued series for each kind of step the worker carries out."""
    for kind in kinds:
        DOCUMENT_JOB_STEPS_IN_PROGRESS.labels(kind=kind)
        DOCUMENT_JOB_CLAIMS_AFTER_DEATH_TOTAL.labels(kind=kind)
        for status in ("pending", "waiting", "asking", "done", "gap"):
            DOCUMENT_JOB_STEPS_LEFT_TOTAL.labels(kind=kind, status=status)


def initialize_capability_labelsets(names: Iterable[str]) -> None:
    """Create zero-valued ``use``/``done`` series for each registered capability,
    so rates over them work from the first scrape."""
    for name in names:
        HARNESS_STEPS_TOTAL.labels(kind="use", capability=name, status="done", failure_category=NO_LABEL)
        HARNESS_STEP_DURATION_SECONDS.labels(kind="use", capability=name, status="done")


def record_cache_hit(cache_level: str) -> None:
    CACHE_HITS_TOTAL.labels(cache_level=cache_level).inc()


def record_cache_miss() -> None:
    CACHE_MISSES_TOTAL.inc()


def record_cube_eviction() -> None:
    CUBE_EVICTIONS_TOTAL.inc()


def record_cube_index_hit() -> None:
    CUBE_INDEX_HITS_TOTAL.inc()


def record_cube_index_miss() -> None:
    CUBE_INDEX_MISSES_TOTAL.inc()


def record_cube_index_invalidation() -> None:
    CUBE_INDEX_INVALIDATIONS_TOTAL.inc()


def set_db_pool_connections_active(value: int | float | None) -> None:
    if value is not None:
        DB_POOL_CONNECTIONS_ACTIVE.set(value)


def set_admission_occupancy(in_flight: int, queued: int) -> None:
    """Publish how many heavy reductions are resident and how many wait.

    One function for both gauges because they are read together and are only
    meaningful together: in_flight alone cannot distinguish a backend at its
    limit with nobody waiting (healthy, well-sized) from one at its limit with
    a queue behind it (undersized), and those call for opposite responses.
    """
    ADMISSION_IN_FLIGHT.set(in_flight)
    ADMISSION_QUEUED.set(queued)


def record_admission_shed(surface: str) -> None:
    ADMISSION_SHED_TOTAL.labels(surface=surface).inc()


def observe_admission_wait(seconds: float) -> None:
    ADMISSION_WAIT_SECONDS.observe(seconds)


def record_admission_orphaned(surface: str) -> None:
    ADMISSION_ORPHANED_TOTAL.labels(surface=surface).inc()


def observe_admission_rss(rss_bytes: int) -> None:
    ADMISSION_RSS_BYTES.observe(rss_bytes)


def current_process_rss_bytes() -> int | None:
    """Public name for the RSS reader, for callers outside a /metrics scrape.

    ``refresh_process_gauges`` reads RSS when Prometheus asks, which is the
    right cadence for a process-health gauge and the wrong one for admission: a
    reduction that climbs to 1.3 GB and releases between two scrapes never
    appears, and those are the peaks that cause an OOM. services/admission.py
    samples per section instead, and goes through here rather than reaching
    for the private reader.
    """
    return _current_process_rss_bytes()


# Named so the parse can be exercised on a host that has no /proc -- the field
# this reads is the one thing about the Linux path that can silently regress
# (VmRSS is current, the VmHWM two lines above it is the high-water mark), and
# a guard that only runs in the container is no guard on the dev machine.
_LINUX_STATUS_PATH = "/proc/self/status"


def _linux_rss_bytes() -> int | None:
    """VmRSS from /proc/self/status, in bytes. None off Linux."""
    try:
        with open(_LINUX_STATUS_PATH) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    """Win32 PROCESS_MEMORY_COUNTERS. Field order is the ABI contract — the
    struct is matched by layout, not by name, so these must not be reordered."""

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_rss_bytes() -> int | None:
    """WorkingSetSize for this process, in bytes. None off Windows.

    The working set is the physical memory currently resident for the process —
    the Windows analogue of VmRSS, and what psutil reports as ``rss`` on this
    platform. Deliberately **not** ``PeakWorkingSetSize``, which is the same
    high-water-mark trap as ``ru_maxrss``: it only ever climbs, so it would hide
    exactly the plateau-then-shrink shape this gauge exists to make visible.

    Uses ``K32GetProcessMemoryInfo`` (exported from kernel32 since Windows 7)
    rather than psapi's ``GetProcessMemoryInfo``, so there is no second DLL to
    resolve. ``GetCurrentProcess()`` is a pseudo-handle that needs no close.
    """
    if not hasattr(ctypes, "WinDLL"):
        return None
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory_info = kernel32.K32GetProcessMemoryInfo
        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            ctypes.c_uint32,
        ]
        get_memory_info.restype = wintypes.BOOL

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        if not get_memory_info(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return None
        return int(counters.WorkingSetSize)
    except (AttributeError, OSError, ValueError):
        return None


def _psutil_rss_bytes() -> int | None:
    """Current RSS via psutil, if it happens to be installed. None otherwise.

    Not a dependency — the two supported environments (Docker/Linux for the
    deployment, Windows for local development) are both covered without it, and
    adding a C extension to the runtime image to satisfy a platform nobody
    deploys on would be the wrong trade. This exists so a contributor on macOS
    or BSD, where there is no stdlib way to read current RSS, gets a working
    gauge by installing psutil rather than a silently dead one.
    """
    try:
        import psutil
    except ImportError:
        return None
    try:
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001 — a metrics read must never break a scrape
        return None


def _current_process_rss_bytes() -> int | None:
    """Current (not peak) resident set size of **this** process, in bytes.

    Per-process by design: each process exposes its own /metrics, so scraping an
    aggregate here would double-count against Prometheus's own aggregation. If
    the backend is ever run with multiple uvicorn workers, each reports its own
    RSS under its own target, which is what makes a per-worker leak visible at
    all — an aggregate would average it away.

    Peak is deliberately avoided in every reader below: ``ru_maxrss`` and
    ``PeakWorkingSetSize`` only ever climb, which would hide the
    plateau-then-shrink shape this gauge was added to make falsifiable.

    Returns None only on a platform none of the readers cover, in which case
    ``refresh_process_gauges`` leaves the gauge alone rather than raising or
    publishing a fabricated zero — a missing series is honest, a zero one is not,
    and a zero is exactly how the Linux-only version hid on Windows.
    """
    for reader in (_linux_rss_bytes, _windows_rss_bytes, _psutil_rss_bytes):
        rss = reader()
        if rss is not None and rss > 0:
            return rss
    return None


def initialize_labelsets() -> None:
    """Create zero-valued time series for expected low-cardinality labels."""
    for method in ("GET", "POST", "DELETE", "OPTIONS"):
        for path in ("/health", "/metrics", "/chat", "/sessions"):
            HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status_code="200")
            HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path)
    for surface in ("chat", "export"):
        ADMISSION_SHED_TOTAL.labels(surface=surface)
        ADMISSION_ORPHANED_TOTAL.labels(surface=surface)
    for cache_level in ("memory", "zarr", "postgis"):
        CACHE_HITS_TOTAL.labels(cache_level=cache_level)
    for phase in PIPELINE_PHASES:
        PIPELINE_PHASE_DURATION_SECONDS.labels(phase=phase)


initialize_labelsets()
