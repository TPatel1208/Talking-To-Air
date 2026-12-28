import asyncio
import json
import logging
import math
import os
import re
import time
import tracemalloc
import uuid
import contextlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, Annotated, AsyncIterator, Optional, Protocol, cast

from fastapi import FastAPI, HTTPException, Path, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security.utils import get_authorization_scheme_param
from pydantic import BaseModel, Field, JsonValue, StringConstraints, field_validator, model_validator
from redis import asyncio as aioredis
from redis.exceptions import RedisError
from starlette.routing import Match
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from tta_backend.config.connectors import CONNECTOR_REGISTRY, CONNECTOR_REGISTRY_BY_TYPE
from tta_backend.infrastructure.settings import get_settings
from tta_backend.config.starter_prompts import STARTER_PROMPTS, StarterPrompt
from tta_backend.earthdata_mcp.connection import STATE_CONNECTING, STATE_READY, EarthdataMCPConnectionManager
from tta_backend.earthdata_mcp.results import (
    CATEGORY_CONTRACT,
    CATEGORY_NOT_FOUND,
    CATEGORY_NO_DATA,
    CATEGORY_PROVIDER_UNAVAILABLE,
    CATEGORY_TOO_LARGE,
    CATEGORY_USER_INPUT,
    MCPToolError,
)
from tta_backend.repositories.chart_repository import ensure_chart_table
from tta_backend.repositories.session_metadata_repository import (
    SESSION_PAGE_SIZE,
    InvalidSessionCursor,
    ensure_session_metadata_table,
    get_session_metadata,
    mark_session_activity,
    save_session_metadata_once,
    session_belongs_to_user,
)
from tta_backend.repositories.session_repository import SessionRepository
from tta_backend.repositories.user_connector_repository import (
    delete_connector,
    ensure_user_connector_table,
    list_connectors_for_user,
    upsert_connector,
)
from tta_backend.repositories.artifact_repository import ensure_artifact_table
from tta_backend.services import admission
from tta_backend.services import cube_cache, frame_store, overlay_store, turn_registry, warmup
from tta_backend.services.open_handle import OPEN_PIPELINE_VERSION, sweep_extract_cache
from tta_backend.services.connector_credential_service import (
    CONNECTOR_TYPE_AIRNOW,
    CONNECTOR_TYPE_FIRMS,
    CONNECTOR_TYPE_EARTHDATA,
    CONNECTOR_TYPE_EPA_AQS,
    EdlCredentialInjector,
    get_airnow_key_injector,
    get_firms_key_injector,
    get_aqs_credential_injector,
)
from tta_backend.services.connector_token_service import TokenValidationError, decode_token_expiry
from tta_backend.services.artifact_store import artifact_store
from tta_backend.harness.handles.payloads import PayloadStore
from tta_backend.document_jobs.service import DocumentJobs
from tta_backend.document_jobs.store import PostgresDocumentJobStore
from tta_backend.document_jobs.store import ensure_tables as ensure_document_job_tables
from tta_backend.documents.model import (
    CHANGE_ID_PATTERN,
    COMMENT_ID_PATTERN,
    DOCUMENT_ID_PATTERN,
    MAX_COMMENT_CHARS,
    MAX_QUOTE_CHARS,
    REVIEW_ID_PATTERN,
    REVISION_ID_PATTERN,
    REWRITE_ID_PATTERN,
    SECTION_ID_PATTERN,
    ChangeClosed,
    ChangeNotFound,
    ChangeOutOfDate,
    CommentCategory,
    CommentNotFound,
    Document,
    DocumentChange,
    DocumentNotFound,
    DocumentStore,
    NotASuggestion,
    Revision,
    ReviewBusy,
    RevisionNotFound,
    RewriteBusy,
    Section,
    SectionChanged,
    SectionNotFound,
    SuggestionStale,
)
from tta_backend.documents.nodes import SectionBody
from tta_backend.documents.service import DocumentService
from tta_backend.documents.methods import StoresMethods
from tta_backend.documents.page_numbers import LayoutFailed, page_numbers, pdf_file
from tta_backend.documents.render_docx import StoresReader, render_docx
from tta_backend.documents.view import (
    FigureCache, StaleFigure, change_view, contents_view, document_view, edit_view, figure_view, methods_view, review_view,
    rewrite_view,
)
from tta_backend.harness.supervisor.supervisor import AppAnswer
from tta_backend.harness.handles.model import is_derived_id
from tta_backend.services.chart_service import ChartLink, ChartService
from tta_backend.services.export_service import ExportService, hold_admission, materialize_first_chunk
from tta_backend.services.harness_chat import HarnessChat, build_harness_chat, transcript_history
from tta_backend.services import consistency_review, paused_runs, section_rewrite
from tta_backend.services.harness_host import McpEarthdataSession
from tta_backend.services.payload_figures import chart_rows, csv_bytes, figure_png
from tta_backend.services.result_export import (
    NO_DATA_SERVICE,
    ResultExporter,
    ResultNotFound,
    chart_citations,
    chart_provenance,
)
from tta_backend.services.data_download_service import DataDownloadError, export_converted, iter_file_chunks
from tta_backend.services.discovery_service import (
    check_coverage,
    describe_dataset,
    inspect_granules,
    preview_dataset,
    search_datasets,
)
from tta_backend.services.turn_event_log import TurnEventLog
from tta_backend.services.turn_registry import TurnRegistry
from tta_backend.services.supabase_jwt import (
    AuthenticationError,
    IdentityProviderUnavailable,
    SupabaseJwtVerifier,
    make_jwks_fetcher,
)
from tta_backend.services.jobs_service import cancel_job, list_jobs
from tta_backend.services.methods_export_service import build_methods_markdown
from tta_backend.services.provenance_service import get_citations, get_lineage
from cryptography.fernet import MultiFernet

from tta_backend.infrastructure.connector_crypto import encrypt_secret, get_connector_cipher
from tta_backend.infrastructure.llm_usage import LEDGER
from tta_backend.utils.db import (
    active_pool_connections,
    check_db_pool,
    close_db_pool,
    init_db_pool,
    pg_connection,
    validate_config,
)
from tta_backend.infrastructure.logging import configure_logging
from tta_backend.infrastructure.metrics import (
    observe_http_request,
    prometheus_content_type,
    render_prometheus_metrics,
    set_db_pool_connections_active,
)
from tta_backend.utils.process_gauges import refresh_process_gauges
from tta_backend.domain.monitors.aqs import (
    AqsCredential,
    AqsCredentialsRejected,
    AqsUnavailable,
    validate_credentials,
)
from tta_backend.domain.fires.firms import FirmsKeyRejected, FirmsUnavailable
from tta_backend.domain.fires.firms import validate_key as validate_firms_key
from tta_backend.domain.monitors.airnow import AirNowKeyRejected, AirNowUnavailable
from tta_backend.domain.monitors.airnow import validate_key as validate_airnow_key
from tta_backend.utils.streaming import current_user_id, iter_with_user_id, user_id_context

# The chat host every message goes through, built in the lifespan.
agent: HarnessChat | None = None
settings = get_settings()
configure_logging(settings)
logger = logging.getLogger(__name__)

chart_service = ChartService()
export_service = ExportService(settings.csv_export_max_granules)
session_repository = SessionRepository()
# Constructed at import time so tests can patch the verifier before requests.
# validate_config() runs during lifespan before any request is served, so a missing
# SUPABASE_URL may briefly produce "None/auth/v1" but cannot be used in a valid boot.
supabase_verifier = SupabaseJwtVerifier(make_jwks_fetcher(settings.supabase_url or ""),
                                        issuer = f"{settings.supabase_url}/auth/v1"
                                        )

async def _on_earthdata_mcp_ready(tools: dict[str, Any]) -> None:
    """earthdata_mcp_manager's on_ready hook: refreshes the persistent
    app.state.earthdata_mcp_tools dict, read by the chart export.png endpoint
    and by every chat turn's earthdata session.

    The dict is updated in place, never replaced, so a turn already running
    when the MCP server restarts reads the reconnected tools on its next
    call. Entries are added before stale ones are dropped, so no key a
    reader is indexing disappears in between."""
    live = app.state.earthdata_mcp_tools
    if live is None:  # a late callback racing lifespan shutdown — nothing to refresh
        return
    live.update(tools)
    for stale in [key for key in live if key not in tools]:
        del live[stale]
    logger.info("earthdata_mcp_tools_ready", extra={"_event": "earthdata_mcp_tools_ready"})


# One shared instance -- its in-process cache and per-turn
# last_used_at coalescing are only meaningful as process-lifetime state, and
# the connector endpoints below invalidate it directly on re-paste/disconnect.
edl_credential_injector = EdlCredentialInjector(settings)
# The same instance the chat host resolves monitor credentials through, so
# invalidating it here reaches the next monitor call.
aqs_credential_injector = get_aqs_credential_injector()
airnow_key_injector = get_airnow_key_injector()
firms_key_injector = get_firms_key_injector()
earthdata_mcp_manager = EarthdataMCPConnectionManager(
    settings, current_user_id, on_ready=_on_earthdata_mcp_ready, edl_injector=edl_credential_injector,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global agent
    validate_config()
    # Start the JWKS fetch before the slow part of boot so keys are cached
    # before anything is served. Not awaited: a Supabase blip must not stop the
    # container starting, and requests handle a cold cache. After
    # validate_config() so SUPABASE_URL is set.
    supabase_verifier.start_warm()
    await init_db_pool()
    await ensure_session_metadata_table()
    await ensure_user_connector_table()
    await ensure_artifact_table()
    await ensure_chart_table()

    # Reclaim staging dirs and manifest-less entries left by a crash mid-write
    # (space, not correctness: they're never served), and rebuild the
    # handle->cube index from the surviving manifests.
    cube_cache.sweep_store(OPEN_PIPELINE_VERSION)

    # Same for the frame store: after a version bump old stacks are
    # unreachable but would otherwise keep counting against the cap.
    frame_store.sweep_store(OPEN_PIPELINE_VERSION)

    # Overlay writes are staged and renamed into place; this removes staging
    # files a process killed mid-write left behind. Size is bounded at write
    # time by eviction, so there is nothing else to reclaim here.
    overlay_store.sweep_store()

    # The third on-disk store, and the one that used to be reclaimed only as a
    # side effect of new work. Its pruner's other trigger is the start of an
    # extraction, so a backend that stops receiving bundle retrievals -- a quiet
    # night, a weekend -- never ran it again and held whatever the last busy
    # period left. Unlike the two above this sweep is not about a version bump:
    # the cache is bounded by age and size, and this is simply the one moment
    # those bounds are guaranteed to be applied even if nobody opens a bundle
    # again for days.
    sweep_extract_cache()

    # Pay the render path's one-time lazy-import cost here rather than charging
    # it to whoever asks the first question: measured at ~0.44 s of dask and
    # ~0.10 s of PIL, pulled in by the aggregate-and-render chain the first
    # time any plot, statistic or comparison runs. Synchronous on purpose --
    # nothing is being served yet, and a request that arrives mid-warm is no
    # worse off than it was before this existed.
    warmup.warm_render_path()

    logger.info("startup_begin", extra={"_model": settings.llm_model})
    # The backend boots without the earthdata-retrieval MCP — ground/EPA
    # features work immediately. earthdata_mcp_manager connects in the
    # background (capped exponential backoff); misconfiguration (a malformed URL) still fails loud
    # from validate_config() above, before any of this runs. A chat turn
    # started before it is ready still runs: its satellite sources fail as
    # temporarily unavailable.
    # One Redis pool behind both. The log writes a turn's frames and the
    # registry holds the per-thread claim and the idempotency records — same
    # Redis, and no reason for two sets of connections to it.
    assert settings.redis_url is not None  # validate_config() refused to boot without it
    app.state.redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    app.state.turn_event_log = TurnEventLog(client=app.state.redis)
    app.state.turn_registry = TurnRegistry(app.state.turn_event_log, client=app.state.redis)

    app.state.earthdata_mcp_tools = {}
    app.state.earthdata_mcp_manager = earthdata_mcp_manager
    earthdata_mcp_manager.start()

    # Every chat message goes through this one host.
    agent = await build_harness_chat(
        settings,
        mcp_manager=earthdata_mcp_manager,
        live_tools=app.state.earthdata_mcp_tools,
        chart_service=chart_service,
        edl=edl_credential_injector,
        aqs=aqs_credential_injector,
        airnow=airnow_key_injector,
        firms=firms_key_injector,
    )
    app.state.agent = agent
    LEDGER.start(pg_connection)
    # After the chat host, whose build creates the documents tables these refer to.
    await ensure_document_job_tables(pg_connection)
    document_jobs = DocumentJobs(agent, PostgresDocumentJobStore(pg_connection))
    app.state.document_jobs = document_jobs
    if settings.document_jobs_worker:
        document_jobs.start()
    logger.info("startup_complete")
    try:
        yield
    finally:
        # First, while everything its steps use still works, so they are handed back cleanly.
        await document_jobs.close()
        app.state.document_jobs = None
        await consistency_review.close_jobs(agent)
        await section_rewrite.close_jobs(agent)
        await earthdata_mcp_manager.stop()
        # Same reason the MCP manager is stopped here: a warm still sleeping on
        # capped backoff would otherwise outlive the loop it was created on.
        # stop_warm() is safe when the task already finished.
        await supabase_verifier.stop_warm()
        agent = None
        app.state.agent = None
        app.state.earthdata_mcp_tools = None
        app.state.earthdata_mcp_manager = None
        # The registry cancels whatever turns are still running; the log
        # flushes what they had buffered. Both before the pool they share.
        await app.state.turn_registry.aclose()
        await app.state.turn_event_log.aclose()
        await LEDGER.stop()
        await app.state.redis.aclose()
        app.state.turn_registry = None
        app.state.turn_event_log = None
        app.state.redis = None
        await close_db_pool()
        logger.info("shutdown_complete")


app = FastAPI(title="Talking to Air API", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1024)


_forwarded_trust_warned = False


def _warn_once_if_forwarded_headers_were_discarded(request: Request) -> None:
    """Say so, once, when the trusted-proxy configuration is not taking effect.

    nginx appends the caller's address to X-Forwarded-For, so when uvicorn has
    honoured the header the peer address is one of that header's hops. When a
    request carries the header and the peer is *not* in it, --proxy-headers
    refused the hop: FORWARDED_ALLOW_IPS does not cover the subnet the proxy is
    actually on, the header was dropped, and every anonymous request is now
    being counted against the proxy's own address -- one shared bucket, so the
    first visitor to exhaust a public endpoint locks out all the rest.

    Worth a log line because nothing else reveals it. The misconfiguration
    changes no status code and breaks no request; it just quietly removes the
    isolation that per-address limiting is supposed to provide.
    """
    global _forwarded_trust_warned
    if _forwarded_trust_warned:
        return
    forwarded = request.headers.get("x-forwarded-for")
    if not forwarded:
        return
    peer = get_remote_address(request)
    if peer in {hop.strip() for hop in forwarded.split(",")}:
        return
    _forwarded_trust_warned = True
    logger.warning(
        "forwarded_headers_discarded peer=%s x_forwarded_for=%s -- FORWARDED_ALLOW_IPS "
        "does not cover this proxy, so every anonymous request shares one rate-limit bucket",
        peer,
        forwarded,
    )


def _rate_limit_key(request: Request) -> str:
    """The bucket a request is counted against.

    Signed-in traffic is keyed by user id rather than by address. Per-IP is
    the wrong bucket for an authenticated route: a campus or corporate NAT
    puts an entire userbase behind one address, so the first heavy user would
    lock out everyone sharing it, while one user on several networks would get
    a fresh allowance per network. The auth middleware runs before any route
    handler and sets request.state.current_user, and slowapi calls this from
    inside the handler, so the attribute is present by the time we look.

    Only PUBLIC_ENDPOINTS reach here without a user, and those fall back to the
    peer address. That address is trustworthy only because the backend runs
    behind --proxy-headers with FORWARDED_ALLOW_IPS scoped to the compose
    network -- see docker-compose.yml. Without that, every request arrives
    wearing nginx's container address and the fallback collapses into one
    global bucket.

    The prefixes keep the two namespaces apart, so a user id can never collide
    with an address and inherit its count.
    """
    user = getattr(request.state, "current_user", None)
    if user is not None:
        return f"user:{user.id}"
    _warn_once_if_forwarded_headers_were_discarded(request)
    return f"ip:{get_remote_address(request)}"


# Constructed from the environment rather than armed and switched off later.
# The test suite disables it (Backend/conftest.py, tests/cache_isolation.py),
# and flipping ``limiter.enabled`` after the fact only works if something has
# already imported this module: most endpoint tests here import it lazily
# inside setUp, by which point a limiter built armed has already begun counting
# -- and refusing -- their requests.
limiter = Limiter(
    key_func=_rate_limit_key,
    enabled=os.getenv("RATE_LIMITING_ENABLED", "1").strip().lower() not in {"0", "false", "no"},
)
app.state.limiter = limiter


def _rate_limit_exceeded_response(request: Request, exc: RateLimitExceeded) -> Response:
    """A 429 the client can actually act on.

    Two departures from slowapi's stock handler, both deliberate.

    **Retry-After.** slowapi will emit it, but only under
    ``headers_enabled=True`` -- and that flag also makes the limiter inject
    headers on the *success* path, where ``_inject_headers`` hard-requires the
    endpoint to have returned a ``starlette.responses.Response``. Almost every
    route here returns a plain dict for FastAPI to serialise, so switching the
    flag on turns each successful call into a 500 ("parameter `response` must be
    an instance of starlette.responses.Response"). Measured, not inferred. So
    the flag stays off and the one header worth having is built here, on the
    only path where it applies.

    **``detail``, not ``error``.** Every other failure this API returns is
    ``{"detail": ...}`` -- HTTPException's shape, which ``_auth_error`` follows
    too -- and the frontend reads ``data.detail`` when a response is not ok.
    Left as slowapi's ``{"error": ...}``, a throttled user would be shown a bare
    "HTTP 429" with the reason sitting unread in a key nothing looks at.
    """
    retry_after = _retry_after_seconds(request)
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse(
        {"detail": f"Rate limit exceeded: {exc.detail}"},
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers=headers,
    )


def _retry_after_seconds(request: Request) -> int | None:
    """Whole seconds until the offending window resets, or None if unknowable.

    ``view_rate_limit`` is the (limit, key-args) pair slowapi records on the
    request as it evaluates; the storage can then say when that window rolls
    over. Guarded because this runs *inside* an error handler: a storage that
    cannot answer should still yield a plain 429 rather than turn backpressure
    into a 500. Floored at 1 so a window about to roll over never advertises
    "retry in 0 seconds", which reads as "retry immediately" and invites a
    client to spin.
    """
    current = getattr(request.state, "view_rate_limit", None)
    if not current:
        return None
    try:
        reset_at, _remaining = limiter.limiter.get_window_stats(current[0], *current[1])
    except Exception:  # storage unavailable or not introspectable
        logger.debug("retry_after_unavailable", exc_info=True)
        return None
    return max(1, math.ceil(reset_at - time.time()))


# Starlette types every handler as taking a bare Exception; this one is only
# ever registered for, and called with, RateLimitExceeded.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_response)  # type: ignore[arg-type]

PUBLIC_ENDPOINTS = {
    ("GET", "/health"),
    ("GET", "/metrics"),
    ("GET", "/capabilities/starters"),
    ("GET", "/config/map-tiles"),
    ("GET", "/config/auth"),
}
ThreadId = Annotated[str, Path(pattern=r"^[A-Za-z0-9-]+$")]
ThreadIdQuery = Annotated[str, Query(min_length=1, pattern=r"^[A-Za-z0-9-]+$")]
RunId = Annotated[str, Path(pattern=r"^run_[0-9a-f]{32}$")]
JobHandle = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]+$")]
DatasetHandle = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]+$")]
ConnectorType = Annotated[str, Path(pattern=r"^[a-z0-9_-]+$")]


def _route_path(request: Request) -> str:
    """The route *template* for a matched request, and a single constant for
    an unmatched one.

    This value becomes a Prometheus label. Returning the raw URL path for a
    request that matched no route let any unauthenticated caller mint an
    unbounded number of permanently-retained label children just by varying
    the path they 404 on.
    """
    for route in app.routes:
        match, _ = route.matches(request.scope)
        if match != Match.NONE:
            # Not every route type carries a path template -- starlette's Host
            # has no .path -- so this needs its own bounded constant. Falling
            # back to the raw URL here would put the same unbounded,
            # caller-controlled value straight back into the label.
            return getattr(route, "path", None) or "__unnamed__"
    return "__unmatched__"


@app.middleware("http")
async def record_request_metrics(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    started = time.perf_counter()
    status_code = 500
    path = _route_path(request)
    response = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        set_db_pool_connections_active(active_pool_connections())
        # A streaming response (StreamingResponse, or the equivalent
        # call_next builds when another BaseHTTPMiddleware wraps this one)
        # exposes body_iterator; call_next already returned by the time
        # headers exist, well before an SSE stream's slow work runs, so
        # observing here would put every /chat turn at ~0ms. Defer to the
        # iterator's own close instead; non-streaming routes are unaffected.
        if response is not None and hasattr(response, "body_iterator"):
            _observe_request_metrics_at_stream_close(
                cast(_StreamedBody, response), request.method, path, status_code, started,
            )
        else:
            observe_http_request(request.method, path, status_code, time.perf_counter() - started)


class _StreamedBody(Protocol):
    """Any response streaming its body: StreamingResponse, or the private
    response type BaseHTTPMiddleware's call_next builds, which is not one."""

    body_iterator: AsyncIterator[str | bytes | memoryview]


def _observe_request_metrics_at_stream_close(
    response: _StreamedBody, method: str, path: str, status_code: int, started: float,
) -> None:
    original_iterator = response.body_iterator

    async def _timed_iterator() -> AsyncIterator[str | bytes | memoryview]:
        try:
            async for chunk in original_iterator:
                yield chunk
        finally:
            observe_http_request(method, path, status_code, time.perf_counter() - started)

    response.body_iterator = _timed_iterator()


# Sent with every 401 so a client knows what kind of credential to present.
# Deliberately absent from the 503 below: that is not a challenge, and a
# browser offered one may retry rather than surface the outage.
_BEARER_CHALLENGE = {"WWW-Authenticate": "Bearer"}


def _auth_error(status_code: int, detail: str, headers: dict[str, str] | None = None) -> Response:
    return Response(
        content=json.dumps({"detail": detail}),
        status_code=status_code,
        media_type="application/json",
        headers=headers,
    )


@app.middleware("http")
async def require_authentication(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    if request.method == "OPTIONS" or (request.method, request.url.path) in PUBLIC_ENDPOINTS:
        return await call_next(request)
    if not any(route.matches(request.scope)[0] != Match.NONE for route in app.routes):
        return await call_next(request)

    # Header parsing lives here; the verifier takes a bare token and knows
    # nothing about HTTP.
    scheme, token = get_authorization_scheme_param(request.headers.get("Authorization"))
    if scheme.lower() != "bearer" or not token:
        return _auth_error(status.HTTP_401_UNAUTHORIZED, "Not authenticated", _BEARER_CHALLENGE)
    try:
        # verify() is synchronous and, whenever the JWKS cache misses, blocks on
        # urllib inside _keyset. Called bare it would stall the event loop for
        # every request behind it; warm() routes its own fetch through a thread
        # for exactly this reason. A cache hit is dict lookups, so the hop costs
        # approximately nothing on the common path.
        request.state.current_user = await asyncio.to_thread(supabase_verifier.verify, token)
    except AuthenticationError as exc:
        # The verifier's own message is passed through. There is no account
        # enumeration to protect here -- a token either carries a valid Supabase
        # signature or it does not, and knowing which check failed does not help
        # forge one -- while an opaque 401 is genuinely expensive to debug from
        # the browser. The one place where distinguishing WOULD leak is already
        # flattened inside the verifier: both unknown-kid paths share a message
        # so the refresh throttle's state stays invisible.
        return _auth_error(status.HTTP_401_UNAUTHORIZED, str(exc), _BEARER_CHALLENGE)
    except IdentityProviderUnavailable:
        # Not a 401. The frontend opens its re-auth modal on 401, and signing
        # in again cannot fix an unreachable identity provider -- it would just
        # hand the user a login form that also fails. The message stays vague
        # about which dependency is down.
        return _auth_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Authentication is temporarily unavailable. Please try again shortly.",
        )
    return await call_next(request)


# Registered LAST on purpose, which makes it the OUTERMOST middleware: each
# add_middleware inserts at index 0, so the final registration runs first. The
# auth middleware returns its 401s and 503s directly rather than calling
# call_next, so anything registered outside it never sees those responses --
# with CORS inside, a cross-origin 401 has no Access-Control-Allow-Origin and
# the browser reports a network error instead, so the frontend's re-auth
# prompt never fires. Do not move this up next to the app construction.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# The largest answer value the question control may send, as JSON text.
MAX_ANSWER_JSON_CHARS = 20_000


class ChatAnswer(BaseModel):
    """An answer from the app's question control to the question a paused run waits on."""

    run_id: str = Field(pattern=r"^run_[0-9a-f]{32}$")
    # Dotted, as a document's outline question (document.outline) or a workflow's input step.
    step: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
    value: JsonValue

    @field_validator("value")
    @classmethod
    def _bounded(cls, value: JsonValue) -> JsonValue:
        # No question takes null, and the runner reads a missing answer as none given.
        if value is None:
            raise ValueError("the answer has no value")
        if len(json.dumps(value)) > MAX_ANSWER_JSON_CHARS:
            raise ValueError(f"the answer is longer than {MAX_ANSWER_JSON_CHARS} characters as JSON")
        return value


class ChatResume(BaseModel):
    """A request to continue a waiting run whose retrieval jobs are finished."""

    run_id: str = Field(pattern=r"^run_[0-9a-f]{32}$")


class ChatRequest(BaseModel):
    # With an answer, the picked option's text, which the transcript records as the user's message;
    # with a resume, the fixed text of the request.
    message: str = Field(min_length=1, max_length=10_000)
    thread_id: Optional[str] = Field(default=None, min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    answer: Optional[ChatAnswer] = None
    resume: Optional[ChatResume] = None

    @model_validator(mode="after")
    def _one_request(self) -> "ChatRequest":
        if self.answer is not None and self.resume is not None:
            raise ValueError("a message carries an answer or a resume, not both")
        return self


class DiscoverySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    filters: Optional[dict[str, Any]] = None


class DiscoveryPreviewRequest(BaseModel):
    location: Optional[str] = Field(default=None, min_length=1, max_length=200)
    time_range: Optional[str] = Field(default=None, min_length=1, max_length=200)
    layer: Optional[str] = Field(default=None, min_length=1, max_length=200)


class DiscoveryCoverageRequest(BaseModel):
    location: str = Field(min_length=1, max_length=200)
    time_range: str = Field(min_length=1, max_length=200)


class DiscoveryGranulesRequest(BaseModel):
    location: str = Field(min_length=1, max_length=200)
    time_range: str = Field(min_length=1, max_length=200)
    limit: Optional[int] = Field(default=None, ge=1)

class SetConnectorTokenRequest(BaseModel):
    token: str = Field(min_length=1, max_length=8192)

class SetConnectorCredentialsRequest(BaseModel):
    email: Annotated[str, StringConstraints(strip_whitespace=True, max_length=320, pattern=r"^[^@\s]+@[^@\s]+$")]
    key: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]

class SetConnectorKeyRequest(BaseModel):
    key: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]

class ConnectorStatusView(BaseModel):
    connector_type: str
    display_name: str
    auth_method: str
    description: str
    token_docs_url: str
    docs_link_label: str
    status: str
    connected_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None

# Per-user connector (Earthdata Login token, EPA AQS email + key)
# storage. Registry-driven -- CONNECTOR_REGISTRY is the single source of what
# cards the frontend can render and what connector_type values these
# endpoints accept. No endpoint here ever selects or returns
# encrypted_secret (see repositories/user_connector_repository.py), and the
# AQS email is stored only inside it, so no response carries it either.
def _connector_status(row: dict[str, Any] | None) -> str:
    if row is None:
        return "not_connected"
    expires_at = row.get("expires_at")
    if expires_at is not None and expires_at <= datetime.now(timezone.utc):
        return "expired"
    if row.get("status") == "error":
        return "error"
    return "connected"


def _connector_view(entry: dict[str, Any], row: dict[str, Any] | None) -> ConnectorStatusView:
    return ConnectorStatusView(
        connector_type=entry["connector_type"],
        display_name=entry["display_name"],
        auth_method=entry["auth_method"],
        description=entry["description"],
        token_docs_url=entry["token_docs_url"],
        docs_link_label=entry["docs_link_label"],
        status=_connector_status(row),
        connected_at=row.get("connected_at") if row else None,
        expires_at=row.get("expires_at") if row else None,
    )


def _require_connector_cipher() -> MultiFernet:
    cipher = get_connector_cipher(settings)
    if cipher is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Connectors are not configured on this deployment.",
        )
    return cipher


def _connector_registry_entry(connector_type: str) -> dict[str, Any]:
    entry = CONNECTOR_REGISTRY_BY_TYPE.get(connector_type)
    if entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown connector type")
    return entry


def _require_auth_method(entry: dict[str, Any], auth_method: str) -> None:
    if entry["auth_method"] != auth_method:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{entry['display_name']} is not connected this way.",
        )


def _invalidate_connector_cache(connector_type: str, user_id: str) -> None:
    """A re-paste or disconnect must never be shadowed by the
    injector's short-TTL cache of the previous (possibly invalid) row."""
    if connector_type == CONNECTOR_TYPE_EARTHDATA:
        edl_credential_injector.invalidate(user_id)
    elif connector_type == CONNECTOR_TYPE_EPA_AQS:
        aqs_credential_injector.invalidate(user_id)
    elif connector_type == CONNECTOR_TYPE_AIRNOW:
        airnow_key_injector.invalidate(user_id)
    elif connector_type == CONNECTOR_TYPE_FIRMS:
        firms_key_injector.invalidate(user_id)


@app.get("/connectors")
@limiter.limit("60/minute")
async def list_connectors_endpoint(request: Request) -> dict[str, Any]:
    _require_connector_cipher()
    rows = {row["connector_type"]: row for row in await list_connectors_for_user(request.state.current_user.id)}
    return {"connectors": [_connector_view(entry, rows.get(entry["connector_type"])) for entry in CONNECTOR_REGISTRY]}


@app.put("/connectors/{connector_type}/token")
@limiter.limit("5/minute")
async def set_connector_token_endpoint(connector_type: ConnectorType, req: SetConnectorTokenRequest, request: Request) -> ConnectorStatusView:
    cipher = _require_connector_cipher()
    entry = _connector_registry_entry(connector_type)
    _require_auth_method(entry, "token")
    try:
        expires_at = decode_token_expiry(req.token)
    except TokenValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    encrypted_secret = encrypt_secret(cipher, req.token)
    row = await upsert_connector(
        request.state.current_user.id, connector_type, entry["auth_method"], encrypted_secret, expires_at,
    )
    _invalidate_connector_cache(connector_type, request.state.current_user.id)
    return _connector_view(entry, row)


async def validate_aqs_credentials(email: str, key: str) -> None:
    """One live EPA call on the pair, never answered from the cache.

    Raises AqsCredentialsRejected for a bad pair, AqsUnavailable when EPA gives no verdict."""
    await validate_credentials(AqsCredential(email, key))


@app.put("/connectors/{connector_type}/credentials")
@limiter.limit("5/minute")
async def set_connector_credentials_endpoint(
    connector_type: ConnectorType, req: SetConnectorCredentialsRequest, request: Request,
) -> ConnectorStatusView:
    """Stores an email + key pair (EPA AQS) after one live check against
    the service. AQS keys never expire, so the row has no expires_at."""
    cipher = _require_connector_cipher()
    entry = _connector_registry_entry(connector_type)
    _require_auth_method(entry, "email_key")
    try:
        await validate_aqs_credentials(req.email, req.key)
    except AqsCredentialsRejected as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="EPA didn't accept that email and key. Check both match the signup email EPA sent.",
        ) from exc
    except AqsUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Couldn't reach EPA AQS to check that key. Try again in a minute.",
        ) from exc

    encrypted_secret = encrypt_secret(cipher, json.dumps({"email": req.email, "key": req.key}))
    row = await upsert_connector(
        request.state.current_user.id, connector_type, entry["auth_method"], encrypted_secret, None,
    )
    _invalidate_connector_cache(connector_type, request.state.current_user.id)
    return _connector_view(entry, row)


async def validate_airnow_api_key(key: str) -> None:
    """The one live check of an AirNow key; tests patch this seam.

    Raises AirNowKeyRejected for a bad key, AirNowUnavailable when AirNow gives no verdict."""
    await validate_airnow_key(key)


async def validate_firms_map_key(key: str) -> None:
    """The one live check of a NASA FIRMS MAP_KEY; tests patch this seam.

    Raises FirmsKeyRejected for a bad key, FirmsUnavailable when FIRMS gives no verdict."""
    await validate_firms_key(key)


@app.put("/connectors/{connector_type}/key")
@limiter.limit("5/minute")
async def set_connector_key_endpoint(
    connector_type: ConnectorType, req: SetConnectorKeyRequest, request: Request,
) -> ConnectorStatusView:
    """Stores one API key (AirNow, NASA FIRMS) after one live check against the service.
    Neither kind expires, so the row has no expires_at."""
    cipher = _require_connector_cipher()
    entry = _connector_registry_entry(connector_type)
    _require_auth_method(entry, "api_key")
    name = entry["display_name"]
    try:
        if connector_type == CONNECTOR_TYPE_FIRMS:
            await validate_firms_map_key(req.key)
        else:
            await validate_airnow_api_key(req.key)
    except (AirNowKeyRejected, FirmsKeyRejected) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{name} didn't accept that key. Check it matches the key {name} emailed you.",
        ) from exc
    except (AirNowUnavailable, FirmsUnavailable) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Couldn't reach {name} to check that key. Try again in a minute.",
        ) from exc

    row = await upsert_connector(
        request.state.current_user.id, connector_type, entry["auth_method"], encrypt_secret(cipher, req.key), None,
    )
    _invalidate_connector_cache(connector_type, request.state.current_user.id)
    return _connector_view(entry, row)


@app.delete("/connectors/{connector_type}")
@limiter.limit("10/minute")
async def disconnect_connector_endpoint(connector_type: ConnectorType, request: Request) -> ConnectorStatusView:
    _require_connector_cipher()
    entry = _connector_registry_entry(connector_type)
    await delete_connector(request.state.current_user.id, connector_type)
    _invalidate_connector_cache(connector_type, request.state.current_user.id)
    return _connector_view(entry, None)


# response_model=None: this returns a plain dict or a 503 JSONResponse, and
# FastAPI cannot build a response model from that union.
@app.get("/health", response_model=None)
@limiter.limit("120/minute")
async def health(request: Request) -> dict[str, Any] | JSONResponse:
    db_ok, db_error = await check_db_pool(timeout_seconds=2.0)
    active_agent = getattr(app.state, "agent", None) or agent
    agent_ok = active_agent is not None
    # The data layer's connection state, not just db/agent —
    # so an MCP outage or schema mismatch is visible to monitoring the same
    # way it's visible to a researcher.
    manager = getattr(app.state, "earthdata_mcp_manager", None)
    earthdata_mcp_state = manager.state if manager is not None else STATE_CONNECTING
    # Reported, not failed on: chat works without it.
    document_jobs = getattr(app.state, "document_jobs", None)
    parts = {
        "earthdata_mcp": earthdata_mcp_state,
        "document_jobs": document_jobs.worker_state if document_jobs is not None else "off",
    }
    if db_ok and agent_ok:
        return {"status": "ok", "db": True, "agent": True, **parts}

    body = {"status": "degraded", "db": db_ok, "agent": agent_ok, **parts}
    if db_error:
        body["db_error"] = db_error
    if not agent_ok:
        body["agent_error"] = "agent is not initialized"
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=body)


@app.get("/metrics")
@limiter.limit("60/minute")
def metrics(request: Request) -> Response:
    refresh_process_gauges()
    return Response(content=render_prometheus_metrics(), media_type=prometheus_content_type())


@app.get("/config/auth")
@limiter.limit("120/minute")
def config_auth(request: Request) -> dict[str, Any]:
    """The identity provider's coordinates, served at runtime rather than
    baked into the frontend bundle, so one image runs against either the dev or
    the prod Supabase project. Baking VITE_* in would mean a dev-keyed bundle
    shipped to prod fails only at login, which is the worst place to find out.

    Necessarily unauthenticated, and uniquely so: this is the only thing the app
    can call before anyone holds a token. Without it the login screen cannot
    construct a Supabase client and therefore cannot offer a login at all --
    a 401 here is a deadlock, not a rejection.

    The publishable key is safe to hand an anonymous caller. It normally reaches
    a project's Postgres through Supabase's PostgREST, but our data lives in our
    own database (Supabase is the identity provider only), so it can do nothing here
    but talk to Supabase Auth. Do not "fix" this by hiding it behind auth.
    """
    return {
        "supabase_url": settings.supabase_url,
        "supabase_publishable_key": settings.supabase_publishable_key,
    }


@app.get("/debug/heap-snapshot")
@limiter.limit("1/minute")
async def heap_snapshot(request: Request, limit: int = 25) -> dict[str, Any]:
    """tracemalloc top-allocations snapshot for chasing memory issues -- gated behind
    DEBUG_HEAP_PROFILING_ENABLED, off by default, since tracemalloc adds
    per-allocation overhead this deployment shouldn't pay standingly.
    Requires auth like every other route (not in PUBLIC_ENDPOINTS)."""
    if not settings.debug_heap_profiling_enabled:
        raise HTTPException(status_code=404, detail="Not found")
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        return {"top": [], "note": "tracemalloc just started; call again after some traffic for history."}
    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics("lineno")[:limit]
    return {
        "top": [
            {
                "file": stat.traceback[0].filename,
                "line": stat.traceback[0].lineno,
                "size_bytes": stat.size,
                "count": stat.count,
            }
            for stat in top_stats
        ],
    }


@app.get("/config/map-tiles")
@limiter.limit("120/minute")
def config_map_tiles(request: Request) -> dict[str, Any]:
    """Basemap/terrain tile sources as configuration, not code, so a
    keyed or self-hosted provider can be swapped in without a redeploy.
    Unauthenticated -- the map needs these before the chart underneath it can
    even render, and MAP_TILE_API_KEY (substituted by the resolved_* properties
    below) is not a secret: the browser must send it to CARTO on every tile
    regardless, so it is domain-restricted at the provider, not hidden here."""
    return {
        "basemap_light_url": settings.resolved_map_basemap_light_url,
        "basemap_dark_url": settings.resolved_map_basemap_dark_url,
        "terrain_dem_url": settings.resolved_map_terrain_dem_url,
        "basemap_attribution": settings.map_basemap_attribution,
        "terrain_attribution": settings.map_terrain_attribution,
    }


@app.get("/capabilities/starters")
@limiter.limit("120/minute")
def capabilities_starters(request: Request) -> list[StarterPrompt]:
    """The empty-chat's example questions — unauthenticated so a
    first-time visitor sees them before signing in. The eval harness checks
    the same constant (config.starter_prompts), so they can't drift into
    questions the agent can't answer."""
    return STARTER_PROMPTS


# One exception handler for every classified MCP tool outcome, so every
# endpoint returns the same JSON error shape. MCP unavailable/incompatible
# states use it too (via _earthdata_tools raising MCPToolError).
_CATEGORY_STATUS_CODES = {
    CATEGORY_USER_INPUT: status.HTTP_422_UNPROCESSABLE_CONTENT,
    CATEGORY_TOO_LARGE: status.HTTP_422_UNPROCESSABLE_CONTENT,
    CATEGORY_NO_DATA: status.HTTP_200_OK,
    CATEGORY_NOT_FOUND: status.HTTP_404_NOT_FOUND,
    CATEGORY_PROVIDER_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
    CATEGORY_CONTRACT: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


@app.exception_handler(admission.AdmissionOverloaded)
async def _handle_admission_overloaded(request: Request, exc: Exception) -> JSONResponse:
    """Too many heavy requests are already resident: refuse, don't queue.

    One handler rather than a try/except on each export route, because the
    routes have nothing to add -- there is no per-endpoint recovery, and three
    copies of the same translation is how one of them drifts.

    Only the request/response endpoints reach here. The chat path raises the
    same exception from inside an already-committed SSE stream, where no status
    code is available any more; the chat host (services/harness_chat.py) ends
    that turn with an error frame instead.

    503 with ``Retry-After`` rather than 429: this is not the caller being too
    frequent -- their own rate limit is untouched and a retry may well be
    admitted immediately -- it is the server being momentarily out of memory to
    serve them with. 429 would tell the client to slow down, which is both
    untrue and unhelpful advice for a queue that drains in seconds.
    """
    logger.warning(
        "export_shed",
        extra={
            "_event": "export_shed",
            "_path": request.url.path,
            "_in_flight": admission.in_flight(),
            "_queued": admission.queued(),
        },
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        headers={"Retry-After": "5"},
        content={"error": {
            "category": "overloaded",
            "message": "The server is busy handling other large requests. Please retry shortly.",
        }},
    )


@app.exception_handler(MCPToolError)
async def _handle_mcp_tool_error(request: Request, exc: MCPToolError) -> JSONResponse:
    status_code = _CATEGORY_STATUS_CODES.get(exc.category, status.HTTP_500_INTERNAL_SERVER_ERROR)
    body: dict[str, Any] = {"category": exc.category, "message": exc.message}
    if exc.suggestion:
        body["suggestion"] = exc.suggestion
    return JSONResponse(status_code=status_code, content={"error": body})


@app.exception_handler(RedisError)
async def _handle_event_log_unavailable(request: Request, exc: RedisError) -> JSONResponse:
    """Chat is down, not degraded, while the event log is unreachable.

    Every event, the per-thread claim and the stop signal all travel through
    it. The rejected alternatives both hide the outage — a direct-streaming
    fallback keeps a branch alive that only runs during an incident, and
    running without narration is a silent five-minute spinner.
    """
    logger.warning("turn_event_log_unavailable", exc_info=True,
                   extra={"_event": "turn_event_log_unavailable"})
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Chat is temporarily unavailable. Try again in a moment."},
    )


@app.exception_handler(turn_registry.RegistryClosing)
async def _handle_registry_closing(request: Request, exc: Exception) -> JSONResponse:
    """This replica is draining, so the send goes elsewhere.

    A 503 rather than a queue or a wait: the turn would have to outlive a
    process that is on its way out, and the load balancer already has
    somewhere to send the retry.
    """
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "The server is restarting. Try again in a moment."},
    )


def _earthdata_tools(request: Request) -> dict[str, Any]:
    """Discovery/jobs/provenance endpoints' MCP tools, read through
    earthdata_mcp_manager rather than app.state.earthdata_mcp_tools
    directly, so a not-ready connection answers with the shared structured
    503 instead of proxying a bare 500 from an empty/absent tool dict."""
    manager = getattr(request.app.state, "earthdata_mcp_manager", None)
    state = manager.state if manager is not None else STATE_CONNECTING
    if manager is None or state != STATE_READY:
        raise MCPToolError(
            CATEGORY_PROVIDER_UNAVAILABLE,
            f"The satellite data layer is temporarily unavailable (earthdata_mcp: {state}).",
            suggestion="Ground/EPA endpoints are unaffected. Try again in a moment.",
        )
    tools: dict[str, Any] = manager.tools
    return tools


@app.get("/chart/{chart_id}/export.csv")
@limiter.limit("3/minute")
async def export_chart_csv(chart_id: str, request: Request) -> Response:
    payload = await _get_owned_chart(chart_id, request.state.current_user.id)
    link = ChartLink.of(payload)
    if link is not None:
        # Written from the payload alone, so it needs no data service.
        return await _harness_chart_csv(payload, link)
    # Resolved through the readiness gate (shared structured 503),
    # never app.state.earthdata_mcp_tools directly — a not-ready MCP must
    # fail here, before any 200 header is committed, not inside the
    # StreamingResponse generator.
    tools = _earthdata_tools(request)
    if not payload.get("export"):
        raise HTTPException(status_code=422, detail="This chart does not include full-resolution export metadata.")

    # Materialize the first chunk before committing to a 200 — the
    # common failures (missing handle, evicted export) raise here as a clean
    # 4xx/5xx instead of truncating the download mid-stream. An MCPToolError
    # propagates to the shared taxonomy handler.
    #
    # iter_with_user_id wraps the row generator rather than a `with
    # user_id_context(...)` wrapping only this await: StreamingResponse pulls
    # every chunk after the first one *outside* the handler, and this export
    # opens a handle per panel — a heatmap_multi comparison reaches panel B
    # long after the first 64 KiB chunk went out. Bound at the innermost seam,
    # so every pull, first or last, carries the request's user.
    try:
        stream = await materialize_first_chunk(
            iter_with_user_id(
                request.state.current_user.id,
                hold_admission(export_service.iter_chart_csv_chunks(payload, tools)),
            )
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    return StreamingResponse(
        stream,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{export_service.safe_export_name(payload, "csv")}"',
            "Cache-Control": "no-store",
        },
    )


def _not_exported(link: ChartLink, what: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=f"{what} The archive of the result that drew it, /result/{link.run_id}/export.zip, holds its methods, "
        "provenance and the data the result kept.",
    )


async def _harness_chart_csv(payload: dict[str, Any], link: ChartLink) -> Response:
    """A harness chart's CSV, from the data its payload holds in full: a time series's lines or a profile's layers."""
    rows = await chart_rows(payload)
    if rows is None:
        raise _not_exported(link, f"A {payload.get('type') or 'chart'} chart drawn by a harness run has no CSV export.")
    return Response(
        content=csv_bytes(rows),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{export_service.safe_export_name(payload, "csv")}"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/chart/{chart_id}/export.png")
@limiter.limit("20/minute")
async def export_chart_png(chart_id: str, request: Request) -> Response:
    payload = await _get_owned_chart(chart_id, request.state.current_user.id)
    link = ChartLink.of(payload)
    if link is not None:
        # Drawn from the payload, since the chart may render a handle the data service cannot open.
        content = await figure_png(payload)
        if content is None:
            raise _not_exported(link, f"A {payload.get('type') or 'chart'} chart drawn by a harness run is not drawn as PNG.")
        return Response(
            content=content,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{export_service.safe_export_name(payload, "png")}"'},
        )
    try:
        with user_id_context(request.state.current_user.id):
            # Gated like the CSV export and for the same reason: _render_png
            # materialises a full-resolution grid. Unlike CSV this one is not a
            # stream, so the permit covers the build and is returned before the
            # bytes go out -- there is no client-paced hold to worry about.
            async with admission.admit(surface="export"):
                content = await export_service.build_chart_png(payload, request.app.state.earthdata_mcp_tools)
    except admission.AdmissionOverloaded:
        # Ahead of the bare `except Exception` below, which would otherwise
        # report a busy server as a 422 "this chart cannot be exported" -- a
        # permanent-sounding answer to a condition that clears in seconds, and
        # the same swallowing shape that once turned a region refusal into a
        # globe-wide chart. The handler above turns this into a 503.
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return Response(
        content=content,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{export_service.safe_export_name(payload, "png")}"'},
    )


def _chart_overlay_source(payload: dict[str, Any], panel: int | None) -> dict[str, Any] | None:
    """The part of a chart payload that owns the overlay: the chart itself, or
    for a heatmap_multi comparison its Nth panel / difference panel."""
    if payload.get("type") == "heatmap_multi":
        if panel is not None:
            panels = payload.get("panels") or []
            source = panels[panel] if 0 <= panel < len(panels) else None
        else:
            source = payload.get("difference")
        return source if isinstance(source, dict) else None
    return payload


def _chart_overlay_path(payload: dict[str, Any], panel: int | None) -> str | None:
    """Resolve the stored overlay PNG path for a chart or one of its panels."""
    source = _chart_overlay_source(payload, panel) or {}
    path: str | None = (source.get("overlay") or {}).get("_path")
    return path


async def _rescaled_overlay_png(
    payload: dict[str, Any], panel: int | None, vmin: float | None, vmax: float | None, cmap: str | None,
) -> bytes:
    """The overlay recolored at ``vmin``..``vmax`` from its stored value
    raster, at full resolution. A 404 covers a chart drawn before rasters were
    stored and a raster the store has evicted; the frontend then recolors the
    payload's thinned grid instead, as it did before."""
    from tta_backend.utils import colormaps
    from tta_backend.utils.overlay_render import render_value_raster_png

    if vmin is None or vmax is None or not (math.isfinite(vmin) and math.isfinite(vmax)) or vmin >= vmax:
        raise HTTPException(status_code=422, detail="vmin and vmax must both be finite, with vmin below vmax.")
    source = _chart_overlay_source(payload, panel)
    if source is None:
        raise HTTPException(status_code=404, detail="This chart has no such panel.")
    name = cmap or (source.get("colormap") or {}).get("name")
    colormap = colormaps.by_name(name) if name else None
    if colormap is None:
        raise HTTPException(status_code=422, detail="Unknown colormap.")
    raster = (source.get("overlay") or {}).get("_values") or {}
    content = None
    if raster.get("_path"):
        content = await asyncio.to_thread(overlay_store.read_overlay, raster["_path"])
    if content is None:
        raise HTTPException(status_code=404, detail="This chart has no stored values to recolor.")
    return await asyncio.to_thread(
        render_value_raster_png, content, float(raster["lo"]), float(raster["hi"]), colormap.lut, vmin, vmax,
    )


@app.get("/chart/{chart_id}/overlay.png")
@limiter.limit("120/minute")
async def chart_overlay_png(
    chart_id: str,
    request: Request,
    panel: int | None = None,
    thumb: int | None = Query(default=None, ge=16, le=256),
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str | None = Query(default=None, max_length=64),
) -> Response:
    payload = await _get_owned_chart(chart_id, request.state.current_user.id)
    if vmin is not None or vmax is not None or cmap is not None:
        # A scale chosen after the chart was drawn: compare mode's shared scale.
        content = await _rescaled_overlay_png(payload, panel, vmin, vmax, cmap)
    else:
        overlay_path = _chart_overlay_path(payload, panel)
        # A 404 covers both a chart that never had an overlay and one whose
        # overlay the store has evicted. The frontend falls back to drawing the
        # payload's grid in either case.
        stored = None
        if overlay_path:
            stored = await asyncio.to_thread(overlay_store.read_overlay, overlay_path)
        if stored is None:
            raise HTTPException(status_code=404, detail="This chart has no rendered overlay.")
        content = stored
    if thumb is not None:
        content = await asyncio.to_thread(overlay_store.thumbnail_png, content, thumb)
    return Response(content=content, media_type="image/png", headers={"Cache-Control": "no-store"})


# Unlike overlay.png's `no-store`: a frame blob is never regenerated in
# place, so this URL's bytes cannot change and a cache that keeps them forever can never serve
# a stale field. `private` because charts are ownership-scoped — every route
# here goes through `_get_owned_chart`, there is no shared cache to warm, and
# no cross-user entry for one researcher's region to leak into.
_FRAME_CACHE_CONTROL = "private, immutable, max-age=31536000"


def _if_none_match(request: Request) -> set[str]:
    header = request.headers.get("if-none-match", "")
    return {tag.strip().removeprefix("W/") for tag in header.split(",") if tag.strip()}


@app.get("/chart/{chart_id}/frames.f32.gz")
@limiter.limit("30/minute")
async def chart_frames(chart_id: str, request: Request) -> Response:
    """The float32 frame stack behind a chart's scrubber.

    Serves the stored bytes still gzipped, so the browser inflates them
    natively and no client-side decompressor stands between the checked bytes
    and the canvas. Everything needed to *label* the scrub — the axis, the
    intervals, coverage, QA rates, per-frame statistics — travels in the chart
    payload instead, so a 404 here (e.g. evicted) disables the scrubber but
    keeps the axis drawn. Stacks are never rebuilt in place.
    """
    payload = await _get_owned_chart(chart_id, request.state.current_user.id)
    frames = payload.get("frames")
    key = frames.get("_key") if isinstance(frames, dict) else None
    if not key:
        raise HTTPException(status_code=404, detail="This chart has no stored frame stack.")

    # Off the event loop for the same reason the overlay read is: a slow
    # volume must not stall every other in-flight stream for the read's
    # duration, and this one hashes what it reads as well.
    blob = await asyncio.to_thread(
        frame_store.read_frames, key, pipeline_version=OPEN_PIPELINE_VERSION
    )
    if blob is None:
        raise HTTPException(
            status_code=404, detail="The frame values for this chart are no longer available."
        )

    return _frame_blob_response(blob, request)


@app.get("/chart/{chart_id}/frames.{statistic}.f32.gz")
@limiter.limit("30/minute")
async def chart_frame_plane(chart_id: str, statistic: str, request: Request) -> Response:
    """One additional statistic's frame stack.

    A path per statistic, not a query parameter, so each URL has one fixed
    body: `immutable` caching stays true without `Vary`, and the mean's URL
    is untouched.

    Every failure here is a 404: an unknown statistic, one this chart never
    computed, and one whose entry has been evicted are all "there is no such
    blob", and the frontend's answer to each is the same — offer the statistics
    that are there. The axis is in Postgres either way, so the scrubber stays
    drawn and labeled.
    """
    # Constrained to the statistics the reduction actually produces, so the
    # segment can never become an arbitrary key lookup into the chart's block.
    if statistic not in frame_store.STORABLE_STATISTICS:
        raise HTTPException(status_code=404, detail="Unknown frame statistic.")

    payload = await _get_owned_chart(chart_id, request.state.current_user.id)
    frames = payload.get("frames")
    planes = frames.get("planes") if isinstance(frames, dict) else None
    plane = planes.get(statistic) if isinstance(planes, dict) else None
    # `mean` is never a key in there — its blob is the chart's own, at the URL
    # above — so it falls out as a miss with no special case for it.
    key = plane.get("_key") if isinstance(plane, dict) else None
    if not key:
        raise HTTPException(
            status_code=404, detail="This chart has no stored frames for that statistic."
        )

    blob = await asyncio.to_thread(
        frame_store.read_frames, key,
        pipeline_version=OPEN_PIPELINE_VERSION, statistic=statistic,
    )
    if blob is None:
        raise HTTPException(
            status_code=404,
            detail="The frame values for that statistic are no longer available.",
        )
    return _frame_blob_response(blob, request)


def _frame_blob_response(blob: frame_store.FrameBlob, request: Request) -> Response:
    """The stored bytes, still gzipped, under the ETag they were stored with.

    Shared by the mean's route and every plane's, so the two cannot drift into
    serving the same kind of thing under different cache rules.
    """
    etag = f'"{blob.etag}"'
    headers = {"ETag": etag, "Cache-Control": _FRAME_CACHE_CONTROL}
    if etag in _if_none_match(request):
        return Response(status_code=304, headers=headers)
    return Response(
        content=blob.gzipped,
        media_type="application/octet-stream",
        headers={**headers, "Content-Encoding": "gzip"},
    )


@app.get("/chart/{chart_id}/provenance")
@limiter.limit("30/minute")
async def chart_provenance_endpoint(chart_id: str, request: Request) -> dict[str, Any]:
    user_id = request.state.current_user.id
    payload = await _get_owned_chart(chart_id, user_id)
    link = ChartLink.of(payload)
    with user_id_context(user_id):
        if link is not None:
            # The harness's lineage walks derived handles, which the data service does not know; without the
            # data service the retrieved data's own lineage is left out and the answer says so.
            return await chart_provenance(_harness(request).stores, user_id, link, _data_service(request))
        tools = _earthdata_tools(request)
        return await get_lineage(_chart_source_handles(payload), tools)


@app.get("/chart/{chart_id}/citations")
@limiter.limit("30/minute")
async def chart_citations_endpoint(chart_id: str, request: Request) -> dict[str, Any]:
    user_id = request.state.current_user.id
    payload = await _get_owned_chart(chart_id, user_id)
    link = ChartLink.of(payload)
    with user_id_context(user_id):
        if link is not None:
            # Without the data service a harness chart has no citations to give, and the answer says so.
            earthdata = _data_service(request)
            citations = await chart_citations(_harness(request).stores, user_id, link, earthdata)
            return {"citations": citations} if earthdata is not None else {"citations": citations, "note": NO_DATA_SERVICE}
        tools = _earthdata_tools(request)
        return {"citations": await get_citations(_chart_source_handles(payload), tools)}


@app.get("/chart/{chart_id}/methods.md")
@limiter.limit("20/minute")
async def chart_methods_endpoint(chart_id: str, request: Request) -> Response:
    payload = await _get_owned_chart(chart_id, request.state.current_user.id)
    link = ChartLink.of(payload)
    if link is not None:
        # A harness chart's methods are those of the result that drew it.
        return await _result_methods_response(request, link.run_id, export_service.safe_export_name(payload, "md"))
    tools = _earthdata_tools(request)
    source_handles = _chart_source_handles(payload)
    with user_id_context(request.state.current_user.id):
        lineage = await get_lineage(source_handles, tools)
        citations = await get_citations(source_handles, tools)

    provenance = payload.get("provenance") or {}
    try:
        markdown = build_methods_markdown(
            artifact_title=payload.get("title") or "Untitled artifact",
            aoi_description=provenance.get("region_name") or "the study area",
            time_window=_methods_time_window(provenance),
            lineage=lineage,
            citations=citations,
            maturity=provenance.get("maturity"),
            maturity_note=provenance.get("maturity_note"),
            # The whole payload, not the provenance sub-dict — the
            # frames disclosure reads two blocks that live at the top level
            # (``frames``/``frames_unavailable`` and ``export.frames``), and
            # the precedence rule between them belongs in one place rather
            # than split across this endpoint.
            chart=payload,
        )
    except MCPToolError:
        raise
    except Exception as exc:
        # Any surprise inside the methods assembly (e.g. a KeyError on a
        # shifted provenance shape) is a contract failure, not a stack trace
        # to leak: classify it through the shared taxonomy handler with a
        # generic message — the raw exception text stays in the logs. Without
        # this the KeyError escaped as a bare ExceptionGroup 500 (QA
        # 2026-07-17 blocker).
        logger.exception("methods_markdown_assembly_failed", extra={"_chart_id": chart_id})
        raise MCPToolError(
            CATEGORY_CONTRACT,
            "The methods document could not be assembled for this chart.",
        ) from exc
    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="methods-{export_service.safe_export_name(payload, "md")}"'},
    )


@app.get("/chart/{chart_id}/export.nc")
@limiter.limit("3/minute")
async def export_chart_netcdf(chart_id: str, request: Request) -> StreamingResponse:
    payload = await _get_owned_chart(chart_id, request.state.current_user.id)
    source_handles = _chart_source_handles(payload)
    if not source_handles:
        raise HTTPException(status_code=422, detail="This chart does not include a source handle to export.")
    link = ChartLink.of(payload)
    if link is not None and is_derived_id(source_handles[0]):
        raise _not_exported(
            link, "This chart shows data the backend derived, which the data service cannot convert to NetCDF.",
        )
    # Same readiness gate (shared structured 503) as every other
    # MCP-backed endpoint, instead of a bespoke bare-detail 503.
    tools = _earthdata_tools(request)

    try:
        with user_id_context(request.state.current_user.id):
            export = await export_converted(source_handles[0], "netcdf", tools)
    except DataDownloadError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    # Materialize the first chunk before committing to a 200 — an
    # evicted/vanished converted file raises here instead of streaming a
    # truncated "successful" download.
    try:
        stream = await materialize_first_chunk(iter_file_chunks(export["storage_uri"]))
    except OSError as exc:
        logger.exception("export_netcdf_file_unreadable", extra={"_chart_id": chart_id})
        raise HTTPException(status_code=422, detail="The converted export is no longer available. Please retry the export.") from exc

    return StreamingResponse(
        stream,
        media_type="application/x-netcdf",
        headers={
            "Content-Disposition": f'attachment; filename="{export_service.safe_export_name(payload, "nc")}"',
            "Cache-Control": "no-store",
            # Left unbuffered: this route holds no admission permit (the work is
            # an MCP-side conversion, and iter_file_chunks is a plain disk read),
            # so there is nothing for nginx buffering to shorten -- only a large
            # download for it to spool.
            "X-Accel-Buffering": "no",
        },
    )


# A result's export. Each reads the run as the requesting user, so another
# user's run is a 404 exactly as a missing one is.

RunIdPath = Annotated[str, Path(min_length=1, max_length=64)]


def _harness(request: Request) -> HarnessChat:
    host: HarnessChat | None = getattr(request.app.state, "agent", None)
    if host is None:
        raise HTTPException(status_code=503, detail="The server is starting. Try again in a moment.")
    return host


def _data_service(request: Request) -> McpEarthdataSession | None:
    """The data service for lineage and citations, or None while it is not connected."""
    manager = getattr(request.app.state, "earthdata_mcp_manager", None)
    if manager is None or manager.state != STATE_READY:
        return None
    return McpEarthdataSession(manager.tools)


def _result_exporter(request: Request) -> ResultExporter:
    host = _harness(request)
    return ResultExporter(
        host.stores, chart_service=host.chart_service, artifacts=artifact_store, payload_root=host.payload_root,
        earthdata=_data_service(request),
    )


async def _result_methods_response(request: Request, run_id: str, filename: str) -> Response:
    user_id = request.state.current_user.id
    try:
        with user_id_context(user_id):
            markdown = await _result_exporter(request).methods(user_id, run_id)
    except ResultNotFound as exc:
        raise HTTPException(status_code=404, detail="Result not found") from exc
    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="methods-{filename}"', "Cache-Control": "no-store"},
    )


@app.get("/result/{run_id}/methods.md")
@limiter.limit("20/minute")
async def result_methods_endpoint(run_id: RunIdPath, request: Request) -> Response:
    return await _result_methods_response(request, run_id, f"{run_id}.md")


@app.get("/result/{run_id}/provenance.json")
@limiter.limit("20/minute")
async def result_provenance_endpoint(run_id: RunIdPath, request: Request) -> Response:
    user_id = request.state.current_user.id
    try:
        with user_id_context(user_id):
            provenance = await _result_exporter(request).provenance(user_id, run_id)
    except ResultNotFound as exc:
        raise HTTPException(status_code=404, detail="Result not found") from exc
    return Response(
        content=json.dumps(provenance, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="provenance-{run_id}.json"', "Cache-Control": "no-store"},
    )


@app.get("/result/{run_id}/export.zip")
@limiter.limit("6/minute")
async def result_archive_endpoint(run_id: RunIdPath, request: Request) -> Response:
    user_id = request.state.current_user.id
    try:
        with user_id_context(user_id):
            content = await _result_exporter(request).archive(user_id, run_id)
    except ResultNotFound as exc:
        raise HTTPException(status_code=404, detail="Result not found") from exc
    return Response(
        content=content,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="result-{run_id}.zip"', "Cache-Control": "no-store"},
    )


@app.get("/artifacts/{artifact_id}")
@limiter.limit("120/minute")
async def get_artifact(
    artifact_id: str,
    request: Request,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
) -> dict[str, Any]:
    try:
        return await artifact_store.get_page(artifact_id, request.state.current_user.id, offset, limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Artifact not found") from exc


@app.get("/artifacts/{artifact_id}/csv")
@limiter.limit("10/minute")
async def export_artifact_csv(artifact_id: str, request: Request) -> StreamingResponse:
    try:
        # reference() carries the ownership check itself, so this raises -- and
        # becomes a 404 -- before the StreamingResponse below is constructed.
        # iter_csv_chunks re-checks, but as an async generator it would not do
        # so until the first chunk, long after headers had gone out.
        artifact = await artifact_store.reference(artifact_id, request.state.current_user.id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Artifact not found") from exc

    filename = _safe_artifact_filename(artifact.title or artifact.id)
    return StreamingResponse(
        artifact_store.iter_csv_chunks(artifact_id, request.state.current_user.id),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}.csv"',
            "Cache-Control": "no-store",
            # Same as the NetCDF route above: a store read, not a grid
            # reduction, so it takes no permit and needs no buffering.
            "X-Accel-Buffering": "no",
        },
    )


DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _documents_host() -> tuple[HarnessChat, DocumentStore]:
    host = _runs_host()
    if host.document_store is None:
        raise HTTPException(status_code=503, detail="Documents are not available")
    return host, host.document_store


@app.get("/documents")
@limiter.limit("60/minute")
async def list_documents(request: Request) -> list[dict[str, Any]]:
    """The caller's documents, newest first."""
    _, store = _documents_host()
    return [
        {
            "id": document.id,
            "title": document.title,
            "created_at": document.created_at.isoformat(),
            "updated_at": document.updated_at.isoformat(),
        }
        for document in await store.list_documents(request.state.current_user.id)
    ]


# Figures the document view drew, shared by every user's requests and keyed by user.
_document_figures = FigureCache()


async def _document_parts(
    store: DocumentStore, user_id: str, document_id: str,
) -> tuple[Document, list[Section], dict[str, Revision]]:
    """The document, its sections and their current revisions; 404 for a missing document and another user's alike."""
    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        return (
            await store.get_document(user_id, document_id),
            await store.sections(user_id, document_id),
            await store.current_revisions(user_id, document_id),
        )
    except DocumentNotFound:
        raise HTTPException(status_code=404, detail="Document not found") from None


def _document_reader(host: HarnessChat) -> StoresReader:
    payloads = PayloadStore(host.payload_root) if host.payload_root is not None else None
    return StoresReader(host.stores, host.chart_service, artifact_store, payloads)


@app.get("/documents/{document_id}/view")
@limiter.limit("60/minute")
async def view_document(document_id: str, request: Request) -> dict[str, Any]:
    """The document as the app shows it, figures without their pictures."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    document, sections, revisions = await _document_parts(store, user_id, document_id)
    comments = await store.comments(user_id, document_id)
    suggestions = await store.suggestions(user_id, document_id)
    rewrites = await section_rewrite.jobs_for(host).rewrites(user_id, document_id)
    changes = await store.changes(user_id, document_id)
    with _review_errors():
        reviews = await consistency_review.jobs_for(host).reviews(user_id, document_id)
    with user_id_context(user_id):
        return await document_view(
            document, sections, revisions, user_id=user_id, reader=_document_reader(host),
            comments=comments, suggestions=suggestions, rewrites=rewrites, review=reviews[-1] if reviews else None,
            changes=changes,
        )


@app.get("/documents/{document_id}/methods")
@limiter.limit("30/minute")
async def view_document_methods(document_id: str, request: Request) -> dict[str, Any]:
    """The document's references and methods appendix, as its Word file has them."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    _, sections, revisions = await _document_parts(store, user_id, document_id)
    with user_id_context(user_id):
        return await methods_view(
            sections, revisions, user_id=user_id, reader=_document_reader(host),
            methods=StoresMethods(host.stores, _data_service(request)),
        )


@app.get("/documents/{document_id}/contents")
@limiter.limit("20/minute")
async def view_document_contents(document_id: str, request: Request) -> dict[str, Any]:
    """The contents and lists of the document's Word file, with the page each entry is on there."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    document, sections, revisions = await _document_parts(store, user_id, document_id)
    with user_id_context(user_id):
        return await contents_view(
            document, sections, revisions, user_id=user_id, reader=_document_reader(host),
            methods=StoresMethods(host.stores, _data_service(request)), pages=page_numbers, cache=_document_figures,
        )


@app.get("/documents/{document_id}/sections/{section_id}/figures/{index}")
@limiter.limit("240/minute")
async def view_document_figure(
    document_id: str, section_id: str, index: int, request: Request, version: int | None = None,
    suggestion: str | None = None,
) -> dict[str, Any]:
    """One figure of a section's current text, its panels drawn for the screen; 409 when ``version`` is not the
    section's current version, as after the section was rewritten since the page loaded. With ``suggestion``, a
    pending suggestion's id, the figure is the suggestion's; 404 once it is accepted or rejected. A proposed new
    section's figures are served while its add is pending."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    if not SECTION_ID_PATTERN.fullmatch(section_id):
        raise HTTPException(status_code=404, detail="Figure not found")
    _, sections, revisions = await _document_parts(store, user_id, document_id)
    pending = await _suggestion_in(store, user_id, document_id, suggestion) if suggestion is not None else None
    proposed: set[str] = set()
    if any(s.id == section_id and s.status == "excluded" for s in sections):
        proposed = {c.section_id for c in await store.changes(user_id, document_id) if c.kind == "add"}
    try:
        with user_id_context(user_id):
            found = await figure_view(
                sections, revisions, section_id, index, user_id=user_id, reader=_document_reader(host),
                cache=_document_figures, version=version, suggestion=pending, proposed=proposed,
            )
    except StaleFigure:
        raise HTTPException(status_code=409, detail="This section has changed since the page loaded; refresh to see it.") from None
    if found is None:
        raise HTTPException(status_code=404, detail="Figure not found")
    return found


async def _word_file(request: Request, document_id: str) -> tuple[bytes, str]:
    """The caller's document as a Word file, and the name to save it under, without an extension."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    document, sections, revisions = await _document_parts(store, user_id, document_id)
    with user_id_context(user_id):
        data = await render_docx(
            document, sections, revisions, user_id=user_id, reader=_document_reader(host),
            methods=StoresMethods(host.stores, _data_service(request)), pages=page_numbers,
        )
    return data, _safe_artifact_filename(document.title or document.id)


def _download(data: bytes, media_type: str, filename: str) -> Response:
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"},
    )


@app.get("/documents/{document_id}/docx")
@limiter.limit("10/minute")
async def export_document_docx(document_id: str, request: Request) -> Response:
    """The document as a Word file. A missing document and another user's alike are 404."""
    data, filename = await _word_file(request, document_id)
    return _download(data, DOCX_MEDIA_TYPE, f"{filename}.docx")


@app.get("/documents/{document_id}/pdf")
@limiter.limit("10/minute")
async def export_document_pdf(document_id: str, request: Request) -> Response:
    """The document's Word file as a PDF, its contents linked; 503 when the server cannot lay it out."""
    data, filename = await _word_file(request, document_id)
    try:
        pdf = await pdf_file(data)
    except LayoutFailed:
        raise HTTPException(
            status_code=503, detail="The PDF could not be made. Try again, or download the Word file.",
        ) from None
    return _download(pdf, "application/pdf", f"{filename}.pdf")


class CommentRequest(BaseModel):
    body: str = Field(min_length=1, max_length=MAX_COMMENT_CHARS)
    quote: str | None = Field(default=None, max_length=MAX_QUOTE_CHARS)
    category: CommentCategory | None = None


def _check_id(pattern: re.Pattern[str], value: str, what: str) -> None:
    if not pattern.fullmatch(value):
        raise HTTPException(status_code=404, detail=f"{what} not found")


async def _section_in(store: DocumentStore, user_id: str, document_id: str, section_id: str) -> Section:
    """The section, when it is in the user's document; 404 otherwise."""
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    _check_id(SECTION_ID_PATTERN, section_id, "Section")
    try:
        section = await store.get_section(user_id, section_id)
    except SectionNotFound:
        raise HTTPException(status_code=404, detail="Section not found") from None
    if section.document_id != document_id:
        raise HTTPException(status_code=404, detail="Section not found")
    return section


async def _suggestion_in(store: DocumentStore, user_id: str, document_id: str, revision_id: str) -> Revision:
    """The pending suggestion, when it is in the user's document; 404 otherwise."""
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    _check_id(REVISION_ID_PATTERN, revision_id, "Suggestion")
    try:
        found = {s.id: s for s in await store.suggestions(user_id, document_id)}
    except DocumentNotFound:
        raise HTTPException(status_code=404, detail="Document not found") from None
    if revision_id not in found:
        raise HTTPException(status_code=404, detail="Suggestion not found")
    return found[revision_id]


def _documents_service(host: HarnessChat) -> DocumentService:
    if host.documents is None:
        raise HTTPException(status_code=503, detail="Documents are not available")
    return host.documents


class SectionEditRequest(BaseModel):
    # The section version the edit was made from.
    base_version: int = Field(ge=0)
    body: dict[str, Any]


@app.get("/documents/{document_id}/sections/{section_id}/edit")
@limiter.limit("60/minute")
async def section_for_editing(document_id: str, section_id: str, request: Request) -> dict[str, Any]:
    """The section's stored text and version for the editor, with what each finding, reference, figure, table
    and gap shows."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    section = await _section_in(store, user_id, document_id, section_id)
    _, sections, revisions = await _document_parts(store, user_id, document_id)
    with user_id_context(user_id):
        return await edit_view(sections, revisions, section, user_id=user_id, reader=_document_reader(host))


@app.put("/documents/{document_id}/sections/{section_id}/body")
@limiter.limit("30/minute")
async def save_section_edit(
    document_id: str, section_id: str, payload: SectionEditRequest, request: Request,
) -> dict[str, Any]:
    """A person's text for the section, saved straight in. 409 when the section has changed since the edit
    began; 422 with every reason when the text does not pass the checks."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    await _section_in(store, user_id, document_id, section_id)
    try:
        body = SectionBody.model_validate(payload.body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"The text is not a section body: {str(exc)[:500]}") from None
    try:
        with user_id_context(user_id):
            proposal = await _documents_service(host).edit(user_id, section_id, body, base_version=payload.base_version)
    except SectionChanged:
        raise HTTPException(
            status_code=409, detail="The section changed while you were editing; copy your text, then reload and edit again.",
        ) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"The text could not be saved: {str(exc)[:500]}") from None
    if proposal.revision is None:
        reasons = " ".join(failure.message for failure in proposal.failures)
        raise HTTPException(status_code=422, detail=f"The text could not be saved. {reasons}")
    return {"id": proposal.revision.id, "version": proposal.revision.version, "flagged": proposal.flagged}


@app.post("/documents/{document_id}/sections/{section_id}/comments", status_code=201)
@limiter.limit("60/minute")
async def add_section_comment(
    document_id: str, section_id: str, payload: CommentRequest, request: Request,
) -> dict[str, Any]:
    """A comment on a section, about the text quoted when there is a quote."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    await _section_in(store, user_id, document_id, section_id)
    try:
        comment = await _documents_service(host).add_comment(
            user_id, section_id, body=payload.body, quote=payload.quote, category=payload.category,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"id": comment.id, "status": comment.status}


@app.post("/documents/{document_id}/comments/{comment_id}/resolve")
@limiter.limit("60/minute")
async def resolve_section_comment(document_id: str, comment_id: str, request: Request) -> dict[str, Any]:
    host, store = _documents_host()
    user_id = request.state.current_user.id
    _check_id(COMMENT_ID_PATTERN, comment_id, "Comment")
    try:
        comment = await store.get_comment(user_id, comment_id)
        await _section_in(store, user_id, document_id, comment.section_id)
        resolved = await _documents_service(host).resolve_comment(user_id, comment_id)
    except CommentNotFound:
        raise HTTPException(status_code=404, detail="Comment not found") from None
    return {"id": resolved.id, "status": resolved.status}


@app.post("/documents/{document_id}/comments/{comment_id}/rewrite", status_code=202)
@limiter.limit("10/minute")
async def rewrite_section_from_comment(document_id: str, comment_id: str, request: Request) -> dict[str, Any]:
    """Start rewriting the comment's section in the background: the data the comment needs is fetched, then the
    writer's text is kept as a suggestion beside the current one. The document view shows how it goes. 409 with
    the reason when it was not started."""
    host, _ = _documents_host()
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    _check_id(COMMENT_ID_PATTERN, comment_id, "Comment")
    with _rewrite_errors():
        job = await section_rewrite.jobs_for(host).start(request.state.current_user.id, document_id, comment_id)
    return rewrite_view(job)


REWRITE_BUSY = "This section already has a rewrite under way; wait for it, or stop it first."


class RewriteAnswerRequest(BaseModel):
    run_id: str = Field(max_length=200)
    step: str = Field(max_length=200)
    value: Any = None


@app.post("/documents/{document_id}/rewrites/{rewrite_id}/answer", status_code=202)
@limiter.limit("30/minute")
async def answer_section_rewrite(
    document_id: str, rewrite_id: str, payload: RewriteAnswerRequest, request: Request,
) -> dict[str, Any]:
    """Answer the question a rewrite stopped on, and continue it in the background."""
    host, _ = _documents_host()
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    _check_id(REWRITE_ID_PATTERN, rewrite_id, "Rewrite")
    answer = AppAnswer(run_id=payload.run_id, step=payload.step, value=payload.value)
    with _rewrite_errors():
        job = await section_rewrite.jobs_for(host).answer(request.state.current_user.id, document_id, rewrite_id, answer)
    return rewrite_view(job)


@app.post("/documents/{document_id}/rewrites/{rewrite_id}/cancel")
@limiter.limit("30/minute")
async def cancel_section_rewrite(document_id: str, rewrite_id: str, request: Request) -> dict[str, Any]:
    """Stop a rewrite under way; runs it started stay in the chat."""
    host, _ = _documents_host()
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    _check_id(REWRITE_ID_PATTERN, rewrite_id, "Rewrite")
    with _rewrite_errors():
        job = await section_rewrite.jobs_for(host).cancel(request.state.current_user.id, document_id, rewrite_id)
    return rewrite_view(job)


@contextlib.contextmanager
def _rewrite_errors() -> Iterator[None]:
    try:
        yield
    except section_rewrite.RewriteUnavailable:
        raise HTTPException(status_code=503, detail="Documents are not available") from None
    except section_rewrite.CommentGone:
        raise HTTPException(status_code=404, detail="Not found") from None
    except RewriteBusy:
        raise HTTPException(status_code=409, detail=REWRITE_BUSY) from None
    except section_rewrite.RewriteRefusedNow as refused:
        raise HTTPException(status_code=409, detail=refused.reason) from None


REVIEW_BUSY = "This document already has a review under way; wait for it, or stop it first."


@app.post("/documents/{document_id}/review", status_code=202)
@limiter.limit("10/minute")
async def review_document(document_id: str, request: Request) -> dict[str, Any]:
    """Start a consistency review of the document in the background: statements in two sections that cannot
    both be true become reviewer comments, with fixes drafted as suggestions where it can. The document view
    shows how it goes. 409 when one is under way."""
    host, _ = _documents_host()
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    with _review_errors():
        job = await consistency_review.jobs_for(host).start(request.state.current_user.id, document_id)
    return review_view(job)


@app.post("/documents/{document_id}/reviews/{review_id}/cancel")
@limiter.limit("30/minute")
async def cancel_document_review(document_id: str, review_id: str, request: Request) -> dict[str, Any]:
    """Stop a review under way; comments and rewrites it started stay. 409 once it has ended."""
    host, _ = _documents_host()
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    _check_id(REVIEW_ID_PATTERN, review_id, "Review")
    with _review_errors():
        job = await consistency_review.jobs_for(host).cancel(request.state.current_user.id, document_id, review_id)
    return review_view(job)


@contextlib.contextmanager
def _review_errors() -> Iterator[None]:
    try:
        yield
    except consistency_review.ReviewUnavailable:
        raise HTTPException(status_code=503, detail="Documents are not available") from None
    except consistency_review.ReviewGone:
        raise HTTPException(status_code=404, detail="Not found") from None
    except ReviewBusy:
        raise HTTPException(status_code=409, detail=REVIEW_BUSY) from None
    except consistency_review.ReviewRefusedNow as refused:
        raise HTTPException(status_code=409, detail=refused.reason) from None


@app.post("/documents/{document_id}/suggestions/{revision_id}/accept")
@limiter.limit("60/minute")
async def accept_section_suggestion(document_id: str, revision_id: str, request: Request) -> dict[str, Any]:
    """Make the suggestion the section's text. 409 when the section has changed since it was written."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    await _suggestion_in(store, user_id, document_id, revision_id)
    try:
        accepted = await _documents_service(host).accept_suggestion(user_id, revision_id)
    except SuggestionStale:
        raise HTTPException(
            status_code=409, detail="The section has changed since this suggestion was written; reject it instead.",
        ) from None
    except (NotASuggestion, RevisionNotFound):
        raise HTTPException(status_code=404, detail="Suggestion not found") from None
    return {"id": accepted.id, "state": accepted.state, "version": accepted.version}


@app.post("/documents/{document_id}/suggestions/{revision_id}/reject")
@limiter.limit("60/minute")
async def reject_section_suggestion(document_id: str, revision_id: str, request: Request) -> dict[str, Any]:
    host, store = _documents_host()
    user_id = request.state.current_user.id
    await _suggestion_in(store, user_id, document_id, revision_id)
    try:
        rejected = await _documents_service(host).reject_suggestion(user_id, revision_id)
    except (NotASuggestion, RevisionNotFound):
        raise HTTPException(status_code=404, detail="Suggestion not found") from None
    return {"id": rejected.id, "state": rejected.state}


async def _change_in(store: DocumentStore, user_id: str, document_id: str, change_id: str) -> None:
    """404 unless the change is on the user's document ``document_id``, pending or not."""
    _check_id(DOCUMENT_ID_PATTERN, document_id, "Document")
    _check_id(CHANGE_ID_PATTERN, change_id, "Change")
    try:
        change = await store.get_change(user_id, change_id)
    except ChangeNotFound:
        raise HTTPException(status_code=404, detail="Change not found") from None
    if change.document_id != document_id:
        raise HTTPException(status_code=404, detail="Change not found")


async def _decided_change(store: DocumentStore, user_id: str, change: DocumentChange) -> dict[str, Any]:
    """The change as the view names it, with its new state, its sections read after the decision."""
    sections = await store.sections(user_id, change.document_id)
    decided_at = change.decided_at.isoformat() if change.decided_at is not None else None
    return {**change_view(change, sections), "state": change.state, "decided_at": decided_at}


@contextlib.contextmanager
def _change_errors() -> Iterator[None]:
    try:
        yield
    except ChangeNotFound:
        raise HTTPException(status_code=404, detail="Change not found") from None
    except ChangeClosed:
        raise HTTPException(status_code=409, detail=CHANGE_CLOSED) from None
    except ChangeOutOfDate as out_of_date:
        raise HTTPException(status_code=409, detail=out_of_date.reason) from None


CHANGE_CLOSED = "This change has already been accepted, rejected or replaced; refresh to see the document as it is."


@app.post("/documents/{document_id}/changes/{change_id}/accept")
@limiter.limit("60/minute")
async def accept_document_change(document_id: str, change_id: str, request: Request) -> dict[str, Any]:
    """Make a proposed structural change: remove, move, rename or show a new section. 409 with the reason when it
    is no longer pending or can no longer be made."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    await _change_in(store, user_id, document_id, change_id)
    with _change_errors():
        accepted = await _documents_service(host).accept_change(user_id, change_id)
    return await _decided_change(store, user_id, accepted)


@app.post("/documents/{document_id}/changes/{change_id}/reject")
@limiter.limit("60/minute")
async def reject_document_change(document_id: str, change_id: str, request: Request) -> dict[str, Any]:
    """Turn down a proposed structural change; a proposed new section stays hidden. 409 when it is no longer
    pending."""
    host, store = _documents_host()
    user_id = request.state.current_user.id
    await _change_in(store, user_id, document_id, change_id)
    with _change_errors():
        rejected = await _documents_service(host).reject_change(user_id, change_id)
    return await _decided_change(store, user_id, rejected)


@app.get("/jobs")
@limiter.limit("60/minute")
async def get_jobs(request: Request) -> dict[str, Any]:
    tools = _earthdata_tools(request)
    with user_id_context(request.state.current_user.id):
        jobs = await list_jobs(tools)
    return {"jobs": jobs}


@app.post("/jobs/{job_handle}/cancel")
@limiter.limit("20/minute")
async def cancel_job_endpoint(job_handle: JobHandle, request: Request) -> dict[str, Any]:
    tools = _earthdata_tools(request)
    with user_id_context(request.state.current_user.id):
        return await cancel_job(job_handle, tools)


def _runs_host() -> HarnessChat:
    host = getattr(app.state, "agent", None) or agent
    if host is None:
        raise HTTPException(status_code=503, detail="Agent is not ready")
    return cast(HarnessChat, host)


@app.get("/runs")
@limiter.limit("60/minute")
async def get_runs(request: Request, thread_id: ThreadIdQuery) -> dict[str, Any]:
    """The caller's runs in the conversation that wait on an answer or on their retrieval jobs."""
    host = _runs_host()
    try:
        return {"runs": await paused_runs.list_paused_runs(host, thread_id, request.state.current_user.id)}
    except paused_runs.RunsUnavailable:
        raise HTTPException(status_code=503, detail="Runs are not available") from None


@app.post("/runs/{run_id}/cancel")
@limiter.limit("20/minute")
async def cancel_run_endpoint(run_id: RunId, request: Request) -> dict[str, Any]:
    """Cancel a paused run. Its provider jobs keep running."""
    host = _runs_host()
    try:
        return await paused_runs.cancel_paused_run(host, request.state.current_user.id, run_id)
    except paused_runs.RunNotPaused:
        raise HTTPException(status_code=404, detail="Run not found") from None
    except paused_runs.RunsUnavailable:
        raise HTTPException(status_code=503, detail="Runs are not available") from None


@app.post("/discovery/search")
@limiter.limit("20/minute")
async def discovery_search_endpoint(req: DiscoverySearchRequest, request: Request) -> dict[str, Any]:
    tools = _earthdata_tools(request)
    with user_id_context(request.state.current_user.id):
        return await search_datasets(req.query, req.filters, tools)


@app.get("/discovery/dataset/{dataset_handle}")
@limiter.limit("40/minute")
async def discovery_describe_endpoint(dataset_handle: DatasetHandle, request: Request) -> dict[str, Any]:
    tools = _earthdata_tools(request)
    with user_id_context(request.state.current_user.id):
        return await describe_dataset(dataset_handle, tools)


@app.post("/discovery/dataset/{dataset_handle}/preview")
@limiter.limit("20/minute")
async def discovery_preview_endpoint(dataset_handle: DatasetHandle, req: DiscoveryPreviewRequest, request: Request) -> dict[str, Any]:
    tools = _earthdata_tools(request)
    with user_id_context(request.state.current_user.id):
        return await preview_dataset(dataset_handle, req.location, req.time_range, req.layer, tools)


@app.post("/discovery/dataset/{dataset_handle}/coverage")
@limiter.limit("20/minute")
async def discovery_coverage_endpoint(dataset_handle: DatasetHandle, req: DiscoveryCoverageRequest, request: Request) -> dict[str, Any]:
    tools = _earthdata_tools(request)
    with user_id_context(request.state.current_user.id):
        return await check_coverage(dataset_handle, req.location, req.time_range, tools)


@app.post("/discovery/dataset/{dataset_handle}/granules")
@limiter.limit("20/minute")
async def discovery_granules_endpoint(dataset_handle: DatasetHandle, req: DiscoveryGranulesRequest, request: Request) -> dict[str, Any]:
    tools = _earthdata_tools(request)
    with user_id_context(request.state.current_user.id):
        return await inspect_granules(dataset_handle, req.location, req.time_range, req.limit, tools)


def _safe_artifact_filename(value: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in value.lower())
    safe = "-".join(part for part in safe.split("-") if part)
    return safe[:80] or "artifact"


async def _get_owned_chart(chart_id: str, user_id: str) -> dict[str, Any]:
    payload = await chart_service.get_chart(chart_id)
    if not payload or payload.get("user_id") != user_id:
        raise HTTPException(status_code=404, detail="Chart not found")
    return payload


def _chart_source_handles(payload: dict[str, Any]) -> list[str]:
    handles: list[str] = (payload.get("metadata") or {}).get("source_handles") or (payload.get("provenance") or {}).get("source_handles", [])
    return handles


def _methods_time_window(provenance: dict[str, Any]) -> str:
    start, end = provenance.get("start_date"), provenance.get("end_date")
    if start and end:
        return f"{start}/{end}"
    return "the analyzed period"


@app.post("/chat")
@limiter.limit("10/minute")
async def chat(req: ChatRequest, request: Request) -> Response:
    user = request.state.current_user
    active_agent = getattr(app.state, "agent", None) or agent
    if active_agent is None:
        raise HTTPException(status_code=503, detail="Agent is not ready")
    thread_id = await _resolve_thread(req, user.id)
    request_id = str(uuid.uuid4())
    await _save_session_metadata(thread_id, req.message, user.id, request_id)
    frames = _stamp_activity_on_first_frame(
        active_agent.stream_chat_events(
            req.message, thread_id, user.id, request_id, **_paused_run_request(req),
        ),
        thread_id,
        request_id,
    )
    if get_settings().chat_detached_turns_enabled:
        # The POST only accepts the message. Everything this turn
        # narrates goes to the event log and leaves over the GET, so the
        # reattach path is exercised by every turn and cannot rot.
        registry = app.state.turn_registry
        claim = await registry.begin(
            thread_id,
            frames,
            idempotency_key=request.headers.get("Idempotency-Key"),
            cancel_jobs=_job_canceller(user.id),
        )
        # A refused send still names the turn, so the caller joins the one
        # in flight rather than being told only that it cannot send.
        accepted = 409 if claim.outcome == turn_registry.ALREADY_RUNNING else 202
        return JSONResponse(
            status_code=accepted,
            content={"turn_id": claim.turn_id, "thread_id": thread_id},
        )
    return StreamingResponse(
        frames,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _paused_run_request(req: ChatRequest) -> dict[str, Any]:
    """The answer or resume the chat request carries, for the host; nothing for a plain message."""
    if req.answer is not None:
        return {"answer": req.answer}
    if req.resume is not None:
        return {"resume": req.resume}
    return {}


def _job_canceller(user_id: str) -> turn_registry.CancelJobs:
    """What a stopped turn uses to drop the retrievals it orphaned.

    The MCP is resolved inside the closure rather than captured: the turn
    outlives the request that started it, so whether the provider was reachable
    at POST time says nothing about whether it is reachable when Stop is
    pressed minutes later.
    """

    async def cancel(handles: list[str]) -> None:
        manager = getattr(app.state, "earthdata_mcp_manager", None)
        if manager is None or manager.state != STATE_READY:
            logger.warning(
                "turn_stop_jobs_unreachable",
                extra={
                    "_event": "turn_stop_jobs_unreachable",
                    "_job_handles": handles,
                },
            )
            return
        with user_id_context(user_id):
            for handle in handles:
                # One at a time and each guarded: a provider that refuses one
                # handle must not keep the rest running.
                try:
                    await cancel_job(handle, manager.tools)
                except Exception:
                    logger.warning(
                        "turn_stop_job_cancel_failed",
                        exc_info=True,
                        extra={
                            "_event": "turn_stop_job_cancel_failed",
                            "_job_handle": handle,
                        },
                    )

    return cancel


@app.post("/chat/{thread_id}/stop")
@limiter.limit("30/minute")
async def chat_stop(thread_id: ThreadId, request: Request) -> dict[str, Any]:
    """Stop the turn running on this thread, from any tab or any replica.

    Named by thread rather than by turn: after a reattach the tab pressing
    Stop may have joined the turn rather than started it, and knows only
    which conversation it is looking at.
    """
    user = request.state.current_user
    if not await session_belongs_to_user(thread_id, user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    registry = app.state.turn_registry
    turn_id = await registry.turn_for(thread_id)
    if turn_id is None:
        # Nothing to stop. A 200 here would tell the caller its Stop landed.
        raise HTTPException(status_code=404, detail="No turn is running on this thread")
    await registry.stop(turn_id)
    return {"turn_id": turn_id, "thread_id": thread_id}


@app.get("/chat/{thread_id}/stream")
@limiter.limit("60/minute")
async def chat_stream(
    thread_id: ThreadId,
    request: Request,
    cursor: Annotated[str | None, Query(alias="from")] = None,
    known_turn: Annotated[str | None, Query(alias="turn")] = None,
) -> StreamingResponse:
    """The only place a chat turn's SSE comes from.

    A reader hands back the cursor it last saw and gets only what it missed,
    so switching sessions, sleeping a laptop or landing on a different replica
    costs it nothing.
    """
    user = request.state.current_user
    if not await session_belongs_to_user(thread_id, user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    registry = app.state.turn_registry
    # Naming a turn says "I am coming back to one I already know about" --
    # the tab that sent the message, or a remount resuming from its stored
    # cursor -- and such a reader wants the tail even of a turn that has
    # just ended, because the answer is not in history until the write-back
    # lands. Naming none is only asking whether anything is running, and
    # must not be handed a finished turn to replay over the history it just
    # loaded. The id is that statement of intent and nothing more: whatever
    # this thread's turn actually is, is what gets streamed.
    turn_id = await registry.turn_for(thread_id, include_ended=known_turn is not None)
    if turn_id is None:
        # No turn to attach to. History is the source of truth for anything
        # that finished long enough ago to have been dropped.
        raise HTTPException(status_code=404, detail="No turn is running on this thread")
    return StreamingResponse(
        registry.follow(turn_id, cursor),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/chat/{thread_id}/status")
@limiter.limit("60/minute")
async def chat_status(thread_id: ThreadId, request: Request) -> dict[str, Any]:
    """Whether this thread has a turn in flight, without opening its stream.

    For the sidebar: a thread the user sent a message to and then navigated
    away from keeps running under it — this is what lets a badge say so
    for every thread that is not the one on screen, without paying for a
    stream connection per row.
    """
    user = request.state.current_user
    if not await session_belongs_to_user(thread_id, user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    registry = app.state.turn_registry
    turn_id, terminal = await registry.status(thread_id)
    if turn_id is None:
        raise HTTPException(status_code=404, detail="No turn is running on this thread")
    return {"turn_id": turn_id, "thread_id": thread_id, "terminal": terminal}


async def _resolve_thread(req: ChatRequest, user_id: str) -> str:
    thread_id = req.thread_id or str(uuid.uuid4())
    if req.thread_id:
        metadata = await get_session_metadata(thread_id)
        if metadata is not None and metadata["user_id"] != user_id:
            raise HTTPException(status_code=404, detail="Session not found")
    return thread_id


async def _save_session_metadata(thread_id: str, message: str, user_id: str, request_id: str) -> None:
    try:
        await save_session_metadata_once(thread_id, message, user_id)
    except Exception:
        logger.exception("session_metadata_save_failed", extra={"_request_id": request_id, "_thread_id": thread_id})


async def _stamp_activity_on_first_frame(
    frames: AsyncIterator[str], thread_id: str, request_id: str
) -> AsyncIterator[str]:
    """Put the thread in "Recent analyses", at the top, when its turn starts
    narrating.

    Both facts are stamped from this one event: whether the thread is listed
    at all, and where it sits. The first is stamped once per thread, the
    second on every turn -- the repository does that part; this only says
    when the event happened, which is the first frame of each turn and not
    the message that asked for it. A thread reordered when the message is
    posted jumps the list on the strength of a turn that may produce
    nothing.

    The metadata row above is written before anything runs because it is the
    only record of who owns the thread, and both ``/chat/{thread}/stream`` and
    ``/chat/{thread}/stop`` refuse without one. It therefore cannot double as
    "this conversation has something in it": a turn that is stopped or dies
    before saying anything leaves a titled row over an empty conversation.

    Wrapped here, not inside the chat host, because every turn's frames pass
    through this point.

    Stamped before the frame is yielded: a reader that has seen the frame may
    ask for the session list in the next breath.
    """
    listed = False
    async for frame in frames:
        if not listed:
            listed = True
            try:
                await mark_session_activity(thread_id)
            except Exception:
                # The turn is answering; the sidebar is not worth failing it
                # for. Same policy as the metadata save above.
                logger.exception(
                    "session_first_frame_mark_failed",
                    extra={"_request_id": request_id, "_thread_id": thread_id},
                )
        yield frame


# Session endpoint catch-alls answer with a fixed generic detail — the
# real exception goes to the logs with request context, never to the client.
_INTERNAL_ERROR_DETAIL = "Internal server error"

# A client-chosen page size above this is refused, or ?limit= is the
# unbounded listing again.
MAX_SESSION_PAGE_SIZE = 100


@app.get("/sessions")
@limiter.limit("60/minute")
async def get_sessions(
    request: Request,
    limit: int = Query(default=SESSION_PAGE_SIZE, ge=1, le=MAX_SESSION_PAGE_SIZE),
    cursor: str | None = None,
) -> dict[str, Any]:
    try:
        return await session_repository.list_sessions(
            request.state.current_user.id, limit=limit, cursor=cursor
        )
    except HTTPException:
        raise
    except InvalidSessionCursor as exc:
        raise HTTPException(status_code=400, detail="Invalid session cursor") from exc
    except Exception as exc:
        logger.exception("sessions_list_failed", extra={"_user_id": request.state.current_user.id})
        raise HTTPException(status_code=500, detail=_INTERNAL_ERROR_DETAIL) from exc

@app.get("/session/{thread_id}/history")
@limiter.limit("60/minute")
async def get_history(thread_id: ThreadId, request: Request) -> dict[str, Any]:
    try:
        user_id = request.state.current_user.id
        if not await session_belongs_to_user(thread_id, user_id):
            raise HTTPException(status_code=404, detail="Session not found")
        return {"messages": await transcript_history(thread_id, user_id, chart_service)}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("session_history_failed", extra={"_thread_id": thread_id})
        raise HTTPException(status_code=500, detail=_INTERNAL_ERROR_DETAIL) from exc


@app.delete("/session/{thread_id}")
@limiter.limit("20/minute")
async def remove_session(thread_id: ThreadId, request: Request) -> dict[str, Any]:
    try:
        deleted = await session_repository.delete_session(thread_id, request.state.current_user.id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"deleted": thread_id}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("session_delete_failed", extra={"_thread_id": thread_id})
        raise HTTPException(status_code=500, detail=_INTERNAL_ERROR_DETAIL) from exc
