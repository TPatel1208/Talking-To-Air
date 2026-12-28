"""What each model call was for, and a durable record of every call's tokens.

A call is charged to a *feature*, the thing a person started (a chat turn, a
document, a document job, a section rewrite, a consistency review), and a
*step*, the part of that work the model was doing (the supervisor, an
exploration, a section writer). The feature is set once where the work starts
and the step where the model is asked; both are context variables, so tasks a
turn starts inherit them and LangChain's callbacks, which run in a copy of the
caller's context, read them.

The ``llm_usage`` table holds one row per call: no user, conversation or text,
so rows outlive deleted conversations and Grafana may read every column.
Rows are buffered in memory and written in batches off the request path; a
write that fails is retried on the next flush, and only rows past the buffer's
bound are lost.
"""
from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager
from contextvars import ContextVar
from dataclasses import astuple, dataclass
from typing import Any

from tta_backend.infrastructure.metrics import LLM_USAGE_ROWS_DROPPED_TOTAL

logger = logging.getLogger(__name__)

FEATURES = frozenset({"chat", "document", "document_job", "rewrite", "review"})
STEPS = frozenset({"supervisor", "summary", "explore", "workflow", "outline", "revision_plan", "writer", "reviewer"})
# What a call made outside any charged scope is recorded under; a series of
# these means an entry point or call site that sets neither.
UNKNOWN = "unknown"

_feature: ContextVar[str | None] = ContextVar("llm_feature", default=None)
_step: ContextVar[str | None] = ContextVar("llm_step", default=None)


@contextlib.contextmanager
def charged_to(feature: str) -> Iterator[None]:
    """Charge the model calls made inside to ``feature``, replacing any outer feature."""
    if feature not in FEATURES:
        raise ValueError(f"unknown feature: {feature!r}")
    token = _feature.set(feature)
    try:
        yield
    finally:
        _feature.reset(token)


@contextlib.contextmanager
def llm_step(step: str) -> Iterator[None]:
    """Charge the model calls made inside to ``step``."""
    if step not in STEPS:
        raise ValueError(f"unknown step: {step!r}")
    token = _step.set(step)
    try:
        yield
    finally:
        _step.reset(token)


def current_charge() -> tuple[str, str]:
    """The (feature, step) a model call made here is charged to."""
    return _feature.get() or UNKNOWN, _step.get() or UNKNOWN


@dataclass(frozen=True)
class UsageRow:
    """One model call. A count the provider did not report is None, never 0."""

    at: datetime.datetime
    feature: str
    step: str
    model: str
    outcome: str
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_creation_tokens: int | None


# cache_read and cache_creation are parts of input_tokens, not additions to it.
_TABLE = (
    """
    CREATE TABLE IF NOT EXISTS llm_usage (
        id BIGSERIAL PRIMARY KEY,
        at TIMESTAMPTZ NOT NULL,
        feature TEXT NOT NULL,
        step TEXT NOT NULL,
        model TEXT NOT NULL,
        outcome TEXT NOT NULL,
        input_tokens INTEGER,
        output_tokens INTEGER,
        cache_read_tokens INTEGER,
        cache_creation_tokens INTEGER
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_llm_usage_at ON llm_usage (at)",
)

_INSERT = (
    "INSERT INTO llm_usage (at, feature, step, model, outcome, input_tokens, output_tokens,"
    " cache_read_tokens, cache_creation_tokens) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
)

# Yields a psycopg async connection that commits on clean exit.
Connect = Callable[[], AbstractAsyncContextManager[Any]]


async def ensure_usage_table(connect: Connect) -> None:
    """Create the ``llm_usage`` table; safe on every startup."""
    async with connect() as conn:
        for statement in _TABLE:
            await conn.execute(statement)


async def write_rows(connect: Connect, rows: Sequence[UsageRow]) -> None:
    async with connect() as conn:
        async with conn.cursor() as cursor:
            await cursor.executemany(_INSERT, [astuple(row) for row in rows])


class UsageLedger:
    """Buffers usage rows from any thread and writes them to Postgres in batches.

    ``record`` does nothing until ``start``, so tests and benchmarks that never
    start it keep no rows.
    """

    def __init__(self, *, max_pending: int = 10_000, interval_seconds: float = 10.0) -> None:
        self._max_pending = max_pending
        self._interval = interval_seconds
        self._pending: deque[UsageRow] = deque()
        self._lock = threading.Lock()
        self._connect: Connect | None = None
        self._task: asyncio.Task[None] | None = None
        # One flush at a time, so a shutdown flush never races the loop's.
        self._flushing: asyncio.Lock | None = None

    def record(self, row: UsageRow) -> None:
        if self._connect is None:
            return
        with self._lock:
            self._pending.append(row)
            dropped = self._trim()
        _count_dropped(dropped)

    def _trim(self) -> int:
        dropped = 0
        while len(self._pending) > self._max_pending:
            self._pending.popleft()
            dropped += 1
        return dropped

    async def flush(self) -> None:
        connect, flushing = self._connect, self._flushing
        if connect is None or flushing is None:
            return
        async with flushing:
            with self._lock:
                rows = list(self._pending)
                self._pending.clear()
            if not rows:
                return
            try:
                await write_rows(connect, rows)
            except Exception as exc:
                logger.warning("could not write %d llm usage rows: %s", len(rows), type(exc).__name__)
                with self._lock:
                    # Back in front of anything recorded meanwhile, in call order.
                    self._pending.extendleft(reversed(rows))
                    dropped = self._trim()
                _count_dropped(dropped)

    def start(self, connect: Connect) -> None:
        if self._task is not None:
            return
        self._connect = connect
        self._flushing = asyncio.Lock()
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self.flush()

    async def stop(self) -> None:
        """Stop the loop and write what is left; record does nothing afterwards."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self.flush()
        self._connect = self._flushing = None


def _count_dropped(rows: int) -> None:
    if rows:
        LLM_USAGE_ROWS_DROPPED_TOTAL.inc(rows)


LEDGER = UsageLedger()
