"""The loop that carries out document job steps, as tasks of this process.

It claims ready steps while a slot of their kind is free, looking when woken
and every ``poll_seconds``. Each claimed step is a task that runs the step's
handler while its claim is renewed, then saves how the handler left it.

How a step's task ends:

- the handler says how to leave the step: that is saved;
- the claim is lost, to a person or another worker, or cannot be renewed
  before it lapses: the handler is cancelled and nothing is written;
- the handler raises: nothing is written and the claim is left to lapse, so
  the store counts it as a worker's death and the step cannot fail forever;
- the handler runs past ``handler_seconds``: it is cancelled, and the claim
  left to lapse in the same way;
- the worker closes: the handler is cancelled and the step handed back as
  ``pending``, which counts for nothing.

A handler that ignores being cancelled is waited for only so long, then left
behind: its slot is free again, and without the claim it can write nothing to
the step. A store call that does not answer in ``store_seconds`` is left behind
too, since cancelling one on a dead connection can hang as the call did. It may
still have been saved: a claim that arrives late is handed back or lapses, and
a save made twice finds the claim gone.
"""
from __future__ import annotations

import asyncio
import datetime
import logging
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from tta_backend.document_jobs.model import Claim, ClaimLost, DocumentJobStore, StepKind, StepOutcome
from tta_backend.infrastructure import metrics

logger = logging.getLogger(__name__)

# Carries a claimed step as far as it goes and says how to leave it. May raise ClaimLost.
Handler = Callable[[Claim], Awaitable[StepOutcome]]

WorkerState = Literal["running", "off", "stopped"]
_Why = Literal["lost", "late", "closing"]
_T = TypeVar("_T")

DEFAULT_SLOTS: Mapping[StepKind, int] = {"evidence": 2, "section": 3}
MAX_BACKOFF_SECONDS = 60.0
_LEAVE_TRIES = 3


@dataclass(eq=False)
class _Held:
    """A step this worker holds. ``stopped`` is set, with ``why``, to end it before its handler does:
    its claim is gone, its handler ran too long, or the worker is closing."""

    claim: Claim
    until: datetime.datetime
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    why: _Why | None = None

    def stop(self, why: _Why) -> None:
        # A lost claim stays lost while the worker closes, and a late step is not handed back uncounted.
        if self.why is None or why == "lost":
            self.why = why
        self.stopped.set()


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


class Worker:
    """Carries out the steps of ``store`` whose kind has a handler; other kinds are never claimed."""

    def __init__(
        self, store: DocumentJobStore, handlers: Mapping[StepKind, Handler], *,
        slots: Mapping[StepKind, int] | None = None, max_jobs_per_user: int = 2,
        now: Callable[[], datetime.datetime] = _utcnow, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        poll_seconds: float = 5.0, claim_for: datetime.timedelta = datetime.timedelta(minutes=2),
        renew_seconds: float = 30.0, handler_seconds: float = 1800.0, store_seconds: float = 30.0,
        end_seconds: float = 10.0, stop_seconds: float = 1.0, close_seconds: float = 2.0,
    ) -> None:
        self._store = store
        self._handlers = dict(handlers)
        self._slots = {kind: (slots or DEFAULT_SLOTS).get(kind, 1) for kind in self._handlers}
        self._max_jobs_per_user = max_jobs_per_user
        self._now = now
        self._sleep = sleep
        self._poll_seconds = poll_seconds
        self._claim_for = claim_for
        self._renew_seconds = renew_seconds
        # How long a handler may work under one claim, and a store call take to answer.
        self._handler_seconds = handler_seconds
        self._store_seconds = store_seconds
        # How long a cancelled handler has to end; then the same once the worker closes, and closing as a whole.
        self._end_seconds = end_seconds
        self._stop_seconds = stop_seconds
        self._close_seconds = close_seconds
        self._wake = asyncio.Event()
        self._closing = asyncio.Event()
        self._loop: asyncio.Task[None] | None = None
        self._held: dict[asyncio.Task[None], _Held] = {}
        self._saving: set[asyncio.Task[None]] = set()
        # Store calls and handlers given up on, kept until they end.
        self._behind: set[asyncio.Task[Any]] = set()

    @property
    def state(self) -> WorkerState:
        """Whether steps are being claimed: ``off`` when it was never started, ``stopped`` once closed or ended."""
        if self._loop is None:
            return "off"
        return "stopped" if self._closing.is_set() or self._loop.done() else "running"

    def start(self) -> None:
        """Start claiming steps. Called once, from the running event loop."""
        if self._loop is None and not self._closing.is_set():
            metrics.initialize_document_job_labelsets(self._slots)
            self._loop = asyncio.create_task(self._run())
            self._loop.add_done_callback(self._loop_ended)
            logger.info(
                "document job worker started: %s", ", ".join(f"{kind}={n}" for kind, n in self._slots.items()),
            )

    def _loop_ended(self, loop: asyncio.Task[None]) -> None:
        error = None if loop.cancelled() else loop.exception()
        if not self._closing.is_set():
            why = "cancelled" if loop.cancelled() else type(error).__name__
            logger.error("document job worker ended unexpectedly, so no step is claimed any more: %s", why)

    def wake(self) -> None:
        """Look for ready steps now rather than at the next poll."""
        self._wake.set()

    async def stop(self, step_ids: Collection[str], *, timeout: float = 5.0) -> None:
        """Stop working on steps whose claims a person's change has ended, waiting for them up to ``timeout``."""
        tasks = [task for task, held in self._held.items() if held.claim.step.id in step_ids]
        for task in tasks:
            self._held[task].stop("lost")
        if tasks:
            await asyncio.wait(tasks, timeout=timeout)

    async def close(self) -> None:
        """Stop, handing back the steps being worked on, within ``close_seconds``."""
        if self._loop is not None and not self._closing.is_set():
            logger.info("document job worker closing with %d steps in progress", len(self._held))
        self._closing.set()
        self._wake.set()
        for held in self._held.values():
            held.stop("closing")
        tasks = set(self._held)
        if self._loop is not None:
            tasks.add(self._loop)
        if not tasks:
            return
        _, late = await asyncio.wait(tasks, timeout=self._close_seconds)
        for task in late:
            task.cancel()

    # Claiming

    async def _run(self) -> None:
        failures = 0
        while not self._closing.is_set():
            # Cleared before looking, so a wake during the look is not missed.
            self._wake.clear()
            try:
                await self._fill()
                failures = 0
            except Exception as exc:
                # The type name only: an exception's text can carry values or secrets.
                logger.warning("document job steps could not be claimed: %s", type(exc).__name__)
                failures += 1
            if failures:
                delay = min(self._poll_seconds * 2 ** min(failures, 10), MAX_BACKOFF_SECONDS)
                await self._pause(delay, self._closing)
            else:
                await self._pause(self._poll_seconds, self._wake)

    def _free(self) -> list[StepKind]:
        busy = [held.claim.step.kind for held in self._held.values()]
        return [kind for kind, slots in self._slots.items() if busy.count(kind) < slots]

    async def _fill(self) -> None:
        """Claim ready steps until none is left or no slot is free."""
        while not self._closing.is_set() and (kinds := self._free()):
            now = self._now()
            until = now + self._claim_for
            claim = await self._answer(
                self._store.claim(kinds=kinds, now=now, until=until, max_jobs_per_user=self._max_jobs_per_user),
                self._store_seconds, self._claimed_late,
            )
            metrics.record_document_jobs_look()
            if claim is None:
                return
            # The process can stall past a lease, and its own step be ready again before it has noticed.
            await self.stop([claim.step.id], timeout=self._end_seconds + self._stop_seconds)
            held = _Held(claim, until)
            if self._closing.is_set():
                # Closed while the claim was being made.
                held.stop("closing")
                await self._leave(held, StepOutcome(status="pending"))
                return
            task = asyncio.create_task(self._carry(held))
            self._held[task] = held
            metrics.record_document_job_step_begun(claim.step.kind, after_death=claim.was == "running")
            task.add_done_callback(self._ended)
        if not self._closing.is_set():
            # Every slot is busy, so there is nothing to ask for.
            metrics.record_document_jobs_look()

    async def _answer(
        self, call: Coroutine[Any, Any, _T], seconds: float, late: Callable[[_T], None] | None = None,
    ) -> _T:
        """What a store call answers, or TimeoutError after ``seconds``. A call given up on is cancelled but not
        waited for; ``late`` takes an answer it still gives."""
        task = asyncio.create_task(call)
        try:
            await asyncio.wait({task}, timeout=seconds)
        except asyncio.CancelledError:
            self._leave_behind(task, late)
            raise
        if task.done():
            return task.result()
        self._leave_behind(task, late)
        raise TimeoutError

    def _leave_behind(self, task: asyncio.Task[_T], late: Callable[[_T], None] | None = None) -> None:
        def ended(task: asyncio.Task[_T]) -> None:
            self._behind.discard(task)
            # Reading the exception keeps asyncio from reporting it with its text.
            if not task.cancelled() and task.exception() is None and late is not None:
                late(task.result())

        self._behind.add(task)
        task.add_done_callback(ended)
        task.cancel()

    def _claimed_late(self, claim: Claim | None) -> None:
        """Hand back a step whose claim was given up on before it was answered."""
        if claim is not None:
            held = _Held(claim, self._now())
            held.stop("closing")
            self._save_soon(held, StepOutcome(status="pending"))

    def _ended(self, task: asyncio.Task[None]) -> None:
        metrics.record_document_job_step_ended(self._held[task].claim.step.kind)
        del self._held[task]
        self._wake.set()
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("a document job step's task stopped on an internal error: %s", type(error).__name__)

    async def _pause(self, seconds: float, event: asyncio.Event) -> None:
        """Wait until ``event`` is set or ``seconds`` have passed."""
        waits = {asyncio.ensure_future(event.wait()), asyncio.ensure_future(self._sleep(seconds))}
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()

    # Working on one step

    async def _handle(self, claim: Claim) -> StepOutcome:
        return await self._handlers[claim.step.kind](claim)

    async def _carry(self, held: _Held) -> None:
        # The handler has a task of its own, so stopping it never cancels the save that follows.
        work = asyncio.create_task(self._handle(held.claim))
        renewing = asyncio.create_task(self._renew(held))
        stopped = asyncio.create_task(held.stopped.wait())
        limit = asyncio.ensure_future(self._sleep(self._handler_seconds))
        try:
            await asyncio.wait({work, stopped, limit}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                if not held.stopped.is_set():
                    held.stop("late")
                    # Not renewed any more, so that it lapses and is counted.
                    renewing.cancel()
                    logger.error(
                        "a document job step of kind %s ran for more than %d seconds and was stopped",
                        held.claim.step.kind, self._handler_seconds,
                    )
                work.cancel()
                await asyncio.wait({work}, timeout=self._stop_seconds if held.why == "closing" else self._end_seconds)
            outcome = self._outcome(held, work)
            if outcome is not None:
                await self._leave(held, outcome)
        finally:
            renewing.cancel()
            stopped.cancel()
            limit.cancel()
            if not work.done():
                logger.warning("a document job step of kind %s did not end when cancelled", held.claim.step.kind)
                self._leave_behind(work)

    def _outcome(self, held: _Held, work: asyncio.Task[StepOutcome]) -> StepOutcome | None:
        """How to leave the step once its handler has ended or been given up on; None to write nothing."""
        error: BaseException | None = None
        if work.done():
            error = asyncio.CancelledError() if work.cancelled() else work.exception()
        if held.why == "lost" or isinstance(error, ClaimLost):
            return None
        if work.done() and error is None:
            return work.result()
        if held.why == "closing":
            return StepOutcome(status="pending")
        if held.why == "late":
            return None
        logger.error("a document job step stopped on an internal error: %s", type(error).__name__)
        return None

    async def _leave(self, held: _Held, outcome: StepOutcome) -> None:
        """Save ``outcome``, finishing the save even if the task waiting on it is cancelled."""
        await asyncio.shield(self._save_soon(held, outcome))

    def _save_soon(self, held: _Held, outcome: StepOutcome) -> asyncio.Task[None]:
        saving = asyncio.create_task(self._save(held, outcome))
        self._saving.add(saving)
        saving.add_done_callback(self._saving.discard)
        return saving

    async def _save(self, held: _Held, outcome: StepOutcome) -> None:
        for tries in range(1, _LEAVE_TRIES + 1):
            try:
                await self._answer(self._store.leave(held.claim, outcome, now=self._now()), self._store_seconds)
                metrics.record_document_job_step_left(held.claim.step.kind, outcome.status)
                return
            except ClaimLost:
                return
            except Exception as exc:
                logger.warning("how a document job step was left was not saved: %s", type(exc).__name__)
            if held.why is not None or tries == _LEAVE_TRIES:
                # The claim lapses, and the next worker reads the step's run again.
                return
            await self._pause(float(tries), held.stopped)

    async def _renew(self, held: _Held) -> None:
        """Keep the claim until this is cancelled; stop the step when it is lost or lapses unrenewed."""
        while True:
            left = (held.until - self._now()).total_seconds()
            await self._sleep(min(self._renew_seconds, max(left, 0.0)))
            until = self._now() + self._claim_for
            left = (held.until - self._now()).total_seconds()
            try:
                # A call that hangs must not outlast the claim.
                await self._answer(
                    self._store.renew(held.claim, until=until), min(max(left, 1.0), self._store_seconds),
                )
                held.until = until
                continue
            except ClaimLost:
                break
            except Exception as exc:
                logger.warning("a document job step's claim was not renewed: %s", type(exc).__name__)
            if self._now() >= held.until:
                break
        held.stop("lost")


__all__ = ["DEFAULT_SLOTS", "Handler", "Worker", "WorkerState"]
