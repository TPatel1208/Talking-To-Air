"""Document jobs as the app uses them: what a person does to a job, and the worker that carries it out.

One ``DocumentJobs`` is built with the chat host. ``start`` and ``close`` go
in the app's lifespan; a process that never calls ``start`` still saves, shows
and changes jobs, which wait for one that does. Another user's job behaves as
a missing one: every method raises the store's own exceptions (``JobNotFound``,
``JobClosed``, ``JobExists``, ``InvalidPlan``).
"""
from __future__ import annotations

import asyncio
import datetime
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tta_backend.document_jobs.evidence import EvidenceSteps, cancel_run, evidence_request
from tta_backend.document_jobs.model import (
    DocumentJob,
    DocumentJobStore,
    InvalidPlan,
    JobStep,
    NewStep,
    StepKind,
    document_conversation,
    question_key,
)
from tta_backend.document_jobs.worker import Handler, Worker, WorkerState
from tta_backend.services.harness_chat import HarnessChat
from tta_backend.utils.streaming import user_id_context

logger = logging.getLogger(__name__)

SKIPPED = "This step was skipped."
_CANCELS_AT_ONCE = 4


@dataclass(frozen=True)
class JobView:
    """A job with its steps in plan order."""

    job: DocumentJob
    steps: tuple[JobStep, ...]

    @property
    def asked(self) -> dict[str, str]:
        """For each step asking a question that takes an answer, by step id: what ``DocumentJobs.answer`` takes
        as ``asked``. A step asking for a connector is not among them."""
        return {
            step.id: question_key(step.question) for step in self.steps
            if step.status == "asking" and step.question is not None and step.question.get("kind") != "connect"
        }


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


class DocumentJobs:
    """``handlers`` adds the kinds of step besides evidence that this process carries out;
    ``worker`` replaces the worker built from them."""

    def __init__(
        self, chat: HarnessChat, store: DocumentJobStore, *, now: Callable[[], datetime.datetime] = _utcnow,
        handlers: Mapping[StepKind, Handler] | None = None, worker: Worker | None = None,
    ) -> None:
        if chat.runner is None:
            raise ValueError("document jobs need a chat host with a workflow runner")
        self._chat = chat
        self._runner = chat.runner
        self._store = store
        self._now = now
        self._worker = worker or Worker(
            store, {"evidence": EvidenceSteps(chat, store, now=now), **(handlers or {})}, now=now,
        )

    def start(self) -> None:
        """Start carrying out steps, as the app starts."""
        self._worker.start()

    async def close(self) -> None:
        """Stop this process's steps and hand them back, as the app shuts down."""
        await self._worker.close()

    @property
    def worker_state(self) -> WorkerState:
        """``running`` while this process carries out steps, ``off`` if it never started to, else ``stopped``."""
        return self._worker.state

    # Reading

    async def get(self, user_id: str, job_id: str) -> JobView:
        job = await self._store.get_job(user_id, job_id)
        return JobView(job, tuple(await self._store.steps(user_id, job_id)))

    async def latest(self, user_id: str, document_id: str) -> JobView | None:
        """The document's unfinished job, else its newest; None when it has none."""
        job = await self._store.latest_job(user_id, document_id)
        return None if job is None else JobView(job, tuple(await self._store.steps(user_id, job.id)))

    # Changing

    async def create(
        self, user_id: str, document_id: str, steps: Sequence[NewStep], *, outline: str, outline_version: int,
    ) -> DocumentJob:
        """Save a job and start on it. A workflow that does not exist is not refused: its step becomes a gap."""
        for step in steps:
            if step.kind == "evidence" and evidence_request(step.inputs) is None:
                raise InvalidPlan(f"step {step.key!r} needs a workflow, its version and its inputs")
        job = await self._store.create_job(
            user_id, document_id, steps, outline=outline, outline_version=outline_version, now=self._now(),
        )
        self._worker.wake()
        return job

    async def pause(self, user_id: str, job_id: str, *, reason: str | None = None) -> DocumentJob:
        """Start nothing more of the job; steps being worked on finish."""
        return await self._store.pause_job(user_id, job_id, reason=reason, now=self._now())

    async def resume(self, user_id: str, job_id: str) -> DocumentJob:
        job = await self._store.resume_job(user_id, job_id, now=self._now())
        self._worker.wake()
        return job

    async def cancel(self, user_id: str, job_id: str) -> DocumentJob:
        """Cancel the job and its unfinished steps, and the runs those were on. Provider jobs are not cancelled."""
        cancelled = await self._store.cancel_job(user_id, job_id, now=self._now())
        # Stopped first, so a run being started is there to be cancelled.
        await self._worker.stop([step.id for step in cancelled])
        gate = asyncio.Semaphore(_CANCELS_AT_ONCE)

        async def end(step: JobStep) -> None:
            async with gate:
                await self._end_run(step, step.run_id)

        await asyncio.gather(*(end(step) for step in cancelled if step.run_id is not None))
        self._worker.wake()
        return await self._store.get_job(user_id, job_id)

    async def answer(
        self, user_id: str, job_id: str, step_id: str, value: Any, *, run_id: str, asked: str,
    ) -> JobStep:
        """Give ``value`` to the question the step's run ``run_id`` asked, which ``JobView.asked`` named ``asked``.
        One that does not fit is asked again; JobClosed when the step is not asking that question any more."""
        step = await self._store.answer_step(
            user_id, job_id, step_id, value, run_id=run_id, asked=asked, now=self._now(),
        )
        self._worker.wake()
        return step

    async def retry(self, user_id: str, job_id: str, step_id: str) -> JobStep:
        """Run the step again from the start."""
        step = await self._store.retry_step(user_id, job_id, step_id, now=self._now())
        self._worker.wake()
        if step.past_run_ids:
            await self._end_run(step, step.past_run_ids[-1])
        return step

    async def skip(self, user_id: str, job_id: str, step_id: str, *, reason: str = SKIPPED) -> JobStep:
        """Turn the step into a gap now, cancelling the run it was on."""
        step = await self._store.skip_step(user_id, job_id, step_id, reason=reason, now=self._now())
        self._worker.wake()
        await self._end_run(step, step.run_id)
        return step

    async def _end_run(self, step: JobStep, run_id: str | None) -> None:
        """Cancel a run its step no longer wants, if it has not finished. The person's change stands either way."""
        if run_id is None:
            return
        context, ports = self._chat.quiet_context(document_conversation(step.document_id), step.user_id)
        try:
            with user_id_context(step.user_id):
                await cancel_run(context, self._runner, ports.build_env, run_id)
        except Exception as exc:
            # The type name only: an exception's text can carry values or secrets.
            logger.warning("run %s of a document job could not be cancelled: %s", run_id, type(exc).__name__)


__all__ = ["DocumentJobs", "JobView"]
