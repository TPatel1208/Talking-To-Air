"""Rewriting a section from one of its comments, in the background.

A rewrite first has the chat's agent fetch any data the comment needs that the
section's results do not hold. The agent works on a message history of its
own, in the conversation the section came from, so its runs show in that chat
without touching the chat's own history. The rewrite continues those runs as
their download jobs finish, for up to ``wait_limit`` from its start, and stops
to ask the person when one waits on a question. Then the writer drafts the
section from the section's results and the fetched ones, kept as a suggestion
answering the comment. A rewrite started without fetching goes straight to the
writer, from the section's own results.

Each step is saved on the rewrite, which the document view shows. A running
rewrite touches its row every ``heartbeat_seconds``; one left untouched for
STALE_AFTER, whose process has gone, is failed the next time rewrites are
listed or one is started.
"""
from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from tta_backend.documents.model import (
    Comment,
    CommentNotFound,
    DocumentStore,
    NotASuggestion,
    RevisionNotFound,
    RewriteClosed,
    RewriteJob,
    RewriteNotFound,
    SectionNotFound,
)
from tta_backend.harness.jobs import JobState
from tta_backend.harness.results import Result
from tta_backend.harness.run_context import EarthdataSession, RunContext
from tta_backend.harness.supervisor.supervisor import AppAnswer, Turn
from tta_backend.harness.trace import Run, RunNotFound
from tta_backend.harness.workflows.agent import value_json
from tta_backend.harness.workflows.answers import answerable
from tta_backend.harness.workflows.runner import EnvFactory
from tta_backend.harness.writing.port import DeskBrief
from tta_backend.harness.writing.rewrite import NO_SECTION, RewriteAsk, RewriteRefused, rewrite_section
from tta_backend.infrastructure.llm_usage import charged_to
from tta_backend.services.harness_chat import HarnessChat, question_payload
from tta_backend.utils.streaming import get_call_budget, user_id_context

logger = logging.getLogger(__name__)

STALE_AFTER = datetime.timedelta(minutes=2)
_CURRENT_CHARS = 6000

RESOLVED = "This comment is resolved; add a new comment to ask for another rewrite."
NO_CONVERSATION = (
    "No chat holds the results this document was written from any more, so this section cannot be rewritten."
)
GONE = "The app stopped before this rewrite finished. The section is unchanged; start the rewrite again."
FAILED = "The rewrite stopped on an internal error. The section is unchanged."
NOT_ASKING = "This rewrite is not waiting on an answer."
ENDED = "This rewrite has already ended."
NOTHING_FETCHED = "No new data was fetched: the agent that fetches it stopped before it finished"
WRONG_QUESTION = "That answer is for a question this rewrite is no longer asking."
TIMED_OUT = "still downloading when the rewrite stopped waiting; it stays in the chat's Runs list"
JOB_FAILED = "its download failed"
NOT_CONTINUED = "it could not be continued"
NO_ANSWER = "it asked a question this page cannot answer; answer it in the chat"

GATHER_INTRO = (
    "A reader commented on one section of a report written from this conversation's results. Get the data the "
    "comment needs that the section's results do not hold, by running workflows or exploring, as you would if "
    "they asked for it here. Do not write the report: another step rewrites the section once the data is in, "
    "from the section's results and the runs you start now. If the comment only asks to change wording, order "
    "or emphasis, or the section's results already hold what it needs, start nothing and say so."
)
GATHER_OUTRO = "End with one or two sentences on what you started."


class RewriteUnavailable(Exception):
    """The host keeps no documents, or its supervisor cannot fetch data outside chat."""


class CommentGone(Exception):
    """No such comment or rewrite on that document, or another user's."""


class RewriteRefusedNow(Exception):
    """The request was not taken; ``reason`` is fixed wording."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _RewriteSupervisor(Protocol):
    async def turn(
        self, context: RunContext, build_env: EnvFactory, earthdata: EarthdataSession, message: str,
        answer: AppAnswer | None = None, resume: Any = None, *, thread: str | None = None, gathering: bool = False,
    ) -> Turn: ...

    async def job_states(self, context: RunContext, earthdata: EarthdataSession) -> dict[str, JobState] | None: ...

    async def continue_ready(self, context: RunContext, build_env: EnvFactory, run_id: str) -> Result | None: ...

    async def answer_run(self, context: RunContext, build_env: EnvFactory, answer: AppAnswer) -> Result | str: ...


_SUPERVISOR_METHODS = ("turn", "job_states", "continue_ready", "answer_run")


@dataclass(frozen=True)
class _Gather:
    pass


@dataclass(frozen=True)
class _Answer:
    answer: AppAnswer


@dataclass(frozen=True)
class _Wait:
    pass


@dataclass(frozen=True)
class _Write:
    pass


_Phase = _Gather | _Answer | _Wait | _Write


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def gather_message(brief: DeskBrief, comment: str, quote: str | None, category: str | None) -> str:
    """The request the agent gets for a comment's data, built from the section and the comment."""
    current = value_json({"blocks": list(brief.current)}) if brief.current else "(not written yet)"
    if len(current) > _CURRENT_CHARS:
        current = current[:_CURRENT_CHARS] + " …(cut)"
    lines = [
        GATHER_INTRO, "", f"Report: {brief.document_title}", f"Section: {brief.title}",
        "Section's current text:", current, "", "Comment:", comment,
    ]
    if quote:
        lines.append(f"The part it is about: {value_json(quote)}")
    if category:
        lines.append(f"Kind of problem: {category}")
    lines.extend(["", GATHER_OUTRO])
    return "\n".join(lines)


def _described(run: Run | None, run_id: str) -> str:
    if run is not None and run.mode.workflow is not None:
        return f"The {run.mode.workflow.name} run"
    return "An exploration" if run is not None else f"Run {run_id}"


class RewriteJobs:
    """Starts, continues and stops the rewrites of one chat host, each as a task of this process."""

    def __init__(
        self, chat: HarnessChat, *, poll_seconds: float = 15.0,
        wait_limit: datetime.timedelta = datetime.timedelta(minutes=30), heartbeat_seconds: float = 30.0,
    ) -> None:
        self._chat = chat
        self._poll_seconds = poll_seconds
        self._wait_limit = wait_limit
        self._heartbeat_seconds = heartbeat_seconds
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def _store(self) -> DocumentStore:
        store = self._chat.document_store
        if store is None or self._chat.documents is None:
            raise RewriteUnavailable()
        return store

    def _supervisor(self) -> _RewriteSupervisor:
        if not all(hasattr(self._chat.supervisor, name) for name in _SUPERVISOR_METHODS):
            raise RewriteUnavailable()
        return cast(_RewriteSupervisor, self._chat.supervisor)

    async def _sweep(self, store: DocumentStore) -> None:
        before = _utcnow() - STALE_AFTER
        await store.stop_stale_rewrites(GONE, before=before)

    async def rewrites(self, user_id: str, document_id: str) -> list[RewriteJob]:
        """The document's rewrites, oldest first, with any whose process has gone marked failed."""
        store = self._store()
        await self._sweep(store)
        return await store.rewrites(user_id, document_id)

    async def _job_on(self, store: DocumentStore, user_id: str, document_id: str, rewrite_id: str) -> RewriteJob:
        try:
            job = await store.get_rewrite(user_id, rewrite_id)
            section = await store.get_section(user_id, job.section_id)
        except (RewriteNotFound, SectionNotFound):
            raise CommentGone() from None
        if section.document_id != document_id:
            raise CommentGone()
        return job

    async def _conversation(self, store: DocumentStore, user_id: str, job: RewriteJob) -> str | None:
        """The conversation of the rewrite's own runs, else of the section's, else of the document's."""
        section = await store.get_section(user_id, job.section_id)
        revisions = await store.current_revisions(user_id, section.document_id)
        own = revisions.get(job.section_id)
        others = [r for key, r in revisions.items() if key != job.section_id]
        candidates = [*job.run_ids, *(own.run_ids if own is not None else ()), *(i for r in others for i in r.run_ids)]
        for run_id in dict.fromkeys(candidates):
            try:
                return (await self._chat.stores.traces.get_run(user_id, run_id)).conversation_id
            except RunNotFound:
                continue
        return None

    async def start(self, user_id: str, document_id: str, comment_id: str, *, fetch: bool = True) -> RewriteJob:
        """Start rewriting the comment's section in the background; without ``fetch`` no data is fetched and
        the rewrite is ``writing`` from the start. Raises RewriteUnavailable, CommentGone, RewriteBusy when the
        section has a rewrite under way, or RewriteRefusedNow."""
        store = self._store()
        if fetch:
            self._supervisor()
        try:
            comment = await store.get_comment(user_id, comment_id)
            section = await store.get_section(user_id, comment.section_id)
        except (CommentNotFound, SectionNotFound):
            raise CommentGone() from None
        if section.document_id != document_id:
            raise CommentGone()
        if comment.status != "open":
            raise RewriteRefusedNow(RESOLVED)
        await self._sweep(store)
        job = await store.start_rewrite(user_id, comment_id)
        conversation = await self._conversation(store, user_id, job)
        if conversation is None:
            return await store.update_rewrite(user_id, job.id, "failed", reason=NO_CONVERSATION)
        if not fetch:
            job = await store.update_rewrite(user_id, job.id, "writing")
        self._spawn(job, conversation, _Gather() if fetch else _Write())
        return job

    async def answer(self, user_id: str, document_id: str, rewrite_id: str, answer: AppAnswer) -> RewriteJob:
        """Answer the question the rewrite stopped on and continue it. Raises CommentGone or RewriteRefusedNow."""
        store = self._store()
        self._supervisor()
        job = await self._job_on(store, user_id, document_id, rewrite_id)
        if job.status != "asking" or job.question is None:
            raise RewriteRefusedNow(NOT_ASKING)
        if (job.question.get("run_id"), job.question.get("step")) != (answer.run_id, answer.step):
            raise RewriteRefusedNow(WRONG_QUESTION)
        conversation = await self._conversation(store, user_id, job)
        if conversation is None:
            return await store.update_rewrite(user_id, job.id, "failed", reason=NO_CONVERSATION)
        try:
            # Kept until the answer is taken, so a refused one asks again.
            job = await store.update_rewrite(user_id, job.id, "waiting", question=job.question, expect="asking")
        except RewriteClosed:
            raise RewriteRefusedNow(NOT_ASKING) from None
        self._spawn(job, conversation, _Answer(answer))
        return job

    async def cancel(self, user_id: str, document_id: str, rewrite_id: str) -> RewriteJob:
        """Stop a rewrite under way; runs it started stay in the chat. Raises CommentGone or RewriteRefusedNow."""
        store = self._store()
        job = await self._job_on(store, user_id, document_id, rewrite_id)
        try:
            job = await store.update_rewrite(user_id, job.id, "cancelled", run_ids=job.run_ids)
        except RewriteClosed:
            raise RewriteRefusedNow(ENDED) from None
        task = self._tasks.pop(job.id, None)
        if task is not None:
            task.cancel()
        return job

    async def close(self) -> None:
        """Stop this process's rewrites, as the app shuts down."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _spawn(self, job: RewriteJob, conversation: str, phase: _Phase) -> None:
        task = asyncio.create_task(self._drive(job, conversation, phase))
        self._tasks[job.id] = task

    async def _beat(self, store: DocumentStore, job: RewriteJob) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_seconds)
            try:
                await store.touch_rewrite(job.user_id, job.id)
            except Exception as exc:
                logger.warning("a rewrite's heartbeat was not saved: %s", type(exc).__name__)

    async def _end(self, store: DocumentStore, job: RewriteJob, reason: str) -> None:
        try:
            await store.update_rewrite(job.user_id, job.id, "failed", reason=reason)
        except (RewriteClosed, RewriteNotFound):
            pass

    async def _drive(self, job: RewriteJob, conversation: str, phase: _Phase) -> None:
        store = self._store()
        supervisor = None if isinstance(phase, _Write) else self._supervisor()
        user_id = job.user_id
        context, ports = self._chat.quiet_context(conversation, user_id)
        heartbeat = asyncio.create_task(self._beat(store, job))
        try:
            with user_id_context(user_id), charged_to("rewrite"):
                # Set here so the tasks a turn starts share one budget, as in a chat turn.
                get_call_budget()
                await self._steps(store, supervisor, context, ports.build_env, ports.earthdata, job, phase)
        except RewriteClosed:
            # Cancelled by the person meanwhile.
            pass
        except RewriteRefused as refused:
            await self._end(store, job, refused.reason)
        except asyncio.CancelledError:
            # A person's cancel has already ended it; a shutdown leaves it failed.
            await asyncio.shield(self._end(store, job, GONE))
            raise
        except Exception as exc:
            logger.error("a section rewrite stopped on an internal error: %s", type(exc).__name__)
            await self._end(store, job, FAILED)
        finally:
            heartbeat.cancel()
            if self._tasks.get(job.id) is asyncio.current_task():
                del self._tasks[job.id]

    async def _steps(
        self, store: DocumentStore, supervisor: _RewriteSupervisor | None, context: RunContext, build_env: EnvFactory,
        earthdata: EarthdataSession, job: RewriteJob, phase: _Phase,
    ) -> None:
        user_id = job.user_id
        run_ids = list(job.run_ids)
        comment = await store.get_comment(user_id, job.comment_id)
        if supervisor is None:
            await self._write(store, context, build_env, job, comment, run_ids, [])
            return
        notes: list[str] = []
        # The wait counts from the start, and again from each answer the person gives.
        deadline = job.started_at + self._wait_limit
        if isinstance(phase, _Gather):
            desk = context.documents
            brief = await desk.brief(job.section_id) if desk is not None else None
            if brief is None:
                raise RewriteRefused(NO_SECTION)
            message = gather_message(brief, comment.body, comment.quote, comment.category)
            turn = await supervisor.turn(
                context, build_env, earthdata, message, thread=f"rewrite/{job.id}", gathering=True,
            )
            # A finished run it only read back holds data for the section as much as one it started.
            read = [result for result in turn.recalled if result.status == "done"]
            run_ids = list(dict.fromkeys(result.trace_id for result in (*turn.results, *read)))
            if turn.status != "answered":
                notes.append(NOTHING_FETCHED)
            job = await store.update_rewrite(user_id, job.id, "fetching", run_ids=run_ids)
        elif isinstance(phase, _Answer):
            taken = await supervisor.answer_run(context, build_env, phase.answer)
            if isinstance(taken, str):
                await store.update_rewrite(
                    user_id, job.id, "asking", question=job.question, reason=taken, expect="waiting",
                )
                return
            job = await store.update_rewrite(user_id, job.id, "waiting")
            deadline = _utcnow() + self._wait_limit
        settled = await self._settle(store, supervisor, context, build_env, earthdata, job, run_ids, deadline)
        if settled is None:
            return
        await store.update_rewrite(user_id, job.id, "writing")
        await self._write(store, context, build_env, job, comment, run_ids, [*notes, *settled])

    async def _write(
        self, store: DocumentStore, context: RunContext, build_env: EnvFactory, job: RewriteJob, comment: Comment,
        run_ids: Sequence[str], unavailable: Sequence[str],
    ) -> None:
        """Have the writer draft the suggestion and keep it on the rewrite."""
        user_id = job.user_id
        ask = RewriteAsk(
            section_id=job.section_id, comment_id=comment.id, comment=comment.body, quote=comment.quote,
            category=comment.category, run_ids=tuple(run_ids), unavailable=tuple(unavailable),
        )
        done = await rewrite_section(context, build_env, ask)
        missing = " ".join(f"{line}." for line in unavailable) or None
        if done.suggestion_id is None:
            await store.update_rewrite(user_id, job.id, "failed", reason=done.reason)
        else:
            try:
                await store.update_rewrite(user_id, job.id, "done", reason=missing, suggestion_id=done.suggestion_id)
            except RewriteClosed:
                # Stopped while the suggestion was being kept: the person no longer wants it.
                with contextlib.suppress(NotASuggestion, RevisionNotFound):
                    await store.reject_suggestion(user_id, done.suggestion_id)
                raise

    async def _settle(
        self, store: DocumentStore, supervisor: _RewriteSupervisor, context: RunContext, build_env: EnvFactory,
        earthdata: EarthdataSession, job: RewriteJob, run_ids: Sequence[str], deadline: datetime.datetime,
    ) -> list[str] | None:
        """Wait on the rewrite's runs until none waits on its jobs, or the wait runs out; the lines saying what
        could not be fetched, or None when it stopped to ask the person."""
        user_id = job.user_id
        traces, results = self._chat.stores.traces, self._chat.stores.results
        given_up: dict[str, str] = {}
        status = job.status
        while True:
            runs: dict[str, Run | None] = {}
            for run_id in run_ids:
                try:
                    runs[run_id] = await traces.get_run(user_id, run_id)
                except RunNotFound:
                    runs[run_id] = None
            saved = await results.for_runs(user_id, list(run_ids))
            for run_id, run in runs.items():
                current = saved.get(run_id)
                if run is None or run.status != "needs_input" or run_id in given_up:
                    continue
                if current is not None and current.status == run.status and answerable(current.question, run_id):
                    await store.update_rewrite(
                        user_id, job.id, "asking", question=question_payload(current.question),
                    )
                    return None
                given_up[run_id] = NO_ANSWER
            waiting = [i for i, run in runs.items() if run is not None and run.status == "waiting" and i not in given_up]
            if not waiting:
                break
            if _utcnow() >= deadline:
                given_up.update(dict.fromkeys(waiting, TIMED_OUT))
                break
            if status != "waiting":
                status = "waiting"
                await store.update_rewrite(user_id, job.id, "waiting")
            await asyncio.sleep(self._poll_seconds)
            states = await supervisor.job_states(context, earthdata) or {}
            for run_id in waiting:
                state = states.get(run_id)
                if state == "ready" and await supervisor.continue_ready(context, build_env, run_id) is None:
                    given_up[run_id] = NOT_CONTINUED
                elif state == "failed":
                    given_up[run_id] = JOB_FAILED
        lines = [f"{_described(runs.get(i), i)}: {why}" for i, why in given_up.items()]
        for run_id, run in runs.items():
            current = saved.get(run_id)
            if run is not None and run_id not in given_up and run.status in ("failed", "cancelled"):
                lines.append(f"{_described(run, run_id)}: {(current.reason if current else None) or run.status}")
        return lines


_JOBS: weakref.WeakKeyDictionary[HarnessChat, RewriteJobs] = weakref.WeakKeyDictionary()


def jobs_for(chat: HarnessChat) -> RewriteJobs:
    """The rewrites of ``chat``, made on first use."""
    jobs = _JOBS.get(chat)
    if jobs is None:
        jobs = _JOBS[chat] = RewriteJobs(chat)
    return jobs


async def close_jobs(chat: HarnessChat | None) -> None:
    """Stop ``chat``'s rewrites, as the app shuts down."""
    jobs = _JOBS.pop(chat, None) if chat is not None else None
    if jobs is not None:
        await jobs.close()
