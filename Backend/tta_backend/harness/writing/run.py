"""The document run: an outline proposed and confirmed, then every section written through the host.

- ``start_document(context, build_env, request)`` refuses with
  DocumentRefused when the context has no document desk or nothing in the
  conversation can be written up. Otherwise it starts an exploratory run whose
  first entry records the request, has the outline proposed and pauses on a
  ``pick_one`` question carrying the outline, with the one option ``WRITE_IT``.
- ``resume_document(context, build_env, run_id, answer)`` takes the user's
  reply: ``WRITE_IT`` (case and spacing ignored) writes the document, any
  other text revises the outline, at most ``MAX_REVISIONS`` times, and asks
  again. Anything else raises BadAnswer, as the workflow runner does.

Writing creates the document and its sections, keys ``s1``, ``s2``, ..., in
outline order, then fills the sections concurrently, at most
``MAX_PARALLEL_SECTIONS`` at once, each under a lease released whatever
happens. A section with no runs, with no finished run, whose writer failed or
whose draft was refused twice is stored as a gap written by code and listed
among the result's gaps. No new runs start.

A paused document run is cancelled and expired as any paused exploratory run is.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

from pydantic import ValidationError

from tta_backend.harness.models import Backoff, DEFAULT_BACKOFF
from tta_backend.harness.results import Gap, Mode, Result, ResultStatus
from tta_backend.harness.run_context import RunContext, RunEnv, report_finished
from tta_backend.harness.trace import Run, RunClosed, RunStatus, TraceEntry, new_run_id
from tta_backend.harness.workflows.answers import MAX_TEXT_CHARS, answerable, question_payload
from tta_backend.harness.workflows.compile import CANCELLED_REASON
from tta_backend.harness.workflows.runner import (
    ANSWER_REQUIRED,
    NOT_ASKING_DONE,
    NOT_ASKING_STEP,
    AnswerNotTaken,
    AnswerRequired,
    BadAnswer,
    EnvFactory,
    NotAsking,
    RunNotResumable,
)
from tta_backend.harness.writing.evidence import (
    DOCUMENT_STEP,
    WRITABLE_STATUSES,
    Evidence,
    Printed,
    eligible_runs,
    is_document_entries,
    printed_findings,
)
from tta_backend.harness.writing.outline import OUTLINE_STEP, Outline, OutlineSection, propose_outline
from tta_backend.harness.writing.port import DeskArtifact, DeskSection, DocumentDesk, SectionBusy
from tta_backend.harness.writing.recording import cut_text, fits
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.writing.placing import place
from tta_backend.harness.writing.writer import draft_section, writer_prompt
from tta_backend.infrastructure.llm_usage import charged_to

logger = logging.getLogger(__name__)

MODE = Mode.exploratory()
WRITE_IT = "Write it"
OUTLINE_PROMPT = "Write the report with this outline? Reply with any changes."
MAX_REQUEST_CHARS = 1000
MAX_REVISIONS = 3
MAX_PARALLEL_SECTIONS = 3
LEASE_SECONDS = 600.0
SECTION_STAGE = "document.section"
CHECK_STEP = "document.check"
_RECORDED_FAILURES = 10
_FAILURE_CHARS = 300
_TERMINAL = frozenset({"done", "failed", "cancelled", "insufficient_evidence", "incomplete"})
_GAP_REASON_CHARS = 1000

NO_DESK = "Documents cannot be written here, so no report was started."
NOTHING_TO_WRITE = (
    "Nothing in this conversation can be written up yet: there are no finished results to draw on. "
    "Run the workflows the request needs, then call write_document again once they finish."
)
REVISION_LIMIT = (
    f"The outline was revised {MAX_REVISIONS} times, the most one report request allows, so nothing was written; "
    "ask for the report again to start over."
)
BAD_REPLY = f"The reply must be '{WRITE_IT}' to write the report, or the changes to make to the outline in words."
INTERNAL_REASON = "The report stopped on an internal error."

STAFF_TEXT = "Text for staff to write"
NO_RUNS_REASON = "No results were chosen for this section."
RESULTS_MISSING = "Results for this section"
NOT_FINISHED_REASON = "The results chosen for this section did not finish: {reasons}"
RESULT_GONE = "a result that is no longer in the conversation"
RUN_ENDED = "run {run_id} ended {status}"
WRITER_TEXT = "Writer text"
WRITER_FAILED = (
    "The writer could not be reached, so this section was left for a person to write from its results: {runs}."
)
WRITER_REFUSED = (
    "The writer's text was refused twice by the document checks, so this section was left for a person to write "
    "from its results: {runs}."
)
SECTION_BUSY = "The section was held by someone else, so it was not written."
SECTION_FAILED = "The section stopped on an internal error, so it was not written."
SECTION_GAP = 'Section "{title}": {reason}'
FLAGGED = (
    'Section "{title}" has {numbers} the writer typed rather than citing a finding; they are highlighted in the document '
    "for a person to check against the results."
)


class DocumentRefused(Exception):
    """No document run was started; ``reason`` is fixed wording."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def outline_question(run_id: str, outline: Outline) -> dict[str, Any]:
    """The question a document run waits on: the outline and the one option that writes it."""
    payload = question_payload(run_id, OUTLINE_STEP, "pick_one", OUTLINE_PROMPT, options=[WRITE_IT])
    payload["outline"] = outline.model_dump(mode="json")
    return payload


def waiting_outline(question: Mapping[str, Any] | None, run_id: str) -> Outline | None:
    """The outline a document run's question carries; None for any other question."""
    if not answerable(question, run_id) or question is None or question.get("step") != OUTLINE_STEP:
        return None
    try:
        return Outline.model_validate(question.get("outline"))
    except ValidationError:
        return None


# Starting and resuming


async def start_document(
    context: RunContext, build_env: EnvFactory, request: str, *, backoff: Backoff = DEFAULT_BACKOFF,
) -> Result:
    """Start a document run for ``request`` and propose its outline. Raises DocumentRefused before
    anything is written when there is no desk or nothing to draw on."""
    if context.documents is None:
        raise DocumentRefused(NO_DESK)
    runs = await eligible_runs(context)
    if not runs:
        raise DocumentRefused(NOTHING_TO_WRITE)
    run_id = new_run_id()
    identity = context.identity
    await context.storage.traces.start_run(Run(
        id=run_id, user_id=identity.user_id, conversation_id=identity.conversation_id,
        mode=MODE, started=context.clock.now(),
    ))

    async def body() -> Result:
        env = await build_env(context, run_id)
        context.events.progress("Proposing a report outline", stage=OUTLINE_STEP, run_id=run_id)
        asked = cut_text(request, MAX_REQUEST_CHARS)
        async with env.recorder.step(kind="agent", step=DOCUMENT_STEP, params={"request": asked}) as scope:
            scope.result = {"runs": len(runs)}
        return await _propose(env, asked, runs, revision=0, backoff=backoff)

    with charged_to("document"):
        return await _guarded(context, run_id, body)


def _reply(run_id: str, answer: Any) -> str | None:
    """None for the reply that writes the document, else the user's changes; raises BadAnswer."""
    if isinstance(answer, str):
        text = answer.replace("\x00", "").strip()
        if " ".join(text.split()).casefold() == WRITE_IT.casefold():
            return None
        if 1 <= len(text) <= MAX_TEXT_CHARS:
            return text
    raise BadAnswer(run_id, OUTLINE_STEP, BAD_REPLY)


def _revisions(entries: Sequence[TraceEntry]) -> int:
    """How many times the outline has been revised, from the revision its proposals recorded."""
    found = [
        entry.params.get("revision") for entry in entries if entry.step == OUTLINE_STEP and entry.status == "done"
    ]
    return max((r for r in found if isinstance(r, int) and not isinstance(r, bool)), default=0)


async def resume_document(
    context: RunContext,
    build_env: EnvFactory,
    run_id: str,
    answer: Any,
    *,
    step: str | None = None,
    backoff: Backoff = DEFAULT_BACKOFF,
) -> Result:
    """Continue the document run ``run_id`` with the user's reply to its outline.

    Raises RunNotFound for a run that is not this user's, RunNotResumable for
    one that is not a paused document run, and AnswerNotTaken (BadAnswer,
    NotAsking, AnswerRequired) for a reply the run does not take; nothing is
    resumed then.
    """
    traces, user_id = context.storage.traces, context.identity.user_id
    run = await traces.get_run(user_id, run_id)
    entries = await traces.entries(user_id, run_id)
    if not is_document_entries(entries):
        raise RunNotResumable(run_id, "not_a_document")
    if run.status != "needs_input":
        if answer is not None:
            raise NotAsking(run_id, step, NOT_ASKING_DONE.format(run_id=run_id, status=run.status))
        raise RunNotResumable(run_id, run.status)
    try:
        saved = await context.storage.results.get(user_id, run_id)
    except Exception:
        raise RunNotResumable(run_id, run.status) from None
    outline = waiting_outline(saved.question, run_id) if saved.status == "needs_input" else None
    if outline is None:
        raise RunNotResumable(run_id, run.status)
    if step is not None and step != OUTLINE_STEP:
        raise NotAsking(run_id, step, NOT_ASKING_STEP.format(run_id=run_id, step=step, asked=OUTLINE_STEP))
    if answer is None:
        raise AnswerRequired(run_id, OUTLINE_STEP, ANSWER_REQUIRED.format(run_id=run_id, step=OUTLINE_STEP))
    change = _reply(run_id, answer)
    if change is None and context.documents is None:
        raise AnswerNotTaken(run_id, OUTLINE_STEP, NO_DESK)
    request = str(entries[0].params.get("request") or "")
    revisions = _revisions(entries)
    try:
        await traces.resume_run(user_id, run_id)
    except RunClosed as closed:
        raise RunNotResumable(run_id, closed.status) from None

    async def body() -> Result:
        env = await build_env(context, run_id)
        if change is None:
            return await _write(env, outline, backoff)
        if revisions >= MAX_REVISIONS:
            return await _finish(context, _ended(run_id, "failed", REVISION_LIMIT))
        runs = await eligible_runs(context)
        return await _propose(
            env, request, runs, revision=revisions + 1, previous=outline, change=change, backoff=backoff,
        )

    with charged_to("document"):
        return await _guarded(context, run_id, body)


async def _propose(
    env: RunEnv,
    request: str,
    runs: Sequence[Evidence],
    *,
    revision: int,
    previous: Outline | None = None,
    change: str | None = None,
    backoff: Backoff,
) -> Result:
    desk = env.context.documents
    artifacts = await _describe(desk, runs, "the outline", env.run_id) if desk is not None else {}
    outline = await propose_outline(
        env, request, runs, revision=revision, previous=previous, change=change, backoff=backoff,
        artifacts=artifacts,
    )
    if isinstance(outline, str):
        return await _finish(env.context, _ended(env.run_id, "failed", outline))
    question = outline_question(env.run_id, outline)
    return await _finish(
        env.context, Result(status="needs_input", mode=MODE, question=question, trace_id=env.run_id),
    )


# Writing


async def _write(env: RunEnv, outline: Outline, backoff: Backoff) -> Result:
    context = env.context
    desk = context.documents
    if desk is None:
        return await _finish(context, _ended(env.run_id, "failed", NO_DESK))
    runs = {run.run_id: run for run in await eligible_runs(context)}
    document_id = await desk.create(outline.title)
    placed: list[DeskSection] = []
    for index, section in enumerate(outline.sections, 1):
        placed.append(await desk.add_section(
            document_id, key=f"s{index}", title=section.title, guidance=section.guidance,
        ))
    drawn = [run for run in runs.values() if any(run.run_id in section.run_ids for section in outline.sections)]
    artifacts = await _describe(desk, drawn, "the report", env.run_id)
    places = place(outline.sections, runs, artifacts)
    slots = asyncio.Semaphore(MAX_PARALLEL_SECTIONS)
    # Per section index, the typed numbers its stored text has marked unverified.
    flagged: dict[int, int] = {}

    async def bounded(index: int, section: OutlineSection, desk_section: DeskSection) -> str | None:
        # What other sections show, by artifact id.
        elsewhere = {i: outline.sections[at].title for i, at in places.items() if at != index - 1}
        placed_here = [i for i, at in places.items() if at == index - 1]
        async with slots:
            return await _write_section(
                env, desk, outline, index, section, desk_section, runs, backoff, flagged, elsewhere, placed_here,
            )

    reasons = await asyncio.gather(*(
        bounded(index, section, desk_section)
        for index, (section, desk_section) in enumerate(zip(outline.sections, placed, strict=True), 1)
    ))
    gaps = tuple(
        Gap(step=f"{SECTION_STAGE}.s{index}", reason=SECTION_GAP.format(title=section.title, reason=reason))
        for index, (section, reason) in enumerate(zip(outline.sections, reasons, strict=True), 1)
        if reason is not None
    )
    disclosures = tuple(
        FLAGGED.format(title=outline.sections[index - 1].title, numbers=counted(count, "number"))
        for index, count in sorted(flagged.items())
    )
    result = Result(
        status="done", mode=MODE, gaps=gaps, disclosures=disclosures, documents=(document_id,), trace_id=env.run_id,
    )
    return await _finish(context, result)


async def _write_section(
    env: RunEnv,
    desk: DocumentDesk,
    outline: Outline,
    index: int,
    section: OutlineSection,
    desk_section: DeskSection,
    runs: Mapping[str, Evidence],
    backoff: Backoff,
    flagged: dict[int, int],
    elsewhere: Mapping[str, str],
    placed: Collection[str],
) -> str | None:
    """Fill one section under its lease; the reason it became a gap, or None when the writer's draft was taken.
    A count of typed numbers stored marked unverified goes into ``flagged`` under the section's index."""
    key = f"s{index}"
    env.context.events.progress(
        f"Writing section {index}: {section.title}", stage=SECTION_STAGE,
        detail={"key": key, "title": section.title}, run_id=env.run_id,
    )
    try:
        lease = await desk.claim(desk_section.id, run_id=env.run_id, seconds=LEASE_SECONDS)
    except SectionBusy:
        return SECTION_BUSY
    except Exception as exc:
        # The type name only: an exception's text can carry values or secrets.
        logger.error("section %s of run %s could not be claimed: %s", key, env.run_id, type(exc).__name__)
        return SECTION_FAILED
    try:
        return await _fill(env, desk, outline, index, section, lease, runs, backoff, flagged, elsewhere, placed)
    except Exception as exc:
        logger.error("section %s of run %s hit an internal error: %s", key, env.run_id, type(exc).__name__)
        return SECTION_FAILED
    finally:
        await _release(desk, desk_section.id, env.run_id)


async def _release(desk: DocumentDesk, section_id: str, run_id: str) -> None:
    try:
        await asyncio.shield(desk.release(section_id, run_id=run_id))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # An unreleased lease expires on its own.
        logger.warning("a section lease of run %s could not be released: %s", run_id, type(exc).__name__)


async def _fill(
    env: RunEnv,
    desk: DocumentDesk,
    outline: Outline,
    index: int,
    section: OutlineSection,
    lease: DeskSection,
    runs: Mapping[str, Evidence],
    backoff: Backoff,
    flagged: dict[int, int],
    elsewhere: Mapping[str, str],
    placed: Collection[str],
) -> str | None:
    others = [other.title for number, other in enumerate(outline.sections, 1) if number != index]
    reason, count = await fill_section(
        env, desk, lease, key=f"s{index}", document_title=outline.title, title=section.title,
        guidance=section.guidance, others=others, run_ids=section.run_ids, runs=runs, backoff=backoff,
        elsewhere=elsewhere, placed=placed,
    )
    if count:
        flagged[index] = count
    return reason


async def fill_section(
    env: RunEnv,
    desk: DocumentDesk,
    lease: DeskSection,
    *,
    key: str,
    document_title: str,
    title: str,
    guidance: str,
    others: Sequence[str],
    run_ids: Sequence[str],
    runs: Mapping[str, Evidence],
    backoff: Backoff,
    elsewhere: Mapping[str, str] = MappingProxyType({}),
    placed: Collection[str] = (),
) -> tuple[str | None, int]:
    """Write the leased section from ``run_ids``, leaving out the figures and tables ``elsewhere`` gives to
    another section (artifact id to that section's title) and asking for those in ``placed``, which only it shows, or store a gap written by code: the reason it became a gap, or
    None when the writer's draft was taken, and the typed numbers its stored text has marked unverified."""

    async def gap(missing: str, reason: str) -> tuple[str, int]:
        reason = reason[:_GAP_REASON_CHARS]
        stored = await desk.gap(lease.id, missing=missing, reason=reason, run_id=env.run_id, run_ids=run_ids)
        if not stored.accepted:
            logger.warning("the gap for section %s of run %s was refused", key, env.run_id)
        return reason, 0

    if not run_ids:
        return await gap(STAFF_TEXT, NO_RUNS_REASON)
    chosen = [runs[run_id] for run_id in run_ids if run_id in runs]
    if not any(run.status in WRITABLE_STATUSES for run in chosen):
        return await gap(RESULTS_MISSING, NOT_FINISHED_REASON.format(reasons=_not_finished(run_ids, runs)))
    listed = ", ".join(run_ids)
    artifacts = await _describe(desk, chosen, f"section {key}", env.run_id)
    printed = await _printed(env.context, chosen, f"section {key}", env.run_id)
    shown = [(a.title, elsewhere[i]) for i, a in artifacts.items() if i in elsewhere]
    artifacts = {i: a for i, a in artifacts.items() if i not in elsewhere}
    failures: tuple[str, ...] = ()
    for attempt in (1, 2):
        prompt = writer_prompt(
            document_title, others, title, guidance, chosen, failures, artifacts, printed=printed, elsewhere=shown,
            sole=bool(artifacts) and all(i in placed for i in artifacts),
        )
        draft = await draft_section(
            env, prompt, key=key, attempt=attempt, run_ids=[run.run_id for run in chosen], backoff=backoff,
        )
        if draft is None:
            return await gap(WRITER_TEXT, WRITER_FAILED.format(runs=listed))
        # The last attempt keeps typed numbers, marked unverified, rather than leave the section empty.
        proposed = await desk.propose(
            lease.id, draft, base_version=lease.version, run_id=env.run_id, run_ids=run_ids, flag_numbers=attempt == 2,
        )
        if proposed.accepted:
            if proposed.flagged:
                await _record_flags(env, key, attempt, proposed.flagged)
            return None, proposed.flagged
        failures = proposed.failures
        await _record_refusal(env, key, attempt, failures)
    return await gap(WRITER_TEXT, WRITER_REFUSED.format(runs=listed))


async def _describe(desk: DocumentDesk, chosen: Sequence[Evidence], what: str, run_id: str) -> Mapping[str, DeskArtifact]:
    """The chosen runs' charts and tables as the desk describes them, for ``what``; empty when the desk cannot."""
    ids = list(dict.fromkeys(i for run in chosen for i in run.result.charts))
    if not ids:
        return {}
    try:
        return await desk.describe(ids)
    except Exception as exc:
        # The type name only: an exception's text can carry values or secrets.
        logger.warning("the figures for %s of run %s could not be described: %s", what, run_id, type(exc).__name__)
        return {}


async def _printed(context: RunContext, chosen: Sequence[Evidence], what: str, run_id: str) -> Printed:
    """The chosen runs' findings as they will print, for ``what``; empty when the handles cannot be read."""
    try:
        return await printed_findings(context, chosen)
    except Exception as exc:
        # The type name only: an exception's text can carry values or secrets.
        logger.warning("the findings for %s of run %s could not be printed: %s", what, run_id, type(exc).__name__)
        return {}


async def _record_refusal(env: RunEnv, key: str, attempt: int, failures: Sequence[str]) -> None:
    """An ``agent`` entry of step ``CHECK_STEP`` holding why the desk refused a draft, as many failures as fit."""
    shown = [cut_text(" ".join(f.split()), _FAILURE_CHARS) for f in failures[:_RECORDED_FAILURES]]
    while shown and not fits({"failures": shown, "count": len(failures)}):
        shown.pop()
    params = {"section": key, "attempt": attempt}
    async with env.recorder.step(kind="agent", step=CHECK_STEP, params=params) as scope:
        scope.result = {"accepted": False, "count": len(failures), "failures": shown}


async def _record_flags(env: RunEnv, key: str, attempt: int, flagged: int) -> None:
    """An ``agent`` entry of step ``CHECK_STEP``: the draft was stored with typed numbers marked unverified."""
    async with env.recorder.step(kind="agent", step=CHECK_STEP, params={"section": key, "attempt": attempt}) as scope:
        scope.result = {"accepted": True, "flagged": flagged}


def _not_finished(run_ids: Sequence[str], runs: Mapping[str, Evidence]) -> str:
    said: list[str] = []
    for run_id in run_ids:
        run = runs.get(run_id)
        if run is None:
            said.append(RESULT_GONE)
            continue
        result = run.result
        reason = result.reason or next((g.reason for g in result.gaps), None)
        said.append(" ".join(reason.split()) if reason else RUN_ENDED.format(run_id=run_id, status=run.status))
    return "; ".join(dict.fromkeys(said))


# Finishing


def _ended(run_id: str, status: ResultStatus, reason: str) -> Result:
    return Result(status=status, mode=MODE, trace_id=run_id, reason=reason)


async def _save(context: RunContext, result: Result) -> None:
    """Save the run's result. A failure is logged, not raised, so it never hides the run's own outcome."""
    try:
        await context.storage.results.put(context.identity.user_id, result)
    except Exception as exc:
        # The type name only: an exception's text can carry values or secrets.
        logger.error("the result of document run %s could not be saved: %s", result.trace_id, type(exc).__name__)


def _marked_cancelled(saved: Result) -> Result:
    return Result.model_validate(
        {**saved.model_dump(), "status": "cancelled", "reason": CANCELLED_REASON, "question": None}
    )


async def _finish(context: RunContext, result: Result) -> Result:
    """Save ``result`` and finish its run with its status. A run cancelled meanwhile keeps a cancelled result."""
    traces, user_id = context.storage.traces, context.identity.user_id
    if (await traces.get_run(user_id, result.trace_id)).status not in _TERMINAL:
        await _save(context, result)
    try:
        await traces.finish_run(user_id, result.trace_id, cast(RunStatus, result.status), context.clock.now())
    except RunClosed as closed:
        if closed.status != "cancelled":
            raise
        cancelled = _marked_cancelled(result)
        await _save(context, cancelled)
        return cancelled
    return result


async def _close(context: RunContext, result: Result) -> None:
    """Save ``result`` and finish its run, unless it is finished already; shielded from a cancellation."""
    traces, user_id = context.storage.traces, context.identity.user_id

    async def closing() -> None:
        if (await traces.get_run(user_id, result.trace_id)).status in _TERMINAL:
            return
        await _save(context, result)
        await traces.finish_run(user_id, result.trace_id, cast(RunStatus, result.status), context.clock.now())

    try:
        await asyncio.shield(closing())
    except RunClosed:
        pass


async def _guarded(context: RunContext, run_id: str, body: Callable[[], Awaitable[Result]]) -> Result:
    """Run ``body`` so the run always finishes, and say so with its ``finished`` progress line.
    A cancelled task finishes the run as cancelled; anything unexpected fails it with fixed wording."""
    try:
        result = await body()
    except asyncio.CancelledError:
        await _close(context, _ended(run_id, "cancelled", CANCELLED_REASON))
        raise
    except Exception as exc:
        cancelled = isinstance(exc, RunClosed) and exc.status == "cancelled"
        if cancelled:
            try:
                result = _marked_cancelled(await context.storage.results.get(context.identity.user_id, run_id))
            except Exception:
                result = _ended(run_id, "cancelled", CANCELLED_REASON)
            await _save(context, result)
        else:
            # The type name only: an exception's text can carry values or secrets.
            logger.error("document run %s hit an internal error: %s", run_id, type(exc).__name__)
            result = _ended(run_id, "failed", INTERNAL_REASON)
            await _close(context, result)
    report_finished(context.events, run_id, result.status)
    return result
