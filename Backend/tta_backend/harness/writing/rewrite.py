"""Rewriting one section from a person's comment: a short run whose draft is kept as a suggestion.

``rewrite_section(context, build_env, ask)`` reads the section through the
desk, gives the writer its current text and guidance, the comment and the results of the
runs it was written from and of any started for the comment, and proposes the draft as a suggestion answering the
comment. The section's text does not change until a person accepts it, and no
other section is read or written. The draft goes through the same checks as
any writer's, refused once with the failures and then kept with typed numbers
marked unverified, as when the section was first written.

RewriteRefused, before any run starts or the section is leased, when there is
no desk, no such section, no results it was written from that finished, or the
section is held by a person or another run. Otherwise a run is recorded in the
conversation the context names, its first entry of step ``REWRITE_STEP``.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tta_backend.harness.models import DEFAULT_BACKOFF, Backoff
from tta_backend.harness.results import Result
from tta_backend.harness.run_context import RunContext, RunEnv
from tta_backend.harness.trace import Run, new_run_id
from tta_backend.harness.workflows.runner import EnvFactory
from tta_backend.harness.writing.evidence import REWRITE_STEP, WRITABLE_STATUSES, Evidence, evidence_for
from tta_backend.harness.writing.port import DeskBrief, DocumentDesk, SectionBusy
from tta_backend.harness.writing.recording import cut_text
from tta_backend.harness.writing.run import (
    LEASE_SECONDS,
    MODE,
    NO_DESK,
    _describe,
    _ended,
    _finish,
    _guarded,
    _printed,
    _record_flags,
    _record_refusal,
    _release,
)
from tta_backend.harness.writing.writer import Revising, draft_section, writer_prompt

logger = logging.getLogger(__name__)

REWRITE_STAGE = "document.rewrite"
_RECORDED_COMMENT_CHARS = 1000

NO_SECTION = "That section is not in any of your documents."
NO_RESULTS = (
    "This section has no results to write from, so it cannot be rewritten; write it by hand, or ask for the report "
    "again in chat."
)
NOT_FINISHED = "None of the results this section was written from finished, so it cannot be rewritten."
BUSY = "This section is being written or edited right now; try again once that is done."
WRITER_FAILED = "The writer could not be reached, so no suggestion was made. The section is unchanged."
WRITER_REFUSED = (
    "The writer's text was refused twice by the document checks, so no suggestion was made. The section is unchanged."
)


class RewriteRefused(Exception):
    """No rewrite was started; ``reason`` is fixed wording."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class RewriteAsk:
    section_id: str
    comment_id: str
    comment: str
    quote: str | None = None
    category: str | None = None
    # Runs started for this comment, written from beside the section's own.
    run_ids: tuple[str, ...] = ()
    # What was asked for this comment but could not be fetched, in plain words.
    unavailable: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rewritten:
    run_id: str
    # The suggestion's revision id; None when no suggestion was made, and ``reason`` says why.
    suggestion_id: str | None
    reason: str | None = None
    # Typed numbers the suggestion holds marked unverified.
    flagged: int = 0


@dataclass
class _Outcome:
    suggestion_id: str | None = None
    reason: str | None = None
    flagged: int = 0


async def rewrite_section(
    context: RunContext, build_env: EnvFactory, ask: RewriteAsk, *, backoff: Backoff = DEFAULT_BACKOFF,
) -> Rewritten:
    desk = context.documents
    if desk is None:
        raise RewriteRefused(NO_DESK)
    brief = await desk.brief(ask.section_id)
    if brief is None:
        raise RewriteRefused(NO_SECTION)
    if not (brief.run_ids or ask.run_ids):
        raise RewriteRefused(NO_RESULTS)
    chosen, kept = await rewrite_evidence(context, brief.run_ids, ask.run_ids)
    if not chosen:
        raise RewriteRefused(NOT_FINISHED)
    run_id = new_run_id()
    try:
        lease = await desk.claim(ask.section_id, run_id=run_id, seconds=LEASE_SECONDS)
    except SectionBusy:
        raise RewriteRefused(BUSY) from None
    if lease.version != brief.version:
        # Written again between the read and the lease; the brief is of a text no longer current.
        await _release(desk, ask.section_id, run_id)
        raise RewriteRefused(BUSY)
    identity = context.identity
    outcome = _Outcome()
    try:
        await context.storage.traces.start_run(Run(
            id=run_id, user_id=identity.user_id, conversation_id=identity.conversation_id,
            mode=MODE, started=context.clock.now(),
        ))

        async def body() -> Result:
            env = await build_env(context, run_id)
            context.events.progress(
                f"Rewriting section: {brief.title}", stage=REWRITE_STAGE,
                detail={"key": brief.key, "title": brief.title}, run_id=run_id,
            )
            params = {
                "section": brief.key,
                "comment": cut_text(ask.comment, _RECORDED_COMMENT_CHARS),
                "quote": cut_text(ask.quote, _RECORDED_COMMENT_CHARS) if ask.quote else None,
                "category": ask.category,
                "fetched": list(ask.run_ids),
            }
            async with env.recorder.step(kind="agent", step=REWRITE_STEP, params=params) as scope:
                scope.result = {"runs": len(chosen)}
            revising = Revising(
                current=brief.current, comment=ask.comment, quote=ask.quote, category=ask.category,
                unavailable=ask.unavailable, persons_blocks=brief.persons_blocks,
            )
            made = await suggest_rewrite(
                env, desk, brief, section_id=ask.section_id, base_version=lease.version, chosen=chosen, kept=kept,
                revising=revising, comment_id=ask.comment_id, backoff=backoff,
            )
            if not made.accepted:
                outcome.reason = WRITER_FAILED if made.failed == "writer" else WRITER_REFUSED
                return await _finish(context, _ended(run_id, "failed", outcome.reason))
            outcome.suggestion_id, outcome.flagged = made.revision_id, made.flagged
            return await _finish(context, Result(
                status="done", mode=MODE, documents=(brief.document_id,), trace_id=run_id,
            ))

        result = await _guarded(context, run_id, body)
    finally:
        await _release(desk, ask.section_id, run_id)
    if result.status != "done" or outcome.suggestion_id is None:
        return Rewritten(run_id=run_id, suggestion_id=None, reason=outcome.reason or result.reason)
    return Rewritten(run_id=run_id, suggestion_id=outcome.suggestion_id, flagged=outcome.flagged)


@dataclass(frozen=True)
class Suggestion:
    """What came of writing a section again as a suggestion."""

    accepted: bool
    revision_id: str | None = None
    # Typed numbers the suggestion holds marked unverified.
    flagged: int = 0
    # Why none was kept: "writer" when no model gave a draft, "refused" when the checks refused two.
    failed: Literal["writer", "refused"] | None = None


async def rewrite_evidence(
    context: RunContext, own: Sequence[str], extra: Sequence[str],
) -> tuple[tuple[Evidence, ...], tuple[str, ...]]:
    """The finished runs a rewrite writes from, of the section's own runs and ``extra``, and the runs its
    suggestion cites: the section's runs stay its runs, and an extra run joins them once the writer could draw on it."""
    wanted = tuple(dict.fromkeys((*own, *extra)))
    found = await evidence_for(context, wanted) if wanted else ()
    chosen = tuple(run for run in found if run.status in WRITABLE_STATUSES)
    kept = tuple(dict.fromkeys((*own, *(run.run_id for run in chosen))))
    return chosen, kept


async def suggest_rewrite(
    env: RunEnv,
    desk: DocumentDesk,
    brief: DeskBrief,
    *,
    section_id: str,
    base_version: int,
    chosen: Sequence[Evidence],
    kept: Sequence[str],
    revising: Revising,
    comment_id: str | None,
    backoff: Backoff,
    title: str | None = None,
) -> Suggestion:
    """Have the writer write the leased section again from ``chosen`` and keep the draft as a suggestion citing
    ``kept``. A refused draft is written again once with the failures, and that one keeps typed numbers marked
    unverified. ``title`` is the heading the writer is told, the section's own when None."""
    artifacts = await _describe(desk, chosen, f"section {brief.key}", env.run_id)
    printed = await _printed(env.context, chosen, f"section {brief.key}", env.run_id)
    failures: tuple[str, ...] = ()
    for attempt in (1, 2):
        prompt = writer_prompt(
            brief.document_title, brief.other_titles, title or brief.title, brief.guidance, chosen, failures,
            artifacts, revising, printed,
        )
        draft = await draft_section(
            env, prompt, key=brief.key, attempt=attempt, run_ids=[run.run_id for run in chosen], backoff=backoff,
        )
        if draft is None:
            return Suggestion(accepted=False, failed="writer")
        proposed = await desk.suggest(
            section_id, draft, base_version=base_version, run_id=env.run_id, run_ids=kept,
            comment_id=comment_id, flag_numbers=attempt == 2,
        )
        if proposed.accepted:
            if proposed.flagged:
                await _record_flags(env, brief.key, attempt, proposed.flagged)
            return Suggestion(accepted=True, revision_id=proposed.revision_id, flagged=proposed.flagged)
        failures = proposed.failures
        await _record_refusal(env, brief.key, attempt, failures)
    return Suggestion(accepted=False, failed="refused")
