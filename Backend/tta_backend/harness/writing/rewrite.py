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
from dataclasses import dataclass

from tta_backend.harness.models import DEFAULT_BACKOFF, Backoff
from tta_backend.harness.results import Result
from tta_backend.harness.run_context import RunContext
from tta_backend.harness.trace import Run, new_run_id
from tta_backend.harness.workflows.runner import EnvFactory
from tta_backend.harness.writing.evidence import REWRITE_STEP, WRITABLE_STATUSES, evidence_for
from tta_backend.harness.writing.port import SectionBusy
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
    wanted = tuple(dict.fromkeys((*brief.run_ids, *ask.run_ids)))
    if not wanted:
        raise RewriteRefused(NO_RESULTS)
    chosen = [run for run in await evidence_for(context, wanted) if run.status in WRITABLE_STATUSES]
    if not chosen:
        raise RewriteRefused(NOT_FINISHED)
    # The section's runs stay its runs; a fetched run joins them once the writer could draw on it.
    kept = tuple(dict.fromkeys((*brief.run_ids, *(run.run_id for run in chosen))))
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
            artifacts = await _describe(desk, chosen, f"section {brief.key}", run_id)
            printed = await _printed(context, chosen, f"section {brief.key}", run_id)
            failures: tuple[str, ...] = ()
            for attempt in (1, 2):
                prompt = writer_prompt(
                    brief.document_title, brief.other_titles, brief.title, brief.guidance, chosen, failures,
                    artifacts, revising, printed,
                )
                draft = await draft_section(
                    env, prompt, key=brief.key, attempt=attempt, run_ids=[run.run_id for run in chosen],
                    backoff=backoff,
                )
                if draft is None:
                    outcome.reason = WRITER_FAILED
                    return await _finish(context, _ended(run_id, "failed", WRITER_FAILED))
                proposed = await desk.suggest(
                    ask.section_id, draft, base_version=lease.version, run_id=run_id, run_ids=kept,
                    comment_id=ask.comment_id, flag_numbers=attempt == 2,
                )
                if proposed.accepted:
                    outcome.suggestion_id, outcome.flagged = proposed.revision_id, proposed.flagged
                    if proposed.flagged:
                        await _record_flags(env, brief.key, attempt, proposed.flagged)
                    return await _finish(context, Result(
                        status="done", mode=MODE, documents=(brief.document_id,), trace_id=run_id,
                    ))
                failures = proposed.failures
                await _record_refusal(env, brief.key, attempt, failures)
            outcome.reason = WRITER_REFUSED
            return await _finish(context, _ended(run_id, "failed", WRITER_REFUSED))

        result = await _guarded(context, run_id, body)
    finally:
        await _release(desk, ask.section_id, run_id)
    if result.status != "done" or outcome.suggestion_id is None:
        return Rewritten(run_id=run_id, suggestion_id=None, reason=outcome.reason or result.reason)
    return Rewritten(run_id=run_id, suggestion_id=outcome.suggestion_id, flagged=outcome.flagged)
