"""Consistency reviews of a document, each started by a person, in the background.

A review reads every written section as the page prints it, and one reviewer
call, recorded as a run in the conversation the document's runs belong to,
finds statements that cannot both be true, in two sections or within one. Code
checks what it returns, skips what an earlier review of the document already
raised, and keeps at most MAX_KEPT. Conflicts on a section that changed while
the review ran are left out too, and the review's reason says how many were
left out and why.

Each conflict left becomes a reviewer comment on the section that should
change, or on both when the reviewer could not tell. A section's conflicts
that can be fixed share one comment, and a text-only rewrite of that comment
drafts the fix as a suggestion; any other conflict gets a comment of its own
saying why no fix was drafted.

A running review touches its row every ``heartbeat_seconds``; one left
untouched for STALE_AFTER, whose process has gone, is failed the next time
reviews are listed or one is started. Comments a review left stay whatever
becomes of it.
"""
from __future__ import annotations

import asyncio
import dataclasses
import datetime
import logging
import weakref
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

from tta_backend.documents.model import (
    MAX_COMMENT_CHARS,
    MAX_QUOTE_CHARS,
    Comment,
    DocumentNotFound,
    DocumentStore,
    ReviewClosed,
    ReviewConflict,
    ReviewJob,
    ReviewNotFound,
    Revision,
    RewriteBusy,
    Section,
    SectionNotFound,
)
from tta_backend.documents.resolve import RenderReader, StoresReader
from tta_backend.documents.review_text import PrintedSection, printed_sections
from tta_backend.harness.handles.payloads import PayloadStore
from tta_backend.harness.models import DEFAULT_BACKOFF, Backoff
from tta_backend.harness.results import Result
from tta_backend.harness.run_context import RunContext
from tta_backend.harness.trace import Run, RunNotFound, new_run_id
from tta_backend.harness.workflows.runner import EnvFactory
from tta_backend.harness.writing.consistency import (
    MAX_KEPT,
    Decision,
    Found,
    OpenConflict,
    LeftOut,
    Reviewed,
    ReviewedSection,
    decide,
    find_conflicts,
)
from tta_backend.harness.writing.run import MODE, _ended, _finish, _guarded
from tta_backend.infrastructure.llm_usage import charged_to
from tta_backend.services import section_rewrite
from tta_backend.services.artifact_store import artifact_store
from tta_backend.services.harness_chat import HarnessChat
from tta_backend.utils.streaming import get_call_budget, user_id_context

logger = logging.getLogger(__name__)

STALE_AFTER = datetime.timedelta(minutes=2)
REVIEW_STAGE = "document.review"
# Longest quote of either side a comment's body repeats.
_BODY_QUOTE_CHARS = 300

NO_CONVERSATION = "No chat holds the results this document was written from any more, so it cannot be reviewed."
TOO_FEW = "No section is written yet, so there was nothing to review."
REVIEWER_FAILED = "The reviewer could not be reached, so nothing was checked. The document is unchanged."
GONE = "The app stopped before this review finished; start it again. Any comments it left stay."
FAILED = "The review stopped on an internal error. Any comments it left stay."
ENDED = "This review has already ended."
MOVED = "{count} disagreement{s} left out because a section changed during the review; review again to check."
UNMATCHED = "{count} disagreement{s} left out because the reviewer's quotes could not be matched to the text."
ALREADY_RAISED = "{count} disagreement{s} already raised by an earlier review."
OVER_LIMIT = "{count} disagreement{s} left for the next review, which raises at most {limit} at a time."
NO_RESULTS_NOTE = "This section has no results to write from, so no fix was drafted."
FIX_BUSY_NOTE = "This section already has a rewrite under way, so no fix was drafted."
FIX_REFUSED_NOTE = "No fix was drafted: {reason}"
FIX_FAILED_NOTE = "The fix could not be started."


class ReviewUnavailable(Exception):
    """The host keeps no documents."""


class ReviewGone(Exception):
    """No such document or review, or another user's."""


class ReviewRefusedNow(Exception):
    """The request was not taken; ``reason`` is fixed wording."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def _cut(text: str, limit: int) -> str:
    text = text.replace("\x00", "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _were(count: int) -> dict[str, object]:
    return {"count": count, "s": " was" if count == 1 else "s were"}


def left_out_reason(left_out: Mapping[int, LeftOut], moved: int) -> str | None:
    """What a review says about the disagreements it did not raise; None when it raised all it was given."""
    unmatched = sum(1 for why in left_out.values() if why in ("unknown_section", "quote_not_found", "same_statement"))
    already = sum(1 for why in left_out.values() if why == "raised_before")
    over = sum(1 for why in left_out.values() if why == "over_limit")
    parts = [
        UNMATCHED.format(**_were(unmatched)) if unmatched else None,
        ALREADY_RAISED.format(**_were(already)) if already else None,
        OVER_LIMIT.format(**_were(over), limit=MAX_KEPT) if over else None,
        MOVED.format(**_were(moved)) if moved else None,
    ]
    return " ".join(p for p in parts if p) or None


def _said(found: Found, target: str, titles: Mapping[str, str], quote_chars: int = _BODY_QUOTE_CHARS) -> str:
    """What the two sides say and why both cannot be true, from ``target``'s side."""
    this, that, other = found.sides(target)
    where = "it also says" if found.within else f'the "{titles[other]}" section says'
    return f'This section says "{_cut(this, quote_chars)}", but {where} "{_cut(that, quote_chars)}". {_sentence(found.reason)}'


def _agree(found: Found, target: str, titles: Mapping[str, str]) -> str:
    """The closing line of a comment whose fix is drafted."""
    if found.within:
        return f' Make "{_cut(found.sides(target)[0], _BODY_QUOTE_CHARS)}" agree with the rest of the section.'
    return f' Make this section agree with the "{titles[found.other_of(target)]}" section.'


def comment_body(found: Sequence[Found], target: str, titles: Mapping[str, str], note: str | None) -> str:
    """A reviewer comment on ``target`` for one conflict, or for several it should be fixed for; ``note`` says
    why no fix was drafted."""
    if len(found) == 1:
        body = _said(found[0], target, titles)
        if note is None:
            body += _agree(found[0], target, titles)
    else:
        head = "Statements in this section disagree with others. Make them agree:"
        # Each conflict gets an equal share, so none is cut off the end and left without a fix.
        room = (MAX_COMMENT_CHARS - len(head)) // len(found) - 1
        quote_chars = min(_BODY_QUOTE_CHARS, max(40, room // 4))
        body = "\n".join([head, *(_cut(f"- {_said(f, target, titles, quote_chars)}", room) for f in found)])
    if note is not None:
        body += f" {note}"
    return _cut(body, MAX_COMMENT_CHARS)


@dataclass
class _Comment:
    """A comment to leave on one section, and the review's conflicts it stands for."""

    key: str
    found: list[Found]
    note: str | None
    records: list[int] = field(default_factory=list)

    @property
    def fix(self) -> bool:
        return self.note is None


class ReviewJobs:
    """Starts and stops the consistency reviews of one chat host, each as a task of this process."""

    def __init__(
        self, chat: HarnessChat, *, heartbeat_seconds: float = 30.0, reader: RenderReader | None = None,
        rewrites: section_rewrite.RewriteJobs | None = None, backoff: Backoff = DEFAULT_BACKOFF,
    ) -> None:
        self._chat = chat
        self._backoff = backoff
        self._heartbeat_seconds = heartbeat_seconds
        self._reader = reader
        self._rewrites = rewrites
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def _store(self) -> DocumentStore:
        store = self._chat.document_store
        if store is None or self._chat.documents is None:
            raise ReviewUnavailable()
        return store

    def _render_reader(self) -> RenderReader:
        if self._reader is not None:
            return self._reader
        chat = self._chat
        payloads = PayloadStore(chat.payload_root) if chat.payload_root is not None else None
        return StoresReader(chat.stores, chat.chart_service, artifact_store, payloads)

    def _rewrite_jobs(self) -> section_rewrite.RewriteJobs:
        return self._rewrites or section_rewrite.jobs_for(self._chat)

    async def _sweep(self, store: DocumentStore) -> None:
        await store.stop_stale_reviews(GONE, before=_utcnow() - STALE_AFTER)

    async def reviews(self, user_id: str, document_id: str) -> list[ReviewJob]:
        """The document's reviews, oldest first, with any whose process has gone marked failed. Raises
        ReviewGone for another user's document."""
        store = self._store()
        await self._sweep(store)
        try:
            return await store.reviews(user_id, document_id)
        except DocumentNotFound:
            raise ReviewGone() from None

    async def _conversation(self, store: DocumentStore, user_id: str, document_id: str) -> str | None:
        """The conversation of the first of the sections' runs still kept."""
        revisions = await store.current_revisions(user_id, document_id)
        for run_id in dict.fromkeys(i for r in revisions.values() for i in r.run_ids):
            try:
                return (await self._chat.stores.traces.get_run(user_id, run_id)).conversation_id
            except RunNotFound:
                continue
        return None

    async def start(self, user_id: str, document_id: str) -> ReviewJob:
        """Start reviewing the document in the background. Raises ReviewUnavailable, ReviewGone, or ReviewBusy
        when the document has a review under way."""
        store = self._store()
        try:
            await store.get_document(user_id, document_id)
        except DocumentNotFound:
            raise ReviewGone() from None
        await self._sweep(store)
        job = await store.start_review(user_id, document_id)
        if not await store.current_revisions(user_id, document_id):
            return await store.update_review(user_id, job.id, "done", reason=TOO_FEW)
        conversation = await self._conversation(store, user_id, document_id)
        if conversation is None:
            return await store.update_review(user_id, job.id, "failed", reason=NO_CONVERSATION)
        task = asyncio.create_task(self._drive(job, conversation))
        self._tasks[job.id] = task
        return job

    async def cancel(self, user_id: str, document_id: str, review_id: str) -> ReviewJob:
        """Stop a review under way; comments and rewrites it has started stay. Raises ReviewGone or
        ReviewRefusedNow."""
        store = self._store()
        try:
            job = await store.get_review(user_id, review_id)
        except ReviewNotFound:
            raise ReviewGone() from None
        if job.document_id != document_id:
            raise ReviewGone()
        try:
            job = await store.update_review(user_id, job.id, "cancelled", reason=job.reason)
        except ReviewClosed:
            raise ReviewRefusedNow(ENDED) from None
        task = self._tasks.pop(job.id, None)
        if task is not None:
            task.cancel()
        return job

    async def close(self) -> None:
        """Stop this process's reviews, as the app shuts down."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _beat(self, store: DocumentStore, job: ReviewJob) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_seconds)
            try:
                await store.touch_review(job.user_id, job.id)
            except Exception as exc:
                logger.warning("a review's heartbeat was not saved: %s", type(exc).__name__)

    async def _end(self, store: DocumentStore, job: ReviewJob, reason: str) -> None:
        try:
            await store.update_review(job.user_id, job.id, "failed", reason=reason)
        except (ReviewClosed, ReviewNotFound):
            pass

    async def _drive(self, job: ReviewJob, conversation: str) -> None:
        store = self._store()
        context, ports = self._chat.quiet_context(conversation, job.user_id)
        heartbeat = asyncio.create_task(self._beat(store, job))
        try:
            with user_id_context(job.user_id), charged_to("review"):
                get_call_budget()
                await self._steps(store, context, ports.build_env, job)
        except ReviewClosed:
            # Cancelled by the person meanwhile.
            pass
        except asyncio.CancelledError:
            # A person's cancel has already ended it; a shutdown leaves it failed.
            await asyncio.shield(self._end(store, job, GONE))
            raise
        except Exception as exc:
            logger.error("a consistency review stopped on an internal error: %s", type(exc).__name__)
            await self._end(store, job, FAILED)
        finally:
            heartbeat.cancel()
            if self._tasks.get(job.id) is asyncio.current_task():
                del self._tasks[job.id]

    async def _steps(self, store: DocumentStore, context: RunContext, build_env: EnvFactory, job: ReviewJob) -> None:
        user_id, document_id = job.user_id, job.document_id
        document = await store.get_document(user_id, document_id)
        sections = await store.sections(user_id, document_id)
        revisions = await store.current_revisions(user_id, document_id)
        printed = await printed_sections(sections, revisions, user_id=user_id, reader=self._render_reader())
        versions = {p.section_id: p.version for p in printed}
        if not printed:
            await store.update_review(user_id, job.id, "done", versions=versions, reason=TOO_FEW)
            return
        earlier = [r for r in await store.reviews(user_id, document_id) if r.id != job.id]
        reviewed = _reviewed(printed, next((r for r in reversed(earlier) if r.status == "done"), None))
        raised = {c.fingerprint for r in earlier for c in r.conflicts}
        still_open = _open_conflicts(earlier, await store.comments(user_id, document_id), printed)
        raised_pairs = _earlier_pairs(earlier, printed)

        run_id = new_run_id()
        # Saved first, so a review cancelled meanwhile never opens a run that nothing finishes.
        await store.update_review(user_id, job.id, "reviewing", run_id=run_id, versions=versions)
        await context.storage.traces.start_run(Run(
            id=run_id, user_id=user_id, conversation_id=context.identity.conversation_id, mode=MODE,
            started=context.clock.now(),
        ))
        answer = await self._ask(
            context, build_env, run_id, document.title, document_id, reviewed, still_open, raised, raised_pairs,
        )
        if answer is None:
            await store.update_review(user_id, job.id, "failed", reason=REVIEWER_FAILED)
            return

        found = list(answer.kept)
        now_sections = {s.id: s for s in await store.sections(user_id, document_id)}
        moved = {i for i, v in versions.items() if i not in now_sections or now_sections[i].version != v}
        by_key = {p.key: p for p in printed}
        left = [f for f in found if not {by_key[f.section].section_id, by_key[f.other_section].section_id} & moved]
        reason = left_out_reason(answer.left_out, len(found) - len(left))

        now_revisions = await store.current_revisions(user_id, document_id)
        held = {p.key for p in printed if p.section_id in now_sections and _held(now_sections[p.section_id])}
        without_results = {p.key for p in printed if not _has_results(now_revisions.get(p.section_id))}
        records: list[ReviewConflict] = []
        planned = _plan(left, reviewed, held, without_results, by_key, records)
        titles = {p.key: p.title for p in printed}

        for item in planned:
            body = comment_body(item.found, item.key, titles, item.note)
            quote = _cut(item.found[0].sides(item.key)[0], MAX_QUOTE_CHARS) if len(item.found) == 1 else None
            try:
                comment = await store.add_comment(
                    user_id, by_key[item.key].section_id, body=body, quote=quote, category="inconsistent",
                    author_kind="reviewer",
                )
            except SectionNotFound:
                continue
            for index in item.records:
                records[index] = dataclasses.replace(records[index], comment_id=comment.id)
            # Saved as each comment is left, so a cancel keeps what was raised and a later review skips it.
            await store.update_review(user_id, job.id, "reviewing", conflicts=_raised(records), reason=reason)
            if item.fix:
                rewrite_id, note = await self._fix(user_id, document_id, comment.id)
                for index in item.records:
                    records[index] = dataclasses.replace(records[index], rewrite_id=rewrite_id, note=note)
        await store.update_review(user_id, job.id, "done", conflicts=_raised(records), reason=reason)

    async def _ask(
        self, context: RunContext, build_env: EnvFactory, run_id: str, title: str, document_id: str,
        reviewed: Sequence[ReviewedSection], still_open: Sequence[OpenConflict], raised: Collection[str],
        raised_pairs: Sequence[OpenConflict],
    ) -> Reviewed | None:
        """The reviewer's answer, its call recorded in the run ``run_id``; None when no model gave one."""
        answered: list[Reviewed] = []

        async def body() -> Result:
            env = await build_env(context, run_id)
            context.events.progress(
                f"Reviewing document: {title}", stage=REVIEW_STAGE, detail={"document_id": document_id}, run_id=run_id,
            )
            answer = await find_conflicts(
                env, title, reviewed, open_conflicts=still_open, raised=raised, raised_pairs=raised_pairs,
                backoff=self._backoff,
            )
            if answer is None:
                return await _finish(context, _ended(run_id, "failed", REVIEWER_FAILED))
            answered.append(answer)
            return await _finish(context, Result(status="done", mode=MODE, documents=(document_id,), trace_id=run_id))

        result = await _guarded(context, run_id, body)
        return answered[0] if answered and result.status == "done" else None

    async def _fix(self, user_id: str, document_id: str, comment_id: str) -> tuple[str | None, str | None]:
        """Start a text-only rewrite of the comment: its id, or None and a note saying why it was not started."""
        try:
            job = await self._rewrite_jobs().start(user_id, document_id, comment_id, fetch=False)
        except RewriteBusy:
            return None, FIX_BUSY_NOTE
        except section_rewrite.RewriteRefusedNow as refused:
            return None, FIX_REFUSED_NOTE.format(reason=refused.reason)
        except (section_rewrite.RewriteUnavailable, section_rewrite.CommentGone):
            return None, FIX_FAILED_NOTE
        return job.id, None


def _reviewed(printed: Sequence[PrintedSection], last_done: ReviewJob | None) -> list[ReviewedSection]:
    """The sections as the reviewer reads them; each changed unless the latest finished review read it at its
    current version."""
    return [
        ReviewedSection(
            key=p.key, title=p.title,
            changed=last_done is None or last_done.versions.get(p.section_id) != p.version,
            blocks=tuple(b.text for b in p.blocks),
            persons=frozenset(i for i, b in enumerate(p.blocks) if b.persons),
        )
        for p in printed
    ]


def _open_conflicts(
    earlier: Sequence[ReviewJob], comments: Sequence[Comment], printed: Sequence[PrintedSection],
) -> list[OpenConflict]:
    """Conflicts earlier reviews raised whose reviewer comments are still open, newest first, each once; those on
    a section no longer printed are left out."""
    open_ids = {
        c.id for c in comments if c.author_kind == "reviewer" and c.category == "inconsistent" and c.status == "open"
    }
    return _earlier_pairs(earlier, printed, lambda c: c.comment_id in open_ids)


def _earlier_pairs(
    earlier: Sequence[ReviewJob], printed: Sequence[PrintedSection],
    keep: Callable[[ReviewConflict], bool] = lambda c: True,
) -> list[OpenConflict]:
    """Conflicts earlier reviews raised that ``keep`` takes, newest first, each once; those on a section no longer
    printed are left out."""
    keys = {p.section_id: p.key for p in printed}
    out: list[OpenConflict] = []
    seen: set[str] = set()
    for review in reversed(earlier):
        for c in review.conflicts:
            if c.fingerprint in seen or not keep(c):
                continue
            key, other_key = keys.get(c.section_id), keys.get(c.other_section_id)
            if key is None or other_key is None:
                continue
            seen.add(c.fingerprint)
            out.append(OpenConflict(key=key, quote=c.quote, other_key=other_key, other_quote=c.other_quote))
    return out


def _held(section: Section) -> bool:
    """Whether a person has the section locked or a run holds a live lease on it."""
    leased = section.lease_run_id is not None and section.lease_expires_at is not None and (
        section.lease_expires_at > _utcnow()
    )
    return section.locked_by_user is not None or leased


def _has_results(revision: Revision | None) -> bool:
    return revision is not None and bool(revision.run_ids)


def _plan(
    found: Sequence[Found], reviewed: Sequence[ReviewedSection], held: set[str], without_results: set[str],
    by_key: Mapping[str, PrintedSection], records: list[ReviewConflict],
) -> list[_Comment]:
    """The comments to leave, in the reviewer's order: one per section for the conflicts it should be fixed for,
    one each for the rest. ``records`` gets the review's conflicts, one per section commented on."""
    planned: list[_Comment] = []
    fixing: dict[str, _Comment] = {}
    for one in found:
        decision = decide(one, reviewed, held=held)
        if decision.fix and decision.targets[0] in without_results:
            decision = Decision(targets=decision.targets, fix=False, note=NO_RESULTS_NOTE)
        for target in decision.targets:
            this, that, other = one.sides(target)
            records.append(ReviewConflict(
                section_id=by_key[target].section_id, quote=_cut(this, MAX_QUOTE_CHARS),
                other_section_id=by_key[other].section_id, other_quote=_cut(that, MAX_QUOTE_CHARS),
                reason=one.reason, fingerprint=one.fingerprint, note=decision.note,
            ))
            if decision.fix:
                item = fixing.get(target)
                if item is None:
                    item = fixing[target] = _Comment(key=target, found=[], note=None)
                    planned.append(item)
                item.found.append(one)
            else:
                item = _Comment(key=target, found=[one], note=decision.note)
                planned.append(item)
            item.records.append(len(records) - 1)
    return planned


def _raised(records: Sequence[ReviewConflict]) -> list[ReviewConflict]:
    """The conflicts a comment was left for."""
    return [r for r in records if r.comment_id is not None]


_JOBS: weakref.WeakKeyDictionary[HarnessChat, ReviewJobs] = weakref.WeakKeyDictionary()


def jobs_for(chat: HarnessChat) -> ReviewJobs:
    """The reviews of ``chat``, made on first use."""
    jobs = _JOBS.get(chat)
    if jobs is None:
        jobs = _JOBS[chat] = ReviewJobs(chat)
    return jobs


async def close_jobs(chat: HarnessChat | None) -> None:
    """Stop ``chat``'s reviews, as the app shuts down."""
    jobs = _JOBS.pop(chat, None) if chat is not None else None
    if jobs is not None:
        await jobs.close()
