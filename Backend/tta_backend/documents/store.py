"""Document storage: an in-memory store and a Postgres store with the same behaviour.

Every read is scoped by user; another user's rows behave exactly as missing
ones. Bodies are stored as JSON, so callers never alias what is stored.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, get_args

import psycopg.errors
from psycopg.types.json import Jsonb

from tta_backend.documents.model import (
    ACTIVE_REVIEW,
    ACTIVE_REWRITE,
    CHANGE_ANCHOR_GONE,
    CHANGE_ANCHOR_PROPOSED,
    CHANGE_SECTION_BUSY,
    CHANGE_SECTION_GONE,
    MAX_CHANGE_REQUEST_CHARS,
    MAX_COMMENT_CHARS,
    MAX_QUOTE_CHARS,
    AuthorKind,
    ChangeClosed,
    ChangeKind,
    ChangeNotFound,
    ChangeOutOfDate,
    Comment,
    CommentAuthor,
    CommentCategory,
    CommentNotFound,
    Document,
    DocumentChange,
    DocumentNotFound,
    DuplicateSectionKey,
    NotASuggestion,
    Revision,
    RevisionNotFound,
    ReviewBusy,
    ReviewClosed,
    ReviewConflict,
    ReviewJob,
    ReviewNotFound,
    ReviewStatus,
    RewriteBusy,
    RewriteClosed,
    RewriteJob,
    RewriteNotFound,
    RewriteStatus,
    Section,
    SectionChanged,
    SectionLeased,
    SectionLocked,
    SectionNotFound,
    SectionStatus,
    SuggestionStale,
    new_change_id,
    new_comment_id,
    new_document_id,
    new_review_id,
    new_revision_id,
    new_rewrite_id,
    new_section_id,
)
from tta_backend.documents.nodes import SECTION_KEY_PATTERN, GapNode, SectionBody
from tta_backend.harness.database import Connect
from tta_backend.harness.results import ModeKind


_last_now = datetime.datetime.min.replace(tzinfo=datetime.UTC)


def _now() -> datetime.datetime:
    """The current time, strictly later than any this process returned before, so ordering by it is stable."""
    global _last_now
    now = datetime.datetime.now(datetime.UTC)
    if now <= _last_now:
        now = _last_now + datetime.timedelta(microseconds=1)
    _last_now = now
    return now


_AUTHOR_KINDS = frozenset(get_args(AuthorKind))
_COMMENT_AUTHORS = frozenset(get_args(CommentAuthor))
_CATEGORIES = frozenset(get_args(CommentCategory))
_MODES = frozenset(get_args(ModeKind))
_KEY = re.compile(SECTION_KEY_PATTERN)


def _check_string(value: str) -> None:
    # Postgres text and JSONB cannot hold NUL or a lone surrogate; refused in both stores so they agree.
    if "\x00" in value:
        raise ValueError("no string in a document may contain NUL")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("no string in a document may contain a lone surrogate") from None


def _check_text(*values: str | None) -> None:
    for value in values:
        if value is not None:
            _check_string(value)


def _check_json(data: Any) -> None:
    if isinstance(data, str):
        _check_string(data)
    elif isinstance(data, dict):
        for key, value in data.items():
            _check_string(key)
            _check_json(value)
    elif isinstance(data, list | tuple):
        for item in data:
            _check_json(item)


def _check_section(key: str, title: str, min_mode: str) -> None:
    if not _KEY.fullmatch(key):
        raise ValueError(f"a section key must match {SECTION_KEY_PATTERN}: {key!r}")
    if min_mode not in _MODES:
        raise ValueError(f"unknown min_mode: {min_mode!r}")
    _check_text(key, title)


def _check_author(author_kind: str) -> None:
    if author_kind not in _AUTHOR_KINDS:
        raise ValueError(f"unknown author_kind: {author_kind!r}")


def _comment_parts(
    body: str, quote: str | None, category: str | None, author_kind: str,
) -> tuple[str, str | None]:
    """The comment's body and quote, trimmed, with an empty quote as None; ValueError for any part that does not fit."""
    if author_kind not in _COMMENT_AUTHORS:
        raise ValueError(f"unknown comment author_kind: {author_kind!r}")
    if category is not None and category not in _CATEGORIES:
        raise ValueError(f"unknown comment category: {category!r}")
    body = body.strip()
    if not body:
        raise ValueError("a comment needs some text")
    if len(body) > MAX_COMMENT_CHARS:
        raise ValueError(f"a comment holds at most {MAX_COMMENT_CHARS} characters")
    quote = (quote or "").strip() or None
    if quote is not None and len(quote) > MAX_QUOTE_CHARS:
        raise ValueError(f"a quote holds at most {MAX_QUOTE_CHARS} characters")
    _check_text(body, quote)
    return body, quote


_REWRITE_STATUSES = frozenset(get_args(RewriteStatus))
# A process works on these; a person answers a rewrite that is asking.
_STALE_WHEN_QUIET = ("fetching", "waiting", "writing")
_MAX_REWRITE_REASON_CHARS = 4000


def _check_rewrite(
    status: str, run_ids: Sequence[str] | None, question: dict[str, Any] | None, reason: str | None,
) -> None:
    if status not in _REWRITE_STATUSES:
        raise ValueError(f"unknown rewrite status: {status!r}")
    if reason is not None and len(reason) > _MAX_REWRITE_REASON_CHARS:
        raise ValueError(f"a rewrite's reason holds at most {_MAX_REWRITE_REASON_CHARS} characters")
    _check_text(reason, *(run_ids or ()))
    _check_json(question)


def _copied(job: RewriteJob) -> RewriteJob:
    return dataclasses.replace(job, question=json.loads(json.dumps(job.question)) if job.question is not None else None)


_REVIEW_STATUSES = frozenset(get_args(ReviewStatus))
_MAX_REVIEW_REASON_CHARS = 4000
_CONFLICT_FIELDS = tuple(f.name for f in dataclasses.fields(ReviewConflict))


def _check_review(
    status: str, run_id: str | None, versions: Mapping[str, int] | None, conflicts: Sequence[ReviewConflict] | None,
    reason: str | None,
) -> None:
    if status not in _REVIEW_STATUSES:
        raise ValueError(f"unknown review status: {status!r}")
    if reason is not None and len(reason) > _MAX_REVIEW_REASON_CHARS:
        raise ValueError(f"a review's reason holds at most {_MAX_REVIEW_REASON_CHARS} characters")
    for value in (versions or {}).values():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("a review's versions are whole numbers")
    for conflict in conflicts or ():
        if not isinstance(conflict, ReviewConflict):
            raise ValueError("a review's conflicts are ReviewConflict values")
        _check_text(*(getattr(conflict, name) for name in _CONFLICT_FIELDS))
    _check_text(reason, run_id, *(versions or {}))


def _conflict_from_json(data: Mapping[str, Any]) -> ReviewConflict:
    return ReviewConflict(**{name: data[name] for name in _CONFLICT_FIELDS if name in data})


def _review_copy(
    job: ReviewJob, *, versions: Mapping[str, int] | None = None, conflicts: Sequence[ReviewConflict] | None = None,
) -> ReviewJob:
    """The job with its own copy of ``versions`` and the conflicts, so a caller never aliases what is stored."""
    return dataclasses.replace(
        job, versions=dict(job.versions if versions is None else versions),
        conflicts=tuple(job.conflicts if conflicts is None else conflicts),
    )


def _status_for(body: SectionBody, current: SectionStatus) -> SectionStatus:
    """``gap`` for a body that is only gaps, else ``draft``; an empty body is a draft; excluded stays excluded."""
    if current == "excluded":
        return "excluded"
    if body.content and all(isinstance(block, GapNode) for block in body.content):
        return "gap"
    return "draft"


def _clamp_position(position: int | None, count: int) -> int:
    if position is None:
        return count
    return max(0, min(position, count))


_CHANGE_KINDS = frozenset(get_args(ChangeKind))
# A new pending change of one of these kinds replaces the section's older pending one of the same kind.
_REPLACING_KINDS = frozenset({"move", "rename", "remove"})


def _change_parts(
    kind: str, section_id: str, after_section_id: str | None, title: str | None, run_id: str | None, request: str,
) -> tuple[str | None, str | None, str]:
    """The change's anchor, title and request as stored: an anchor only for a move or an add, a title only for a
    rename, the request cut. ValueError for any part that does not fit."""
    if kind not in _CHANGE_KINDS:
        raise ValueError(f"unknown change kind: {kind!r}")
    if kind not in ("move", "add"):
        after_section_id = None
    if kind == "rename":
        title = (title or "").strip()
        if not title:
            raise ValueError("a rename needs a title")
    else:
        title = None
    if after_section_id == section_id:
        raise ValueError("a section cannot be placed after itself")
    request = request[:MAX_CHANGE_REQUEST_CHARS]
    _check_text(section_id, after_section_id, title, run_id, request)
    return after_section_id, title, request


def _out_of_date(
    change: DocumentChange, section: Section | None, anchor: Section | None, *, anchor_proposed: bool,
) -> str | None:
    """Why the change can no longer be applied to the document as it is now; None when it can."""
    if section is None:
        return CHANGE_SECTION_GONE
    if section.locked_by_user is not None:
        return CHANGE_SECTION_BUSY
    if change.kind in ("move", "rename") and section.status == "excluded":
        return CHANGE_SECTION_GONE
    if change.kind == "move" and change.after_section_id is not None:
        if anchor is None:
            return CHANGE_ANCHOR_GONE
        if anchor.status == "excluded":
            return CHANGE_ANCHOR_PROPOSED if anchor_proposed else CHANGE_ANCHOR_GONE
    return None


def _moved(order: Sequence[str], section_id: str, after_section_id: str | None) -> list[str]:
    """Section ids in position order with ``section_id`` directly after ``after_section_id``, or first for None."""
    rest = [s for s in order if s != section_id]
    at = 0 if after_section_id is None else rest.index(after_section_id) + 1
    return [*rest[:at], section_id, *rest[at:]]


def _shown_status(body: SectionBody | None) -> SectionStatus:
    """A hidden section's status once shown: as a commit of its body would set it, ``empty`` with no body."""
    return "empty" if body is None else _status_for(body, "draft")


class InMemoryDocumentStore:
    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._sections: dict[str, Section] = {}
        # Revisions in the order they were added; bodies as JSON text so reads never alias.
        self._revisions: dict[str, Revision] = {}
        self._bodies: dict[str, str] = {}
        # Comments and rewrites in the order they were added.
        self._comments: dict[str, Comment] = {}
        self._rewrites: dict[str, RewriteJob] = {}
        self._reviews: dict[str, ReviewJob] = {}
        # Structural changes in the order they were added.
        self._changes: dict[str, DocumentChange] = {}

    def _document(self, user_id: str, document_id: str) -> Document:
        document = self._documents.get(document_id)
        if document is None or document.user_id != user_id:
            raise DocumentNotFound(document_id)
        return document

    def _section(self, user_id: str, section_id: str) -> Section:
        section = self._sections.get(section_id)
        if section is None:
            raise SectionNotFound(section_id)
        try:
            self._document(user_id, section.document_id)
        except DocumentNotFound:
            raise SectionNotFound(section_id) from None
        return section

    def _revision(self, revision_id: str) -> Revision:
        revision = self._revisions[revision_id]
        return dataclasses.replace(revision, body=SectionBody.model_validate(json.loads(self._bodies[revision_id])))

    def _in_document(self, document_id: str) -> list[Section]:
        return sorted(
            (s for s in self._sections.values() if s.document_id == document_id), key=lambda s: s.position
        )

    async def create_document(
        self, user_id: str, title: str, *, facts: dict[str, Any] | None = None,
        template: str | None = None, template_version: int | None = None,
    ) -> Document:
        if not user_id:
            raise ValueError("a document belongs to a user")
        _check_text(user_id, title, template)
        facts_json = json.loads(json.dumps(facts or {}))
        _check_json(facts_json)
        now = _now()
        document = Document(
            id=new_document_id(), user_id=user_id, title=title, facts=facts_json,
            template=template, template_version=template_version, created_at=now, updated_at=now,
        )
        self._documents[document.id] = document
        return dataclasses.replace(document, facts=json.loads(json.dumps(facts_json)))

    async def get_document(self, user_id: str, document_id: str) -> Document:
        document = self._document(user_id, document_id)
        return dataclasses.replace(document, facts=json.loads(json.dumps(document.facts)))

    async def list_documents(self, user_id: str) -> list[Document]:
        mine = [d for d in self._documents.values() if d.user_id == user_id]
        mine.sort(key=lambda d: d.updated_at, reverse=True)
        return [dataclasses.replace(d, facts=json.loads(json.dumps(d.facts))) for d in mine]

    async def add_section(
        self, user_id: str, document_id: str, *, key: str, title: str,
        min_mode: ModeKind = "exploratory", position: int | None = None, guidance: str = "", hidden: bool = False,
    ) -> Section:
        _check_section(key, title, min_mode)
        _check_text(guidance)
        document = self._document(user_id, document_id)
        existing = self._in_document(document_id)
        if any(s.key == key for s in existing):
            raise DuplicateSectionKey(key)
        at = _clamp_position(position, len(existing))
        for i, other in enumerate(existing):
            self._sections[other.id] = dataclasses.replace(other, position=i if i < at else i + 1)
        section = Section(
            id=new_section_id(), document_id=document_id, key=key, position=at,
            title=title, status="excluded" if hidden else "empty", min_mode=min_mode, guidance=guidance,
        )
        self._sections[section.id] = section
        self._documents[document_id] = dataclasses.replace(document, updated_at=_now())
        return section

    async def get_section(self, user_id: str, section_id: str) -> Section:
        return self._section(user_id, section_id)

    async def sections(self, user_id: str, document_id: str) -> list[Section]:
        self._document(user_id, document_id)
        return self._in_document(document_id)

    async def get_revision(self, user_id: str, revision_id: str) -> Revision:
        revision = self._revisions.get(revision_id)
        if revision is None:
            raise RevisionNotFound(revision_id)
        try:
            self._section(user_id, revision.section_id)
        except SectionNotFound:
            raise RevisionNotFound(revision_id) from None
        return self._revision(revision_id)

    async def revisions(self, user_id: str, section_id: str) -> list[Revision]:
        self._section(user_id, section_id)
        return [self._revision(r.id) for r in self._revisions.values() if r.section_id == section_id]

    async def current_revisions(self, user_id: str, document_id: str) -> dict[str, Revision]:
        self._document(user_id, document_id)
        return {
            s.id: self._revision(s.current_revision)
            for s in self._in_document(document_id)
            if s.current_revision is not None
        }

    async def add_revision(
        self, user_id: str, section_id: str, *, body: SectionBody, base_version: int,
        author_kind: AuthorKind, run_ids: Sequence[str] = (), suggest: bool = False,
        comment_id: str | None = None, commit_only: bool = False,
    ) -> Revision:
        _check_author(author_kind)
        body_json = body.to_json()
        _check_json(body_json)
        _check_text(*run_ids)
        section = self._section(user_id, section_id)
        if comment_id is not None:
            comment = self._comments.get(comment_id)
            if comment is None or comment.section_id != section_id:
                raise CommentNotFound(comment_id)
        if section.locked_by_user is not None and author_kind != "user":
            raise SectionLocked(section_id)
        committed = section.version == base_version and not suggest
        if commit_only and not committed:
            raise SectionChanged(section_id)
        revision = Revision(
            id=new_revision_id(), section_id=section_id,
            version=base_version + 1 if committed else None, base_version=base_version,
            body=body, state="committed" if committed else "suggested", author_kind=author_kind,
            run_ids=tuple(run_ids), user_id=user_id, created_at=_now(), comment_id=comment_id,
        )
        self._revisions[revision.id] = revision
        self._bodies[revision.id] = json.dumps(body_json)
        if committed:
            self._commit(section, revision, revision.created_at)
        return self._revision(revision.id)

    def _commit(self, section: Section, revision: Revision, at: datetime.datetime) -> None:
        """Make ``revision`` the section's current text at the version after the section's, the document updated ``at``."""
        if section.current_revision is not None:
            previous = self._revisions[section.current_revision]
            self._revisions[previous.id] = dataclasses.replace(previous, state="superseded")
        version = section.version + 1
        self._revisions[revision.id] = dataclasses.replace(revision, state="committed", version=version)
        self._sections[section.id] = dataclasses.replace(
            section, current_revision=revision.id, version=version, status=_status_for(revision.body, section.status),
        )
        document = self._documents[section.document_id]
        self._documents[document.id] = dataclasses.replace(document, updated_at=at)

    def _suggestion(self, user_id: str, revision_id: str) -> tuple[Revision, Section]:
        revision = self._revisions.get(revision_id)
        if revision is None:
            raise RevisionNotFound(revision_id)
        try:
            section = self._section(user_id, revision.section_id)
        except SectionNotFound:
            raise RevisionNotFound(revision_id) from None
        if revision.state != "suggested":
            raise NotASuggestion(revision_id, revision.state)
        return self._revision(revision_id), section

    async def suggestions(self, user_id: str, document_id: str) -> list[Revision]:
        self._document(user_id, document_id)
        sections = {s.id for s in self._in_document(document_id)}
        return [
            self._revision(r.id) for r in self._revisions.values()
            if r.section_id in sections and r.state == "suggested"
        ]

    async def accept_suggestion(self, user_id: str, revision_id: str) -> Revision:
        revision, section = self._suggestion(user_id, revision_id)
        if section.version != revision.base_version:
            raise SuggestionStale(revision_id)
        self._commit(section, revision, _now())
        comment = self._comments.get(revision.comment_id) if revision.comment_id is not None else None
        if comment is not None and comment.status == "open":
            self._comments[comment.id] = dataclasses.replace(
                comment, status="resolved", resolved_by_revision=revision_id,
            )
        return self._revision(revision_id)

    async def reject_suggestion(self, user_id: str, revision_id: str) -> Revision:
        revision, _ = self._suggestion(user_id, revision_id)
        self._revisions[revision_id] = dataclasses.replace(self._revisions[revision_id], state="rejected")
        return self._revision(revision_id)

    async def add_comment(
        self, user_id: str, section_id: str, *, body: str, quote: str | None = None,
        category: CommentCategory | None = None, author_kind: CommentAuthor = "user",
    ) -> Comment:
        body, quote = _comment_parts(body, quote, category, author_kind)
        section = self._section(user_id, section_id)
        comment = Comment(
            id=new_comment_id(), section_id=section_id, revision_id=section.current_revision, quote=quote,
            author_kind=author_kind, user_id=user_id, category=category, body=body, status="open",
            resolved_by_revision=None, created_at=_now(),
        )
        self._comments[comment.id] = comment
        return comment

    async def get_comment(self, user_id: str, comment_id: str) -> Comment:
        comment = self._comments.get(comment_id)
        if comment is None:
            raise CommentNotFound(comment_id)
        try:
            self._section(user_id, comment.section_id)
        except SectionNotFound:
            raise CommentNotFound(comment_id) from None
        return comment

    async def comments(self, user_id: str, document_id: str) -> list[Comment]:
        self._document(user_id, document_id)
        sections = {s.id for s in self._in_document(document_id)}
        return [c for c in self._comments.values() if c.section_id in sections]

    async def resolve_comment(self, user_id: str, comment_id: str) -> Comment:
        comment = await self.get_comment(user_id, comment_id)
        if comment.status == "open":
            comment = dataclasses.replace(comment, status="resolved")
            self._comments[comment_id] = comment
        return comment

    def _rewrite(self, user_id: str, rewrite_id: str) -> RewriteJob:
        job = self._rewrites.get(rewrite_id)
        if job is None or job.user_id != user_id:
            raise RewriteNotFound(rewrite_id)
        try:
            self._section(user_id, job.section_id)
        except SectionNotFound:
            raise RewriteNotFound(rewrite_id) from None
        return _copied(job)

    async def start_rewrite(self, user_id: str, comment_id: str) -> RewriteJob:
        comment = await self.get_comment(user_id, comment_id)
        if any(j.section_id == comment.section_id and j.status in ACTIVE_REWRITE for j in self._rewrites.values()):
            raise RewriteBusy(comment.section_id)
        now = _now()
        job = RewriteJob(
            id=new_rewrite_id(), comment_id=comment_id, section_id=comment.section_id, user_id=user_id,
            status="fetching", started_at=now, updated_at=now,
        )
        self._rewrites[job.id] = job
        return _copied(job)

    async def get_rewrite(self, user_id: str, rewrite_id: str) -> RewriteJob:
        return self._rewrite(user_id, rewrite_id)

    async def rewrites(self, user_id: str, document_id: str) -> list[RewriteJob]:
        self._document(user_id, document_id)
        sections = {s.id for s in self._in_document(document_id)}
        return [_copied(j) for j in self._rewrites.values() if j.section_id in sections]

    async def update_rewrite(
        self, user_id: str, rewrite_id: str, status: RewriteStatus, *, run_ids: Sequence[str] | None = None,
        question: dict[str, Any] | None = None, reason: str | None = None, suggestion_id: str | None = None,
        expect: RewriteStatus | None = None,
    ) -> RewriteJob:
        _check_rewrite(status, run_ids, question, reason)
        job = self._rewrite(user_id, rewrite_id)
        if job.status not in ACTIVE_REWRITE or (expect is not None and job.status != expect):
            raise RewriteClosed(rewrite_id, job.status)
        updated = dataclasses.replace(
            job, status=status, run_ids=job.run_ids if run_ids is None else tuple(run_ids),
            question=json.loads(json.dumps(question)) if question is not None else None, reason=reason,
            suggestion_id=suggestion_id, updated_at=_now(),
        )
        self._rewrites[rewrite_id] = updated
        return _copied(updated)

    async def touch_rewrite(self, user_id: str, rewrite_id: str) -> None:
        job = self._rewrite(user_id, rewrite_id)
        if job.status in ACTIVE_REWRITE:
            self._rewrites[rewrite_id] = dataclasses.replace(job, updated_at=_now())

    async def stop_stale_rewrites(self, reason: str, *, before: datetime.datetime) -> int:
        stopped = [j for j in self._rewrites.values() if j.status in _STALE_WHEN_QUIET and j.updated_at < before]
        for job in stopped:
            self._rewrites[job.id] = dataclasses.replace(
                job, status="failed", question=None, reason=reason, updated_at=_now(),
            )
        return len(stopped)

    def _review(self, user_id: str, review_id: str) -> ReviewJob:
        job = self._reviews.get(review_id)
        if job is None or job.user_id != user_id:
            raise ReviewNotFound(review_id)
        try:
            self._document(user_id, job.document_id)
        except DocumentNotFound:
            raise ReviewNotFound(review_id) from None
        return _review_copy(job)

    async def start_review(self, user_id: str, document_id: str) -> ReviewJob:
        self._document(user_id, document_id)
        if any(j.document_id == document_id and j.status in ACTIVE_REVIEW for j in self._reviews.values()):
            raise ReviewBusy(document_id)
        now = _now()
        job = ReviewJob(
            id=new_review_id(), document_id=document_id, user_id=user_id, status="reviewing",
            started_at=now, updated_at=now,
        )
        self._reviews[job.id] = job
        return _review_copy(job)

    async def get_review(self, user_id: str, review_id: str) -> ReviewJob:
        return self._review(user_id, review_id)

    async def reviews(self, user_id: str, document_id: str) -> list[ReviewJob]:
        self._document(user_id, document_id)
        return [_review_copy(j) for j in self._reviews.values() if j.document_id == document_id]

    async def update_review(
        self, user_id: str, review_id: str, status: ReviewStatus, *, run_id: str | None = None,
        versions: Mapping[str, int] | None = None, conflicts: Sequence[ReviewConflict] | None = None,
        reason: str | None = None, expect: ReviewStatus | None = None,
    ) -> ReviewJob:
        _check_review(status, run_id, versions, conflicts, reason)
        job = self._review(user_id, review_id)
        if job.status not in ACTIVE_REVIEW or (expect is not None and job.status != expect):
            raise ReviewClosed(review_id, job.status)
        updated = dataclasses.replace(
            _review_copy(job, versions=versions, conflicts=conflicts), status=status,
            run_id=job.run_id if run_id is None else run_id, reason=reason, updated_at=_now(),
        )
        self._reviews[review_id] = updated
        return _review_copy(updated)

    async def touch_review(self, user_id: str, review_id: str) -> None:
        job = self._review(user_id, review_id)
        if job.status in ACTIVE_REVIEW:
            self._reviews[review_id] = dataclasses.replace(job, updated_at=_now())

    async def stop_stale_reviews(self, reason: str, *, before: datetime.datetime) -> int:
        stopped = [j for j in self._reviews.values() if j.status in ACTIVE_REVIEW and j.updated_at < before]
        for job in stopped:
            self._reviews[job.id] = dataclasses.replace(job, status="failed", reason=reason, updated_at=_now())
        return len(stopped)

    async def add_change(
        self, user_id: str, document_id: str, *, kind: ChangeKind, section_id: str,
        after_section_id: str | None = None, title: str | None = None, run_id: str | None = None, request: str = "",
    ) -> DocumentChange:
        after_section_id, title, request = _change_parts(kind, section_id, after_section_id, title, run_id, request)
        self._document(user_id, document_id)
        ids = {s.id for s in self._in_document(document_id)}
        for wanted in (section_id, after_section_id):
            if wanted is not None and wanted not in ids:
                raise SectionNotFound(wanted)
        now = _now()
        if kind in _REPLACING_KINDS:
            for old in list(self._changes.values()):
                if old.section_id == section_id and old.kind == kind and old.state == "pending":
                    self._changes[old.id] = dataclasses.replace(old, state="superseded", decided_at=now)
        change = DocumentChange(
            id=new_change_id(), document_id=document_id, user_id=user_id, kind=kind, section_id=section_id,
            after_section_id=after_section_id, title=title, run_id=run_id, request=request, state="pending",
            created_at=now,
        )
        self._changes[change.id] = change
        return change

    def _change(self, user_id: str, change_id: str) -> DocumentChange:
        change = self._changes.get(change_id)
        if change is None:
            raise ChangeNotFound(change_id)
        try:
            self._document(user_id, change.document_id)
        except DocumentNotFound:
            raise ChangeNotFound(change_id) from None
        return change

    async def get_change(self, user_id: str, change_id: str) -> DocumentChange:
        return self._change(user_id, change_id)

    async def changes(self, user_id: str, document_id: str) -> list[DocumentChange]:
        self._document(user_id, document_id)
        return [c for c in self._changes.values() if c.document_id == document_id and c.state == "pending"]

    def _pending(self, user_id: str, change_id: str) -> DocumentChange:
        change = self._change(user_id, change_id)
        if change.state != "pending":
            raise ChangeClosed(change_id, change.state)
        return change

    async def accept_change(self, user_id: str, change_id: str) -> DocumentChange:
        change = self._pending(user_id, change_id)
        sections = self._in_document(change.document_id)
        by_id = {s.id: s for s in sections}
        section = by_id.get(change.section_id)
        anchor = by_id.get(change.after_section_id) if change.after_section_id is not None else None
        proposed = anchor is not None and any(
            c.kind == "add" and c.section_id == anchor.id and c.state == "pending" for c in self._changes.values()
        )
        reason = _out_of_date(change, section, anchor, anchor_proposed=proposed)
        if reason is not None:
            raise ChangeOutOfDate(change_id, reason)
        assert section is not None
        now = _now()
        if change.kind == "remove":
            self._sections[section.id] = dataclasses.replace(section, status="excluded")
            for other in list(self._changes.values()):
                if other.section_id == section.id and other.state == "pending" and other.id != change_id:
                    self._changes[other.id] = dataclasses.replace(other, state="superseded", decided_at=now)
        elif change.kind == "move":
            order = _moved([s.id for s in sections], section.id, change.after_section_id)
            for position, moved_id in enumerate(order):
                self._sections[moved_id] = dataclasses.replace(self._sections[moved_id], position=position)
        elif change.kind == "add":
            body = self._revision(section.current_revision).body if section.current_revision is not None else None
            self._sections[section.id] = dataclasses.replace(section, status=_shown_status(body))
        else:
            self._sections[section.id] = dataclasses.replace(section, title=change.title or section.title)
        document = self._documents[change.document_id]
        self._documents[document.id] = dataclasses.replace(document, updated_at=now)
        decided = dataclasses.replace(change, state="accepted", decided_at=now)
        self._changes[change_id] = decided
        return decided

    async def reject_change(self, user_id: str, change_id: str) -> DocumentChange:
        change = self._pending(user_id, change_id)
        decided = dataclasses.replace(change, state="rejected", decided_at=_now())
        self._changes[change_id] = decided
        return decided

    async def claim_lease(self, user_id: str, section_id: str, *, run_id: str, seconds: float) -> Section:
        _check_text(run_id)
        section = self._section(user_id, section_id)
        now = datetime.datetime.now(datetime.UTC)
        if section.locked_by_user is not None:
            raise SectionLocked(section_id)
        if _held_by_another(section.lease_run_id, section.lease_expires_at, run_id, now):
            raise SectionLeased(section_id)
        leased = dataclasses.replace(
            section, lease_run_id=run_id, lease_expires_at=now + datetime.timedelta(seconds=seconds),
        )
        self._sections[section_id] = leased
        return leased

    async def release_lease(self, user_id: str, section_id: str, *, run_id: str) -> None:
        try:
            section = self._section(user_id, section_id)
        except SectionNotFound:
            return
        if section.lease_run_id == run_id:
            self._sections[section_id] = dataclasses.replace(section, lease_run_id=None, lease_expires_at=None)


def _held_by_another(
    holder: str | None, expires_at: datetime.datetime | None, run_id: str, now: datetime.datetime,
) -> bool:
    return holder is not None and holder != run_id and expires_at is not None and expires_at > now


_TABLES = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        template TEXT,
        template_version INTEGER,
        facts JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS documents_by_user ON documents (user_id, updated_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS document_sections (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
        key TEXT NOT NULL,
        position INTEGER NOT NULL,
        title TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN
            ('empty', 'running', 'waiting', 'gap', 'draft', 'reviewed', 'excluded')),
        min_mode TEXT NOT NULL,
        current_revision TEXT,
        version INTEGER NOT NULL DEFAULT 0,
        lease_run_id TEXT,
        lease_expires_at TIMESTAMPTZ,
        locked_by_user TEXT,
        stale_reason TEXT,
        UNIQUE (document_id, key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS document_sections_by_document ON document_sections (document_id, position)",
    # Added after the table was first created, so older databases gain it here.
    "ALTER TABLE document_sections ADD COLUMN IF NOT EXISTS guidance TEXT NOT NULL DEFAULT ''",
    """
    CREATE TABLE IF NOT EXISTS section_revisions (
        id TEXT PRIMARY KEY,
        seq BIGSERIAL,
        section_id TEXT NOT NULL REFERENCES document_sections (id) ON DELETE CASCADE,
        version INTEGER,
        base_version INTEGER NOT NULL,
        body JSONB NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('committed', 'suggested', 'rejected', 'superseded')),
        author_kind TEXT NOT NULL CHECK (author_kind IN ('writer', 'user', 'reviewer', 'system')),
        run_ids TEXT[] NOT NULL DEFAULT '{}',
        user_id TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS section_revisions_by_section ON section_revisions (section_id, seq)",
    # Added after the table was first created, so older databases gain it here.
    "ALTER TABLE section_revisions ADD COLUMN IF NOT EXISTS comment_id TEXT",
    """
    CREATE TABLE IF NOT EXISTS section_comments (
        id TEXT PRIMARY KEY,
        seq BIGSERIAL,
        section_id TEXT NOT NULL REFERENCES document_sections (id) ON DELETE CASCADE,
        revision_id TEXT,
        quote TEXT,
        author_kind TEXT NOT NULL CHECK (author_kind IN ('user', 'reviewer')),
        user_id TEXT NOT NULL,
        category TEXT,
        body TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('open', 'resolved')),
        resolved_by_revision TEXT,
        created_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS section_comments_by_section ON section_comments (section_id, seq)",
    # Databases made before a category existed hold the shorter list, so the constraint is replaced when it lacks one.
    f"""
    DO $$
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM pg_constraint
            WHERE conrelid = 'section_comments'::regclass AND conname = 'section_comments_category_check'
              AND pg_get_constraintdef(oid) LIKE '%inconsistent%'
        ) THEN
            ALTER TABLE section_comments DROP CONSTRAINT IF EXISTS section_comments_category_check;
            ALTER TABLE section_comments ADD CONSTRAINT section_comments_category_check
                CHECK (category IN ({", ".join(f"'{c}'" for c in sorted(get_args(CommentCategory)))}));
        END IF;
    END $$
    """,
    """
    CREATE TABLE IF NOT EXISTS section_rewrites (
        id TEXT PRIMARY KEY,
        seq BIGSERIAL,
        comment_id TEXT NOT NULL REFERENCES section_comments (id) ON DELETE CASCADE,
        section_id TEXT NOT NULL REFERENCES document_sections (id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN
            ('fetching', 'waiting', 'asking', 'writing', 'done', 'failed', 'cancelled')),
        run_ids TEXT[] NOT NULL DEFAULT '{}',
        question JSONB,
        reason TEXT,
        suggestion_id TEXT,
        started_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS section_rewrites_by_section ON section_rewrites (section_id, seq)",
    # At most one rewrite under way per section, whatever reaches the table.
    """
    CREATE UNIQUE INDEX IF NOT EXISTS section_rewrites_one_active ON section_rewrites (section_id)
    WHERE status IN ('fetching', 'waiting', 'asking', 'writing')
    """,
    """
    CREATE TABLE IF NOT EXISTS document_reviews (
        id TEXT PRIMARY KEY,
        seq BIGSERIAL,
        document_id TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('reviewing', 'done', 'failed', 'cancelled')),
        run_id TEXT,
        versions JSONB NOT NULL DEFAULT '{}'::jsonb,
        conflicts JSONB NOT NULL DEFAULT '[]'::jsonb,
        reason TEXT,
        started_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS document_reviews_by_document ON document_reviews (document_id, seq)",
    # At most one review under way per document, whatever reaches the table.
    """
    CREATE UNIQUE INDEX IF NOT EXISTS document_reviews_one_active ON document_reviews (document_id)
    WHERE status = 'reviewing'
    """,
    # after_section_id has no foreign key: NULL already means "first".
    """
    CREATE TABLE IF NOT EXISTS document_changes (
        id TEXT PRIMARY KEY,
        seq BIGSERIAL,
        document_id TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('add', 'remove', 'move', 'rename')),
        section_id TEXT NOT NULL REFERENCES document_sections (id) ON DELETE CASCADE,
        after_section_id TEXT,
        title TEXT,
        run_id TEXT,
        request TEXT NOT NULL DEFAULT '',
        state TEXT NOT NULL CHECK (state IN ('pending', 'accepted', 'rejected', 'superseded')),
        created_at TIMESTAMPTZ NOT NULL,
        decided_at TIMESTAMPTZ
    )
    """,
    "CREATE INDEX IF NOT EXISTS document_changes_by_document ON document_changes (document_id, state)",
)


async def ensure_tables(connect: Connect) -> None:
    async with connect() as conn:
        for statement in _TABLES:
            await conn.execute(statement)


_DOCUMENT_COLUMNS = "id, user_id, title, template, template_version, facts, created_at, updated_at"
_SECTION_COLUMNS = (
    "s.id, s.document_id, s.key, s.position, s.title, s.status, s.min_mode, s.current_revision, s.version, "
    "s.lease_run_id, s.lease_expires_at, s.locked_by_user, s.stale_reason, s.guidance"
)
_REVISION_COLUMNS = (
    "r.id, r.section_id, r.version, r.base_version, r.body, r.state, r.author_kind, r.run_ids, "
    "r.user_id, r.created_at, r.comment_id"
)
_COMMENT_COLUMNS = (
    "c.id, c.section_id, c.revision_id, c.quote, c.author_kind, c.user_id, c.category, c.body, c.status, "
    "c.resolved_by_revision, c.created_at"
)


def _document_from_row(row: Sequence[Any]) -> Document:
    return Document(
        id=row[0], user_id=row[1], title=row[2], template=row[3], template_version=row[4],
        facts=row[5], created_at=row[6], updated_at=row[7],
    )


def _section_from_row(row: Sequence[Any]) -> Section:
    return Section(
        id=row[0], document_id=row[1], key=row[2], position=row[3], title=row[4], status=row[5],
        min_mode=row[6], current_revision=row[7], version=row[8], lease_run_id=row[9],
        lease_expires_at=row[10], locked_by_user=row[11], stale_reason=row[12], guidance=row[13],
    )


def _revision_from_row(row: Sequence[Any]) -> Revision:
    return Revision(
        id=row[0], section_id=row[1], version=row[2], base_version=row[3],
        body=SectionBody.model_validate(row[4]), state=row[5], author_kind=row[6],
        run_ids=tuple(row[7]), user_id=row[8], created_at=row[9], comment_id=row[10],
    )


_REWRITE_COLUMNS = (
    "w.id, w.comment_id, w.section_id, w.user_id, w.status, w.run_ids, w.question, w.reason, w.suggestion_id, "
    "w.started_at, w.updated_at"
)


def _rewrite_from_row(row: Sequence[Any]) -> RewriteJob:
    return RewriteJob(
        id=row[0], comment_id=row[1], section_id=row[2], user_id=row[3], status=row[4], run_ids=tuple(row[5]),
        question=row[6], reason=row[7], suggestion_id=row[8], started_at=row[9], updated_at=row[10],
    )


_REVIEW_COLUMNS = "v.id, v.document_id, v.user_id, v.status, v.run_id, v.versions, v.conflicts, v.reason, v.started_at, v.updated_at"


def _review_from_row(row: Sequence[Any]) -> ReviewJob:
    return ReviewJob(
        id=row[0], document_id=row[1], user_id=row[2], status=row[3], run_id=row[4],
        versions={str(k): int(v) for k, v in row[5].items()},
        conflicts=tuple(_conflict_from_json(c) for c in row[6]), reason=row[7], started_at=row[8], updated_at=row[9],
    )


_CHANGE_COLUMNS = (
    "c.id, c.document_id, c.user_id, c.kind, c.section_id, c.after_section_id, c.title, c.run_id, c.request, "
    "c.state, c.created_at, c.decided_at"
)


def _change_from_row(row: Sequence[Any]) -> DocumentChange:
    return DocumentChange(
        id=row[0], document_id=row[1], user_id=row[2], kind=row[3], section_id=row[4], after_section_id=row[5],
        title=row[6], run_id=row[7], request=row[8], state=row[9], created_at=row[10], decided_at=row[11],
    )


def _comment_from_row(row: Sequence[Any]) -> Comment:
    return Comment(
        id=row[0], section_id=row[1], revision_id=row[2], quote=row[3], author_kind=row[4], user_id=row[5],
        category=row[6], body=row[7], status=row[8], resolved_by_revision=row[9], created_at=row[10],
    )


async def _lock_document_of_section(conn: Any, user_id: str, section_id: str) -> str | None:
    """Lock the user's document holding the section; its id, or None when there is none.
    Locks are taken document first, then section, the order add_section uses too."""
    cur = await conn.execute(
        """
        SELECT d.id FROM documents d JOIN document_sections s ON s.document_id = d.id
        WHERE s.id = %s AND d.user_id = %s
        FOR UPDATE OF d
        """,
        (section_id, user_id),
    )
    row = await cur.fetchone()
    return None if row is None else str(row[0])


async def _lock_section(conn: Any, section_id: str) -> Sequence[Any] | None:
    """Lock the section; its version, current revision, document id, person holding it and status.
    Compare-and-commit is atomic: a concurrent writer waits here and then sees the new version."""
    cur = await conn.execute(
        """
        SELECT version, current_revision, document_id, locked_by_user, status
        FROM document_sections WHERE id = %s FOR UPDATE
        """,
        (section_id,),
    )
    row: Sequence[Any] | None = await cur.fetchone()
    return row


async def _commit(
    conn: Any, revision_id: str, section_id: str, document_id: str, previous: str | None, version: int,
    status: SectionStatus, at: datetime.datetime,
) -> None:
    """Make the revision the section's current text at ``version``, the one it replaces superseded, the document
    updated ``at``."""
    if previous is not None:
        await conn.execute("UPDATE section_revisions SET state = 'superseded' WHERE id = %s", (previous,))
    await conn.execute(
        "UPDATE section_revisions SET state = 'committed', version = %s WHERE id = %s", (version, revision_id),
    )
    await conn.execute(
        "UPDATE document_sections SET current_revision = %s, version = %s, status = %s WHERE id = %s",
        (revision_id, version, status, section_id),
    )
    await conn.execute("UPDATE documents SET updated_at = %s WHERE id = %s", (at, document_id))


class PostgresDocumentStore:
    def __init__(self, connect: Connect) -> None:
        self._connect = connect

    async def create_document(
        self, user_id: str, title: str, *, facts: dict[str, Any] | None = None,
        template: str | None = None, template_version: int | None = None,
    ) -> Document:
        if not user_id:
            raise ValueError("a document belongs to a user")
        _check_text(user_id, title, template)
        facts_json = json.loads(json.dumps(facts or {}))
        _check_json(facts_json)
        now = _now()
        document = Document(
            id=new_document_id(), user_id=user_id, title=title, facts=facts_json,
            template=template, template_version=template_version, created_at=now, updated_at=now,
        )
        async with self._connect() as conn:
            await conn.execute(
                f"INSERT INTO documents ({_DOCUMENT_COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    document.id, user_id, title, template, template_version, Jsonb(facts_json),
                    now, now,
                ),
            )
        return document

    async def get_document(self, user_id: str, document_id: str) -> Document:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE id = %s AND user_id = %s",
                (document_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise DocumentNotFound(document_id)
        return _document_from_row(row)

    async def list_documents(self, user_id: str) -> list[Document]:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE user_id = %s ORDER BY updated_at DESC, id",
                (user_id,),
            )
            rows = await cur.fetchall()
        return [_document_from_row(row) for row in rows]

    async def add_section(
        self, user_id: str, document_id: str, *, key: str, title: str,
        min_mode: ModeKind = "exploratory", position: int | None = None, guidance: str = "", hidden: bool = False,
    ) -> Section:
        _check_section(key, title, min_mode)
        _check_text(guidance)
        status: SectionStatus = "excluded" if hidden else "empty"
        async with self._connect() as conn:
            # The document row serialises concurrent inserts, so positions never collide.
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s FOR UPDATE", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                "SELECT count(*), coalesce(bool_or(key = %s), false) FROM document_sections WHERE document_id = %s",
                (key, document_id),
            )
            counted = await cur.fetchone()
            assert counted is not None
            count, duplicate = counted
            if duplicate:
                raise DuplicateSectionKey(key)
            at = _clamp_position(position, count)
            # Later sections shift down one to make room.
            await conn.execute(
                "UPDATE document_sections SET position = position + 1 WHERE document_id = %s AND position >= %s",
                (document_id, at),
            )
            section = Section(
                id=new_section_id(), document_id=document_id, key=key, position=at,
                title=title, status=status, min_mode=min_mode, guidance=guidance,
            )
            await conn.execute(
                """
                INSERT INTO document_sections
                    (id, document_id, key, position, title, status, min_mode, version, guidance)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 0, %s)
                """,
                (section.id, document_id, key, at, title, status, min_mode, guidance),
            )
            await conn.execute("UPDATE documents SET updated_at = %s WHERE id = %s", (_now(), document_id))
        return section

    async def get_section(self, user_id: str, section_id: str) -> Section:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_SECTION_COLUMNS} FROM document_sections s
                JOIN documents d ON d.id = s.document_id
                WHERE s.id = %s AND d.user_id = %s
                """,
                (section_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise SectionNotFound(section_id)
        return _section_from_row(row)

    async def sections(self, user_id: str, document_id: str) -> list[Section]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                f"SELECT {_SECTION_COLUMNS} FROM document_sections s WHERE s.document_id = %s ORDER BY s.position",
                (document_id,),
            )
            rows = await cur.fetchall()
        return [_section_from_row(row) for row in rows]

    async def get_revision(self, user_id: str, revision_id: str) -> Revision:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_REVISION_COLUMNS} FROM section_revisions r
                JOIN document_sections s ON s.id = r.section_id
                JOIN documents d ON d.id = s.document_id
                WHERE r.id = %s AND d.user_id = %s
                """,
                (revision_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise RevisionNotFound(revision_id)
        return _revision_from_row(row)

    async def revisions(self, user_id: str, section_id: str) -> list[Revision]:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                SELECT s.id FROM document_sections s JOIN documents d ON d.id = s.document_id
                WHERE s.id = %s AND d.user_id = %s
                """,
                (section_id, user_id),
            )
            if await cur.fetchone() is None:
                raise SectionNotFound(section_id)
            cur = await conn.execute(
                f"SELECT {_REVISION_COLUMNS} FROM section_revisions r WHERE r.section_id = %s ORDER BY r.seq",
                (section_id,),
            )
            rows = await cur.fetchall()
        return [_revision_from_row(row) for row in rows]

    async def current_revisions(self, user_id: str, document_id: str) -> dict[str, Revision]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                f"""
                SELECT {_REVISION_COLUMNS} FROM section_revisions r
                JOIN document_sections s ON s.current_revision = r.id
                WHERE s.document_id = %s
                """,
                (document_id,),
            )
            rows = await cur.fetchall()
        return {str(row[1]): _revision_from_row(row) for row in rows}

    async def add_revision(
        self, user_id: str, section_id: str, *, body: SectionBody, base_version: int,
        author_kind: AuthorKind, run_ids: Sequence[str] = (), suggest: bool = False,
        comment_id: str | None = None, commit_only: bool = False,
    ) -> Revision:
        _check_author(author_kind)
        body_json = body.to_json()
        _check_json(body_json)
        _check_text(*run_ids)
        async with self._connect() as conn:
            if await _lock_document_of_section(conn, user_id, section_id) is None:
                raise SectionNotFound(section_id)
            locked = await _lock_section(conn, section_id)
            if locked is None:
                raise SectionNotFound(section_id)
            version, previous, document_id, locked_by_user, status = locked
            if comment_id is not None:
                cur = await conn.execute(
                    "SELECT 1 FROM section_comments WHERE id = %s AND section_id = %s", (comment_id, section_id),
                )
                if await cur.fetchone() is None:
                    raise CommentNotFound(comment_id)
            if locked_by_user is not None and author_kind != "user":
                raise SectionLocked(section_id)
            committed = version == base_version and not suggest
            if commit_only and not committed:
                raise SectionChanged(section_id)
            revision = Revision(
                id=new_revision_id(), section_id=section_id,
                version=base_version + 1 if committed else None, base_version=base_version,
                body=body, state="committed" if committed else "suggested", author_kind=author_kind,
                run_ids=tuple(run_ids), user_id=user_id, created_at=_now(), comment_id=comment_id,
            )
            await conn.execute(
                """
                INSERT INTO section_revisions
                    (id, section_id, version, base_version, body, state, author_kind, run_ids, user_id, created_at,
                     comment_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::text[], %s, %s, %s)
                """,
                (
                    revision.id, section_id, revision.version, base_version, Jsonb(body_json), revision.state,
                    author_kind, list(run_ids), user_id, revision.created_at, comment_id,
                ),
            )
            if committed:
                await _commit(conn, revision.id, section_id, document_id, previous, base_version + 1,
                              _status_for(body, status), revision.created_at)
        return revision

    async def _suggestion(self, conn: Any, user_id: str, revision_id: str) -> tuple[Revision, tuple[Any, ...]]:
        """The pending suggestion and its section's locked row (version, current revision, document, lock, status),
        with the document and section locked in add_revision's order."""
        cur = await conn.execute(
            """
            SELECT d.id FROM documents d
            JOIN document_sections s ON s.document_id = d.id
            JOIN section_revisions r ON r.section_id = s.id
            WHERE r.id = %s AND d.user_id = %s
            FOR UPDATE OF d
            """,
            (revision_id, user_id),
        )
        if await cur.fetchone() is None:
            raise RevisionNotFound(revision_id)
        cur = await conn.execute(
            f"SELECT {_REVISION_COLUMNS} FROM section_revisions r WHERE r.id = %s", (revision_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise RevisionNotFound(revision_id)
        revision = _revision_from_row(row)
        locked = await _lock_section(conn, revision.section_id)
        if locked is None:
            raise RevisionNotFound(revision_id)
        if revision.state != "suggested":
            raise NotASuggestion(revision_id, revision.state)
        return revision, tuple(locked)

    async def suggestions(self, user_id: str, document_id: str) -> list[Revision]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                f"""
                SELECT {_REVISION_COLUMNS} FROM section_revisions r
                JOIN document_sections s ON s.id = r.section_id
                WHERE s.document_id = %s AND r.state = 'suggested'
                ORDER BY r.seq
                """,
                (document_id,),
            )
            rows = await cur.fetchall()
        return [_revision_from_row(row) for row in rows]

    async def accept_suggestion(self, user_id: str, revision_id: str) -> Revision:
        async with self._connect() as conn:
            revision, (version, previous, document_id, _, status) = await self._suggestion(conn, user_id, revision_id)
            if version != revision.base_version:
                raise SuggestionStale(revision_id)
            await _commit(conn, revision_id, revision.section_id, document_id, previous, version + 1,
                          _status_for(revision.body, status), _now())
            if revision.comment_id is not None:
                await conn.execute(
                    """
                    UPDATE section_comments SET status = 'resolved', resolved_by_revision = %s
                    WHERE id = %s AND status = 'open'
                    """,
                    (revision_id, revision.comment_id),
                )
        return dataclasses.replace(revision, state="committed", version=version + 1)

    async def reject_suggestion(self, user_id: str, revision_id: str) -> Revision:
        async with self._connect() as conn:
            revision, _ = await self._suggestion(conn, user_id, revision_id)
            await conn.execute("UPDATE section_revisions SET state = 'rejected' WHERE id = %s", (revision_id,))
        return dataclasses.replace(revision, state="rejected")

    async def add_comment(
        self, user_id: str, section_id: str, *, body: str, quote: str | None = None,
        category: CommentCategory | None = None, author_kind: CommentAuthor = "user",
    ) -> Comment:
        body, quote = _comment_parts(body, quote, category, author_kind)
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                SELECT s.current_revision FROM document_sections s JOIN documents d ON d.id = s.document_id
                WHERE s.id = %s AND d.user_id = %s
                """,
                (section_id, user_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise SectionNotFound(section_id)
            comment = Comment(
                id=new_comment_id(), section_id=section_id, revision_id=row[0], quote=quote,
                author_kind=author_kind, user_id=user_id, category=category, body=body, status="open",
                resolved_by_revision=None, created_at=_now(),
            )
            await conn.execute(
                """
                INSERT INTO section_comments
                    (id, section_id, revision_id, quote, author_kind, user_id, category, body, status, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'open', %s)
                """,
                (
                    comment.id, section_id, comment.revision_id, quote, author_kind, user_id, category, body,
                    comment.created_at,
                ),
            )
        return comment

    async def get_comment(self, user_id: str, comment_id: str) -> Comment:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_COMMENT_COLUMNS} FROM section_comments c
                JOIN document_sections s ON s.id = c.section_id
                JOIN documents d ON d.id = s.document_id
                WHERE c.id = %s AND d.user_id = %s
                """,
                (comment_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise CommentNotFound(comment_id)
        return _comment_from_row(row)

    async def comments(self, user_id: str, document_id: str) -> list[Comment]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                f"""
                SELECT {_COMMENT_COLUMNS} FROM section_comments c
                JOIN document_sections s ON s.id = c.section_id
                WHERE s.document_id = %s ORDER BY c.seq
                """,
                (document_id,),
            )
            rows = await cur.fetchall()
        return [_comment_from_row(row) for row in rows]

    async def resolve_comment(self, user_id: str, comment_id: str) -> Comment:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                UPDATE section_comments c SET status = 'resolved'
                FROM document_sections s, documents d
                WHERE c.id = %s AND s.id = c.section_id AND d.id = s.document_id AND d.user_id = %s
                RETURNING {_COMMENT_COLUMNS}
                """,
                (comment_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise CommentNotFound(comment_id)
        return _comment_from_row(row)

    async def start_rewrite(self, user_id: str, comment_id: str) -> RewriteJob:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                SELECT c.section_id FROM section_comments c
                JOIN document_sections s ON s.id = c.section_id
                JOIN documents d ON d.id = s.document_id
                WHERE c.id = %s AND d.user_id = %s
                """,
                (comment_id, user_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise CommentNotFound(comment_id)
            section_id = str(row[0])
            # Locked as add_revision locks, so two starts on one section are decided in turn.
            if await _lock_document_of_section(conn, user_id, section_id) is None or await _lock_section(conn, section_id) is None:
                raise CommentNotFound(comment_id)
            cur = await conn.execute(
                "SELECT 1 FROM section_rewrites WHERE section_id = %s AND status = ANY(%s)",
                (section_id, list(ACTIVE_REWRITE)),
            )
            if await cur.fetchone() is not None:
                raise RewriteBusy(section_id)
            now = _now()
            job = RewriteJob(
                id=new_rewrite_id(), comment_id=comment_id, section_id=section_id, user_id=user_id,
                status="fetching", started_at=now, updated_at=now,
            )
            await conn.execute(
                """
                INSERT INTO section_rewrites (id, comment_id, section_id, user_id, status, started_at, updated_at)
                VALUES (%s, %s, %s, %s, 'fetching', %s, %s)
                """,
                (job.id, comment_id, section_id, user_id, now, now),
            )
        return job

    async def get_rewrite(self, user_id: str, rewrite_id: str) -> RewriteJob:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_REWRITE_COLUMNS} FROM section_rewrites w
                JOIN document_sections s ON s.id = w.section_id
                JOIN documents d ON d.id = s.document_id
                WHERE w.id = %s AND w.user_id = %s AND d.user_id = %s
                """,
                (rewrite_id, user_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise RewriteNotFound(rewrite_id)
        return _rewrite_from_row(row)

    async def rewrites(self, user_id: str, document_id: str) -> list[RewriteJob]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                f"""
                SELECT {_REWRITE_COLUMNS} FROM section_rewrites w
                JOIN document_sections s ON s.id = w.section_id
                WHERE s.document_id = %s ORDER BY w.seq
                """,
                (document_id,),
            )
            rows = await cur.fetchall()
        return [_rewrite_from_row(row) for row in rows]

    async def update_rewrite(
        self, user_id: str, rewrite_id: str, status: RewriteStatus, *, run_ids: Sequence[str] | None = None,
        question: dict[str, Any] | None = None, reason: str | None = None, suggestion_id: str | None = None,
        expect: RewriteStatus | None = None,
    ) -> RewriteJob:
        _check_rewrite(status, run_ids, question, reason)
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_REWRITE_COLUMNS} FROM section_rewrites w
                JOIN document_sections s ON s.id = w.section_id
                JOIN documents d ON d.id = s.document_id
                WHERE w.id = %s AND w.user_id = %s AND d.user_id = %s
                FOR UPDATE OF w
                """,
                (rewrite_id, user_id, user_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise RewriteNotFound(rewrite_id)
            job = _rewrite_from_row(row)
            if job.status not in ACTIVE_REWRITE or (expect is not None and job.status != expect):
                raise RewriteClosed(rewrite_id, job.status)
            updated = dataclasses.replace(
                job, status=status, run_ids=job.run_ids if run_ids is None else tuple(run_ids),
                question=json.loads(json.dumps(question)) if question is not None else None, reason=reason,
                suggestion_id=suggestion_id, updated_at=_now(),
            )
            await conn.execute(
                """
                UPDATE section_rewrites SET status = %s, run_ids = %s::text[], question = %s, reason = %s,
                    suggestion_id = %s, updated_at = %s
                WHERE id = %s
                """,
                (
                    status, list(updated.run_ids), Jsonb(updated.question) if updated.question is not None else None,
                    reason, suggestion_id, updated.updated_at, rewrite_id,
                ),
            )
        return updated

    async def touch_rewrite(self, user_id: str, rewrite_id: str) -> None:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                UPDATE section_rewrites w
                SET updated_at = CASE WHEN w.status = ANY(%s) THEN %s ELSE w.updated_at END
                FROM document_sections s JOIN documents d ON d.id = s.document_id
                WHERE w.id = %s AND w.user_id = %s AND s.id = w.section_id AND d.user_id = %s
                RETURNING w.status
                """,
                (list(ACTIVE_REWRITE), _now(), rewrite_id, user_id, user_id),
            )
            if await cur.fetchone() is None:
                raise RewriteNotFound(rewrite_id)

    async def stop_stale_rewrites(self, reason: str, *, before: datetime.datetime) -> int:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                UPDATE section_rewrites SET status = 'failed', question = NULL, reason = %s, updated_at = %s
                WHERE status = ANY(%s) AND updated_at < %s
                """,
                (reason, _now(), list(_STALE_WHEN_QUIET), before),
            )
            return cur.rowcount

    async def start_review(self, user_id: str, document_id: str) -> ReviewJob:
        async with self._connect() as conn:
            # The document row is locked, so two starts on one document are decided in turn.
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s FOR UPDATE", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                "SELECT 1 FROM document_reviews WHERE document_id = %s AND status = ANY(%s)",
                (document_id, list(ACTIVE_REVIEW)),
            )
            if await cur.fetchone() is not None:
                raise ReviewBusy(document_id)
            now = _now()
            job = ReviewJob(
                id=new_review_id(), document_id=document_id, user_id=user_id, status="reviewing",
                started_at=now, updated_at=now,
            )
            try:
                await conn.execute(
                    """
                    INSERT INTO document_reviews (id, document_id, user_id, status, started_at, updated_at)
                    VALUES (%s, %s, %s, 'reviewing', %s, %s)
                    """,
                    (job.id, document_id, user_id, now, now),
                )
            except psycopg.errors.UniqueViolation:
                raise ReviewBusy(document_id) from None
        return job

    async def get_review(self, user_id: str, review_id: str) -> ReviewJob:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_REVIEW_COLUMNS} FROM document_reviews v JOIN documents d ON d.id = v.document_id
                WHERE v.id = %s AND v.user_id = %s AND d.user_id = %s
                """,
                (review_id, user_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise ReviewNotFound(review_id)
        return _review_from_row(row)

    async def reviews(self, user_id: str, document_id: str) -> list[ReviewJob]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                f"SELECT {_REVIEW_COLUMNS} FROM document_reviews v WHERE v.document_id = %s ORDER BY v.seq",
                (document_id,),
            )
            rows = await cur.fetchall()
        return [_review_from_row(row) for row in rows]

    async def update_review(
        self, user_id: str, review_id: str, status: ReviewStatus, *, run_id: str | None = None,
        versions: Mapping[str, int] | None = None, conflicts: Sequence[ReviewConflict] | None = None,
        reason: str | None = None, expect: ReviewStatus | None = None,
    ) -> ReviewJob:
        _check_review(status, run_id, versions, conflicts, reason)
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_REVIEW_COLUMNS} FROM document_reviews v JOIN documents d ON d.id = v.document_id
                WHERE v.id = %s AND v.user_id = %s AND d.user_id = %s
                FOR UPDATE OF v
                """,
                (review_id, user_id, user_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise ReviewNotFound(review_id)
            job = _review_from_row(row)
            if job.status not in ACTIVE_REVIEW or (expect is not None and job.status != expect):
                raise ReviewClosed(review_id, job.status)
            updated = dataclasses.replace(
                _review_copy(job, versions=versions, conflicts=conflicts), status=status,
                run_id=job.run_id if run_id is None else run_id, reason=reason, updated_at=_now(),
            )
            await conn.execute(
                """
                UPDATE document_reviews SET status = %s, run_id = %s, versions = %s, conflicts = %s, reason = %s,
                    updated_at = %s
                WHERE id = %s
                """,
                (
                    status, updated.run_id, Jsonb(updated.versions),
                    Jsonb([dataclasses.asdict(c) for c in updated.conflicts]), reason, updated.updated_at, review_id,
                ),
            )
        return updated

    async def touch_review(self, user_id: str, review_id: str) -> None:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                UPDATE document_reviews v
                SET updated_at = CASE WHEN v.status = ANY(%s) THEN %s ELSE v.updated_at END
                FROM documents d
                WHERE v.id = %s AND v.user_id = %s AND d.id = v.document_id AND d.user_id = %s
                RETURNING v.status
                """,
                (list(ACTIVE_REVIEW), _now(), review_id, user_id, user_id),
            )
            if await cur.fetchone() is None:
                raise ReviewNotFound(review_id)

    async def stop_stale_reviews(self, reason: str, *, before: datetime.datetime) -> int:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                UPDATE document_reviews SET status = 'failed', reason = %s, updated_at = %s
                WHERE status = ANY(%s) AND updated_at < %s
                """,
                (reason, _now(), list(ACTIVE_REVIEW), before),
            )
            return cur.rowcount

    async def add_change(
        self, user_id: str, document_id: str, *, kind: ChangeKind, section_id: str,
        after_section_id: str | None = None, title: str | None = None, run_id: str | None = None, request: str = "",
    ) -> DocumentChange:
        after_section_id, title, request = _change_parts(kind, section_id, after_section_id, title, run_id, request)
        async with self._connect() as conn:
            # The document row is locked, so a change and the one it supersedes are decided in turn.
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s FOR UPDATE", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            wanted = [s for s in (section_id, after_section_id) if s is not None]
            cur = await conn.execute(
                "SELECT id FROM document_sections WHERE document_id = %s AND id = ANY(%s)", (document_id, wanted),
            )
            found = {str(row[0]) for row in await cur.fetchall()}
            for one in wanted:
                if one not in found:
                    raise SectionNotFound(one)
            now = _now()
            if kind in _REPLACING_KINDS:
                await conn.execute(
                    """
                    UPDATE document_changes SET state = 'superseded', decided_at = %s
                    WHERE section_id = %s AND kind = %s AND state = 'pending'
                    """,
                    (now, section_id, kind),
                )
            change = DocumentChange(
                id=new_change_id(), document_id=document_id, user_id=user_id, kind=kind, section_id=section_id,
                after_section_id=after_section_id, title=title, run_id=run_id, request=request, state="pending",
                created_at=now,
            )
            await conn.execute(
                """
                INSERT INTO document_changes
                    (id, document_id, user_id, kind, section_id, after_section_id, title, run_id, request, state,
                     created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s)
                """,
                (change.id, document_id, user_id, kind, section_id, after_section_id, title, run_id, request, now),
            )
        return change

    async def get_change(self, user_id: str, change_id: str) -> DocumentChange:
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_CHANGE_COLUMNS} FROM document_changes c JOIN documents d ON d.id = c.document_id
                WHERE c.id = %s AND d.user_id = %s
                """,
                (change_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise ChangeNotFound(change_id)
        return _change_from_row(row)

    async def changes(self, user_id: str, document_id: str) -> list[DocumentChange]:
        async with self._connect() as conn:
            cur = await conn.execute(
                "SELECT id FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise DocumentNotFound(document_id)
            cur = await conn.execute(
                f"""
                SELECT {_CHANGE_COLUMNS} FROM document_changes c
                WHERE c.document_id = %s AND c.state = 'pending' ORDER BY c.seq
                """,
                (document_id,),
            )
            rows = await cur.fetchall()
        return [_change_from_row(row) for row in rows]

    async def _pending(self, conn: Any, user_id: str, change_id: str) -> DocumentChange:
        """The pending change, its document locked first as add_revision locks it."""
        cur = await conn.execute(
            """
            SELECT d.id FROM documents d JOIN document_changes c ON c.document_id = d.id
            WHERE c.id = %s AND d.user_id = %s
            FOR UPDATE OF d
            """,
            (change_id, user_id),
        )
        if await cur.fetchone() is None:
            raise ChangeNotFound(change_id)
        cur = await conn.execute(
            f"SELECT {_CHANGE_COLUMNS} FROM document_changes c WHERE c.id = %s FOR UPDATE", (change_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise ChangeNotFound(change_id)
        change = _change_from_row(row)
        if change.state != "pending":
            raise ChangeClosed(change_id, change.state)
        return change

    async def accept_change(self, user_id: str, change_id: str) -> DocumentChange:
        async with self._connect() as conn:
            change = await self._pending(conn, user_id, change_id)
            await _lock_section(conn, change.section_id)
            cur = await conn.execute(
                f"SELECT {_SECTION_COLUMNS} FROM document_sections s WHERE s.document_id = %s ORDER BY s.position, s.id",
                (change.document_id,),
            )
            sections = [_section_from_row(row) for row in await cur.fetchall()]
            by_id = {s.id: s for s in sections}
            section = by_id.get(change.section_id)
            anchor = by_id.get(change.after_section_id) if change.after_section_id is not None else None
            proposed = False
            if anchor is not None:
                cur = await conn.execute(
                    "SELECT 1 FROM document_changes WHERE section_id = %s AND kind = 'add' AND state = 'pending'",
                    (anchor.id,),
                )
                proposed = await cur.fetchone() is not None
            reason = _out_of_date(change, section, anchor, anchor_proposed=proposed)
            if reason is not None:
                raise ChangeOutOfDate(change_id, reason)
            assert section is not None
            now = _now()
            if change.kind == "remove":
                await conn.execute("UPDATE document_sections SET status = 'excluded' WHERE id = %s", (section.id,))
                await conn.execute(
                    """
                    UPDATE document_changes SET state = 'superseded', decided_at = %s
                    WHERE section_id = %s AND state = 'pending' AND id <> %s
                    """,
                    (now, section.id, change_id),
                )
            elif change.kind == "move":
                order = _moved([s.id for s in sections], section.id, change.after_section_id)
                await conn.execute(
                    """
                    UPDATE document_sections s SET position = v.position
                    FROM unnest(%s::text[], %s::int[]) AS v(id, position)
                    WHERE s.id = v.id
                    """,
                    (order, list(range(len(order)))),
                )
            elif change.kind == "add":
                body = None
                if section.current_revision is not None:
                    cur = await conn.execute(
                        "SELECT body FROM section_revisions WHERE id = %s", (section.current_revision,),
                    )
                    found = await cur.fetchone()
                    body = SectionBody.model_validate(found[0]) if found is not None else None
                await conn.execute(
                    "UPDATE document_sections SET status = %s WHERE id = %s", (_shown_status(body), section.id),
                )
            else:
                await conn.execute("UPDATE document_sections SET title = %s WHERE id = %s", (change.title, section.id))
            await conn.execute("UPDATE documents SET updated_at = %s WHERE id = %s", (now, change.document_id))
            await conn.execute(
                "UPDATE document_changes SET state = 'accepted', decided_at = %s WHERE id = %s", (now, change_id),
            )
        return dataclasses.replace(change, state="accepted", decided_at=now)

    async def reject_change(self, user_id: str, change_id: str) -> DocumentChange:
        async with self._connect() as conn:
            change = await self._pending(conn, user_id, change_id)
            now = _now()
            await conn.execute(
                "UPDATE document_changes SET state = 'rejected', decided_at = %s WHERE id = %s", (now, change_id),
            )
        return dataclasses.replace(change, state="rejected", decided_at=now)

    async def claim_lease(self, user_id: str, section_id: str, *, run_id: str, seconds: float) -> Section:
        _check_text(run_id)
        now = datetime.datetime.now(datetime.UTC)
        async with self._connect() as conn:
            # One statement decides and takes the lease, so two runs never both win.
            cur = await conn.execute(
                f"""
                UPDATE document_sections s SET lease_run_id = %s, lease_expires_at = %s
                FROM documents d
                WHERE s.id = %s AND d.id = s.document_id AND d.user_id = %s
                  AND s.locked_by_user IS NULL
                  AND (s.lease_run_id IS NULL OR s.lease_run_id = %s
                       OR s.lease_expires_at IS NULL OR s.lease_expires_at <= %s)
                RETURNING {_SECTION_COLUMNS}
                """,
                (run_id, now + datetime.timedelta(seconds=seconds), section_id, user_id, run_id, now),
            )
            row = await cur.fetchone()
            if row is not None:
                return _section_from_row(row)
            cur = await conn.execute(
                """
                SELECT s.locked_by_user FROM document_sections s JOIN documents d ON d.id = s.document_id
                WHERE s.id = %s AND d.user_id = %s
                """,
                (section_id, user_id),
            )
            found = await cur.fetchone()
        if found is None:
            raise SectionNotFound(section_id)
        if found[0] is not None:
            raise SectionLocked(section_id)
        raise SectionLeased(section_id)

    async def release_lease(self, user_id: str, section_id: str, *, run_id: str) -> None:
        async with self._connect() as conn:
            await conn.execute(
                """
                UPDATE document_sections s SET lease_run_id = NULL, lease_expires_at = NULL
                FROM documents d
                WHERE s.id = %s AND d.id = s.document_id AND d.user_id = %s AND s.lease_run_id = %s
                """,
                (section_id, user_id, run_id),
            )
