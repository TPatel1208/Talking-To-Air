"""Documents, their sections and the revisions of each section, and the store that holds them.

Every read takes the requesting user; another user's document behaves exactly
as a missing one. Revisions are append-only: a section's text is its current
revision, and history, suggestions and submissions all come from that table.
"""
from __future__ import annotations

import datetime
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from tta_backend.documents.nodes import SectionBody
from tta_backend.harness.results import ModeKind

SectionStatus = Literal["empty", "running", "waiting", "gap", "draft", "reviewed", "excluded"]
RevisionState = Literal["committed", "suggested", "rejected", "superseded"]
# system: a body code wrote in the writer's place, such as a gap for a run with no evidence.
AuthorKind = Literal["writer", "user", "reviewer", "system"]
CommentAuthor = Literal["user", "reviewer"]
# inconsistent: a consistency review found the section disagreeing with another.
CommentCategory = Literal["wrong-number", "wrong-method", "missing-evidence", "wording", "inconsistent", "other"]
CommentStatus = Literal["open", "resolved"]
# fetching: the agent gets the data a comment needs; waiting: on its runs' download jobs; asking: a fetched run
# waits on the person's answer; writing: the writer is drafting the suggestion.
RewriteStatus = Literal["fetching", "waiting", "asking", "writing", "done", "failed", "cancelled"]
ACTIVE_REWRITE: frozenset[str] = frozenset({"fetching", "waiting", "asking", "writing"})
# reviewing: the reviewer reads the document, and what it finds becomes comments and rewrites.
ReviewStatus = Literal["reviewing", "done", "failed", "cancelled"]
ACTIVE_REVIEW: frozenset[str] = frozenset({"reviewing"})
# A structural change a revision proposes, which waits for a person to accept it.
ChangeKind = Literal["add", "remove", "move", "rename"]
# superseded: a later change of the same kind on the same section, or the section's removal, replaced it.
ChangeState = Literal["pending", "accepted", "rejected", "superseded"]

DOCUMENT_ID_PATTERN = re.compile(r"^doc_[0-9a-f]{32}$")
SECTION_ID_PATTERN = re.compile(r"^sec_[0-9a-f]{32}$")
REVISION_ID_PATTERN = re.compile(r"^rev_[0-9a-f]{32}$")
COMMENT_ID_PATTERN = re.compile(r"^cmt_[0-9a-f]{32}$")
REWRITE_ID_PATTERN = re.compile(r"^rwr_[0-9a-f]{32}$")
REVIEW_ID_PATTERN = re.compile(r"^rvw_[0-9a-f]{32}$")
CHANGE_ID_PATTERN = re.compile(r"^chg_[0-9a-f]{32}$")
# Longest comment and quote a person may write.
MAX_COMMENT_CHARS = 2000
MAX_QUOTE_CHARS = 1000
# How much of the chat request a structural change keeps.
MAX_CHANGE_REQUEST_CHARS = 1000


def new_document_id() -> str:
    return f"doc_{secrets.token_hex(16)}"


def new_section_id() -> str:
    return f"sec_{secrets.token_hex(16)}"


def new_revision_id() -> str:
    return f"rev_{secrets.token_hex(16)}"


def new_comment_id() -> str:
    return f"cmt_{secrets.token_hex(16)}"


def new_rewrite_id() -> str:
    return f"rwr_{secrets.token_hex(16)}"


def new_review_id() -> str:
    return f"rvw_{secrets.token_hex(16)}"


def new_change_id() -> str:
    return f"chg_{secrets.token_hex(16)}"


class DocumentNotFound(Exception):
    """A missing document, or another user's."""

    def __init__(self, document_id: str) -> None:
        super().__init__(f"no document: {document_id}")
        self.document_id = document_id


class SectionNotFound(Exception):
    """A missing section, or one in another user's document."""

    def __init__(self, section_id: str) -> None:
        super().__init__(f"no section: {section_id}")
        self.section_id = section_id


class RevisionNotFound(Exception):
    def __init__(self, revision_id: str) -> None:
        super().__init__(f"no revision: {revision_id}")
        self.revision_id = revision_id


class CommentNotFound(Exception):
    """A missing comment, or one on another user's document."""

    def __init__(self, comment_id: str) -> None:
        super().__init__(f"no comment: {comment_id}")
        self.comment_id = comment_id


class RewriteNotFound(Exception):
    """A missing rewrite, or one on another user's document."""

    def __init__(self, rewrite_id: str) -> None:
        super().__init__(f"no rewrite: {rewrite_id}")
        self.rewrite_id = rewrite_id


class RewriteBusy(Exception):
    """The section already has a rewrite under way."""

    def __init__(self, section_id: str) -> None:
        super().__init__(f"section already has a rewrite under way: {section_id}")
        self.section_id = section_id


class RewriteClosed(Exception):
    """The rewrite has ended, so it no longer changes."""

    def __init__(self, rewrite_id: str, status: str) -> None:
        super().__init__(f"rewrite {rewrite_id} is {status}")
        self.rewrite_id = rewrite_id
        self.status = status


class ReviewNotFound(Exception):
    """A missing review, or one of another user's document."""

    def __init__(self, review_id: str) -> None:
        super().__init__(f"no review: {review_id}")
        self.review_id = review_id


class ReviewBusy(Exception):
    """The document already has a review under way."""

    def __init__(self, document_id: str) -> None:
        super().__init__(f"document already has a review under way: {document_id}")
        self.document_id = document_id


class ReviewClosed(Exception):
    """The review has ended, so it no longer changes."""

    def __init__(self, review_id: str, status: str) -> None:
        super().__init__(f"review {review_id} is {status}")
        self.review_id = review_id
        self.status = status


class ChangeNotFound(Exception):
    """A missing structural change, or one on another user's document."""

    def __init__(self, change_id: str) -> None:
        super().__init__(f"no change: {change_id}")
        self.change_id = change_id


class ChangeClosed(Exception):
    """The change is no longer pending, so it cannot be accepted or rejected."""

    def __init__(self, change_id: str, state: str) -> None:
        super().__init__(f"change {change_id} is {state}, not pending")
        self.change_id = change_id
        self.state = state


CHANGE_SECTION_BUSY = "A person is editing this section; try again when they are done."
CHANGE_SECTION_GONE = "This section is no longer in the document."
CHANGE_ANCHOR_GONE = "The section this was to follow is no longer in the document."
CHANGE_ANCHOR_PROPOSED = "The section this was to follow is itself a proposed new section; accept that section first."


class ChangeOutOfDate(Exception):
    """The document has moved on so the change cannot be applied; ``reason`` says why in fixed wording."""

    def __init__(self, change_id: str, reason: str) -> None:
        super().__init__(f"change {change_id} cannot be applied: {reason}")
        self.change_id = change_id
        self.reason = reason


class SectionChanged(Exception):
    """The section is no longer at the version a change was based on."""

    def __init__(self, section_id: str) -> None:
        super().__init__(f"section has changed: {section_id}")
        self.section_id = section_id


class NotASuggestion(Exception):
    """The revision is not a pending suggestion, so it cannot be accepted or rejected."""

    def __init__(self, revision_id: str, state: str) -> None:
        super().__init__(f"revision {revision_id} is {state}, not suggested")
        self.revision_id = revision_id
        self.state = state


class SuggestionStale(Exception):
    """The section has changed since the suggestion was written from it."""

    def __init__(self, revision_id: str) -> None:
        super().__init__(f"the section has changed since suggestion {revision_id} was written")
        self.revision_id = revision_id


class DuplicateSectionKey(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(f"the document already has a section with key {key!r}")
        self.key = key


class SectionLocked(Exception):
    """A person holds the section, so a revision by anyone else is not stored."""

    def __init__(self, section_id: str) -> None:
        super().__init__(f"section is being edited by a person: {section_id}")
        self.section_id = section_id


class SectionLeased(Exception):
    """Another run holds a live lease on the section."""

    def __init__(self, section_id: str) -> None:
        super().__init__(f"section is leased to another run: {section_id}")
        self.section_id = section_id


@dataclass(frozen=True, kw_only=True)
class Document:
    id: str
    user_id: str
    title: str
    # Values every section shares, such as the area and the events.
    facts: dict[str, Any] = field(default_factory=dict)
    # The pack template a document was created from; None for one built without a template.
    template: str | None = None
    template_version: int | None = None
    created_at: datetime.datetime
    updated_at: datetime.datetime


@dataclass(frozen=True, kw_only=True)
class Section:
    id: str
    document_id: str
    # Stable within the document; a sectionRef names it.
    key: str
    position: int
    title: str
    status: SectionStatus
    # The lowest mode of result the section accepts.
    min_mode: ModeKind = "exploratory"
    current_revision: str | None = None
    # Bumped by every commit; a proposal names the version it was based on.
    version: int = 0
    lease_run_id: str | None = None
    lease_expires_at: datetime.datetime | None = None
    locked_by_user: str | None = None
    stale_reason: str | None = None
    # What the section is for, from the outline it was written from; empty when none was given.
    guidance: str = ""


def holds_lease(section: Section, run_id: str, now: datetime.datetime) -> bool:
    """Whether ``run_id`` holds a lease on the section that has not expired at ``now``."""
    return (
        section.lease_run_id == run_id
        and section.lease_expires_at is not None
        and section.lease_expires_at > now
    )


@dataclass(frozen=True, kw_only=True)
class Revision:
    id: str
    section_id: str
    # The section version this revision made current; None for one never committed.
    version: int | None
    base_version: int
    body: SectionBody
    state: RevisionState
    author_kind: AuthorKind
    # The runs whose results the body may refer to.
    run_ids: tuple[str, ...] = ()
    # The person who wrote it, or whose request started the writer.
    user_id: str
    created_at: datetime.datetime
    # The comment a suggestion was written to answer.
    comment_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class Comment:
    id: str
    section_id: str
    # The section's current revision when the comment was made; None for an unwritten section.
    revision_id: str | None
    # Text the person selected, which the comment is about; None for the whole section.
    quote: str | None
    author_kind: CommentAuthor
    user_id: str
    category: CommentCategory | None
    body: str
    status: CommentStatus
    # The accepted suggestion that answered it.
    resolved_by_revision: str | None
    created_at: datetime.datetime


@dataclass(frozen=True, kw_only=True)
class RewriteJob:
    """One rewrite of a section from a comment, from fetching its data to the suggestion."""

    id: str
    comment_id: str
    section_id: str
    user_id: str
    status: RewriteStatus
    # Runs started for it, in the order they started.
    run_ids: tuple[str, ...] = ()
    # While asking: the question a fetched run waits on.
    question: dict[str, Any] | None = None
    # Why it failed or was stopped, or what it could not get.
    reason: str | None = None
    suggestion_id: str | None = None
    started_at: datetime.datetime
    updated_at: datetime.datetime


@dataclass(frozen=True, kw_only=True)
class ReviewConflict:
    """One disagreement a consistency review found between two sections, and what was done about it."""

    # The section the comment is on, and its words that disagree.
    section_id: str
    quote: str
    other_section_id: str
    other_quote: str
    # Why the two cannot both be true, in the reviewer's words.
    reason: str
    # The same two quotes of the same two sections give the same fingerprint, whichever side is first.
    fingerprint: str
    comment_id: str | None = None
    # The rewrite drafting a fix; None when no fix was drafted, and ``note`` says why.
    rewrite_id: str | None = None
    note: str | None = None


@dataclass(frozen=True, kw_only=True)
class ReviewJob:
    """One consistency review of a document, started by a person."""

    id: str
    document_id: str
    user_id: str
    status: ReviewStatus
    # The run the reviewer's call is recorded in.
    run_id: str | None = None
    # Each section's version when the review read it, by section id; empty until it has read them.
    versions: dict[str, int] = field(default_factory=dict)
    conflicts: tuple[ReviewConflict, ...] = ()
    # Why it failed or was stopped, or what it left out.
    reason: str | None = None
    started_at: datetime.datetime
    updated_at: datetime.datetime


@dataclass(frozen=True, kw_only=True)
class DocumentChange:
    """A structural change to a document that waits for a person: adding, removing, moving or renaming a section.

    An ``add`` points at a real section kept ``excluded`` until the change is accepted.
    """

    id: str
    document_id: str
    user_id: str
    kind: ChangeKind
    section_id: str
    # The section a move or an add is placed after; None places it first.
    after_section_id: str | None = None
    # A rename's new title.
    title: str | None = None
    # The revision run that proposed it.
    run_id: str | None = None
    # The chat request it came from, cut to MAX_CHANGE_REQUEST_CHARS.
    request: str = ""
    state: ChangeState
    created_at: datetime.datetime
    decided_at: datetime.datetime | None = None


class DocumentStore(Protocol):
    async def create_document(
        self, user_id: str, title: str, *, facts: dict[str, Any] | None = None,
        template: str | None = None, template_version: int | None = None,
    ) -> Document: ...

    async def get_document(self, user_id: str, document_id: str) -> Document:
        """DocumentNotFound for a missing document and for another user's alike."""
        ...

    async def list_documents(self, user_id: str) -> list[Document]:
        """The user's documents, most recently updated first."""
        ...

    async def add_section(
        self, user_id: str, document_id: str, *, key: str, title: str,
        min_mode: ModeKind = "exploratory", position: int | None = None, guidance: str = "", hidden: bool = False,
    ) -> Section:
        """A new empty section; at the end when ``position`` is None, else before the section now there.
        ``hidden`` makes it ``excluded``, for a proposed section a person has not accepted yet.

        DuplicateSectionKey when the document already has ``key``.
        """
        ...

    async def get_section(self, user_id: str, section_id: str) -> Section:
        """SectionNotFound for a missing section and for one in another user's document alike."""
        ...

    async def sections(self, user_id: str, document_id: str) -> list[Section]:
        """The document's sections in position order."""
        ...

    async def get_revision(self, user_id: str, revision_id: str) -> Revision: ...

    async def revisions(self, user_id: str, section_id: str) -> list[Revision]:
        """The section's revisions, oldest first."""
        ...

    async def current_revisions(self, user_id: str, document_id: str) -> dict[str, Revision]:
        """Each section's current revision, by section id; sections with none are absent."""
        ...

    async def add_revision(
        self, user_id: str, section_id: str, *, body: SectionBody, base_version: int,
        author_kind: AuthorKind, run_ids: Sequence[str] = (), suggest: bool = False,
        comment_id: str | None = None, commit_only: bool = False,
    ) -> Revision:
        """Store a checked revision and commit it if the section is still at ``base_version``.

        With ``suggest`` it is kept as ``suggested`` whatever the version. With ``commit_only``, a section no
        longer at ``base_version`` stores nothing and raises SectionChanged.
        ``comment_id`` names the comment a suggestion answers.

        In one transaction, holding the document and then the section: when a
        person holds the section (``locked_by_user``) and ``author_kind`` is not
        ``user``, nothing is stored and SectionLocked is raised. Otherwise, when
        the section's version equals ``base_version`` the revision is
        ``committed`` with version ``base_version + 1``, the section's
        ``current_revision`` and ``version`` move to it, the revision it replaces
        becomes ``superseded``, and the status becomes ``gap`` for a body that is
        only gaps, else ``draft`` (a reviewed section returns to draft; an
        ``excluded`` section stays excluded). Otherwise the revision is kept as
        ``suggested`` with no version and the section is unchanged. The
        document's ``updated_at`` moves on commit. Checks are the caller's; this
        only stores.
        """
        ...

    async def suggestions(self, user_id: str, document_id: str) -> list[Revision]:
        """The document's pending suggestions, oldest first. DocumentNotFound for another user's."""
        ...

    async def accept_suggestion(self, user_id: str, revision_id: str) -> Revision:
        """Commit a pending suggestion as the section's next version, in one transaction.

        RevisionNotFound for a missing revision and another user's alike;
        NotASuggestion when it is not pending; SuggestionStale when the
        section's version is no longer the suggestion's ``base_version``.
        The revision it replaces becomes ``superseded``, the status moves as
        ``add_revision``'s does, and an open comment the suggestion answers is
        resolved by it.
        """
        ...

    async def reject_suggestion(self, user_id: str, revision_id: str) -> Revision:
        """Mark a pending suggestion ``rejected``. RevisionNotFound or NotASuggestion as for accepting."""
        ...

    async def add_comment(
        self, user_id: str, section_id: str, *, body: str, quote: str | None = None,
        category: CommentCategory | None = None, author_kind: CommentAuthor = "user",
    ) -> Comment:
        """An open comment on the section's current revision. SectionNotFound for another user's section;
        ValueError for an empty or overlong body or quote, or an unknown category or author."""
        ...

    async def get_comment(self, user_id: str, comment_id: str) -> Comment:
        """CommentNotFound for a missing comment and another user's alike."""
        ...

    async def comments(self, user_id: str, document_id: str) -> list[Comment]:
        """The document's comments, oldest first. DocumentNotFound for another user's."""
        ...

    async def resolve_comment(self, user_id: str, comment_id: str) -> Comment:
        """Mark the comment resolved; resolving a resolved comment changes nothing."""
        ...

    async def start_rewrite(self, user_id: str, comment_id: str) -> RewriteJob:
        """A rewrite of the comment's section, ``fetching``. CommentNotFound for another user's comment;
        RewriteBusy when the section has a rewrite whose status is in ACTIVE_REWRITE."""
        ...

    async def get_rewrite(self, user_id: str, rewrite_id: str) -> RewriteJob:
        """RewriteNotFound for a missing rewrite and another user's alike."""
        ...

    async def rewrites(self, user_id: str, document_id: str) -> list[RewriteJob]:
        """The document's rewrites, oldest first. DocumentNotFound for another user's."""
        ...

    async def update_rewrite(
        self, user_id: str, rewrite_id: str, status: RewriteStatus, *, run_ids: Sequence[str] | None = None,
        question: dict[str, Any] | None = None, reason: str | None = None, suggestion_id: str | None = None,
        expect: RewriteStatus | None = None,
    ) -> RewriteJob:
        """Move a rewrite under way to ``status`` with these values; ``run_ids`` None keeps its runs.
        RewriteClosed when it has already ended, or is not in status ``expect`` when that is given; either
        leaves it as it was."""
        ...

    async def touch_rewrite(self, user_id: str, rewrite_id: str) -> None:
        """Mark a rewrite under way as still being worked on now; nothing for one that has ended."""
        ...

    async def stop_stale_rewrites(self, reason: str, *, before: datetime.datetime) -> int:
        """Fail every user's fetching, waiting and writing rewrites last touched before ``before``, whose
        process has gone; how many. A rewrite asking stays, since it waits on a person."""
        ...

    async def start_review(self, user_id: str, document_id: str) -> ReviewJob:
        """A review of the document, ``reviewing``. DocumentNotFound for another user's document; ReviewBusy
        when the document has a review whose status is in ACTIVE_REVIEW."""
        ...

    async def get_review(self, user_id: str, review_id: str) -> ReviewJob:
        """ReviewNotFound for a missing review and another user's alike."""
        ...

    async def reviews(self, user_id: str, document_id: str) -> list[ReviewJob]:
        """The document's reviews, oldest first. DocumentNotFound for another user's."""
        ...

    async def update_review(
        self, user_id: str, review_id: str, status: ReviewStatus, *, run_id: str | None = None,
        versions: Mapping[str, int] | None = None, conflicts: Sequence[ReviewConflict] | None = None,
        reason: str | None = None, expect: ReviewStatus | None = None,
    ) -> ReviewJob:
        """Move a review under way to ``status`` with these values; ``run_id``, ``versions`` and ``conflicts``
        None keep what it has. ReviewClosed when it has already ended, or is not in status ``expect`` when
        that is given; either leaves it as it was."""
        ...

    async def touch_review(self, user_id: str, review_id: str) -> None:
        """Mark a review under way as still being worked on now; nothing for one that has ended."""
        ...

    async def stop_stale_reviews(self, reason: str, *, before: datetime.datetime) -> int:
        """Fail every user's reviews under way last touched before ``before``, whose process has gone; how many."""
        ...

    async def add_change(
        self, user_id: str, document_id: str, *, kind: ChangeKind, section_id: str,
        after_section_id: str | None = None, title: str | None = None, run_id: str | None = None, request: str = "",
    ) -> DocumentChange:
        """A new pending structural change; ``request`` is cut to MAX_CHANGE_REQUEST_CHARS. A pending move, rename
        or remove supersedes the section's older pending change of the same kind.

        DocumentNotFound for another user's document; SectionNotFound when ``section_id`` or ``after_section_id``
        is not a section of it; ValueError for an unknown kind, a rename without a title, or a move after itself.
        """
        ...

    async def get_change(self, user_id: str, change_id: str) -> DocumentChange:
        """ChangeNotFound for a missing change and another user's alike."""
        ...

    async def changes(self, user_id: str, document_id: str) -> list[DocumentChange]:
        """The document's pending changes, oldest first. DocumentNotFound for another user's."""
        ...

    async def accept_change(self, user_id: str, change_id: str) -> DocumentChange:
        """Apply a pending change, in one transaction holding the document and then the section.

        remove: the section becomes ``excluded`` and its other pending changes are superseded. move: the section
        is placed directly after ``after_section_id`` (first when None), positions renumbered 0..n-1. add: the
        hidden section is shown, ``gap`` for a body only of gaps, ``draft`` for any other body, ``empty`` with
        none. rename: the section takes ``title``. The document's ``updated_at`` moves.

        ChangeNotFound as for get_change; ChangeClosed when it is not pending; ChangeOutOfDate when a person
        holds the section, a move's anchor is no longer shown, or the section a move or rename names is excluded.
        """
        ...

    async def reject_change(self, user_id: str, change_id: str) -> DocumentChange:
        """Mark a pending change ``rejected``; a rejected add's section stays excluded. ChangeNotFound or
        ChangeClosed as for accepting."""
        ...

    async def claim_lease(self, user_id: str, section_id: str, *, run_id: str, seconds: float) -> Section:
        """Lease the section to ``run_id`` for ``seconds`` and return it.

        SectionLocked when a person holds the section; SectionLeased when
        another run's lease has not expired. A run's own lease is renewed and
        an expired one is taken over. SectionNotFound for a missing section
        and for one in another user's document alike.
        """
        ...

    async def release_lease(self, user_id: str, section_id: str, *, run_id: str) -> None:
        """End ``run_id``'s lease; a lease held by another run, or none, and a missing section, change nothing."""
        ...
