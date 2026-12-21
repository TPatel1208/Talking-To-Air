"""The one way a revision reaches a document: checked, then committed or kept as a suggestion.

A proposal that fails any check stores nothing and returns every failure. One
that passes is stored; the store commits it when the section is still at the
proposal's ``base_version`` and keeps it as a suggestion otherwise. A person's
edit is committed straight in or refused, never kept as a suggestion.
"""
from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from tta_backend.documents.artifacts import ArtifactInfo
from tta_backend.documents.checks import (
    MODEL_AUTHORS,
    CheckFailure,
    ReferenceReader,
    check_revision,
    describe_artifacts,
    drop_repeated_units,
    flag_typed_numbers,
    flagged_numbers,
    keep_persons_paragraphs,
    mark_edited,
    strip_flags,
)
from tta_backend.documents.model import (
    AuthorKind,
    ChangeKind,
    Comment,
    CommentCategory,
    Document,
    DocumentChange,
    DocumentStore,
    Revision,
    Section,
    SectionChanged,
    SectionLocked,
    holds_lease,
)
from tta_backend.documents.nodes import SectionBody
from tta_backend.harness.results import ModeKind

LOCKED = "A person is editing this section, so only a person's revision is accepted."
NO_LEASE = "A writer revision needs the proposing run to hold the section's live lease."


@dataclass(frozen=True)
class Proposal:
    # The stored revision, committed or suggested; None when a check failed.
    revision: Revision | None
    failures: tuple[CheckFailure, ...] = ()
    # Stretches of typed numbers marked unverified instead of refused.
    flagged: int = 0

    @property
    def accepted(self) -> bool:
        return self.revision is not None


class DocumentService:
    def __init__(self, store: DocumentStore, reader: ReferenceReader) -> None:
        self._store = store
        self._reader = reader

    async def describe_artifacts(self, user_id: str, artifact_ids: Sequence[str]) -> dict[str, ArtifactInfo]:
        """Each of ``artifact_ids`` the user owns, as a figure or a table with its kind and title; others are left out."""
        return await describe_artifacts(self._reader, user_id, artifact_ids)

    async def create_document(
        self, user_id: str, title: str, *, facts: dict[str, Any] | None = None,
        template: str | None = None, template_version: int | None = None,
    ) -> Document:
        return await self._store.create_document(
            user_id, title, facts=facts, template=template, template_version=template_version,
        )

    async def add_section(
        self, user_id: str, document_id: str, *, key: str, title: str,
        min_mode: ModeKind = "exploratory", position: int | None = None, guidance: str = "", hidden: bool = False,
    ) -> Section:
        return await self._store.add_section(
            user_id, document_id, key=key, title=title, min_mode=min_mode, position=position, guidance=guidance,
            hidden=hidden,
        )

    async def add_change(
        self, user_id: str, document_id: str, *, kind: ChangeKind, section_id: str,
        after_section_id: str | None = None, title: str | None = None, run_id: str | None = None, request: str = "",
    ) -> DocumentChange:
        """A structural change kept pending for a person to accept; nothing in the document moves yet."""
        return await self._store.add_change(
            user_id, document_id, kind=kind, section_id=section_id, after_section_id=after_section_id, title=title,
            run_id=run_id, request=request,
        )

    async def changes(self, user_id: str, document_id: str) -> list[DocumentChange]:
        return await self._store.changes(user_id, document_id)

    async def accept_change(self, user_id: str, change_id: str) -> DocumentChange:
        """Apply the change; ChangeClosed or ChangeOutOfDate when it cannot be."""
        return await self._store.accept_change(user_id, change_id)

    async def reject_change(self, user_id: str, change_id: str) -> DocumentChange:
        return await self._store.reject_change(user_id, change_id)

    async def claim_lease(self, user_id: str, section_id: str, *, run_id: str, seconds: float) -> Section:
        """Lease the section to ``run_id``; SectionLocked or SectionLeased when it is not free."""
        return await self._store.claim_lease(user_id, section_id, run_id=run_id, seconds=seconds)

    async def release_lease(self, user_id: str, section_id: str, *, run_id: str) -> None:
        await self._store.release_lease(user_id, section_id, run_id=run_id)

    async def propose(
        self, user_id: str, section_id: str, body: SectionBody, *, base_version: int,
        author_kind: AuthorKind, run_ids: Sequence[str] = (), lease_run_id: str | None = None,
        flag_numbers: bool = False, suggest: bool = False, comment_id: str | None = None, commit_only: bool = False,
    ) -> Proposal:
        """Check ``body`` and store it, or store nothing and return the failures.

        With ``suggest`` it is kept as a suggestion answering ``comment_id``, whatever the section's version.

        SectionNotFound for a missing section and for another user's alike.
        ValueError for a "system" author: only section_gap writes as system.
        A writer revision is refused unless ``lease_run_id`` is the run holding the section's live lease.
        With ``flag_numbers``, numbers a model typed are marked unverified instead of refused.
        """
        if author_kind == "system":
            raise ValueError("a system revision is written by section_gap, not proposed")
        section = await self._store.get_section(user_id, section_id)
        keys = {s.key for s in await self._store.sections(user_id, section.document_id)}
        current = None
        if section.current_revision is not None:
            current = (await self._store.get_revision(user_id, section.current_revision)).body
        if author_kind in MODEL_AUTHORS:
            body = keep_persons_paragraphs(body, current)
            body = await drop_repeated_units(body, user_id=user_id, run_ids=run_ids, reader=self._reader)
            body = strip_flags(body)
            if flag_numbers:
                body = flag_typed_numbers(body)
            # Validated again: splitting text to mark numbers grows the body, which has a size limit.
            body = SectionBody.model_validate(body.model_dump())
        failures = self._lock_failures(section, author_kind)
        if author_kind == "writer" and not (
            lease_run_id is not None and holds_lease(section, lease_run_id, datetime.datetime.now(datetime.UTC))
        ):
            failures.append(CheckFailure("version", NO_LEASE))
        failures.extend(await check_revision(
            body, user_id=user_id, author_kind=author_kind, run_ids=run_ids,
            section=section, document_keys=keys, reader=self._reader, current=current,
        ))
        if failures:
            return Proposal(revision=None, failures=tuple(failures))
        try:
            revision = await self._store.add_revision(
                user_id, section_id, body=body, base_version=base_version,
                author_kind=author_kind, run_ids=run_ids, suggest=suggest, comment_id=comment_id,
                commit_only=commit_only,
            )
        except SectionLocked:
            # A person took the section after it was read.
            return Proposal(revision=None, failures=(CheckFailure("version", LOCKED),))
        return Proposal(revision=revision, flagged=flagged_numbers(body))

    async def edit(self, user_id: str, section_id: str, body: SectionBody, *, base_version: int) -> Proposal:
        """A person's text for the section, committed straight in when it passes the checks.

        It keeps the runs of the text it replaces, so its findings, figures and tables are checked against
        those. Paragraphs not in the current text are marked edited, and typed numbers are marked unverified
        throughout. SectionChanged when the section is no longer at ``base_version``; SectionNotFound for a
        missing section and for another user's alike.
        """
        section = await self._store.get_section(user_id, section_id)
        if section.version != base_version:
            raise SectionChanged(section_id)
        current = None
        run_ids: tuple[str, ...] = ()
        if section.current_revision is not None:
            revision = await self._store.get_revision(user_id, section.current_revision)
            current, run_ids = revision.body, revision.run_ids
        body = flag_typed_numbers(mark_edited(body, current), edited=True)
        # Validated again: marking numbers splits text, which grows the body.
        body = SectionBody.model_validate(body.model_dump())
        return await self.propose(
            user_id, section_id, body, base_version=base_version, author_kind="user", run_ids=run_ids,
            commit_only=True,
        )

    async def suggestions(self, user_id: str, document_id: str) -> list[Revision]:
        return await self._store.suggestions(user_id, document_id)

    async def accept_suggestion(self, user_id: str, revision_id: str) -> Revision:
        """Commit the suggestion; NotASuggestion or SuggestionStale when it cannot be."""
        return await self._store.accept_suggestion(user_id, revision_id)

    async def reject_suggestion(self, user_id: str, revision_id: str) -> Revision:
        return await self._store.reject_suggestion(user_id, revision_id)

    async def add_comment(
        self, user_id: str, section_id: str, *, body: str, quote: str | None = None,
        category: CommentCategory | None = None,
    ) -> Comment:
        """A person's open comment on the section; ValueError for a body, quote or category that does not fit."""
        return await self._store.add_comment(user_id, section_id, body=body, quote=quote, category=category)

    async def get_comment(self, user_id: str, comment_id: str) -> Comment:
        return await self._store.get_comment(user_id, comment_id)

    async def comments(self, user_id: str, document_id: str) -> list[Comment]:
        return await self._store.comments(user_id, document_id)

    async def resolve_comment(self, user_id: str, comment_id: str) -> Comment:
        return await self._store.resolve_comment(user_id, comment_id)

    async def section_gap(
        self, user_id: str, section_id: str, *, missing: str, reason: str,
        base_version: int | None = None, run_ids: Sequence[str] = (),
    ) -> Proposal:
        """Store a body of one gap, written by code in the writer's place and authored as system.

        It has no references or typed text to check; only the lock applies.
        With no ``base_version`` it is based on the section's current version.
        """
        body = SectionBody.gap(missing, reason)
        section = await self._store.get_section(user_id, section_id)
        failures = self._lock_failures(section, "system")
        if failures:
            return Proposal(revision=None, failures=tuple(failures))
        try:
            revision = await self._store.add_revision(
                user_id, section_id, body=body,
                base_version=section.version if base_version is None else base_version,
                author_kind="system", run_ids=run_ids,
            )
        except SectionLocked:
            return Proposal(revision=None, failures=(CheckFailure("version", LOCKED),))
        return Proposal(revision=revision)

    @staticmethod
    def _lock_failures(section: Section, author_kind: AuthorKind) -> list[CheckFailure]:
        # People win: while a person holds the section, only they write to it.
        if section.locked_by_user is not None and author_kind != "user":
            return [CheckFailure("version", LOCKED)]
        return []
