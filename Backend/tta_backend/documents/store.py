"""Document storage: an in-memory store and a Postgres store with the same behaviour.

Every read is scoped by user; another user's rows behave exactly as missing
ones. Bodies are stored as JSON, so callers never alias what is stored.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import re
from collections.abc import Sequence
from typing import Any, get_args

from psycopg.types.json import Jsonb

from tta_backend.documents.model import (
    AuthorKind,
    Document,
    DocumentNotFound,
    DuplicateSectionKey,
    Revision,
    RevisionNotFound,
    Section,
    SectionLeased,
    SectionLocked,
    SectionNotFound,
    SectionStatus,
    new_document_id,
    new_revision_id,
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


class InMemoryDocumentStore:
    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._sections: dict[str, Section] = {}
        # Revisions in the order they were added; bodies as JSON text so reads never alias.
        self._revisions: dict[str, Revision] = {}
        self._bodies: dict[str, str] = {}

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
        min_mode: ModeKind = "exploratory", position: int | None = None,
    ) -> Section:
        _check_section(key, title, min_mode)
        document = self._document(user_id, document_id)
        existing = self._in_document(document_id)
        if any(s.key == key for s in existing):
            raise DuplicateSectionKey(key)
        at = _clamp_position(position, len(existing))
        for i, other in enumerate(existing):
            self._sections[other.id] = dataclasses.replace(other, position=i if i < at else i + 1)
        section = Section(
            id=new_section_id(), document_id=document_id, key=key, position=at,
            title=title, status="empty", min_mode=min_mode,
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
        author_kind: AuthorKind, run_ids: Sequence[str] = (),
    ) -> Revision:
        _check_author(author_kind)
        body_json = body.to_json()
        _check_json(body_json)
        _check_text(*run_ids)
        section = self._section(user_id, section_id)
        if section.locked_by_user is not None and author_kind != "user":
            raise SectionLocked(section_id)
        committed = section.version == base_version
        revision = Revision(
            id=new_revision_id(), section_id=section_id,
            version=base_version + 1 if committed else None, base_version=base_version,
            body=body, state="committed" if committed else "suggested", author_kind=author_kind,
            run_ids=tuple(run_ids), user_id=user_id, created_at=_now(),
        )
        self._revisions[revision.id] = revision
        self._bodies[revision.id] = json.dumps(body_json)
        if committed:
            if section.current_revision is not None:
                previous = self._revisions[section.current_revision]
                self._revisions[previous.id] = dataclasses.replace(previous, state="superseded")
            self._sections[section_id] = dataclasses.replace(
                section, current_revision=revision.id, version=base_version + 1, status=_status_for(body, section.status),
            )
            document = self._documents[section.document_id]
            self._documents[document.id] = dataclasses.replace(document, updated_at=revision.created_at)
        return self._revision(revision.id)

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
)


async def ensure_tables(connect: Connect) -> None:
    async with connect() as conn:
        for statement in _TABLES:
            await conn.execute(statement)


_DOCUMENT_COLUMNS = "id, user_id, title, template, template_version, facts, created_at, updated_at"
_SECTION_COLUMNS = (
    "s.id, s.document_id, s.key, s.position, s.title, s.status, s.min_mode, s.current_revision, s.version, "
    "s.lease_run_id, s.lease_expires_at, s.locked_by_user, s.stale_reason"
)
_REVISION_COLUMNS = (
    "r.id, r.section_id, r.version, r.base_version, r.body, r.state, r.author_kind, r.run_ids, "
    "r.user_id, r.created_at"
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
        lease_expires_at=row[10], locked_by_user=row[11], stale_reason=row[12],
    )


def _revision_from_row(row: Sequence[Any]) -> Revision:
    return Revision(
        id=row[0], section_id=row[1], version=row[2], base_version=row[3],
        body=SectionBody.model_validate(row[4]), state=row[5], author_kind=row[6],
        run_ids=tuple(row[7]), user_id=row[8], created_at=row[9],
    )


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
        min_mode: ModeKind = "exploratory", position: int | None = None,
    ) -> Section:
        _check_section(key, title, min_mode)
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
                title=title, status="empty", min_mode=min_mode,
            )
            await conn.execute(
                """
                INSERT INTO document_sections (id, document_id, key, position, title, status, min_mode, version)
                VALUES (%s, %s, %s, %s, %s, 'empty', %s, 0)
                """,
                (section.id, document_id, key, at, title, min_mode),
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
        author_kind: AuthorKind, run_ids: Sequence[str] = (),
    ) -> Revision:
        _check_author(author_kind)
        body_json = body.to_json()
        _check_json(body_json)
        _check_text(*run_ids)
        async with self._connect() as conn:
            # Locks are taken document first, then section, the order add_section uses too.
            cur = await conn.execute(
                """
                SELECT d.id FROM documents d JOIN document_sections s ON s.document_id = d.id
                WHERE s.id = %s AND d.user_id = %s
                FOR UPDATE OF d
                """,
                (section_id, user_id),
            )
            if await cur.fetchone() is None:
                raise SectionNotFound(section_id)
            # Compare-and-commit is atomic: a concurrent proposal waits here and then sees the new version.
            cur = await conn.execute(
                """
                SELECT version, current_revision, document_id, locked_by_user, status
                FROM document_sections WHERE id = %s FOR UPDATE
                """,
                (section_id,),
            )
            locked = await cur.fetchone()
            if locked is None:
                raise SectionNotFound(section_id)
            version, previous, document_id, locked_by_user, status = locked
            if locked_by_user is not None and author_kind != "user":
                raise SectionLocked(section_id)
            committed = version == base_version
            revision = Revision(
                id=new_revision_id(), section_id=section_id,
                version=base_version + 1 if committed else None, base_version=base_version,
                body=body, state="committed" if committed else "suggested", author_kind=author_kind,
                run_ids=tuple(run_ids), user_id=user_id, created_at=_now(),
            )
            await conn.execute(
                """
                INSERT INTO section_revisions
                    (id, section_id, version, base_version, body, state, author_kind, run_ids, user_id, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::text[], %s, %s)
                """,
                (
                    revision.id, section_id, revision.version, base_version, Jsonb(body_json), revision.state,
                    author_kind, list(run_ids), user_id, revision.created_at,
                ),
            )
            if committed:
                if previous is not None:
                    await conn.execute(
                        "UPDATE section_revisions SET state = 'superseded' WHERE id = %s", (previous,),
                    )
                await conn.execute(
                    "UPDATE document_sections SET current_revision = %s, version = %s, status = %s WHERE id = %s",
                    (revision.id, base_version + 1, _status_for(body, status), section_id),
                )
                await conn.execute(
                    "UPDATE documents SET updated_at = %s WHERE id = %s", (revision.created_at, document_id),
                )
        return revision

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
