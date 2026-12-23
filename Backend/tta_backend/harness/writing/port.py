"""How a document run reaches documents: through the host, which decides.

No model writes to a document. The harness asks the host to create a
document and its sections and to take a proposed draft; the host checks each
draft and commits it or refuses it with the failures. A desk is bound to one
user, like every other port a run is handed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from tta_backend.harness.writing.draft import Draft


@dataclass(frozen=True)
class DeskSection:
    id: str
    # The version a proposal is based on.
    version: int


@dataclass(frozen=True)
class Proposed:
    """Whether the host stored the draft, and every check failure when it did not."""

    accepted: bool
    failures: tuple[str, ...] = ()
    # Stretches of typed numbers the host stored marked unverified instead of refusing.
    flagged: int = 0
    # The stored revision's id when it was accepted.
    revision_id: str | None = None


@dataclass(frozen=True)
class DeskBrief:
    """A written section as a rewrite reads it."""

    document_id: str
    document_title: str
    key: str
    title: str
    # What the section is for, from its outline; empty when none was given.
    guidance: str
    other_titles: tuple[str, ...]
    # The version a suggestion is based on.
    version: int
    # The runs the current text was written from.
    run_ids: tuple[str, ...]
    # The current text in the draft's block shape; empty for a section never written.
    current: tuple[dict[str, Any], ...]
    # Which blocks of ``current``, counted from 1, a person wrote.
    persons_blocks: tuple[int, ...] = ()


@dataclass(frozen=True)
class DeskOutlineSection:
    """A shown section as a revision plans from it."""

    id: str
    key: str
    title: str
    guidance: str
    run_ids: tuple[str, ...]
    # The current text as plain text, cut to about 600 characters; empty for a section never written.
    excerpt: str
    status: str


@dataclass(frozen=True)
class DeskDocument:
    """A document as a revision reads it: its shown sections, excluded ones left out, in order."""

    id: str
    title: str
    sections: tuple[DeskOutlineSection, ...]
    # Titles of new sections already proposed and waiting for a person to accept.
    proposed: tuple[str, ...] = ()


ChangeKind = Literal["add", "remove", "move", "rename"]


@dataclass(frozen=True)
class DeskArtifact:
    """A chart or table as a writer is told of it."""

    id: str
    # A chart or a map table is a figure; any other table is a table.
    role: Literal["figure", "table"]
    # The chart type, "monitor_map" for a map table, or "table".
    kind: str
    title: str


class SectionBusy(Exception):
    """The section is held by a person or by another run's live lease."""

    def __init__(self, section_id: str) -> None:
        super().__init__(f"section is busy: {section_id}")
        self.section_id = section_id


class DocumentDesk(Protocol):
    async def create(self, title: str) -> str:
        """A new, empty document; its id."""
        ...

    async def add_section(
        self, document_id: str, *, key: str, title: str, guidance: str = "", after: str | None = None,
        hidden: bool = False,
    ) -> DeskSection:
        """A new section keeping ``guidance`` on what it is for: at the end when ``after`` is None, first when it
        is "", else right after the section with that id. ``hidden`` keeps it excluded until a person accepts it."""
        ...

    async def next_key(self, document_id: str) -> str:
        """The next unused section key, s1, s2, ..., counting every section, excluded ones included."""
        ...

    async def document(self, document_id: str) -> DeskDocument | None:
        """The document as a revision reads it; None for a missing document or another user's."""
        ...

    async def propose_change(
        self, document_id: str, *, kind: ChangeKind, section_id: str, after: str | None = None,
        title: str | None = None, run_id: str, request: str,
    ) -> str:
        """Keep a structural change pending for a person to accept; its id. ``after`` is the section a move or an
        add follows, None for first; ``title`` is a rename's new title."""
        ...

    async def claim(self, section_id: str, *, run_id: str, seconds: float) -> DeskSection:
        """Lease the section to ``run_id`` for ``seconds``. Raises SectionBusy."""
        ...

    async def release(self, section_id: str, *, run_id: str) -> None:
        """End ``run_id``'s lease; releasing a lease the run does not hold does nothing."""
        ...

    async def propose(
        self, section_id: str, draft: Draft, *, base_version: int, run_id: str, run_ids: Sequence[str],
        flag_numbers: bool = False,
    ) -> Proposed:
        """Check the draft as a writer revision of the leasing run, citing ``run_ids``, and store it or refuse it.
        With ``flag_numbers``, typed numbers are stored marked unverified instead of refused."""
        ...

    async def gap(
        self, section_id: str, *, missing: str, reason: str, run_id: str, run_ids: Sequence[str],
    ) -> Proposed:
        """Store a body of one gap, written by code in the writer's place."""
        ...

    async def brief(self, section_id: str) -> DeskBrief | None:
        """The section as a rewrite reads it; None for a missing section or another user's."""
        ...

    async def suggest(
        self, section_id: str, draft: Draft, *, base_version: int, run_id: str, run_ids: Sequence[str],
        comment_id: str | None, flag_numbers: bool = False,
    ) -> Proposed:
        """Check the draft as a writer revision of the leasing run and keep it as a suggestion, answering
        ``comment_id`` when given, or refuse it; the section's text does not change."""
        ...

    async def title(self, document_id: str) -> str | None:
        """The document's title; None for a missing document or another user's."""
        ...

    async def describe(self, artifact_ids: Sequence[str]) -> Mapping[str, DeskArtifact]:
        """Each id the user can read, as a figure or a table; others are left out."""
        ...
