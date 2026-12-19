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

    async def add_section(self, document_id: str, *, key: str, title: str, guidance: str = "") -> DeskSection:
        """A new section at the end of the document, keeping ``guidance`` on what it is for."""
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
        comment_id: str, flag_numbers: bool = False,
    ) -> Proposed:
        """Check the draft as a writer revision of the leasing run and keep it as a suggestion answering
        ``comment_id``, or refuse it; the section's text does not change."""
        ...

    async def title(self, document_id: str) -> str | None:
        """The document's title; None for a missing document or another user's."""
        ...

    async def describe(self, artifact_ids: Sequence[str]) -> Mapping[str, DeskArtifact]:
        """Each id the user can read, as a figure or a table; others are left out."""
        ...
