"""The document desk a run is handed: one user's documents, behind the same checks as any other writer.

The harness proposes drafts; this desk converts each into the document's
body format and passes it to ``DocumentService``, which checks and commits it
or refuses it with every failure. Nothing here raises for a draft that is
wrong: it is refused, with the failures as text a writer can act on.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from tta_backend.documents.checks import CheckFailure
from tta_backend.documents.model import DocumentNotFound, DocumentStore, SectionLeased, SectionLocked
from tta_backend.documents.nodes import (
    BulletList,
    FigureAttrs,
    FigureRef,
    FindingAttrs,
    FindingRef,
    GapAttrs,
    GapNode,
    Heading,
    HeadingAttrs,
    Inline,
    ListItem,
    Paragraph,
    SectionBody,
    TableAttrs,
    TableRef,
    Text,
)
from tta_backend.documents.nodes import Block as BodyBlock
from tta_backend.documents.service import DocumentService, Proposal
from tta_backend.harness.writing.draft import (
    Draft,
    FigureBlock,
    FindingPart,
    GapBlock,
    HeadingBlock,
    Parts,
    TableBlock,
    TextPart,
)
from tta_backend.harness.writing.draft import BulletsBlock as DraftBullets
from tta_backend.harness.writing.draft import ParagraphBlock as DraftParagraph
from tta_backend.harness.writing.port import DeskArtifact, DeskSection, Proposed, SectionBusy

# A subheading inside a section sits below the section's own title.
SUBHEADING_LEVEL = 2


def failure_text(failure: CheckFailure) -> str:
    """``"<check>: <message>"``, with the path after it when the failure has one."""
    text = f"{failure.check}: {failure.message}"
    return text if failure.path is None else f"{text} (at {failure.path})"


def _inline(parts: Parts) -> tuple[Inline, ...]:
    nodes: list[Inline] = []
    for part in parts:
        if isinstance(part, TextPart):
            nodes.append(Text(text=part.text))
        elif isinstance(part, FindingPart):
            nodes.append(FindingRef(attrs=FindingAttrs(run_id=part.run_id, name=part.name)))
        else:
            raise ValueError(f"unknown draft part: {type(part).__name__}")
    return tuple(nodes)


def _block(block: object) -> BodyBlock:
    if isinstance(block, DraftParagraph):
        return Paragraph(content=_inline(block.parts))
    if isinstance(block, HeadingBlock):
        return Heading(attrs=HeadingAttrs(level=SUBHEADING_LEVEL), content=(Text(text=block.text),))
    if isinstance(block, DraftBullets):
        return BulletList(content=tuple(ListItem(content=(Paragraph(content=_inline(item)),)) for item in block.items))
    if isinstance(block, FigureBlock):
        return FigureRef(attrs=FigureAttrs(charts=block.charts, caption=block.caption))
    if isinstance(block, TableBlock):
        return TableRef(attrs=TableAttrs(table=block.table, caption=block.caption))
    if isinstance(block, GapBlock):
        return GapNode(attrs=GapAttrs(missing=block.missing, reason=block.reason))
    raise ValueError(f"unknown draft block: {type(block).__name__}")


def to_body(draft: Draft) -> SectionBody:
    """The draft as a section body. ValueError or a pydantic ValidationError when it does not convert."""
    return SectionBody(content=tuple(_block(block) for block in draft.blocks))


def _proposed(proposal: Proposal) -> Proposed:
    return Proposed(
        accepted=proposal.accepted, failures=tuple(failure_text(f) for f in proposal.failures), flagged=proposal.flagged,
    )


class ServiceDesk:
    """A ``DocumentDesk`` for one user over the document service and store."""

    def __init__(self, user_id: str, service: DocumentService, store: DocumentStore) -> None:
        self._user_id = user_id
        self._service = service
        self._store = store

    async def create(self, title: str) -> str:
        return (await self._service.create_document(self._user_id, title)).id

    async def add_section(self, document_id: str, *, key: str, title: str) -> DeskSection:
        section = await self._service.add_section(self._user_id, document_id, key=key, title=title)
        return DeskSection(id=section.id, version=section.version)

    async def claim(self, section_id: str, *, run_id: str, seconds: float) -> DeskSection:
        try:
            section = await self._service.claim_lease(self._user_id, section_id, run_id=run_id, seconds=seconds)
        except (SectionLocked, SectionLeased):
            raise SectionBusy(section_id) from None
        return DeskSection(id=section.id, version=section.version)

    async def release(self, section_id: str, *, run_id: str) -> None:
        await self._service.release_lease(self._user_id, section_id, run_id=run_id)

    async def propose(
        self, section_id: str, draft: Draft, *, base_version: int, run_id: str, run_ids: Sequence[str],
        flag_numbers: bool = False,
    ) -> Proposed:
        # pydantic's ValidationError is a ValueError; so are the store's refusals of NUL and lone surrogates.
        try:
            proposal = await self._service.propose(
                self._user_id, section_id, to_body(draft), base_version=base_version, author_kind="writer",
                run_ids=run_ids, lease_run_id=run_id, flag_numbers=flag_numbers,
            )
        except ValueError as exc:
            return Proposed(accepted=False, failures=(f"shape: the draft does not make a section body: {str(exc)[:500]}",))
        return _proposed(proposal)

    async def gap(
        self, section_id: str, *, missing: str, reason: str, run_id: str, run_ids: Sequence[str],
    ) -> Proposed:
        proposal = await self._service.section_gap(
            self._user_id, section_id, missing=missing, reason=reason, run_ids=run_ids,
        )
        return _proposed(proposal)

    async def title(self, document_id: str) -> str | None:
        try:
            return (await self._store.get_document(self._user_id, document_id)).title
        except DocumentNotFound:
            return None


    async def describe(self, artifact_ids: Sequence[str]) -> Mapping[str, DeskArtifact]:
        found = await self._service.describe_artifacts(self._user_id, artifact_ids)
        return {
            key: DeskArtifact(id=info.id, role=info.role, kind=info.kind, title=info.title)
            for key, info in found.items()
        }
