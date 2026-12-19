"""The document desk a run is handed: one user's documents, behind the same checks as any other writer.

The harness proposes drafts; this desk converts each into the document's
body format and passes it to ``DocumentService``, which checks and commits it
or refuses it with every failure. Nothing here raises for a draft that is
wrong: it is refused, with the failures as text a writer can act on.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tta_backend.documents.checks import CheckFailure
from tta_backend.documents.model import (
    CommentNotFound,
    DocumentNotFound,
    DocumentStore,
    SectionLeased,
    SectionLocked,
    SectionNotFound,
)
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
    OrderedList,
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
from tta_backend.harness.writing.port import DeskArtifact, DeskBrief, DeskSection, Proposed, SectionBusy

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


def _parts(nodes: Sequence[Inline], keys: Mapping[str, str]) -> list[dict[str, Any]]:
    """Inline nodes as draft parts, neighbouring text joined; a section reference as its section's title."""
    parts: list[dict[str, Any]] = []
    for node in nodes:
        if isinstance(node, FindingRef):
            parts.append({"type": "finding", "run_id": node.attrs.run_id, "name": node.attrs.name})
            continue
        text = node.text if isinstance(node, Text) else f'"{keys.get(node.attrs.key, node.attrs.key)}"'
        if parts and parts[-1]["type"] == "text":
            parts[-1]["text"] += text
        else:
            parts.append({"type": "text", "text": text})
    return parts


def _drafted(body: SectionBody, titles: Mapping[str, str] | None) -> list[tuple[dict[str, Any], bool]]:
    """Each block in the draft's shape, with whether a person wrote it: a paragraph they edited, or a list holding
    one."""
    keys = titles or {}
    blocks: list[tuple[dict[str, Any], bool]] = []
    for block in body.content:
        if isinstance(block, Paragraph):
            if block.content:
                blocks.append(({"type": "paragraph", "parts": _parts(block.content, keys)}, block.attrs.edited))
        elif isinstance(block, Heading):
            text = "".join(p.get("text", "") for p in _parts(block.content, keys))
            blocks.append(({"type": "heading", "text": text}, False))
        elif isinstance(block, BulletList | OrderedList):
            items = [_parts([n for p in item.content for n in p.content], keys) for item in block.content]
            edited = any(p.attrs.edited for item in block.content for p in item.content)
            blocks.append(({"type": "bullets", "items": items}, edited))
        elif isinstance(block, FigureRef):
            blocks.append(({"type": "figure", "charts": list(block.attrs.charts), "caption": block.attrs.caption}, False))
        elif isinstance(block, TableRef):
            blocks.append(({"type": "table", "table": block.attrs.table, "caption": block.attrs.caption}, False))
        elif isinstance(block, GapNode):
            blocks.append(({"type": "gap", "missing": block.attrs.missing, "reason": block.attrs.reason}, False))
    return blocks


def draft_blocks(body: SectionBody, titles: Mapping[str, str] | None = None) -> tuple[dict[str, Any], ...]:
    """The body in the draft's block shape, for a writer to read as the current text: marks are dropped, an
    ordered list reads as bullets, a section reference as its title (``titles`` by key) and an uploaded figure
    is left out. Not checked against the draft's limits, since it is read, not proposed."""
    return tuple(block for block, _ in _drafted(body, titles))


def persons_blocks(body: SectionBody) -> tuple[int, ...]:
    """Which of ``draft_blocks``' blocks, counted from 1, a person wrote."""
    return tuple(n for n, (_, theirs) in enumerate(_drafted(body, None), start=1) if theirs)


def _proposed(proposal: Proposal) -> Proposed:
    return Proposed(
        accepted=proposal.accepted, failures=tuple(failure_text(f) for f in proposal.failures), flagged=proposal.flagged,
        revision_id=proposal.revision.id if proposal.revision is not None else None,
    )


class ServiceDesk:
    """A ``DocumentDesk`` for one user over the document service and store."""

    def __init__(self, user_id: str, service: DocumentService, store: DocumentStore) -> None:
        self._user_id = user_id
        self._service = service
        self._store = store

    async def create(self, title: str) -> str:
        return (await self._service.create_document(self._user_id, title)).id

    async def add_section(self, document_id: str, *, key: str, title: str, guidance: str = "") -> DeskSection:
        section = await self._service.add_section(
            self._user_id, document_id, key=key, title=title, guidance=guidance,
        )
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

    async def brief(self, section_id: str) -> DeskBrief | None:
        try:
            section = await self._store.get_section(self._user_id, section_id)
            document = await self._store.get_document(self._user_id, section.document_id)
            sections = await self._store.sections(self._user_id, section.document_id)
        except (SectionNotFound, DocumentNotFound):
            return None
        current: tuple[dict[str, Any], ...] = ()
        run_ids: tuple[str, ...] = ()
        theirs: tuple[int, ...] = ()
        if section.current_revision is not None:
            revision = await self._store.get_revision(self._user_id, section.current_revision)
            current = draft_blocks(revision.body, {s.key: s.title for s in sections})
            theirs = persons_blocks(revision.body)
            run_ids = revision.run_ids
        return DeskBrief(
            document_id=document.id, document_title=document.title, key=section.key, title=section.title,
            guidance=section.guidance, other_titles=tuple(s.title for s in sections if s.id != section.id and s.status != "excluded"),
            version=section.version, run_ids=run_ids, current=current, persons_blocks=theirs,
        )

    async def suggest(
        self, section_id: str, draft: Draft, *, base_version: int, run_id: str, run_ids: Sequence[str],
        comment_id: str, flag_numbers: bool = False,
    ) -> Proposed:
        try:
            proposal = await self._service.propose(
                self._user_id, section_id, to_body(draft), base_version=base_version, author_kind="writer",
                run_ids=run_ids, lease_run_id=run_id, flag_numbers=flag_numbers, suggest=True, comment_id=comment_id,
            )
        except CommentNotFound:
            return Proposed(accepted=False, failures=("version: the comment this answers is no longer on the section",))
        except ValueError as exc:
            return Proposed(accepted=False, failures=(f"shape: the draft does not make a section body: {str(exc)[:500]}",))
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
