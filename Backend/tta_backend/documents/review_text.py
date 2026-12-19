"""Each section's text as the page prints it, as plain strings per block, for a reviewer to read and quote.

Findings read as their printed values, section references as "Section N",
figures and tables as their captions, and gaps as the page writes them. A list
is one block, an item to a line; uploaded figures, which print only a notice,
are left out. Each block says whether a person wrote it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tta_backend.documents.model import Revision, Section
from tta_backend.documents.nodes import (
    BulletList,
    ExternalFigure,
    OrderedList,
    Paragraph,
)
from tta_backend.documents.resolve import RenderReader, bodies, resolve
from tta_backend.documents.view import _Blocks, _shown


@dataclass(frozen=True)
class PrintedBlock:
    text: str
    # A paragraph a person wrote, or a list holding one.
    persons: bool = False


@dataclass(frozen=True)
class PrintedSection:
    section_id: str
    key: str
    title: str
    # The section's version this text is of.
    version: int
    blocks: tuple[PrintedBlock, ...]


def _inline_text(parts: Sequence[Mapping[str, Any]]) -> str:
    return "".join(str(part["text"]) for part in parts)


def _block_text(block: Mapping[str, Any]) -> str:
    kind = block["type"]
    if kind in ("paragraph", "heading"):
        return _inline_text(block["content"])
    if kind == "list":
        return "\n".join(" ".join(_inline_text(p) for p in item) for item in block["items"])
    if kind in ("figure", "table"):
        return str(block["caption"])
    if kind == "gap":
        return f"Missing: {block['missing']} {block['reason']}"
    return str(block.get("text", ""))


def _persons(node: Any) -> bool:
    if isinstance(node, Paragraph):
        return node.attrs.edited
    if isinstance(node, BulletList | OrderedList):
        return any(p.attrs.edited for item in node.content for p in item.content)
    return False


async def printed_sections(
    sections: Sequence[Section], revisions: Mapping[str, Revision], *, user_id: str, reader: RenderReader,
) -> list[PrintedSection]:
    """Every written section not excluded, in order, with its current text's blocks as the page prints them;
    sections are numbered, and figures and tables counted, through the document as the page does."""
    shown = _shown(sections)
    numbers = {s.key: index for index, s in enumerate(shown, start=1)}
    resolved = await resolve(bodies(shown, revisions), user_id=user_id, reader=reader)
    blocks = _Blocks(resolved, numbers)
    out: list[PrintedSection] = []
    for section in shown:
        revision = revisions.get(section.id)
        if revision is None:
            continue
        # One printed block per stored block, in order.
        printed = blocks.body(revision.body)
        kept = tuple(
            PrintedBlock(text=_block_text(json), persons=_persons(node))
            for node, json in zip(revision.body.content, printed, strict=True)
            if not isinstance(node, ExternalFigure)
        )
        out.append(PrintedSection(
            section_id=section.id, key=section.key, title=section.title, version=section.version, blocks=kept,
        ))
    return out


__all__ = ["PrintedBlock", "PrintedSection", "printed_sections"]
