"""A section's body: ProseMirror JSON limited to the nodes a document may hold.

Numbers, figures and tables are references to findings and handles, never
text a model typed. Figure, table and section numbers are not stored; the
renderer computes them.
"""
from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tta_backend.harness.results import RUN_ID_PATTERN

# A body larger than this, as JSON, is refused.
MAX_BODY_BYTES = 256 * 1024

# A section key: lowercase words and digits joined by "/" or "-", like monitoring/hourly/2.
SECTION_KEY_PATTERN = r"^[a-z0-9]+(?:[-_/][a-z0-9]+)*$"


class _Node(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# "unverified" marks a number a model typed that no finding backs; only code sets it, and it prints shaded
# for a person to check.
Mark = Literal["bold", "italic", "unverified"]


class MarkNode(_Node):
    type: Mark


class Text(_Node):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1)
    marks: tuple[MarkNode, ...] = ()


class FindingAttrs(_Node):
    run_id: str = Field(pattern=RUN_ID_PATTERN.pattern)
    # A finding is named within its result; the name must pick out exactly one.
    name: str = Field(min_length=1)


class FindingRef(_Node):
    type: Literal["findingRef"] = "findingRef"
    attrs: FindingAttrs


class SectionAttrs(_Node):
    key: str = Field(pattern=SECTION_KEY_PATTERN)


class SectionRef(_Node):
    type: Literal["sectionRef"] = "sectionRef"
    attrs: SectionAttrs


Inline = Annotated[Text | FindingRef | SectionRef, Field(discriminator="type")]


class ParagraphAttrs(_Node):
    # Set once a person has edited the paragraph: its free text is theirs and is not checked.
    edited: bool = False


class Paragraph(_Node):
    type: Literal["paragraph"] = "paragraph"
    attrs: ParagraphAttrs = ParagraphAttrs()
    content: tuple[Inline, ...] = ()


class HeadingAttrs(_Node):
    # Level 1 is the section's own title, which the renderer writes; a body uses 2 and below.
    level: int = Field(ge=2, le=4)


class Heading(_Node):
    type: Literal["heading"] = "heading"
    attrs: HeadingAttrs
    content: tuple[Inline, ...] = Field(min_length=1)


class ListItem(_Node):
    type: Literal["listItem"] = "listItem"
    content: tuple[Paragraph, ...] = Field(min_length=1)


class BulletList(_Node):
    type: Literal["bulletList"] = "bulletList"
    content: tuple[ListItem, ...] = Field(min_length=1)


class OrderedList(_Node):
    type: Literal["orderedList"] = "orderedList"
    content: tuple[ListItem, ...] = Field(min_length=1)


class FigureAttrs(_Node):
    # One chart id, or several for a panel figure.
    charts: tuple[str, ...] = Field(min_length=1, max_length=12)
    # A sentence after the caption the renderer builds.
    caption: str | None = Field(default=None, min_length=1, max_length=500)


class FigureRef(_Node):
    type: Literal["figureRef"] = "figureRef"
    attrs: FigureAttrs


class TableAttrs(_Node):
    table: str = Field(min_length=1)
    caption: str | None = Field(default=None, min_length=1, max_length=500)


class TableRef(_Node):
    type: Literal["tableRef"] = "tableRef"
    attrs: TableAttrs


class ExternalFigureAttrs(_Node):
    asset: str = Field(min_length=1)
    # Required: an image from outside the system is always credited.
    source: str = Field(min_length=1, max_length=500)
    caption: str | None = Field(default=None, min_length=1, max_length=500)


class ExternalFigure(_Node):
    type: Literal["externalFigure"] = "externalFigure"
    attrs: ExternalFigureAttrs


class GapAttrs(_Node):
    missing: str = Field(min_length=1, max_length=500)
    reason: str = Field(min_length=1, max_length=1000)


class GapNode(_Node):
    type: Literal["gap"] = "gap"
    attrs: GapAttrs


Block = Annotated[
    Heading | Paragraph | BulletList | OrderedList | FigureRef | TableRef | ExternalFigure | GapNode,
    Field(discriminator="type"),
]


class SectionBody(_Node):
    type: Literal["doc"] = "doc"
    content: tuple[Block, ...] = ()

    @model_validator(mode="after")
    def _size(self) -> Self:
        if len(self.to_json_text().encode("utf-8")) > MAX_BODY_BYTES:
            raise ValueError(f"a section body is at most {MAX_BODY_BYTES} bytes")
        return self

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json_text(self) -> str:
        return json.dumps(self.to_json(), separators=(",", ":"))

    @classmethod
    def gap(cls, missing: str, reason: str) -> SectionBody:
        """A body that is one gap, written by code when a section has no evidence."""
        return cls(content=(GapNode(attrs=GapAttrs(missing=missing, reason=reason)),))


def inline_nodes(body: SectionBody) -> list[tuple[Paragraph | Heading, Text | FindingRef | SectionRef]]:
    """Every inline node with the paragraph or heading that holds it, in document order."""
    found: list[tuple[Paragraph | Heading, Text | FindingRef | SectionRef]] = []

    def visit(block: Any) -> None:
        if isinstance(block, Paragraph | Heading):
            found.extend((block, node) for node in block.content)
        elif isinstance(block, BulletList | OrderedList):
            for item in block.content:
                for paragraph in item.content:
                    visit(paragraph)

    for block in body.content:
        visit(block)
    return found


def figure_refs(body: SectionBody) -> list[FigureRef]:
    return [block for block in body.content if isinstance(block, FigureRef)]


def table_refs(body: SectionBody) -> list[TableRef]:
    return [block for block in body.content if isinstance(block, TableRef)]
