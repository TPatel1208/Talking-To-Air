"""What the section writer returns: a compact draft of a section body.

The app turns a draft into the document's own body format. Numbers appear
only as finding parts, figures and tables only as chart and table ids, so a
model never types a value the renderer cannot trace.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from tta_backend.harness.results import RUN_ID_PATTERN

MAX_BLOCKS = 40
MAX_PARTS = 60
MAX_TEXT_CHARS = 2000
MAX_CAPTION_CHARS = 500
MAX_BULLETS = 20


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TextPart(_Model):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class FindingPart(_Model):
    """A finding's value and unit, printed by the renderer; named within its run's result."""

    type: Literal["finding"] = "finding"
    run_id: str = Field(pattern=RUN_ID_PATTERN.pattern)
    name: str = Field(min_length=1, max_length=200)


# Plain unions, not discriminated ones: a discriminated union's schema carries an
# OpenAPI ``discriminator`` keyword some model providers refuse. Each member's
# ``type`` literal still picks out exactly one.
Part = TextPart | FindingPart
Parts = Annotated[tuple[Part, ...], Field(min_length=1, max_length=MAX_PARTS)]


class ParagraphBlock(_Model):
    type: Literal["paragraph"] = "paragraph"
    parts: Parts


class HeadingBlock(_Model):
    """A subheading inside the section; the section's own title is written by the renderer."""

    type: Literal["heading"] = "heading"
    text: str = Field(min_length=1, max_length=200)


class BulletsBlock(_Model):
    type: Literal["bullets"] = "bullets"
    items: tuple[Parts, ...] = Field(min_length=1, max_length=MAX_BULLETS)


class FigureBlock(_Model):
    """A figure of one chart, or a panel of several, by chart id."""

    type: Literal["figure"] = "figure"
    charts: tuple[str, ...] = Field(min_length=1, max_length=12)
    caption: str | None = Field(default=None, min_length=1, max_length=MAX_CAPTION_CHARS)


class TableBlock(_Model):
    type: Literal["table"] = "table"
    table: str = Field(min_length=1)
    caption: str | None = Field(default=None, min_length=1, max_length=MAX_CAPTION_CHARS)


class GapBlock(_Model):
    """Evidence the section needs and the results do not hold."""

    type: Literal["gap"] = "gap"
    missing: str = Field(min_length=1, max_length=500)
    reason: str = Field(min_length=1, max_length=1000)


Block = ParagraphBlock | HeadingBlock | BulletsBlock | FigureBlock | TableBlock | GapBlock


class Draft(_Model):
    blocks: tuple[Block, ...] = Field(min_length=1, max_length=MAX_BLOCKS)
