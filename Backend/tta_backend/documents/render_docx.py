"""A document as a Word file, built from its sections' current revisions.

Everything a body refers to is read first: the results its findings belong
to, the handles behind each finding (for the pollutant whose reporting
precision formats it) and the charts its figures draw, each drawn to a PNG.
The file is then built with python-docx off the event loop.

Section, figure and contents numbers are computed here and never stored. The
contents and the list of figures are Word TOC fields, and each caption number
is a SEQ field whose cached result is the computed number, so the file reads
correctly before Word updates its fields.

A finding, section or chart that cannot be found renders as a visible notice;
rendering never fails on stale references. Every string written passes
through ``clean_text``, so characters XML cannot hold never reach the file.
"""
from __future__ import annotations

import asyncio
import io
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from docx import Document as open_docx
from docx.document import Document as DocxDocument
from docx.enum.text import WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches
from docx.text.paragraph import Paragraph as DocxParagraph
from docx.text.run import Run as DocxRun

from tta_backend.datasets.standards import load_standards, truncate_to_reporting_precision
from tta_backend.documents.model import Document, Revision, Section
from tta_backend.documents.nodes import (
    BulletList,
    ExternalFigure,
    FigureRef,
    FindingRef,
    GapNode,
    Heading,
    OrderedList,
    Paragraph,
    SectionBody,
    SectionRef,
    TableRef,
    Text,
    figure_refs,
    inline_nodes,
)
from tta_backend.harness.handles.errors import HandleError
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.results import Finding, Result
from tta_backend.harness.storage import Stores
from tta_backend.services.payload_figures import figure_png

logger = logging.getLogger(__name__)

NOT_WRITTEN = "This section has not been written."
TABLE_PLACEHOLDER = "Table rendering is not available yet."
EXTERNAL_FIGURE_PLACEHOLDER = "External figures are not available yet."
CONTENTS_TITLE = "Contents"
FIGURES_TITLE = "List of figures"
FIELD_PLACEHOLDER = "Update this field in Word (right-click, Update Field) to fill it in."
TOC_INSTRUCTION = 'TOC \\o "1-3" \\h \\z \\u'
FIGURES_INSTRUCTION = 'TOC \\h \\z \\c "Figure"'
SEQ_INSTRUCTION = "SEQ Figure \\* ARABIC"

# How far up a finding's lineage the pollutant is looked for.
_MAX_LINEAGE = 64
# A notice's shading and border, light enough to print.
_NOTICE_FILL = "F2F2F2"
_GAP_FILL = "FFF2CC"
_BORDER_COLOR = "7F7F7F"

# The elements the schema puts after each one inserted, so it goes in its place.
_AFTER_UPDATE_FIELDS = (
    "w:hdrShapeDefaults", "w:footnotePr", "w:endnotePr", "w:compat", "w:docVars", "w:rsids", "m:mathPr",
    "w:attachedSchema", "w:themeFontLang", "w:clrSchemeMapping", "w:doNotIncludeSubdocsInStats",
    "w:doNotAutoCompressPictures", "w:forceUpgrade", "w:captions", "w:readModeInkLockDown", "w:smartTagType",
    "sl:schemaLibrary", "w:shapeDefaults", "w:doNotEmbedSmartTags", "w:decimalSymbol", "w:listSeparator",
)
_AFTER_SHD = (
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct", "w:topLinePunct",
    "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
    "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
)
_AFTER_PBDR = ("w:shd", *_AFTER_SHD)

# Carriage returns, vertical tabs and form feeds, each written as a line break.
_BREAKS = re.compile("\r\n|[\r\x0b\x0c]")
# Anything XML 1.0 cannot hold: C0 controls but tab and newline, lone surrogates, U+FFFE and U+FFFF.
_NOT_XML = re.compile("[^\t\n\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
# A picture's height is capped at this share of the page's text height, leaving room for its caption.
_PICTURE_HEIGHT_SHARE = 0.85


# What rendering reads


class RenderReader(Protocol):
    async def results(self, user_id: str, run_ids: Sequence[str]) -> dict[str, Result]:
        """The user's results for ``run_ids`` by run id; runs with none are absent."""
        ...

    async def handle(self, user_id: str, handle_id: str) -> HandleRecord | None:
        """The user's record for ``handle_id``, or None when there is none."""
        ...

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """The user's stored chart payloads among ``chart_ids``, by id."""
        ...


class ChartSource(Protocol):
    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict[str, Any]]: ...


class StoresReader:
    """A RenderReader over the harness stores and the chart service."""

    def __init__(self, stores: Stores, charts: ChartSource) -> None:
        self._stores = stores
        self._charts = charts

    async def results(self, user_id: str, run_ids: Sequence[str]) -> dict[str, Result]:
        return await self._stores.results.for_runs(user_id, list(run_ids)) if run_ids else {}

    async def handle(self, user_id: str, handle_id: str) -> HandleRecord | None:
        try:
            return await self._stores.handles.get(user_id, handle_id)
        except HandleError:
            return None

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        return await self._charts.get_owned_charts(list(chart_ids), user_id) if chart_ids else {}


# Number formatting


def _unit_key(unit: str) -> str:
    return unit.strip().lower().replace("µ", "u").replace("μ", "u").replace("³", "3").replace(" ", "")


def _plain_number(value: float) -> str:
    """A float with no pollutant behind it.

    From a million up, the whole number with thousands grouped, so no
    integer digit is lost (1234567.0 is "1,234,567"). Below that, whole
    numbers print without decimals; from 1, two decimals; from 0.001 to 1,
    three significant figures; trailing zeros dropped. Below 0.001, three
    significant figures in scientific form.
    """
    if value == 0:
        return "0"
    size = abs(value)
    if size >= 1e6:
        return f"{value:,.0f}"
    if size < 1e-3:
        return f"{value:.3g}"
    if value.is_integer():
        return str(int(value))
    places = 2 if size >= 1 else 2 - math.floor(math.log10(size))
    return f"{value:.{places}f}".rstrip("0").rstrip(".")


def format_value(value: float | int | str, pollutant: str | None) -> str:
    """A finding's value as printed: truncated to the pollutant's reporting decimals when there is one."""
    if isinstance(value, str) or isinstance(value, bool):
        return str(value)
    if pollutant is not None:
        decimals = load_standards()[pollutant].decimals
        # "+ 0.0" turns a negative zero, which a tiny negative truncates to, into zero.
        return f"{truncate_to_reporting_precision(pollutant, float(value)) + 0.0:.{decimals}f}"
    if isinstance(value, int):
        return str(value)
    return _plain_number(value)


def pollutant_named(record: HandleRecord) -> str | None:
    """The standards pollutant a handle record holds, if it names one.

    A source's own record names it in its ``pollutant`` parameter; any record
    names it by a quantity that starts with the pollutant's standards name,
    as "Ozone concentration" does, which derived handles carry on.
    """
    standards = load_standards()
    named = record.parameters.get("pollutant")
    if (record.operation or "").startswith("sources.") and isinstance(named, str) and named in standards:
        return named
    quantity = record.descriptor.quantity or ""
    for key, info in standards.items():
        if quantity == info.name or quantity.startswith(info.name + " "):
            return key
    return None


async def finding_pollutant(reader: RenderReader, user_id: str, finding: Finding, cache: dict[str, HandleRecord | None]) -> str | None:
    """The pollutant whose reporting decimals format ``finding``, or None.

    The nearest generation of the finding's lineage that names a pollutant
    decides, and only when it names exactly one. The decimals apply only to a
    value in the pollutant's standards unit, so the finding's unit must be it.
    """
    if finding.unit is None or isinstance(finding.value, str):
        return None
    generation = [finding.source_handle]
    seen = set(generation)
    while generation and len(seen) <= _MAX_LINEAGE:
        records: list[HandleRecord] = []
        for handle in generation:
            if handle not in cache:
                cache[handle] = await reader.handle(user_id, handle)
            record = cache[handle]
            if record is not None:
                records.append(record)
        named = {p for p in (pollutant_named(r) for r in records) if p is not None}
        if named:
            if len(named) != 1:
                return None
            pollutant = named.pop()
            unit = load_standards()[pollutant].unit
            return pollutant if _unit_key(finding.unit) == _unit_key(unit) else None
        generation = [p for r in records for p in r.parents if p not in seen]
        seen.update(generation)
    return None


# What the body refers to, resolved before building


@dataclass
class _Resolved:
    # (run_id, name) -> printed value and unit, or None when the finding is missing.
    findings: dict[tuple[str, str], str | None] = field(default_factory=dict)
    # A finding name shared by several findings of the same result.
    ambiguous: set[tuple[str, str]] = field(default_factory=set)
    charts: dict[str, dict[str, Any]] = field(default_factory=dict)
    pngs: dict[str, bytes] = field(default_factory=dict)


def _bodies(sections: Sequence[Section], revisions: Mapping[str, Revision]) -> list[SectionBody]:
    return [revisions[s.id].body for s in sections if s.id in revisions]


async def _resolve(
    bodies: Sequence[SectionBody], *, user_id: str, reader: RenderReader,
) -> _Resolved:
    resolved = _Resolved()
    refs = list(dict.fromkeys(
        (node.attrs.run_id, node.attrs.name)
        for body in bodies for _, node in inline_nodes(body) if isinstance(node, FindingRef)
    ))
    results = await reader.results(user_id, list(dict.fromkeys(run_id for run_id, _ in refs)))
    handles: dict[str, HandleRecord | None] = {}
    for run_id, name in refs:
        result = results.get(run_id)
        matches = [f for f in result.findings if f.name == name] if result is not None else []
        if len(matches) != 1:
            resolved.findings[(run_id, name)] = None
            if len(matches) > 1:
                resolved.ambiguous.add((run_id, name))
            continue
        finding = matches[0]
        text = format_value(finding.value, await finding_pollutant(reader, user_id, finding, handles))
        resolved.findings[(run_id, name)] = f"{text} {finding.unit}" if finding.unit else text

    chart_ids = list(dict.fromkeys(c for body in bodies for ref in figure_refs(body) for c in ref.attrs.charts))
    resolved.charts = await reader.charts(user_id, chart_ids)
    for chart_id, payload in resolved.charts.items():
        try:
            png = await figure_png(payload)
        except Exception as exc:
            logger.warning("document_figure_failed", extra={"_chart_id": chart_id, "_error": type(exc).__name__})
            png = None
        if png is not None:
            resolved.pngs[chart_id] = png
    return resolved


# Building the Word file


def _style(doc: DocxDocument, name: str) -> str | None:
    """``name`` when the template has that style, else None for the default paragraph style."""
    try:
        doc.styles[name]
    except KeyError:
        return None
    return name


def _element(tag: str, **attrs: str) -> Any:
    element = OxmlElement(tag)
    for key, value in attrs.items():
        element.set(qn(f"w:{key}"), value)
    return element


def _field_char(paragraph: DocxParagraph, kind: str, *, dirty: bool = False) -> None:
    attrs = {"fldCharType": kind}
    if dirty:
        attrs["dirty"] = "true"
    paragraph.add_run()._r.append(_element("w:fldChar", **attrs))


def clean_text(text: str) -> str:
    """``text`` as Word can hold it: tabs kept, every line or page break a line
    break, and characters XML cannot hold dropped."""
    return _NOT_XML.sub("", _BREAKS.sub("\n", text))


def _run(paragraph: DocxParagraph, text: str = "") -> DocxRun:
    """A run of ``text``; the one way text is added to the file."""
    return paragraph.add_run(clean_text(text))


def _paragraph(doc: DocxDocument, text: str = "", style: str | None = None) -> DocxParagraph:
    paragraph = doc.add_paragraph(style=style)
    if text:
        _run(paragraph, text)
    return paragraph


def add_field(paragraph: DocxParagraph, instruction: str, result: str, *, dirty: bool = False) -> DocxRun:
    """A complex field: its code, then ``result`` as the value shown until Word updates it."""
    _field_char(paragraph, "begin", dirty=dirty)
    code = _element("w:instrText")
    code.set(qn("xml:space"), "preserve")
    code.text = clean_text(f" {instruction} ")
    paragraph.add_run()._r.append(code)
    _field_char(paragraph, "separate")
    shown = _run(paragraph, result)
    _field_char(paragraph, "end")
    return shown


def _update_fields_on_open(doc: DocxDocument) -> None:
    settings: Any = doc.settings.element
    if settings.find(qn("w:updateFields")) is not None:
        return
    settings.insert_element_before(_element("w:updateFields", val="true"), *_AFTER_UPDATE_FIELDS)


def _box(paragraph: DocxParagraph, fill: str) -> None:
    """Shade ``paragraph`` and draw a border round it, so it stands out on screen and in print."""
    ppr: Any = paragraph._p.get_or_add_pPr()
    borders = _element("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        borders.append(_element(f"w:{side}", val="single", sz="8", space="4", color=_BORDER_COLOR))
    ppr.insert_element_before(borders, *_AFTER_PBDR)
    ppr.insert_element_before(_element("w:shd", val="clear", color="auto", fill=fill), *_AFTER_SHD)


def _notice_run(paragraph: DocxParagraph, text: str) -> DocxRun:
    run = _run(paragraph, text)
    run.bold = True
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return run


def _notice(doc: DocxDocument, text: str) -> DocxParagraph:
    paragraph = doc.add_paragraph()
    run = _run(paragraph, text)
    run.bold = True
    run.italic = True
    _box(paragraph, _NOTICE_FILL)
    return paragraph


def _text_width(doc: DocxDocument) -> int:
    section = doc.sections[-1]
    if section.page_width is None or section.left_margin is None or section.right_margin is None:
        return int(Inches(6))
    return int(section.page_width - section.left_margin - section.right_margin)


def _text_height(doc: DocxDocument) -> int:
    section = doc.sections[-1]
    if section.page_height is None or section.top_margin is None or section.bottom_margin is None:
        return int(Inches(9))
    return int(section.page_height - section.top_margin - section.bottom_margin)


def _with_period(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else f"{text}."


class _Builder:
    def __init__(
        self, doc: DocxDocument, resolved: _Resolved, numbers: Mapping[str, int],
    ) -> None:
        self.doc = doc
        self.resolved = resolved
        self.numbers = numbers
        self.figures = 0
        self.width = _text_width(doc)
        self.height = int(_text_height(doc) * _PICTURE_HEIGHT_SHARE)
        self.normal = _style(doc, "Normal")

    def inlines(self, paragraph: DocxParagraph, nodes: Iterable[Text | FindingRef | SectionRef]) -> None:
        for node in nodes:
            if isinstance(node, Text):
                run = _run(paragraph, node.text)
                marks = {m.type for m in node.marks}
                run.bold = True if "bold" in marks else None
                run.italic = True if "italic" in marks else None
            elif isinstance(node, FindingRef):
                key = (node.attrs.run_id, node.attrs.name)
                shown = self.resolved.findings.get(key)
                if shown is not None:
                    _run(paragraph, shown)
                elif key in self.resolved.ambiguous:
                    _notice_run(paragraph, f"[ambiguous finding: {node.attrs.name}]")
                else:
                    _notice_run(paragraph, f"[missing finding: {node.attrs.name}]")
            else:
                number = self.numbers.get(node.attrs.key)
                if number is None:
                    _notice_run(paragraph, f"[missing section: {node.attrs.key}]")
                else:
                    _run(paragraph, f"Section {number}")

    def body(self, body: SectionBody) -> None:
        for block in body.content:
            if isinstance(block, Heading):
                self.inlines(self.doc.add_paragraph(style=_style(self.doc, f"Heading {block.attrs.level}")), block.content)
            elif isinstance(block, Paragraph):
                self.inlines(self.doc.add_paragraph(style=self.normal), block.content)
            elif isinstance(block, BulletList):
                self.items(block, "List Bullet", restart=False)
            elif isinstance(block, OrderedList):
                self.items(block, "List Number", restart=True)
            elif isinstance(block, FigureRef):
                self.figure(block)
            elif isinstance(block, TableRef):
                _notice(self.doc, TABLE_PLACEHOLDER)
            elif isinstance(block, ExternalFigure):
                _notice(self.doc, EXTERNAL_FIGURE_PLACEHOLDER)
            elif isinstance(block, GapNode):
                self.gap(block)

    def items(self, block: BulletList | OrderedList, style_name: str, *, restart: bool) -> None:
        style = _style(self.doc, style_name)
        num_id = self._restarted_numbering(style) if restart and style is not None else None
        continued = _style(self.doc, "List Continue") or self.normal
        for item in block.content:
            for index, paragraph in enumerate(item.content):
                target = self.doc.add_paragraph(style=style if index == 0 else continued)
                if index == 0 and num_id is not None:
                    numbering: Any = target._p.get_or_add_pPr().get_or_add_numPr()
                    numbering.get_or_add_ilvl().val = 0
                    numbering.get_or_add_numId().val = num_id
                self.inlines(target, paragraph.content)

    def _restarted_numbering(self, style_name: str) -> int | None:
        """A numbering instance of ``style_name``'s list that starts again at 1, or None when the style has none."""
        try:
            style: Any = self.doc.styles[style_name]
            num_id = style.element.pPr.numPr.numId.val
            numbering: Any = self.doc.part.numbering_part.element
            abstract = numbering.num_having_numId(num_id).abstractNumId.val
            num = numbering.add_num(abstract)
            num.add_lvlOverride(ilvl=0).add_startOverride(1)
            return int(num.numId)
        except (AttributeError, KeyError, NotImplementedError):
            # NotImplementedError: python-docx cannot add a numbering part to a template without one.
            return None

    def figure(self, block: FigureRef) -> None:
        self.figures += 1
        titles: list[str] = []
        for chart_id in block.attrs.charts:
            payload = self.resolved.charts.get(chart_id)
            if payload is None:
                _notice(self.doc, f"Figure not available: chart {chart_id} was not found.")
                continue
            chart_type = str(payload.get("type") or "unknown")
            titles.append(str(payload.get("title") or f"{chart_type} chart"))
            png = self.resolved.pngs.get(chart_id)
            if png is None:
                _notice(self.doc, f"Figure not drawn: a {chart_type} chart cannot be drawn for export yet.")
                continue
            if not self.picture(png):
                _notice(self.doc, f"Figure not drawn: the {chart_type} chart's image could not be read.")
        caption = self.doc.add_paragraph(style=_style(self.doc, "Caption"))
        _run(caption, "Figure ")
        add_field(caption, SEQ_INSTRUCTION, str(self.figures))
        tail = [_with_period("; ".join(titles))] if titles else []
        if block.attrs.caption:
            tail.append(_with_period(block.attrs.caption))
        _run(caption, ". " + " ".join(tail) if tail else ".")

    def picture(self, png: bytes) -> bool:
        """``png`` at the text width, or shorter to fit the page's height, keeping its shape; False when unreadable."""
        paragraph = self.doc.add_paragraph(style=self.normal)
        paragraph.paragraph_format.keep_with_next = True
        try:
            shape = paragraph.add_run().add_picture(io.BytesIO(png), width=self.width)
        except Exception as exc:
            logger.warning("document_picture_failed", extra={"_error": type(exc).__name__})
            paragraph._p.getparent().remove(paragraph._p)
            return False
        if shape.height > self.height:
            shape.width = Emu(int(shape.width * self.height / shape.height))
            shape.height = Emu(self.height)
        return True

    def gap(self, block: GapNode) -> None:
        paragraph = self.doc.add_paragraph()
        label = _run(paragraph, "Missing: ")
        label.bold = True
        _run(paragraph, _with_period(block.attrs.missing) + " ")
        reason = _run(paragraph, _with_period(block.attrs.reason))
        reason.italic = True
        _box(paragraph, _GAP_FILL)


def _open(template_path: str | Path | None) -> DocxDocument:
    """The template with its body emptied, keeping its styles and page setup; python-docx's default without one."""
    if template_path is None:
        return open_docx()
    doc = open_docx(str(template_path))
    body: Any = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    return doc


def _front_matter(doc: DocxDocument, title: str) -> None:
    _paragraph(doc, title, _style(doc, "Title"))
    heading = _style(doc, "TOC Heading") or _style(doc, "Heading 1")
    _paragraph(doc, CONTENTS_TITLE, heading)
    add_field(doc.add_paragraph(), TOC_INSTRUCTION, FIELD_PLACEHOLDER, dirty=True)
    _paragraph(doc, FIGURES_TITLE, heading)
    add_field(doc.add_paragraph(), FIGURES_INSTRUCTION, FIELD_PLACEHOLDER, dirty=True)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    _update_fields_on_open(doc)


def _build(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision],
    numbers: Mapping[str, int], resolved: _Resolved, template_path: str | Path | None,
) -> bytes:
    doc = _open(template_path)
    _front_matter(doc, document.title)
    builder = _Builder(doc, resolved, numbers)
    heading = _style(doc, "Heading 1")
    for section in sections:
        _paragraph(doc, f"{numbers[section.key]} {section.title}", heading)
        revision = revisions.get(section.id)
        if revision is None:
            _notice(doc, NOT_WRITTEN)
        else:
            builder.body(revision.body)
    output = io.BytesIO()
    doc.save(output)
    return output.getvalue()


async def render_docx(
    document: Document, sections: Sequence[Section], revisions: Mapping[str, Revision], *,
    user_id: str, reader: RenderReader, template_path: str | Path | None = None,
) -> bytes:
    """The document as .docx bytes.

    ``sections`` are the document's sections in order and ``revisions`` each
    one's current revision by section id. Excluded sections are left out; the
    rest are numbered 1, 2, 3 by their place among those rendered. Styles are
    looked up by name in ``template_path``, a .docx, or in python-docx's
    default document.
    """
    rendered = [s for s in sections if s.status != "excluded"]
    numbers = {s.key: index for index, s in enumerate(rendered, start=1)}
    resolved = await _resolve(_bodies(rendered, revisions), user_id=user_id, reader=reader)
    return await asyncio.to_thread(_build, document, rendered, revisions, numbers, resolved, template_path)


__all__ = [
    "EXTERNAL_FIGURE_PLACEHOLDER",
    "NOT_WRITTEN",
    "TABLE_PLACEHOLDER",
    "ChartSource",
    "RenderReader",
    "StoresReader",
    "add_field",
    "clean_text",
    "finding_pollutant",
    "format_value",
    "pollutant_named",
    "render_docx",
]
