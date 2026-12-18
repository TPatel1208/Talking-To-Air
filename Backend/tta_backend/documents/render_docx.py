"""A document as a Word file, built from its sections' current revisions.

Everything a body refers to is read first: the results its findings belong
to, the handles behind each finding (for the pollutant whose reporting
precision formats it), the charts and map tables its figures draw, each drawn
to a print PNG (``print_figures``), and the tables it shows, read in full from
each table's source handle when that is still stored. The file is then built
with python-docx off the event loop.

A figure of several charts is a panel figure: its panels sit two across in a
borderless table, labelled (a), (b) and so on, under one caption; maps of one
kind share an extent. Captions name the chart or table, then its lineage
(``captions.lineage``), then the writer's sentence.

Section, figure, table and contents numbers are computed here and never
stored. The contents and the lists of figures and tables are Word TOC fields,
and each caption number is a SEQ field whose cached result is the computed
number, so the file reads correctly before Word updates its fields.

A finding, section or chart that cannot be found renders as a visible notice;
rendering never fails on stale references. Every string written passes
through ``clean_text``, so characters XML cannot hold never reach the file.
"""
from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import logging
import re
import string
from xml.sax.saxutils import escape
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from docx import Document as open_docx
from docx.document import Document as DocxDocument
from docx.enum.text import WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt
from docx.table import Table as DocxTable
from docx.table import _Cell
from docx.text.paragraph import Paragraph as DocxParagraph
from docx.text.run import Run as DocxRun
import pandas as pd

from tta_backend.datasets.standards import load_standards
from tta_backend.documents.artifacts import is_map_table
from tta_backend.documents.captions import date_span, lineage, panel_dates, recorded_sources, source_handles
from tta_backend.documents.checks import flagged_numbers
from tta_backend.documents.model import Document, Revision, Section
from tta_backend.documents.numbers import format_value, unit_key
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
    table_refs,
)
from tta_backend.documents.print_figures import (
    figure_kind,
    panel_width_in,
    print_png,
    shared_extent,
)
from tta_backend.documents.report_tables import MAX_REPORT_ROWS, ReportCell, ReportTable, report_table
from tta_backend.harness.capabilities.common import area_label
from tta_backend.harness.handles.errors import HandleError
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.handles.payloads import PayloadStore
from tta_backend.harness.results import Finding, Result
from tta_backend.harness.storage import Stores
from tta_backend.services.artifact_store import is_table_id

logger = logging.getLogger(__name__)

NOT_WRITTEN = "This section has not been written."
UNVERIFIED_NOTE = (
    "Highlighted numbers in this section were typed by the writer, not drawn from a finding; "
    "check them against the results."
)
EXTERNAL_FIGURE_PLACEHOLDER = "External figures are not available yet."
CONTENTS_TITLE = "Contents"
FIGURES_TITLE = "List of figures"
TABLES_TITLE = "List of tables"
FIELD_PLACEHOLDER = "Update this field in Word (right-click, Update Field) to fill it in."
TOC_INSTRUCTION = 'TOC \\o "1-3" \\h \\z \\u'
FIGURES_INSTRUCTION = 'TOC \\h \\z \\c "Figure"'
TABLES_INSTRUCTION = 'TOC \\h \\z \\c "Table"'
SEQ_INSTRUCTION = "SEQ Figure \\* ARABIC"
TABLE_SEQ_INSTRUCTION = "SEQ Table \\* ARABIC"
# Shown in place of a table whose rows were cut when stored and whose source data is gone.
STORED_COPY_NOTICE = "The source data is no longer stored, so the table shows the {shown:,} of {total:,} rows kept with it."

# How far up a finding's lineage the pollutant is looked for.
_MAX_LINEAGE = 64
# A notice's shading and border, light enough to print.
_NOTICE_FILL = "F2F2F2"
_GAP_FILL = "FFF2CC"
_BORDER_COLOR = "7F7F7F"
# A report table's header shading, and an exceedance cell's.
_HEADER_FILL = "D9D9D9"
_EXCEEDANCE_FILL = "F4B183"
_TABLE_FONT = Pt(8)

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
# Figure kinds drawn as maps, which share an extent when they are panels of one figure.
_MAP_KINDS = frozenset({"heatmap", "polygon_map", "monitor_map"})
_PANELS_ACROSS = 2
# Disclosure wordings that mark a run's data as preliminary.
_PRELIMINARY_MARKERS = ("preliminary", "not yet certified")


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

    async def tables(self, user_id: str, table_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """The user's stored tables among ``table_ids``, each ``{"title", "columns", "rows", "metadata"}``, by id."""
        ...

    async def table_frame(self, user_id: str, handle_id: str) -> pd.DataFrame | None:
        """Every row of the user's table handle ``handle_id``; None when it is not a stored table."""
        ...


class ChartSource(Protocol):
    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict[str, Any]]: ...


class TableSource(Protocol):
    async def owned_table(self, artifact_id: str, user_id: str) -> dict[str, Any]: ...


class StoresReader:
    """A RenderReader over the harness stores, the chart service, the table store and the payload store.

    Without a table store no table is found; without a payload store a
    table prints the rows stored with it.
    """

    def __init__(
        self, stores: Stores, charts: ChartSource, tables: TableSource | None = None,
        payloads: PayloadStore | None = None,
    ) -> None:
        self._stores = stores
        self._charts = charts
        self._tables = tables
        self._payloads = payloads

    async def results(self, user_id: str, run_ids: Sequence[str]) -> dict[str, Result]:
        return await self._stores.results.for_runs(user_id, list(run_ids)) if run_ids else {}

    async def handle(self, user_id: str, handle_id: str) -> HandleRecord | None:
        try:
            return await self._stores.handles.get(user_id, handle_id)
        except HandleError:
            return None

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        return await self._charts.get_owned_charts(list(chart_ids), user_id) if chart_ids else {}

    async def tables(self, user_id: str, table_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        if self._tables is None:
            return found
        for table_id in dict.fromkeys(table_ids):
            try:
                found[table_id] = await self._tables.owned_table(table_id, user_id)
            except KeyError:
                # Missing and another user's alike.
                continue
        return found

    async def table_frame(self, user_id: str, handle_id: str) -> pd.DataFrame | None:
        if self._payloads is None:
            return None
        record = await self.handle(user_id, handle_id)
        if record is None or record.kind != "table" or record.origin != "derived":
            return None
        try:
            data = await self._payloads.open(record)
        except (HandleError, OSError, TypeError, ValueError) as exc:
            logger.warning("document_table_unreadable", extra={"_handle": handle_id, "_error": type(exc).__name__})
            return None
        return data if isinstance(data, pd.DataFrame) else None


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
            return pollutant if unit_key(finding.unit) == unit_key(unit) else None
        generation = [p for r in records for p in r.parents if p not in seen]
        seen.update(generation)
    return None


# What the body refers to, resolved before building


@dataclass(frozen=True)
class _Panel:
    artifact_id: str
    # None when the chart or table was not found.
    payload: Mapping[str, Any] | None
    kind: str | None
    png: bytes | None


@dataclass(frozen=True)
class _Figure:
    panels: tuple[_Panel, ...]
    lineage: str


@dataclass(frozen=True)
class _Table:
    table_id: str
    title: str | None
    # None when the table was not found.
    report: ReportTable | None
    lineage: str = ""
    notice: str | None = None


@dataclass
class _Resolved:
    # (run_id, name) -> printed value and unit, or None when the finding is missing.
    findings: dict[tuple[str, str], str | None] = field(default_factory=dict)
    # A finding name shared by several findings of the same result.
    ambiguous: set[tuple[str, str]] = field(default_factory=set)
    # Every figure and every table of the bodies, in document order.
    figures: list[_Figure] = field(default_factory=list)
    tables: list[_Table] = field(default_factory=list)


def _bodies(sections: Sequence[Section], revisions: Mapping[str, Revision]) -> list[SectionBody]:
    return [revisions[s.id].body for s in sections if s.id in revisions]


class _Lineage:
    """Handle records and results read once each, for the pollutants, areas and disclosures captions and values need."""

    def __init__(self, reader: RenderReader, user_id: str) -> None:
        self.reader = reader
        self.user_id = user_id
        self.records: dict[str, HandleRecord | None] = {}
        self.results: dict[str, Result | None] = {}

    async def record(self, handle_id: str) -> HandleRecord | None:
        if handle_id not in self.records:
            self.records[handle_id] = await self.reader.handle(self.user_id, handle_id)
        return self.records[handle_id]

    async def load_results(self, run_ids: Iterable[str]) -> None:
        wanted = [r for r in dict.fromkeys(run_ids) if r not in self.results]
        if not wanted:
            return
        found = await self.reader.results(self.user_id, wanted)
        for run_id in wanted:
            self.results[run_id] = found.get(run_id)

    async def area(self, handle_ids: Sequence[str]) -> str | None:
        """The area name the nearest generation of the handles' lineage records, when it names exactly one."""
        generation = list(dict.fromkeys(handle_ids))
        seen = set(generation)
        while generation and len(seen) <= _MAX_LINEAGE:
            records = [r for r in [await self.record(h) for h in generation] if r is not None]
            names = {name for name in (area_label(r.descriptor.region) for r in records) if name}
            if names:
                return names.pop() if len(names) == 1 else None
            generation = [p for r in records for p in r.parents if p not in seen]
            seen.update(generation)
        return None

    async def preliminary(self, payloads: Sequence[Mapping[str, Any]]) -> bool:
        """Whether a run that drew the payloads disclosed preliminary data."""
        run_ids = [str(r) for p in payloads if isinstance(r := (p.get("metadata") or {}).get("run_id"), str)]
        await self.load_results(run_ids)
        return any(
            marker in disclosure.lower()
            for run_id in run_ids if (result := self.results.get(run_id)) is not None
            for disclosure in result.disclosures
            for marker in _PRELIMINARY_MARKERS
        )

    async def caption(self, payloads: Sequence[Mapping[str, Any]]) -> str:
        handles = [h for p in payloads for h in source_handles(p)]
        return lineage(payloads, area=await self.area(handles), preliminary=await self.preliminary(payloads))


async def _resolve(
    bodies: Sequence[SectionBody], *, user_id: str, reader: RenderReader,
) -> _Resolved:
    resolved = _Resolved()
    known = _Lineage(reader, user_id)
    refs = list(dict.fromkeys(
        (node.attrs.run_id, node.attrs.name)
        for body in bodies for _, node in inline_nodes(body) if isinstance(node, FindingRef)
    ))
    await known.load_results(run_id for run_id, _ in refs)
    for run_id, name in refs:
        result = known.results.get(run_id)
        matches = [f for f in result.findings if f.name == name] if result is not None else []
        if len(matches) != 1:
            resolved.findings[(run_id, name)] = None
            if len(matches) > 1:
                resolved.ambiguous.add((run_id, name))
            continue
        finding = matches[0]
        text = format_value(finding.value, await finding_pollutant(reader, user_id, finding, known.records))
        resolved.findings[(run_id, name)] = f"{text} {finding.unit}" if finding.unit else text

    figures = [ref for body in bodies for ref in figure_refs(body)]
    shown = [ref for body in bodies for ref in table_refs(body)]
    figure_ids = list(dict.fromkeys(c for ref in figures for c in ref.attrs.charts))
    charts = await reader.charts(user_id, [i for i in figure_ids if not is_table_id(i)])
    table_ids = [i for i in figure_ids if is_table_id(i)] + [ref.attrs.table for ref in shown]
    tables = await reader.tables(user_id, list(dict.fromkeys(table_ids))) if table_ids else {}
    drawn: dict[tuple[str, float, Any], bytes | None] = {}
    for ref in figures:
        resolved.figures.append(await _figure(ref, charts, tables, drawn, known))
    for table_ref in shown:
        resolved.tables.append(await _table(table_ref, tables, known))
    return resolved


async def _figure(
    ref: FigureRef, charts: Mapping[str, Mapping[str, Any]], tables: Mapping[str, Mapping[str, Any]],
    drawn: dict[tuple[str, float, Any], bytes | None], known: _Lineage,
) -> _Figure:
    """A figure's panels, each drawn at its panel width, maps of one kind framed alike."""
    found = [(c, (tables if is_table_id(c) else charts).get(c)) for c in ref.attrs.charts]
    payloads = [p for _, p in found if p is not None]
    kinds = {figure_kind(p) for p in payloads}
    width = panel_width_in(len(ref.attrs.charts))
    extent = None
    if len(payloads) > 1 and len(kinds) == 1 and kinds <= _MAP_KINDS:
        extent = shared_extent(payloads)
    panels: list[_Panel] = []
    for chart_id, payload in found:
        kind = figure_kind(payload) if payload is not None else None
        png: bytes | None = None
        if payload is not None and kind is not None:
            key = (chart_id, width, extent)
            if key not in drawn:
                try:
                    drawn[key] = await print_png(payload, width_in=width, extent=extent)
                except Exception as exc:
                    logger.warning("document_figure_failed", extra={"_chart_id": chart_id, "_error": type(exc).__name__})
                    drawn[key] = None
            png = drawn[key]
        panels.append(_Panel(chart_id, payload, kind, png))
    return _Figure(tuple(panels), await known.caption(payloads) if payloads else "")


def _plain_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The frame's rows as plain Python values: numbers, strings and None, a time as its date when every time
    in its column is midnight and as date, hour and minute otherwise. ValueError when the frame cannot be
    written so, as with repeated column names."""
    if frame.columns.duplicated().any():
        raise ValueError("repeated column names")
    frame = frame.copy()
    for column in frame.columns:
        times = frame[column]
        if pd.api.types.is_datetime64_any_dtype(times):
            whole_days = bool((times.dropna() == times.dropna().dt.normalize()).all())
            frame[column] = times.dt.strftime("%Y-%m-%d" if whole_days else "%Y-%m-%d %H:%M").where(times.notna(), None)
    rows: list[dict[str, Any]] = json.loads(frame.to_json(orient="records", date_format="iso"))
    return rows


async def _table(ref: TableRef, tables: Mapping[str, Mapping[str, Any]], known: _Lineage) -> _Table:
    """A table in full from its source handle when that is stored, else the rows stored with it."""
    table_id = ref.attrs.table
    payload = tables.get(table_id)
    if payload is None:
        return _Table(table_id, None, None)
    metadata: Mapping[str, Any] = payload.get("metadata") or {}
    found_colouring = metadata.get("colouring")
    colouring: Mapping[str, Any] = found_colouring if isinstance(found_colouring, Mapping) else {}
    handles = source_handles(payload)
    record = await known.record(handles[0]) if len(handles) == 1 else None
    pollutant = pollutant_named(record) if record is not None else None
    if pollutant is None and isinstance(colouring.get("pollutant"), str) and colouring["pollutant"] in load_standards():
        pollutant = colouring["pollutant"]
    unit = next((u for u in (metadata.get("unit"), colouring.get("unit")) if isinstance(u, str) and u), None)

    # A map table's rows are its own colouring of the source, so it prints as stored.
    frame = None
    if record is not None and not is_map_table(metadata):
        frame = await known.reader.table_frame(known.user_id, record.id)
    notice: str | None = None
    rows: list[Mapping[str, Any]] = []
    if frame is not None:
        try:
            rows = list(_plain_rows(frame.head(MAX_REPORT_ROWS)))
        except (ValueError, TypeError, OverflowError) as exc:
            logger.warning("document_table_unwritable", extra={"_table_id": table_id, "_error": type(exc).__name__})
            frame = None
    if frame is not None:
        columns = [str(c) for c in frame.columns]
        total = len(frame)
    else:
        columns = [str(c) for c in payload.get("columns") or []]
        rows = [r for r in payload.get("rows") or [] if isinstance(r, Mapping)]
        stored_total = metadata.get("row_count")
        total = stored_total if isinstance(stored_total, int) and stored_total > len(rows) else len(rows)
        if total > len(rows) and len(rows) < MAX_REPORT_ROWS:
            notice = STORED_COPY_NOTICE.format(shown=len(rows), total=total)
    report = report_table(columns, rows, pollutant=pollutant, unit=unit)
    if total > report.total_rows:
        report = dataclasses.replace(report, total_rows=total, truncated=True)
    title = payload.get("title")
    return _Table(
        table_id, str(title) if title else None, report, await known.caption([payload]), notice or report.notice,
    )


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
        self.tables = 0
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
                if "unverified" in marks:
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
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
                self.table(block)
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
        figure = self.resolved.figures[self.figures]
        self.figures += 1
        titles: list[str] = []
        many = len(figure.panels) > 1
        for index, panel in enumerate(figure.panels):
            if panel.payload is not None:
                title = str(panel.payload.get("title") or f"{panel.kind or 'chart'}")
                titles.append(f"({_letter(index)}) {title}" if many else title)
        shared = _shared_title(figure.panels) if many else None
        if shared is not None:
            titles = [shared]
        if many:
            self.panels(figure)
        else:
            for panel in figure.panels:
                problem = _undrawn(panel)
                if problem is not None:
                    _notice(self.doc, problem)
                elif panel.png is not None and not self.picture(panel.png):
                    _notice(self.doc, f"Figure not drawn: the image of {panel.artifact_id} could not be read.")
        caption = self.doc.add_paragraph(style=_style(self.doc, "Caption"))
        _run(caption, "Figure ")
        add_field(caption, SEQ_INSTRUCTION, str(self.figures))
        _run(caption, _caption_tail(["; ".join(titles)] if titles else [], figure.lineage, block.attrs.caption))

    def panels(self, figure: _Figure) -> None:
        """The panels two across in a borderless table, each labelled (a), (b), ... above its picture."""
        count = len(figure.panels)
        rows = -(-count // _PANELS_ACROSS)
        table = self.doc.add_table(rows=rows, cols=_PANELS_ACROSS)
        _borderless(table)
        table.autofit = False
        column = Emu(self.width // _PANELS_ACROSS)
        for cells in (row.cells for row in table.rows):
            for cell in cells:
                cell.width = column
        for row in table.rows:
            _row_property(row, "w:cantSplit")
        for index, panel in enumerate(figure.panels):
            cell = table.cell(index // _PANELS_ACROSS, index % _PANELS_ACROSS)
            label = cell.paragraphs[0]
            label.paragraph_format.keep_with_next = True
            _run(label, f"({_letter(index)})").bold = True
            problem = _undrawn(panel)
            picture = cell.add_paragraph()
            if problem is not None:
                _run(picture, problem).italic = True
                continue
            assert panel.png is not None
            try:
                shape = picture.add_run().add_picture(io.BytesIO(panel.png), width=Emu(int(column) - int(Inches(0.1))))
            except Exception as exc:
                logger.warning("document_picture_failed", extra={"_error": type(exc).__name__})
                _run(picture, f"Figure not drawn: the image of {panel.artifact_id} could not be read.").italic = True
                continue
            _fit_height(shape, self.height)
        # The caption stays on the page of the panels' last row.
        for cell in table.rows[-1].cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True

    def table(self, block: TableRef) -> None:
        shown = self.resolved.tables[self.tables]
        self.tables += 1
        caption = self.doc.add_paragraph(style=_style(self.doc, "Caption"))
        caption.paragraph_format.keep_with_next = True
        _run(caption, "Table ")
        add_field(caption, TABLE_SEQ_INSTRUCTION, str(self.tables))
        titles = [shown.title] if shown.title else []
        _run(caption, _caption_tail(titles, shown.lineage, block.attrs.caption))
        if shown.report is None:
            _notice(self.doc, f"Table not available: table {shown.table_id} was not found.")
            return
        if not shown.report.rows:
            _notice(self.doc, "The table has no rows.")
        else:
            self.report(shown.report)
        if shown.notice:
            _notice(self.doc, shown.notice)

    def report(self, report: ReportTable) -> None:
        """A report table: header and units rows repeated on each page, exceedances bold and shaded."""
        table = self.doc.add_table(rows=0, cols=len(report.headers))
        grid = _style(self.doc, "Table Grid")
        if grid is not None:
            table.style = grid
        heads = [tuple(report.headers)] + ([tuple(report.units)] if report.units is not None else [])
        for depth, texts in enumerate(heads):
            row = table.add_row()
            _row_property(row, "w:cantSplit")
            _row_property(row, "w:tblHeader")
            for cell, text in zip(_cells(row, table), texts, strict=True):
                _shade(cell, _HEADER_FILL)
                run = _run(cell.paragraphs[0], text)
                run.font.size = _TABLE_FONT
                run.bold = True if depth == 0 else None
                run.italic = True if depth > 0 else None
        _append_rows(table, report.rows)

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
        _fit_height(shape, self.height)
        return True

    def gap(self, block: GapNode) -> None:
        paragraph = self.doc.add_paragraph()
        label = _run(paragraph, "Missing: ")
        label.bold = True
        _run(paragraph, _with_period(block.attrs.missing) + " ")
        reason = _run(paragraph, _with_period(block.attrs.reason))
        reason.italic = True
        _box(paragraph, _GAP_FILL)


def _cell_text_xml(text: str) -> str:
    """A cell's text as w:t runs, each line break a w:br and each tab a w:tab."""
    lines = []
    for line in clean_text(text).split("\n"):
        parts = [f'<w:t xml:space="preserve">{escape(part)}</w:t>' if part else "" for part in line.split("\t")]
        lines.append("<w:tab/>".join(parts))
    return "<w:br/>".join(lines)


def _append_rows(table: DocxTable, rows: Sequence[Sequence[ReportCell]]) -> None:
    """The body rows of a report table, written as XML in one parse: python-docx's per-element calls take
    seconds for a table of thousands of rows. Each row is kept whole on a page, as the header rows are."""
    widths = [str(col.w.twips) if col.w is not None else "0" for col in table._tbl.tblGrid.gridCol_lst]
    size = str(int(_TABLE_FONT.pt * 2))
    xml: list[str] = [f"<w:tbl {nsdecls('w')}>"]
    for values in rows:
        xml.append('<w:tr><w:trPr><w:cantSplit w:val="true"/></w:trPr>')
        for width, value in zip(widths, values, strict=True):
            shade = f'<w:shd w:val="clear" w:color="auto" w:fill="{_EXCEEDANCE_FILL}"/>' if value.emphasis else ""
            align = '<w:pPr><w:jc w:val="right"/></w:pPr>' if value.numeric else ""
            bold = "<w:b/>" if value.emphasis else ""
            xml.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}</w:tcPr>'
                f'<w:p>{align}<w:r><w:rPr>{bold}<w:sz w:val="{size}"/></w:rPr>{_cell_text_xml(value.text)}</w:r></w:p></w:tc>'
            )
        xml.append("</w:tr>")
    xml.append("</w:tbl>")
    for row in list(parse_xml("".join(xml))):
        table._tbl.append(row)


def _cells(row: Any, table: DocxTable) -> list[_Cell]:
    """A row's cells read from the row alone; ``row.cells`` walks the whole table, which is slow row by row."""
    return [_Cell(tc, table) for tc in row._tr.tc_lst]


def _fit_height(shape: Any, height: int) -> None:
    """Shrink a picture taller than ``height`` to it, keeping its shape."""
    if shape.height > height:
        shape.width = Emu(int(shape.width * height / shape.height))
        shape.height = Emu(height)


def _letter(index: int) -> str:
    """A panel's label: a to z, then aa, ab and on."""
    letters = string.ascii_lowercase
    return letters[index] if index < len(letters) else letters[index // len(letters) - 1] + letters[index % len(letters)]


def _shared_title(panels: Sequence[_Panel]) -> str | None:
    """For panels that all share one title and each cover their own days, the title once with each panel
    labelled by its days, as "Ozone by AQI category: (a) June 6; (b) June 7"; else None."""
    payloads = [panel.payload for panel in panels]
    if any(payload is None for payload in payloads):
        return None
    found = [payload for payload in payloads if payload is not None]
    dates = panel_dates(found)
    if dates is None:
        return None
    # A map drawn one per day ends its title with its own day, which the panel labels give instead.
    titles = {_without_day(str(payload.get("title") or ""), payload) for payload in found}
    if len(titles) != 1 or not next(iter(titles)):
        return None
    return f"{titles.pop()}: " + "; ".join(f"({_letter(index)}) {date}" for index, date in enumerate(dates))


def _without_day(title: str, payload: Mapping[str, Any]) -> str:
    """``title`` without a trailing ", <its days>", as a map drawn one per day is titled."""
    span = date_span(s["period"] for s in recorded_sources(payload) if isinstance(s.get("period"), Mapping))
    return title.removesuffix(f", {span}") if span else title


def _undrawn(panel: _Panel) -> str | None:
    """Why a panel has no picture, or None when it has one."""
    if panel.payload is None:
        return f"Figure not available: {panel.artifact_id} was not found."
    if panel.kind is None:
        what = "a table that is not a map" if is_table_id(panel.artifact_id) else f"a {panel.payload.get('type') or 'unknown'} chart"
        return f"Figure not drawn: {what} cannot be drawn for export."
    if panel.png is None:
        return f"Figure not drawn: the {panel.kind} chart could not be drawn."
    return None


def _caption_tail(titles: Sequence[str], lineage_text: str, sentence: str | None) -> str:
    """What follows a caption's number: ". " then its titles, lineage and the writer's sentence, each ending a sentence."""
    parts = [_with_period(t) for t in titles if t.strip()]
    if lineage_text:
        parts.append(lineage_text)
    if sentence:
        parts.append(_with_period(sentence))
    return ". " + " ".join(parts) if parts else "."


def _row_property(row: Any, tag: str) -> None:
    """Set a row property such as w:cantSplit or w:tblHeader, in the schema's order."""
    trpr: Any = row._tr.get_or_add_trPr()
    if trpr.find(qn(tag)) is None:
        order = ("w:cantSplit", "w:trHeight", "w:tblHeader", "w:tblCellSpacing", "w:jc", "w:hidden")
        later = order[order.index(tag) + 1:]
        trpr.insert_element_before(_element(tag, val="true"), *later)


def _shade(cell: Any, fill: str) -> None:
    tcpr: Any = cell._tc.get_or_add_tcPr()
    tcpr.insert_element_before(
        _element("w:shd", val="clear", color="auto", fill=fill),
        "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark",
    )


def _borderless(table: DocxTable) -> None:
    """No borders on the table or its cells, whatever the template's default table style draws."""
    tblpr: Any = table._tbl.tblPr
    borders = _element("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(_element(f"w:{side}", val="nil"))
    tblpr.insert_element_before(
        borders, "w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription",
    )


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
    _paragraph(doc, TABLES_TITLE, heading)
    add_field(doc.add_paragraph(), TABLES_INSTRUCTION, FIELD_PLACEHOLDER, dirty=True)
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
            if flagged_numbers(revision.body):
                _notice(doc, UNVERIFIED_NOTE)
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
    "STORED_COPY_NOTICE",
    "ChartSource",
    "RenderReader",
    "StoresReader",
    "TableSource",
    "add_field",
    "clean_text",
    "finding_pollutant",
    "format_value",
    "pollutant_named",
    "render_docx",
]
