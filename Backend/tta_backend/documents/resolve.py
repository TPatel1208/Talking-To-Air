"""What a document's bodies refer to, read once for the Word export and the document view.

Findings become their printed values (``datasets.printing.printed_finding``),
from the results they belong to and the pollutant whose reporting precision
formats them. Figures become panels of their charts and map tables, drawn only
when a drawing hook is given, with captions from lineage
(``captions.lineage_text``). Tables are read in full from each table's source
handle when that is still stored, else from the rows stored with them.

A caption reads "Table 1. {what, where, when}. {the writer's sentence}.
Source: {source}.", the same in the Word file and the document view; a figure
of several panels adds its panel key after the lineage, and a table the notes
on columns its layout left out ("Standard: 0.070 ppm (8-hour).") and, when its
daily values print in the appendix, a pointer to them. A chart's or table's
own title is not printed in it.

A table with no rows is not printed or numbered in the Word file; the document
view shows a line in its place.

A table of daily values is compared with a standard only when its lineage
records that they are that standard's daily statistic
(``Lineage.daily_period``).

Sections are numbered as the Word file prints them (``section_numbers``): an
excluded section, and one whose text holds nothing but headings and gaps,
which are notes for reviewers, are left out and take no number.

Maps of one kind in a figure share an extent covering the figure's area, read
from the nearest records of their lineage that hold an area's bounds, and all
they show; a panel figure of such maps draws their legend once, as its key.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import re
import string
from collections.abc import Awaitable, Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from tta_backend.datasets.standards import load_standards
from tta_backend.documents.artifacts import is_map_table
from tta_backend.documents.captions import (
    LineageText,
    date_span,
    lineage_text,
    panel_dates,
    recorded_sources,
    source_handles,
)
from tta_backend.documents.model import Revision, Section
from tta_backend.documents.numbers import printed_finding
from tta_backend.documents.nodes import (
    FigureRef,
    FindingRef,
    GapNode,
    Heading,
    SectionBody,
    TableRef,
    figure_refs,
    inline_nodes,
    table_refs,
)
from tta_backend.documents.print_figures import (
    KEY_TYPE,
    TEXT_WIDTH_IN,
    Extent,
    Frame,
    bounds_extent,
    figure_kind,
    map_key,
    panel_width_in,
    shared_extent,
)
from tta_backend.documents.report_tables import LINE_SUMMARY, MAX_REPORT_ROWS, ReportTable, report_table, table_layout
from tta_backend.domain.monitors.airnow_files import DAILY_STATISTICS
from tta_backend.domain.monitors.pollutants import POLLUTANTS
from tta_backend.harness.capabilities.common import area_label
from tta_backend.harness.handles.errors import HandleError
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.handles.pollutant import finding_pollutant as lineage_pollutant
from tta_backend.harness.handles.pollutant import pollutant_named
from tta_backend.harness.handles.payloads import PayloadStore
from tta_backend.harness.results import Finding, Result
from tta_backend.harness.storage import Stores
from tta_backend.services.artifact_store import is_table_id

logger = logging.getLogger(__name__)

NOT_WRITTEN = "This section has not been written."
UNVERIFIED_NOTE = (
    "Highlighted numbers in this section were typed as text, not drawn from a finding; "
    "check them against the results."
)
EXTERNAL_FIGURE_PLACEHOLDER = "External figures are not available yet."
# The document view's line on a section the Word file leaves out.
LEFT_OUT_NOTE = "Left out of the Word file: nothing in this section prints there, so it takes no number."
# The appendix wide tables' daily values print in, after the last section.
APPENDIX_LETTER = "A"
APPENDIX_TITLE = f"Appendix {APPENDIX_LETTER}. Daily values"
# Ends the caption of a table whose daily values are in the appendix.
DAILY_POINTER = f"Daily values are in Appendix {APPENDIX_LETTER}, Table {APPENDIX_LETTER}{{number}}."
# The document view's line for a table with no rows, which the Word file leaves out.
EMPTY_TABLE_NOTE = "Table left out of the Word file: it has no rows."
# Shown in place of a table whose rows were cut when stored and whose source data is gone.
STORED_COPY_NOTICE = "The source data is no longer stored, so the table shows the {shown:,} of {total:,} rows kept with it."

# How far up a handle's lineage the area is looked for.
_MAX_LINEAGE = 64
# Figure kinds drawn as maps, which share an extent when they are panels of one figure.
_MAP_KINDS = frozenset({"heatmap", "polygon_map", "monitor_map"})
# The operation that makes a line summary, and the sources whose series can hold a standard's daily statistic.
_LINE_SUMMARY_OPERATION = "operations.line_summary"
_AQS_READINGS = "sources.monitors.readings"
_AIRNOW_DAILY = "sources.airnow.daily"
# Disclosure wordings that mark a run's data as preliminary.
_PRELIMINARY_MARKERS = ("preliminary", "not yet certified")

# Draws a payload at a width in inches, framed as given: PNG bytes, or None when it cannot.
Draw = Callable[[Mapping[str, Any], float, Frame], Awaitable[bytes | None]]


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

    async def points_frame(self, user_id: str, handle_id: str) -> pd.DataFrame | None:
        """The user's points handle ``handle_id`` (``id``, ``name``, ...); None when it is not stored points."""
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
        return await self._frame(user_id, handle_id, "table")

    async def points_frame(self, user_id: str, handle_id: str) -> pd.DataFrame | None:
        return await self._frame(user_id, handle_id, "points")

    async def _frame(self, user_id: str, handle_id: str, kind: str) -> pd.DataFrame | None:
        if self._payloads is None:
            return None
        record = await self.handle(user_id, handle_id)
        if record is None or record.kind != kind or record.origin != "derived":
            return None
        try:
            data = await self._payloads.open(record)
        except (HandleError, OSError, TypeError, ValueError) as exc:
            logger.warning("document_table_unreadable", extra={"_handle": handle_id, "_error": type(exc).__name__})
            return None
        return data if isinstance(data, pd.DataFrame) else None


async def finding_pollutant(reader: RenderReader, user_id: str, finding: Finding, cache: dict[str, HandleRecord | None]) -> str | None:
    """The pollutant whose reporting decimals format ``finding``, or None (``handles.pollutant.finding_pollutant``)."""

    async def lookup(handle_id: str) -> HandleRecord | None:
        return await reader.handle(user_id, handle_id)

    return await lineage_pollutant(finding, lookup, cache)


@dataclass(frozen=True)
class Panel:
    artifact_id: str
    # None when the chart or table was not found.
    payload: Mapping[str, Any] | None
    kind: str | None
    png: bytes | None


@dataclass(frozen=True)
class ResolvedFigure:
    panels: tuple[Panel, ...]
    lineage: LineageText
    # The legend a panel figure's maps share, drawn once below them; None when each panel keeps its own.
    key: Panel | None = None


@dataclass(frozen=True)
class FigurePlan:
    panels: tuple[Panel, ...]
    # The width each panel is drawn at, and how: the extent maps of one kind share, and whether each draws a legend.
    width: float
    frame: Frame
    key: Panel | None


@dataclass(frozen=True)
class ResolvedTable:
    table_id: str
    title: str | None
    # None when the table was not found.
    report: ReportTable | None
    lineage: LineageText = LineageText()
    notice: str | None = None
    # The table as stored; None when it was not found.
    payload: Mapping[str, Any] | None = None


@dataclass
class Resolved:
    # (run_id, name) -> printed value and unit, or None when the finding is missing.
    findings: dict[tuple[str, str], str | None] = field(default_factory=dict)
    # A finding name shared by several findings of the same result.
    ambiguous: set[tuple[str, str]] = field(default_factory=set)
    # Every figure and every table of the bodies, in document order.
    figures: list[ResolvedFigure] = field(default_factory=list)
    tables: list[ResolvedTable] = field(default_factory=list)


def bodies(sections: Sequence[Section], revisions: Mapping[str, Revision]) -> list[SectionBody]:
    return [revisions[s.id].body for s in sections if s.id in revisions]


def prints(revision: Revision | None) -> bool:
    """Whether a section not excluded prints in the Word file: unwritten, so its notice prints, or holding a block
    other than a heading or a gap."""
    return revision is None or any(not isinstance(block, GapNode | Heading) for block in revision.body.content)


def word_sections(sections: Sequence[Section], revisions: Mapping[str, Revision]) -> list[Section]:
    """The sections the Word file prints, in order."""
    return [s for s in sections if s.status != "excluded" and prints(revisions.get(s.id))]


def section_numbers(sections: Sequence[Section], revisions: Mapping[str, Revision]) -> dict[str, int]:
    """Each printed section's number by key, 1, 2, 3 in order; sections left out of the Word file have none."""
    return {s.key: index for index, s in enumerate(word_sections(sections, revisions), start=1)}


def _statistic_period(source: HandleRecord) -> str | None:
    """The averaging period of the standard whose daily statistic a source's series holds. AQS daily readings are
    the statistic of the pollutant's first standard, or of the ``averaging`` recorded; AirNow daily values that
    of its first standard. None for hourly readings, any other source, and a record that does not say."""
    parameters = source.parameters
    pollutant = POLLUTANTS.get(str(parameters.get("pollutant")))
    if pollutant is None:
        return None
    if source.operation == _AIRNOW_DAILY:
        return pollutant.standard().averaging_period if pollutant.key in DAILY_STATISTICS else None
    if source.operation != _AQS_READINGS or parameters.get("frequency") != "daily":
        return None
    averaging = parameters.get("averaging")
    try:
        return pollutant.standard(None if averaging is None else str(averaging)).averaging_period
    except KeyError:
        return None


class Lineage:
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

    async def site_names(self, record: HandleRecord) -> dict[str, str]:
        """Site names by id from the points the nearest generation of the record's lineage holds, as the
        monitors a series was read from are; empty when no points are stored."""
        generation = list(record.parents)
        seen = set(generation)
        while generation and len(seen) <= _MAX_LINEAGE:
            records = [r for r in [await self.record(h) for h in generation] if r is not None]
            points = [r for r in records if r.kind == "points"]
            if points:
                names: dict[str, str] = {}
                for found in points:
                    frame = await self.reader.points_frame(self.user_id, found.id)
                    if frame is not None and {"id", "name"} <= set(frame.columns):
                        names.update(
                            (str(i), str(n)) for i, n in zip(frame["id"], frame["name"], strict=True)
                            if isinstance(n, str) and n.strip() and str(n) != str(i)
                        )
                return names
            generation = [p for r in records for p in r.parents if p not in seen]
            seen.update(generation)
        return {}

    async def daily_period(self, record: HandleRecord) -> str | None:
        """The averaging period ("8-hour") of the standard whose daily statistic a line summary's values are, from
        the record of the series it was made of; None when that does not say they are one."""
        if record.operation != _LINE_SUMMARY_OPERATION or len(record.parents) != 1:
            return None
        source = await self.record(record.parents[0])
        return _statistic_period(source) if source is not None else None

    async def area_bounds(self, handle_ids: Sequence[str]) -> Extent | None:
        """The bounds of the areas the nearest generation of the handles' lineage that records any holds, all of
        them together; None when none is recorded."""
        generation = list(dict.fromkeys(handle_ids))
        seen = set(generation)
        while generation and len(seen) <= _MAX_LINEAGE:
            records = [r for r in [await self.record(h) for h in generation] if r is not None]
            found = [
                e for e in (
                    bounds_extent(r.descriptor.region.get("bounds")) for r in records if isinstance(r.descriptor.region, dict)
                ) if e is not None
            ]
            if found:
                return (min(e[0] for e in found), max(e[1] for e in found), min(e[2] for e in found), max(e[3] for e in found))
            generation = [p for r in records for p in r.parents if p not in seen]
            seen.update(generation)
        return None

    async def figure_area(self, ref: FigureRef, charts: Mapping[str, Mapping[str, Any]], tables: Mapping[str, Mapping[str, Any]]) -> Extent | None:
        """The area a figure of maps covers, from its maps' lineage; None for a figure with no map."""
        payloads = [p for p in _found(ref, charts, tables) if p is not None and figure_kind(p) in _MAP_KINDS]
        handles = [h for p in payloads for h in source_handles(p)]
        return await self.area_bounds(handles) if handles else None

    async def caption(self, payloads: Sequence[Mapping[str, Any]]) -> LineageText:
        handles = [h for p in payloads for h in source_handles(p)]
        return lineage_text(payloads, area=await self.area(handles), preliminary=await self.preliminary(payloads))


async def resolve(
    bodies: Sequence[SectionBody], *, user_id: str, reader: RenderReader, draw: Draw | None = None,
    drawn: MutableMapping[tuple[str, float, Frame], bytes | None] | None = None,
) -> Resolved:
    """Everything the bodies refer to: findings' printed values, figures (drawn when ``draw`` is given, reusing any
    ``drawn`` already holds) and tables."""
    resolved = Resolved()
    known = Lineage(reader, user_id)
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
        pollutant = await finding_pollutant(reader, user_id, finding, known.records)
        resolved.findings[(run_id, name)] = printed_finding(finding.value, finding.unit, pollutant)

    figures = [ref for body in bodies for ref in figure_refs(body)]
    shown = [ref for body in bodies for ref in table_refs(body)]
    chart_ids, figure_tables = figure_sources(figures)
    charts = await reader.charts(user_id, chart_ids)
    table_ids = figure_tables + [ref.attrs.table for ref in shown]
    tables = await reader.tables(user_id, list(dict.fromkeys(table_ids))) if table_ids else {}
    drawn = {} if drawn is None else drawn
    for ref in figures:
        resolved.figures.append(await resolve_figure(ref, charts, tables, drawn, known, draw))
    for table_ref in shown:
        resolved.tables.append(await resolve_table(table_ref, tables, known))
    return resolved


def figure_sources(refs: Sequence[FigureRef]) -> tuple[list[str], list[str]]:
    """The chart ids and table ids the figures draw, each once, in order."""
    ids = list(dict.fromkeys(c for ref in refs for c in ref.attrs.charts))
    return [i for i in ids if not is_table_id(i)], [i for i in ids if is_table_id(i)]


def _found(
    ref: FigureRef, charts: Mapping[str, Mapping[str, Any]], tables: Mapping[str, Mapping[str, Any]],
) -> list[Mapping[str, Any] | None]:
    return [(tables if is_table_id(c) else charts).get(c) for c in ref.attrs.charts]


def plan_figure(
    ref: FigureRef, charts: Mapping[str, Mapping[str, Any]], tables: Mapping[str, Mapping[str, Any]],
    area: Extent | None = None,
) -> FigurePlan:
    """A figure's panels, undrawn, with the width each is drawn at and how. Maps of one kind share an extent: the
    figure's ``area`` and all they show when the area is known, else, for several, all they show. Several maps
    with a shared key draw no legend of their own."""
    found = list(zip(ref.attrs.charts, _found(ref, charts, tables), strict=True))
    payloads = [p for _, p in found if p is not None]
    kinds = {figure_kind(p) for p in payloads}
    maps = bool(payloads) and len(kinds) == 1 and kinds <= _MAP_KINDS
    many = len(ref.attrs.charts) > 1
    extent = shared_extent(payloads, area) if maps and (many or area is not None) else None
    legend = map_key(payloads) if maps and many else None
    key = Panel("key:" + ",".join(ref.attrs.charts), legend, KEY_TYPE, None) if legend is not None else None
    panels = tuple(Panel(c, p, figure_kind(p) if p is not None else None, None) for c, p in found)
    return FigurePlan(panels, panel_width_in(len(ref.attrs.charts)), Frame(extent, legend=key is None), key)


async def draw_panels(
    panels: Sequence[Panel], width: float, frame: Frame, draw: Draw,
    drawn: MutableMapping[tuple[str, float, Frame], bytes | None],
) -> list[Panel]:
    """The panels with their pictures, reusing any ``drawn`` already holds; a panel that cannot be drawn keeps none.

    A drawing that fails with an error is not remembered in ``drawn``, so a later call tries it again.
    """
    out: list[Panel] = []
    for panel in panels:
        png: bytes | None = None
        if panel.payload is not None and panel.kind is not None:
            key = (panel.artifact_id, width, frame)
            try:
                png = drawn[key]
            except KeyError:
                try:
                    png = await draw(panel.payload, width, frame)
                except Exception as exc:
                    logger.warning("document_figure_failed", extra={"_chart_id": panel.artifact_id, "_error": type(exc).__name__})
                else:
                    drawn[key] = png
        out.append(dataclasses.replace(panel, png=png))
    return out


async def draw_figure_plan(
    plan: FigurePlan, draw: Draw, drawn: MutableMapping[tuple[str, float, Frame], bytes | None],
) -> tuple[list[Panel], Panel | None]:
    """A planned figure's panels and key, drawn; the key at the text width."""
    panels = await draw_panels(plan.panels, plan.width, plan.frame, draw, drawn)
    key = (await draw_panels([plan.key], TEXT_WIDTH_IN, Frame(), draw, drawn))[0] if plan.key is not None else None
    return panels, key


async def resolve_figure(
    ref: FigureRef, charts: Mapping[str, Mapping[str, Any]], tables: Mapping[str, Mapping[str, Any]],
    drawn: MutableMapping[tuple[str, float, Frame], bytes | None], known: Lineage, draw: Draw | None,
) -> ResolvedFigure:
    """A figure's panels and key, drawn when ``draw`` is given, maps of one kind framed alike."""
    plan = plan_figure(ref, charts, tables, await known.figure_area(ref, charts, tables))
    panels, key = list(plan.panels), plan.key
    if draw is not None:
        panels, key = await draw_figure_plan(plan, draw, drawn)
    payloads = [p.payload for p in panels if p.payload is not None]
    return ResolvedFigure(tuple(panels), await known.caption(payloads) if payloads else LineageText(), key)


def plain_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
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


async def resolve_table(ref: TableRef, tables: Mapping[str, Mapping[str, Any]], known: Lineage) -> ResolvedTable:
    """A table in full from its source handle when that is stored, else the rows stored with it."""
    table_id = ref.attrs.table
    payload = tables.get(table_id)
    if payload is None:
        return ResolvedTable(table_id, None, None)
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
            rows = list(plain_rows(frame.head(MAX_REPORT_ROWS)))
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
    names: dict[str, str] = {}
    period: str | None = None
    if record is not None and table_layout(columns) == LINE_SUMMARY:
        names, period = await known.site_names(record), await known.daily_period(record)
    report = report_table(columns, rows, pollutant=pollutant, unit=unit, site_names=names, daily_period=period)
    if total > report.total_rows:
        report = dataclasses.replace(report, total_rows=total, truncated=True)
    title = payload.get("title")
    return ResolvedTable(
        table_id, str(title) if title else None, report, await known.caption([payload]), notice or report.notice,
        payload,
    )


def with_period(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else f"{text}."


def letter(index: int) -> str:
    """A panel's label: a to z, then aa, ab and on."""
    letters = string.ascii_lowercase
    return letters[index] if index < len(letters) else letters[index // len(letters) - 1] + letters[index % len(letters)]


def shared_title(panels: Sequence[Panel]) -> str | None:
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
    titles = {without_day(str(payload.get("title") or ""), payload) for payload in found}
    if len(titles) != 1 or not next(iter(titles)):
        return None
    return f"{titles.pop()}: " + "; ".join(f"({letter(index)}) {date}" for index, date in enumerate(dates))


def without_day(title: str, payload: Mapping[str, Any]) -> str:
    """``title`` without a trailing ", <its days>", as a map drawn one per day is titled."""
    span = date_span(s["period"] for s in recorded_sources(payload) if isinstance(s.get("period"), Mapping))
    return title.removesuffix(f", {span}") if span else title


def unavailable(panel: Panel) -> str | None:
    """Why a panel cannot be drawn at all, or None when it can."""
    if panel.payload is None:
        return f"Figure not available: {panel.artifact_id} was not found."
    if panel.kind is None:
        what = "a table that is not a map" if is_table_id(panel.artifact_id) else f"a {panel.payload.get('type') or 'unknown'} chart"
        return f"Figure not drawn: {what} cannot be drawn for export."
    return None


def undrawn(panel: Panel) -> str | None:
    """Why a panel has no picture, or None when it has one."""
    problem = unavailable(panel)
    if problem is None and panel.png is None:
        return f"Figure not drawn: the {panel.kind} chart could not be drawn."
    return problem


def panel_titles(panels: Sequence[Panel]) -> list[str]:
    """The titles of a figure's charts: each found panel's, lettered when there are several, or one shared title."""
    many = len(panels) > 1
    titles = [
        f"({letter(index)}) {title}" if many else title
        for index, panel in enumerate(panels) if panel.payload is not None
        for title in [str(panel.payload.get("title") or f"{panel.kind or 'chart'}")]
    ]
    shared = shared_title(panels) if many else None
    return [shared] if shared is not None else titles


def panel_key(panels: Sequence[Panel]) -> str | None:
    """What tells a figure's panels apart: each panel's days, as "(a) June 6; (b) June 7", when each covers its
    own; else each found panel's title, lettered. None for a figure of one panel."""
    if len(panels) < 2:
        return None
    found = [panel.payload for panel in panels]
    dates = panel_dates([p for p in found if p is not None]) if all(p is not None for p in found) else None
    if dates is not None:
        return "; ".join(f"({letter(index)}) {date}" for index, date in enumerate(dates))
    return "; ".join(panel_titles(panels)) or None


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def caption_tail(
    lineage: LineageText, sentence: str | None, *, key: str | None = None, titles: Sequence[str] = (),
    notes: Sequence[str] = (), pointer: str | None = None,
) -> str:
    """What follows a caption's number: ". " then what was measured, where and when; a table's ``notes``; a
    panel figure's key; the writer's sentence, unless it only repeats the lineage or one of ``titles`` (case and
    punctuation aside); the source; and a ``pointer`` to the table's daily values, each ending a sentence."""
    parts = [lineage.what] if lineage.what else []
    parts.extend(with_period(note) for note in notes if note.strip())
    if key and key.strip():
        parts.append(with_period(key))
    if sentence and sentence.strip():
        repeated = {_plain(text) for text in (lineage.what, *titles) if text.strip()}
        if _plain(sentence) not in repeated:
            parts.append(with_period(sentence))
    if lineage.source:
        parts.append(lineage.source)
    if pointer:
        parts.append(with_period(pointer))
    return ". " + " ".join(parts) if parts else "."


def list_entry(lineage: LineageText, sentence: str | None, titles: Sequence[str] = ()) -> str:
    """What follows "Figure N" or "Table N" in a list of figures or tables: ". " then what was measured, where and
    when, and the writer's sentence unless it only repeats that or a title, as the caption gives them; the titles
    when there are neither; "." when there is nothing."""
    parts = [with_period(lineage.what)] if lineage.what.strip() else []
    if sentence and sentence.strip() and _plain(sentence) not in {_plain(t) for t in (lineage.what, *titles) if t.strip()}:
        parts.append(with_period(sentence))
    if not parts and any(t.strip() for t in titles):
        parts.append(with_period("; ".join(t for t in titles if t.strip())))
    return f". {' '.join(parts)}" if parts else "."


def figure_entry(figure: ResolvedFigure, sentence: str | None) -> str:
    """What follows "Figure N" in the list of figures."""
    return list_entry(figure.lineage, sentence, panel_titles(figure.panels))


def table_entry(table: ResolvedTable, sentence: str | None) -> str:
    """What follows "Table N" in the list of tables."""
    return list_entry(table.lineage, sentence, [table.title] if table.title else [])


def figure_caption(figure: ResolvedFigure, sentence: str | None) -> str:
    """What follows "Figure N" in a figure's caption, in the Word file and the document view alike."""
    return caption_tail(figure.lineage, sentence, key=panel_key(figure.panels), titles=panel_titles(figure.panels))


def table_caption(table: ResolvedTable, sentence: str | None, appendix_number: int | None = None) -> str:
    """What follows "Table N" in a table's caption, in the Word file and the document view alike; with
    ``appendix_number``, it ends by pointing to the table's daily values there."""
    notes = table.report.notes if table.report is not None else ()
    pointer = DAILY_POINTER.format(number=appendix_number) if appendix_number is not None else None
    return caption_tail(table.lineage, sentence, titles=[table.title] if table.title else [], notes=notes, pointer=pointer)


def is_empty(table: ResolvedTable) -> bool:
    """A table found with no rows, which the Word file leaves out and does not number."""
    return table.report is not None and not table.report.rows


def has_daily(table: ResolvedTable) -> bool:
    """A table whose daily values print in the appendix."""
    return table.report is not None and table.report.daily is not None and bool(table.report.daily.parts)


def empty_note(table: ResolvedTable) -> str:
    """The document view's line in place of a table with no rows."""
    return f"{EMPTY_TABLE_NOTE} {table.lineage.what}".strip()


def appendix_entry(table: ResolvedTable, number: int, appendix_number: int) -> str:
    """A table's daily values in the list of tables: "Table A1. Daily values for Table 2, in ppm."."""
    daily = table.report.daily if table.report is not None else None
    unit = f", in {daily.unit}" if daily is not None and daily.unit else ""
    return f"Table {APPENDIX_LETTER}{appendix_number}. Daily values for Table {number}{unit}."


def appendix_captions(table: ResolvedTable, number: int, appendix_number: int) -> list[str]:
    """The captions of the parts of a table's daily values: "Table A1. Daily values for Table 2, in ppm. ..."
    for the first, with what, where and when, the emphasis and the source; "Table A1 (continued)." after."""
    daily = table.report.daily if table.report is not None else None
    if daily is None:
        return []
    label = f"Table {APPENDIX_LETTER}{appendix_number}"
    first = [appendix_entry(table, number, appendix_number).removeprefix(f"{label}. ")]
    if table.lineage.what:
        first.append(table.lineage.what)
    if daily.standard:
        first.append(f"Bold, shaded values are above the standard of {daily.standard}.")
    if table.lineage.source:
        first.append(table.lineage.source)
    return [f"{label}. {' '.join(first)}"] + [f"{label} (continued)."] * (len(daily.parts) - 1)


__all__ = [
    "APPENDIX_LETTER",
    "APPENDIX_TITLE",
    "DAILY_POINTER",
    "EMPTY_TABLE_NOTE",
    "EXTERNAL_FIGURE_PLACEHOLDER",
    "LEFT_OUT_NOTE",
    "NOT_WRITTEN",
    "STORED_COPY_NOTICE",
    "UNVERIFIED_NOTE",
    "ChartSource",
    "Draw",
    "FigurePlan",
    "Lineage",
    "Panel",
    "RenderReader",
    "Resolved",
    "ResolvedFigure",
    "ResolvedTable",
    "StoresReader",
    "TableSource",
    "appendix_captions",
    "appendix_entry",
    "bodies",
    "caption_tail",
    "empty_note",
    "figure_caption",
    "draw_figure_plan",
    "draw_panels",
    "figure_entry",
    "figure_sources",
    "finding_pollutant",
    "has_daily",
    "is_empty",
    "letter",
    "list_entry",
    "panel_key",
    "panel_titles",
    "plan_figure",
    "pollutant_named",
    "word_sections",
    "prints",
    "resolve",
    "resolve_figure",
    "resolve_table",
    "section_numbers",
    "shared_title",
    "table_caption",
    "table_entry",
    "unavailable",
    "undrawn",
    "with_period",
    "word_sections",
]
