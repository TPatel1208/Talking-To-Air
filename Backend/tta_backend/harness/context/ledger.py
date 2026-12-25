"""The session ledger: what a conversation has established, for the supervisor's context.

The ledger has no table of its own. ``build_ledger`` reads the conversation's
runs from the trace, their saved results and the handle registry, all as the
context's user, so it cannot disagree with them and never shows another
user's runs. ``render_ledger`` turns it into compact plain text for a model.

A document run is listed among the runs not done while it waits on its
outline, with advice on answering it; documents the conversation's runs
wrote are listed with the titles the context's document desk gives them.

Everything is kept oldest first: runs in the order they started, and within
a run in the order its steps were recorded, so the text changes only when
something new happens. Every line that names a run or a handle carries its
id, since the supervisor passes ids on.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tta_backend.harness.capabilities.definition import draws_charts
from tta_backend.harness.handles.errors import HandleError
from tta_backend.harness.handles.model import HandleRecord, is_handle_id
from tta_backend.harness.jobs import JobState
from tta_backend.harness.results import Finding, Result
from tta_backend.harness.run_context import RunContext
from tta_backend.harness.trace import Run, RunStatus, TraceEntry
from tta_backend.harness.workflows.answers import answerable
from tta_backend.harness.writing.evidence import is_document_entries

logger = logging.getLogger(__name__)

RESOLVE = "sources.areas.resolve"
FIND_MONITORS = "sources.monitors.find"
FIND_AIRNOW_MONITORS = "sources.airnow.find"
# The network named on a ledger line; EPA AQS lines name none.
MONITOR_SEARCHES: dict[str, str | None] = {FIND_MONITORS: None, FIND_AIRNOW_MONITORS: "AirNow"}
# Run statuses the ledger lists as not done; a running run is the work in hand.
NOT_DONE: frozenset[RunStatus] = frozenset(
    {"needs_input", "waiting", "incomplete", "failed", "insufficient_evidence", "cancelled"}
)

EMPTY = "Session ledger: nothing has been resolved, retrieved or run in this conversation yet."
HEADING = "Session ledger (oldest first):"
NO_RESULT = "No result was saved for this run."

_WORDING_CHARS = 120
# A label on an item shown in short.
_LABEL_CHARS = 60
# Kinds of handle an older run's line only counts.
_COUNTED_KINDS = frozenset({"scalar", "table"})
_OPTION_CHARS = 80

# What resume_run's answer is for each kind of question.
ANSWER_SHAPES = {
    "pick_one": "one of the options",
    "pick_many": "a list of one or more of the options",
    "confirm_list": "the list of items as the user edited it",
    "text": "the user's words",
}
ANSWER_ADVICE = (
    "It waits on step {step} ({kind}): when the user answers, call resume_run({run_id}, answer) with {shape} as "
    "the answer; cancel_run({run_id}) drops it."
)
DOCUMENT_ADVICE = (
    "It is a report waiting on the user's reply to its outline: call resume_run({run_id}, \"{write}\") when they "
    "confirm it, or resume_run({run_id}, answer) with the changes they ask for in their words; "
    "cancel_run({run_id}) drops it."
)
UNTITLED = "untitled"


@dataclass(frozen=True, kw_only=True)
class LedgerArea:
    """An area handle and the wording it was resolved from."""

    handle: str
    name: str | None
    wording: str | None
    run_id: str


@dataclass(frozen=True, kw_only=True)
class LedgerProduct:
    """A data product and the rule that chose it, with the runs that used it so."""

    product: str
    rule: str
    run_ids: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class LedgerHandle:
    """A handle a run produced, described from its record; never its data.

    ``known`` is False when the registry holds no record for it.
    """

    id: str
    run_id: str
    known: bool = True
    kind: str | None = None
    summary: str | None = None
    quantity: str | None = None
    product: str | None = None
    unit: str | None = None
    area: str | None = None
    period: str | None = None
    evicted: bool = False


@dataclass(frozen=True, kw_only=True)
class LedgerMonitors:
    """Monitors a search found: the points handle holding them, their ids and where they were searched.

    ``area`` is the area handle searched in, or None for a search near ``point`` (lat, lon).
    """

    handle: str
    monitor_ids: tuple[str, ...]
    pollutant: str | None
    period: str | None
    area: str | None
    point: tuple[float, float] | None
    network: str | None = None
    run_id: str


@dataclass(frozen=True, kw_only=True)
class LedgerChart:
    """A stored chart: its artifact ref, what drew it, and the handles it shows.

    ``kind`` is the render capability without its ``render.`` prefix, such as
    ``map``; None for a chart known only from a result.
    """

    ref: str
    run_id: str
    kind: str | None = None
    title: str | None = None
    handles: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class LedgerFindings:
    """One run's findings, with the label of how its result was made."""

    run_id: str
    mode_label: str
    findings: tuple[Finding, ...]


@dataclass(frozen=True, kw_only=True)
class LedgerOpenRun:
    """A run that is not done, with what its result says it is waiting for.

    ``job_state`` is set for a waiting run only. ``workflow`` says whether it
    is a workflow run, which can be resumed once its jobs are ready, or an
    exploration, which can be resumed only with the answer to its question.
    ``document`` marks a document run, which is resumed with the reply to its outline.
    """

    run_id: str
    status: RunStatus
    mode_label: str
    workflow: bool
    reason: str | None
    question: dict[str, Any] | None
    job_state: JobState | None = None
    has_result: bool = True
    document: bool = False


@dataclass(frozen=True, kw_only=True)
class LedgerDocument:
    """A document a run wrote; ``title`` is None when the desk gave none."""

    id: str
    title: str | None
    run_id: str


@dataclass(frozen=True, kw_only=True)
class Ledger:
    conversation_id: str
    areas: tuple[LedgerArea, ...] = ()
    products: tuple[LedgerProduct, ...] = ()
    monitors: tuple[LedgerMonitors, ...] = ()
    handles: tuple[LedgerHandle, ...] = ()
    charts: tuple[LedgerChart, ...] = ()
    findings: tuple[LedgerFindings, ...] = ()
    open_runs: tuple[LedgerOpenRun, ...] = ()
    documents: tuple[LedgerDocument, ...] = ()

    def is_empty(self) -> bool:
        return not (
            self.areas or self.products or self.monitors or self.handles or self.charts or self.findings
            or self.open_runs or self.documents
        )


# Building


def _handle_of(result: Any) -> str | None:
    value = result.get("handle") if isinstance(result, dict) else None
    return value if isinstance(value, str) and is_handle_id(value) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _handle_params(params: Mapping[str, Any]) -> tuple[str, ...]:
    """The handle ids among a step's parameters, in parameter order."""
    found: list[str] = []
    for value in params.values():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str) and is_handle_id(item) and item not in found:
                found.append(item)
    return tuple(found)


def _period(record: HandleRecord) -> str | None:
    period = record.descriptor.period
    if period is None:
        return None
    return period.start if period.start == period.end else f"{period.start} to {period.end}"


class _Builder:
    def __init__(self, context: RunContext, job_states: Mapping[str, JobState]) -> None:
        self.user_id = context.identity.user_id
        self.storage = context.storage
        self.desk = context.documents
        self.job_states = job_states
        self.areas: dict[str, LedgerArea] = {}
        self.products: dict[tuple[str, str], list[str]] = {}
        self.monitors: dict[str, LedgerMonitors] = {}
        self.handles: dict[str, LedgerHandle] = {}
        self.charts: dict[str, LedgerChart] = {}
        self.findings: list[LedgerFindings] = []
        self.open_runs: list[LedgerOpenRun] = []
        # Each document id with the run that wrote it.
        self.documents: dict[str, str] = {}
        self._records: dict[str, HandleRecord | None] = {}

    async def _record(self, handle_id: str) -> HandleRecord | None:
        if handle_id not in self._records:
            try:
                self._records[handle_id] = await self.storage.handles.get(self.user_id, handle_id)
            except HandleError:
                self._records[handle_id] = None
        return self._records[handle_id]

    def _area(self, handle_id: str, name: str | None, wording: str | None, run_id: str) -> None:
        if handle_id not in self.areas:
            self.areas[handle_id] = LedgerArea(handle=handle_id, name=name, wording=wording, run_id=run_id)

    async def _handle(self, handle_id: str, run_id: str) -> None:
        if handle_id in self.handles or handle_id in self.areas:
            return
        record = await self._record(handle_id)
        if record is None:
            self.handles[handle_id] = LedgerHandle(id=handle_id, run_id=run_id, known=False)
            return
        descriptor = record.descriptor
        region = descriptor.region if isinstance(descriptor.region, dict) else {}
        area_id = region.get("area")
        if isinstance(area_id, str) and is_handle_id(area_id):
            # A handle made over an area records it, as get_data does.
            self._area(area_id, _text(region.get("name")), _text(region.get("wording")), run_id)
        if record.kind == "polygons" and isinstance(region.get("bounds"), list) and "wording" in region:
            # An area handle itself, given to a run rather than resolved in it.
            self._area(record.id, _text(region.get("name")), _text(region.get("wording")), run_id)
            return
        self.handles[handle_id] = LedgerHandle(
            id=record.id,
            run_id=run_id,
            kind=record.kind,
            summary=descriptor.summary,
            quantity=descriptor.quantity,
            product=descriptor.product,
            unit=descriptor.unit,
            area=_text(region.get("name")),
            period=_period(record),
            evicted=record.payload.state == "evicted",
        )

    async def _entry(self, entry: TraceEntry, run_id: str) -> None:
        if entry.kind != "use" or not isinstance(entry.result, dict):
            return
        result = entry.result
        handle = _handle_of(result)
        if entry.capability == RESOLVE:
            if entry.status == "done" and handle is not None:
                summary = _mapping(result.get("summary"))
                self._area(handle, _text(summary.get("name")), _text(entry.params.get("place")), run_id)
            return
        values = _mapping(result.get("values"))
        product, rule = _text(result.get("product")), _text(values.get("rule"))
        if product is not None and rule is not None:
            runs = self.products.setdefault((product, rule), [])
            if run_id not in runs:
                runs.append(run_id)
        if entry.capability in MONITOR_SEARCHES and entry.status == "done" and handle is not None:
            await self._monitors(entry, handle, values, run_id)
        if draws_charts(entry.capability) and entry.status == "done":
            self._charts(entry, result, run_id)
        if handle is not None:
            await self._handle(handle, run_id)

    async def _monitors(self, entry: TraceEntry, handle: str, values: Mapping[str, Any], run_id: str) -> None:
        if handle in self.monitors:
            return
        params = entry.params
        area = params.get("area")
        area_id = area if isinstance(area, str) and is_handle_id(area) else None
        if area_id is not None:
            await self._handle(area_id, run_id)
        lat, lon = params.get("lat"), params.get("lon")
        point = (float(lat), float(lon)) if isinstance(lat, int | float) and isinstance(lon, int | float) else None
        start, end = _text(params.get("start")), _text(params.get("end"))
        period = None
        if start is not None:
            period = start if end is None or end == start else f"{start} to {end}"
        ids = values.get("monitor_ids")
        self.monitors[handle] = LedgerMonitors(
            handle=handle,
            monitor_ids=tuple(str(i) for i in ids) if isinstance(ids, list) else (),
            pollutant=_text(params.get("pollutant")),
            period=period,
            area=area_id,
            point=point,
            run_id=run_id,
            network=MONITOR_SEARCHES.get(entry.capability or ""),
        )

    def _charts(self, entry: TraceEntry, result: Mapping[str, Any], run_id: str) -> None:
        charts = result.get("charts")
        if not isinstance(charts, list) or entry.capability is None:
            return
        summary = _mapping(result.get("summary"))
        shown = _handle_params(entry.params)
        sources = summary.get("source_handles")
        if not shown and isinstance(sources, list):
            shown = tuple(h for h in sources if isinstance(h, str) and is_handle_id(h))
        for ref in charts:
            if isinstance(ref, str) and ref not in self.charts:
                self.charts[ref] = LedgerChart(
                    ref=ref, run_id=run_id, kind=entry.capability.rpartition(".")[2],
                    title=_text(summary.get("title")), handles=shown,
                )

    async def _result(self, run: Run, result: Result | None, *, document: bool = False) -> None:
        if result is not None:
            for document_id in result.documents:
                self.documents.setdefault(document_id, run.id)
            for handle in result.handles:
                await self._handle(handle, run.id)
            for ref in result.charts:
                self.charts.setdefault(ref, LedgerChart(ref=ref, run_id=run.id))
            if result.findings:
                self.findings.append(
                    LedgerFindings(run_id=run.id, mode_label=run.mode.label(), findings=result.findings)
                )
        if run.status not in NOT_DONE:
            return
        # The run's status is the trace's; the result is read only when it says the same.
        current = result if result is not None and result.status == run.status else None
        self.open_runs.append(LedgerOpenRun(
            run_id=run.id,
            status=run.status,
            mode_label=run.mode.label(),
            workflow=run.mode.workflow is not None,
            reason=current.reason if current is not None else None,
            question=current.question if current is not None else None,
            job_state=self.job_states.get(run.id, "unknown") if run.status == "waiting" else None,
            has_result=result is not None,
            document=document,
        ))

    async def _title(self, document_id: str) -> str | None:
        if self.desk is None:
            return None
        try:
            return await self.desk.title(document_id)
        except Exception as exc:
            # The document is still listed, by id.
            logger.warning("a document's title could not be read: %s", type(exc).__name__)
            return None

    async def build(self, conversation_id: str) -> Ledger:
        traces = self.storage.traces
        runs = await traces.list_runs(self.user_id, conversation_id)
        saved = await self.storage.results.for_runs(self.user_id, [run.id for run in runs])
        for run in runs:
            entries = await traces.entries(self.user_id, run.id)
            for entry in entries:
                await self._entry(entry, run.id)
            await self._result(run, saved.get(run.id), document=is_document_entries(entries))
        return Ledger(
            conversation_id=conversation_id,
            areas=tuple(self.areas.values()),
            products=tuple(
                LedgerProduct(product=product, rule=rule, run_ids=tuple(run_ids))
                for (product, rule), run_ids in self.products.items()
            ),
            monitors=tuple(self.monitors.values()),
            # Areas and monitors have sections of their own.
            handles=tuple(h for h in self.handles.values() if h.id not in self.areas and h.id not in self.monitors),
            charts=tuple(self.charts.values()),
            findings=tuple(self.findings),
            open_runs=tuple(self.open_runs),
            documents=tuple(
                [LedgerDocument(id=document_id, title=await self._title(document_id), run_id=run_id)
                 for document_id, run_id in self.documents.items()]
            ),
        )


async def build_ledger(context: RunContext, *, job_states: Mapping[str, JobState] | None = None) -> Ledger:
    """The ledger of the context's conversation, read as the context's user.

    ``job_states`` maps a waiting run's id to the state of the retrieval jobs
    it waits on; a waiting run it does not name is ``unknown``.
    """
    return await _Builder(context, job_states or {}).build(context.identity.conversation_id)


# Rendering


def _line(text: str, limit: int | None = None) -> str:
    """``text`` on one line, cut to ``limit`` characters."""
    text = " ".join(text.split())
    if limit is not None and len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _number(value: float | int | str) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return _line(str(value), _WORDING_CHARS)


def _area_line(area: LedgerArea) -> str:
    name = _line(area.name, _WORDING_CHARS) if area.name else "an area"
    asked = ""
    if area.wording and _line(area.wording).lower() != _line(area.name or "").lower():
        asked = f' (asked as "{_line(area.wording, _WORDING_CHARS)}")'
    return f"- {name}{asked}: {area.handle}, run {area.run_id}"


def _product_line(product: LedgerProduct) -> str:
    noun = "run" if len(product.run_ids) == 1 else "runs"
    return f"- {product.product}, chosen by rule {product.rule}: {noun} {', '.join(product.run_ids)}"


def _monitors_line(found: LedgerMonitors, areas: Mapping[str, LedgerArea]) -> str:
    if found.area is not None:
        area = areas.get(found.area)
        name = _line(area.name, _WORDING_CHARS) if area is not None and area.name else "the area"
        where = f"in {name} ({found.area})"
    elif found.point is not None:
        where = f"near {found.point[0]:g}, {found.point[1]:g}"
    else:
        where = "near a point"
    what = " ".join(part for part in (found.pollutant, found.network, "monitors") if part)
    when = f", {found.period}" if found.period else ""
    ids = ", ".join(found.monitor_ids) if found.monitor_ids else "none listed"
    return f"- {found.handle}: {len(found.monitor_ids)} {what} {where}{when}; monitor ids {ids} (run {found.run_id})"


def _chart_line(chart: LedgerChart) -> str:
    said = [f"- {chart.ref}:", chart.kind or "chart"]
    if chart.title:
        said.append(f'"{_line(chart.title, _WORDING_CHARS)}"')
    if chart.handles:
        said.append("of " + ", ".join(chart.handles))
    return f"{' '.join(said)} (run {chart.run_id})"


def _newest_areas(areas: Sequence[LedgerArea]) -> list[LedgerArea]:
    """One area for each place and wording, the newest: resolving a place again gives an equal area a new handle."""
    newest = {(area.name or area.handle, area.wording): area for area in areas}
    kept = {area.handle for area in newest.values()}
    return [area for area in areas if area.handle in kept]


def _short_chart_line(chart: LedgerChart) -> str:
    title = f' "{_line(chart.title, _LABEL_CHARS)}"' if chart.title else ""
    return f"- {chart.ref}: {chart.kind or 'chart'}{title} (run {chart.run_id})"


def _short_handle(handle: LedgerHandle) -> str:
    if not handle.known:
        return f"{handle.id}: no record"
    evicted = ", evicted" if handle.evicted else ""
    label = f' "{_line(handle.summary, _LABEL_CHARS)}"' if handle.summary else ""
    return f"{handle.id} {handle.kind}{evicted}{label}"


def _short_handle_lines(handles: Sequence[LedgerHandle]) -> list[str]:
    """One line for each run, naming its handles; scalars and tables, which ``read_run`` lists, are counted."""
    by_run: dict[str, list[str]] = {}
    counted: dict[str, Counter[str]] = {}
    for handle in handles:
        said = by_run.setdefault(handle.run_id, [])
        if handle.known and handle.kind in _COUNTED_KINDS:
            counted.setdefault(handle.run_id, Counter())[handle.kind] += 1
        else:
            said.append(_short_handle(handle))
    for run_id, kinds in counted.items():
        by_run[run_id].extend(f"{n} {kind}{'' if n == 1 else 's'}" for kind, n in sorted(kinds.items()))
    return [f"- run {run_id}: {'; '.join(said)}" for run_id, said in by_run.items()]


def _handle_line(handle: LedgerHandle) -> str:
    if not handle.known:
        return f"- {handle.id}: no record"
    evicted = ", evicted" if handle.evicted else ""
    head = f"- {handle.id} {handle.kind}{evicted}"
    summary = _line(handle.summary or "")
    parts = [summary] if summary else []
    for label, value in (
        ("product", handle.product), ("quantity", handle.quantity), ("area", handle.area),
        ("period", handle.period), ("unit", handle.unit),
    ):
        # Only what the summary does not already say.
        if value and _line(value) not in summary:
            parts.append(f"{label} {_line(value, _WORDING_CHARS)}")
    described = f": {'; '.join(parts)}" if parts else ""
    return f"{head}{described} (run {handle.run_id})"


def _finding_line(finding: Finding) -> str:
    unit = f" {_line(finding.unit, _WORDING_CHARS)}" if finding.unit else ""
    where = [_line(text, _WORDING_CHARS) for text in (finding.region, finding.period) if text]
    context = f", {', '.join(where)}" if where else ""
    return f"  - {_line(finding.name, _WORDING_CHARS)} = {_number(finding.value)}{unit}{context} (from {finding.source_handle})"


def _option(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return _line(text, _OPTION_CHARS)


def _question_text(question: dict[str, Any], reason: str | None) -> list[str]:
    said: list[str] = []
    prompt = question.get("prompt")
    if isinstance(prompt, str) and prompt.strip() and _line(prompt) != _line(reason or ""):
        said.append(f"Question: {_line(prompt)}")
    options = question.get("options")
    if isinstance(options, list) and options:
        said.append("Options: " + " | ".join(_option(o) for o in options))
    items = question.get("items")
    if isinstance(items, list) and items:
        said.append("Items: " + " | ".join(_option(i) for i in items))
    inputs = question.get("inputs")
    if isinstance(inputs, list) and inputs:
        names = [_line(str(i.get("name")), _WORDING_CHARS) for i in inputs if isinstance(i, dict) and i.get("name")]
        if names:
            said.append("Inputs asked for: " + ", ".join(names))
    return said


def _waiting_advice(run: LedgerOpenRun) -> str:
    state = run.job_state or "unknown"
    if run.workflow:
        return {
            "ready": f"Its retrieval jobs are ready: continue it with resume_run({run.run_id}).",
            "running": f"Its retrieval jobs are still running; resume_run({run.run_id}) once they are ready.",
            "failed": (
                f"A retrieval job it waits on failed; resume_run({run.run_id}) submits it again, "
                "or ends the run once the step has been submitted too often."
            ),
            "unknown": (
                f"Its retrieval jobs have not been checked; resume_run({run.run_id}) collects them if they "
                "are ready, or the run waits again."
            ),
        }[state]
    jobs = {
        "ready": "Its retrieval jobs are ready.",
        "running": "Its retrieval jobs are still running.",
        "failed": "A retrieval job it waits on failed.",
        "unknown": "Its retrieval jobs have not been checked.",
    }[state]
    if state == "failed":
        return f"{jobs} An exploration cannot be resumed; asking again starts a new run."
    return f"{jobs} An exploration cannot be resumed; asking the same question again collects the saved job."


def _outline_text(question: dict[str, Any]) -> list[str]:
    """A document run's outline: its title and each section with the runs it draws on."""
    outline = question.get("outline")
    if not isinstance(outline, dict):
        return []
    sections = [s for s in outline.get("sections") or () if isinstance(s, dict)]
    said = []
    for number, section in enumerate(sections, 1):
        runs = [r for r in section.get("run_ids") or () if isinstance(r, str)]
        drawn = f" (runs {', '.join(runs)})" if runs else " (no runs)"
        said.append(f"{number}. {_line(str(section.get('title') or ''), _WORDING_CHARS)}{drawn}")
    title = _line(str(outline.get("title") or ""), _WORDING_CHARS)
    return [f'Outline "{title}": ' + "; ".join(said)]


def _answer_advice(run: LedgerOpenRun) -> str | None:
    """How to answer a run paused on a question that takes an answer; None for any other run."""
    question = run.question
    if run.status != "needs_input" or question is None or not answerable(question, run.run_id):
        return None
    if run.document:
        return DOCUMENT_ADVICE.format(run_id=run.run_id, write=_write_option(question))
    kind = str(question["kind"])
    return ANSWER_ADVICE.format(
        step=_line(str(question["step"]), _WORDING_CHARS), kind=kind, run_id=run.run_id, shape=ANSWER_SHAPES[kind],
    )


def _write_option(question: dict[str, Any]) -> str:
    options = question.get("options")
    first = options[0] if isinstance(options, list) and options else None
    return _line(first, _OPTION_CHARS) if isinstance(first, str) else ""


def _open_line(run: LedgerOpenRun) -> str:
    kind = " document run" if run.document else ""
    said = [f"- {run.run_id} {run.status}, {_line(run.mode_label)}{kind}:"]
    if run.reason:
        said.append(_line(run.reason))
    elif not run.has_result:
        said.append(NO_RESULT)
    if run.question:
        said.extend(_question_text(run.question, run.reason))
        if run.document:
            said.extend(_outline_text(run.question))
    if run.status == "waiting":
        said.append(_waiting_advice(run))
    advice = _answer_advice(run)
    if advice is not None:
        said.append(advice)
    return " ".join(said)


def _document_line(document: LedgerDocument) -> str:
    title = f'"{_line(document.title, _WORDING_CHARS)}"' if document.title else UNTITLED
    return f"- {document.id}: {title} (run {document.run_id})"


def _findings_count_line(group: LedgerFindings) -> str:
    noun = "finding" if len(group.findings) == 1 else "findings"
    return f"- {group.run_id}, {_line(group.mode_label)}: {len(group.findings)} {noun}"


def render_ledger(
    ledger: Ledger, *, max_handles: int = 12, max_finding_runs: int = 4, max_charts: int = 8
) -> str:
    """The ledger as plain text lines under short headings, for a model.

    The newest ``max_handles`` handles are described in full; any older are
    shown as id, kind and a short label, one line for each run, with its
    scalars and tables counted. Likewise the newest ``max_finding_runs`` runs' findings are
    listed in full and older runs' as one line each with the run id and the
    number of findings, and charts past ``max_charts`` keep their ref and a
    short title. A place resolved several times is listed once, by its newest
    handle. Monitors, documents and runs not done are always listed in full.
    """
    if max_handles < 0:
        raise ValueError("max_handles is at least 0")
    if max_finding_runs < 0:
        raise ValueError("max_finding_runs is at least 0")
    if max_charts < 0:
        raise ValueError("max_charts is at least 0")
    if ledger.is_empty():
        return EMPTY
    lines = [HEADING]
    if ledger.areas:
        lines.append("Areas:")
        lines.extend(_area_line(area) for area in _newest_areas(ledger.areas))
    if ledger.products:
        lines.append("Products:")
        lines.extend(_product_line(product) for product in ledger.products)
    if ledger.monitors:
        areas = {area.handle: area for area in ledger.areas}
        lines.append("Monitors:")
        lines.extend(_monitors_line(found, areas) for found in ledger.monitors)
    if ledger.handles:
        older = max(0, len(ledger.handles) - max_handles)
        lines.append("Handles:" if not older else f"Handles ({older} oldest shown in short; read_run lists a run's):")
        lines.extend(_short_handle_lines(ledger.handles[:older]))
        lines.extend(_handle_line(handle) for handle in ledger.handles[older:])
    if ledger.charts:
        older = max(0, len(ledger.charts) - max_charts)
        lines.append("Charts:" if not older else f"Charts ({older} oldest shown in short):")
        lines.extend(_short_chart_line(chart) for chart in ledger.charts[:older])
        lines.extend(_chart_line(chart) for chart in ledger.charts[older:])
    if ledger.findings:
        older = max(0, len(ledger.findings) - max_finding_runs)
        lines.append("Findings:" if not older else f"Findings ({older} oldest runs shown as a count; read_run gives them in full):")
        for i, group in enumerate(ledger.findings):
            if i < older:
                lines.append(_findings_count_line(group))
                continue
            lines.append(f"- {group.run_id}, {_line(group.mode_label)}:")
            lines.extend(_finding_line(finding) for finding in group.findings)
    if ledger.documents:
        lines.append("Documents written:")
        lines.extend(_document_line(document) for document in ledger.documents)
    if ledger.open_runs:
        lines.append("Runs not done:")
        lines.extend(_open_line(run) for run in ledger.open_runs)
    return "\n".join(lines)
