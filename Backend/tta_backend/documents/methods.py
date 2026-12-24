"""How the results a document prints were made, and the references for their data, for the Word export.

Nothing here is written by a model. A run's steps are the method sentences its
trace recorded, reworded only where they hold keys and ISO dates
(``reader_text``). Drawing and explaining steps are left out, and so are those
that did not finish, which are for reviewers. A run that drew on data an
earlier run made says which analysis made it or, when that run is not
described, gives the steps that did.

A run is described when something printed comes from it: a figure or table it
drew, a finding in a section's text, or, for a section that refers to
nothing, the runs it was written from. Every product behind those runs, and
every product a printed figure or table names, has one reference, numbered by
first use.
"""
from __future__ import annotations

import asyncio
import dataclasses
import datetime
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from tta_backend.datasets.printing import prose_date
from tta_backend.datasets.qa_flags import QA_CF_DETERMINISTIC, QA_INFERRED, QA_VERIFIED
from tta_backend.datasets.registry import load_registry
from tta_backend.documents.captions import NAMES, date_span, product_name, quantity_text, recorded_sources, source_products
from tta_backend.documents.model import Revision, Section
from tta_backend.documents.nodes import FindingRef, figure_refs, inline_nodes, table_refs
from tta_backend.documents.references import has_doi, is_catalogued, reference_text
from tta_backend.documents.resolve import Resolved, is_empty
from tta_backend.harness.capabilities.common import area_label
from tta_backend.harness.capabilities.sources.satellite import RULE_WORDING
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.results import Mode
from tta_backend.harness.run_context import EarthdataSession
from tta_backend.harness.storage import Stores
from tta_backend.harness.trace import RunNotFound, TraceEntry
from tta_backend.services.result_export import ResultNotFound, ResultRecord, handle_lineage, load_result

logger = logging.getLogger(__name__)

# One product's catalogue lookup may take this long before the export goes on without it.
CITATION_SECONDS = 20.0
_SOURCE_PREFIX = "sources."
# Steps that show or explain a result rather than make one.
_NOT_METHODS = ("render.", "explain.")
# Notes on how a product or area was picked, which the method sentence already says, and on sizing a retrieval.
_NOT_NOTES = re.compile(r"Product: |Moved from .+ was ruled out|The data provider reports no size for |'.+' was resolved to ")
_MAX_QUANTITIES = 2
# What a step records of its quality mask when the mask ran.
_SCREENED = (QA_VERIFIED, QA_CF_DETERMINISTIC, QA_INFERRED)

_ISO_DATE = re.compile(r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\dT-])")
_ONE_DAY = re.compile(r"(?:from )?(?<![\d-])(\d{4}-\d{2}-\d{2}) to \1(?![\dT-])")
_RULE = re.compile(r"chosen by (?:the )?rule (\w+)")
# Pollutants and monitor networks, by the keys a step records.
_KEY_NAMES = {**NAMES, "aqs": "EPA AQS", "airnow": "AirNow"}
_KEYS = re.compile(rf"\b({'|'.join(_KEY_NAMES)})\b")
# An area found under the name it was asked for, which says nothing.
_SAME_AREA = re.compile(r"The area '(.+)' was resolved to \1\.")


def _made(entry: TraceEntry) -> str | None:
    """The handle a finished step made."""
    if entry.kind != "use" or entry.status != "done" or not isinstance(entry.result, dict):
        return None
    handle = entry.result.get("handle")
    return handle if isinstance(handle, str) else None


class MethodsReader(Protocol):
    async def run(self, user_id: str, run_id: str) -> ResultRecord | None:
        """The record of the user's run, or None when there is none."""
        ...

    async def earlier(self, user_id: str, record: ResultRecord) -> list[tuple[str, TraceEntry]]:
        """The steps of other runs that made data the run drew on, each with its run id, in the order they ran."""
        ...

    async def citation(self, user_id: str, retrieval: HandleRecord) -> tuple[Mapping[str, Any] | None, bool]:
        """The catalogue's citation of the dataset behind a retrieval, and whether the catalogue answered."""
        ...


class StoresMethods:
    """A MethodsReader over the harness stores and, when it is connected, the data service."""

    def __init__(self, stores: Stores, earthdata: EarthdataSession | None) -> None:
        self._stores = stores
        self._earthdata = earthdata
        # The entries of runs already searched, for this export.
        self._entries: dict[str, Sequence[TraceEntry]] = {}

    async def run(self, user_id: str, run_id: str) -> ResultRecord | None:
        try:
            # Without the data service: its lineage and citations are read once per product instead.
            return await load_result(self._stores, user_id, run_id, None, choices=False)
        except ResultNotFound:
            return None

    async def earlier(self, user_id: str, record: ResultRecord) -> list[tuple[str, TraceEntry]]:
        wanted = set(record.records) - {handle for e in record.entries if (handle := _made(e)) is not None}
        if not wanted:
            return []
        # Retrievals do not record their run, so the conversation's runs are searched too.
        runs = {r.run_id for h, r in record.records.items() if h in wanted and r.run_id is not None}
        runs.update(run.id for run in await self._stores.traces.list_runs(user_id, record.run.conversation_id))
        found: list[tuple[str, TraceEntry]] = []
        for run_id in runs - {record.run.id}:
            if run_id not in self._entries:
                try:
                    self._entries[run_id] = await self._stores.traces.entries(user_id, run_id)
                except RunNotFound:
                    self._entries[run_id] = []
            found.extend((run_id, e) for e in self._entries[run_id] if _made(e) in wanted)
        return sorted(found, key=lambda item: (item[1].started, item[0], item[1].seq))

    async def citation(self, user_id: str, retrieval: HandleRecord) -> tuple[Mapping[str, Any] | None, bool]:
        try:
            async with asyncio.timeout(CITATION_SECONDS):
                _, citations, answered = await handle_lineage(self._stores, user_id, [retrieval.id], self._earthdata)
        except Exception as exc:
            logger.warning("document_citation_unavailable", extra={"_error": type(exc).__name__})
            return None, False
        return (citations[0] if citations else None), answered


@dataclass(frozen=True)
class DataSource:
    # As the captions credit it.
    name: str
    number: int
    detail: str


@dataclass(frozen=True)
class Analysis:
    title: str
    # What of the document it is behind: "Figure 1", "Table 2", "the text of Section 1".
    used: tuple[str, ...]
    mode: str
    steps: tuple[str, ...]
    notes: tuple[str, ...]
    # The numbers of the analyses whose data it drew on.
    builds_on: tuple[int, ...] = ()


@dataclass(frozen=True)
class Methods:
    # In number order, from 1.
    references: tuple[str, ...] = ()
    sources: tuple[DataSource, ...] = ()
    # Notes that several analyses' data share.
    notes: tuple[str, ...] = ()
    analyses: tuple[Analysis, ...] = ()
    # What is printed whose run is no longer stored.
    unexplained: tuple[str, ...] = ()
    # Sources whose catalogue record could not be read, so their reference has no DOI.
    without_doi: tuple[str, ...] = ()


@dataclass
class Uses:
    """What the document prints, by the run behind it, each in order of first use."""

    runs: dict[str, list[str]] = field(default_factory=dict)
    # The products the figures and tables name themselves.
    products: list[str] = field(default_factory=list)

    def add(self, run_id: str, label: str) -> None:
        labels = self.runs.setdefault(run_id, [])
        if label not in labels:
            labels.append(label)

    def drawn(self, payload: Mapping[str, Any], label: str) -> None:
        run_id = (payload.get("metadata") or {}).get("run_id")
        if isinstance(run_id, str):
            self.add(run_id, label)
        self.products.extend(p for s in recorded_sources(payload) for p in source_products(s))


def printed_uses(
    sections: Sequence[Section], revisions: Mapping[str, Revision], numbers: Mapping[str, int], resolved: Resolved,
) -> Uses:
    """The runs behind what the sections print, with figures and tables numbered as the Word file numbers them."""
    uses = Uses()
    figures, tables = iter(resolved.figures), iter(resolved.tables)
    figure_number = table_number = 0
    for section in sections:
        revision = revisions.get(section.id)
        if revision is None:
            continue
        body = revision.body
        label = f"the text of Section {numbers[section.key]}"
        findings = [node for _, node in inline_nodes(body) if isinstance(node, FindingRef)]
        for node in findings:
            uses.add(node.attrs.run_id, label)
        shown_figures, shown_tables = figure_refs(body), table_refs(body)
        for _ in shown_figures:
            figure_number += 1
            for panel in next(figures).panels:
                if panel.payload is not None:
                    uses.drawn(panel.payload, f"Figure {figure_number}")
        for _ in shown_tables:
            table = next(tables)
            if is_empty(table):
                continue
            table_number += 1
            if table.payload is not None:
                uses.drawn(table.payload, f"Table {table_number}")
        if not (findings or shown_figures or shown_tables):
            for run_id in revision.run_ids:
                uses.add(run_id, label)
    return uses


def reader_text(text: str) -> str:
    """A recorded sentence for a reader: dates as prose, a choosing rule as its reason, and product and pollutant
    keys as captions name them."""
    text = _ONE_DAY.sub(r"on \1", text).replace("for on ", "for ")
    text = _ISO_DATE.sub(_prose, text)
    text = _RULE.sub(lambda m: f"chosen because {RULE_WORDING[m[1]]}" if m[1] in RULE_WORDING else m[0], text)
    products = "|".join(map(re.escape, sorted(load_registry(), key=len, reverse=True)))
    text = re.sub(rf"\b({products})\b", lambda m: product_name(m[1]), text)
    return _KEYS.sub(lambda m: _KEY_NAMES[m[1]], text)


def _prose(match: re.Match[str]) -> str:
    try:
        return prose_date(datetime.date(int(match[1]), int(match[2]), int(match[3])))
    except ValueError:
        return match[0]


def _source_records(record: ResultRecord) -> list[HandleRecord]:
    """The handles a source filled, with a product: retrievals, and what the other sources' steps made."""
    return [
        r for r in record.records.values()
        if r.descriptor.product and (r.origin == "retrieval" or (r.operation or "").startswith(_SOURCE_PREFIX))
    ]


def _title(records: Sequence[HandleRecord]) -> str:
    """What was measured, where and when, from the data itself or, without any, the monitors listed."""
    data = [r for r in records if r.kind != "points"] or list(records)
    quantities = list(dict.fromkeys(quantity_text(r.descriptor.quantity) for r in data if r.descriptor.quantity))
    areas = {name for name in (area_label(r.descriptor.region) for r in data) if name}
    days = date_span(r.descriptor.period.model_dump() for r in data if r.descriptor.period is not None)
    parts = [
        " and ".join(quantities) if len(quantities) <= _MAX_QUANTITIES else "",
        areas.pop() if len(areas) == 1 else "", days or "",
    ]
    title = ", ".join(p for p in parts if p)
    return title[:1].upper() + title[1:]


def _mode_text(mode: Mode) -> str:
    if mode.workflow is None:
        return "Exploratory: the steps were chosen during the conversation, and no validated workflow was run."
    if mode.kind == "draft":
        return f"Draft workflow {mode.workflow.name}, version {mode.workflow.version}, which has not been validated."
    return f"Validated workflow {mode.workflow.name}, version {mode.workflow.version}."


def _done(entries: Iterable[TraceEntry]) -> list[tuple[str, tuple[str, ...]]]:
    """Each finished step's method sentence and notes, for the steps that made the result."""
    found: list[tuple[str, tuple[str, ...]]] = []
    for entry in entries:
        name, result = entry.capability or "", entry.result
        if entry.kind != "use" or entry.status != "done" or not isinstance(result, dict) or name.startswith(_NOT_METHODS):
            continue
        method, notes = result.get("method"), result.get("disclosures")
        found.append((
            method if isinstance(method, str) else "",
            tuple(n for n in notes if isinstance(n, str) and not _NOT_NOTES.match(n)) if isinstance(notes, list) else (),
        ))
    return found


def _analysis(
    record: ResultRecord, used: Sequence[str], earlier: Sequence[tuple[str, TraceEntry]], numbers: Mapping[str, int],
) -> Analysis:
    """The run as an analysis; ``numbers`` are the described runs' own, by run id."""
    done = _done([*(entry for run_id, entry in earlier if run_id not in numbers), *record.entries])
    return Analysis(
        title=_title(_source_records(record)), used=tuple(used), mode=_mode_text(record.run.mode),
        steps=tuple(dict.fromkeys(reader_text(method) for method, _ in done if method and not _SAME_AREA.fullmatch(method))),
        notes=tuple(dict.fromkeys(reader_text(note) for _, notes in done for note in notes)),
        builds_on=tuple(sorted({numbers[run_id] for run_id, _ in earlier if run_id in numbers})),
    )


def _screening(entries: Iterable[TraceEntry]) -> dict[tuple[str, str], set[str | None]]:
    """The quality flags that screened each product's variables, None for data that was not screened, as the
    finished steps recorded. A retrieval's own record only plans the screening, which may not have run."""
    found: dict[tuple[str, str], set[str | None]] = {}
    for entry in entries:
        result = entry.result if _made(entry) is not None else None
        values = result.get("values") if isinstance(result, dict) else None
        masking = values.get("masking") if isinstance(values, dict) else None
        if not isinstance(result, dict) or not isinstance(masking, dict):
            continue
        product, variable, flag = result.get("product"), masking.get("variable"), masking.get("quality_flag")
        if isinstance(product, str) and isinstance(variable, str):
            ran = isinstance(flag, str) and masking.get("qa_status") in _SCREENED
            found.setdefault((product, variable), set()).add(str(flag) if ran else None)
    return found


def _source_detail(
    product: str, records: Sequence[HandleRecord], screening: Mapping[tuple[str, str], set[str | None]],
) -> str:
    """The variables read and the quality flags that screened them, and a product's maturity when it is known."""
    parts: list[str] = []
    variables: dict[str, set[str | None]] = {}
    for record in records:
        masking = record.descriptor.masking
        if isinstance(masking, dict) and isinstance(variable := masking.get("variable"), str):
            flags = variables.setdefault(variable, set(screening.get((product, variable), ())))
            if masking.get("point_sample"):
                flags.add(None)
    for variable, flags in variables.items():
        names = " and ".join(sorted(flag for flag in flags if flag is not None))
        if not names:
            parts.append(f"Variable {variable}.")
        elif None in flags:
            parts.append(f"Variable {variable}. Some of its data was screened with the quality flag {names}, and some was not.")
        else:
            parts.append(f"Variable {variable}, screened with the quality flag {names}.")
    config = load_registry().get(product)
    if config is not None and config.maturity != "unknown":
        parts.append(f"Product maturity: {config.maturity}. {' '.join(config.maturity_note.split())}".strip())
    return " ".join(parts)


async def document_methods(uses: Uses, *, user_id: str, reader: MethodsReader) -> Methods:
    """The methods and references of a document that prints ``uses``."""
    records: list[tuple[ResultRecord, Sequence[str]]] = []
    unexplained: list[str] = []
    behind: dict[str, dict[str, HandleRecord]] = {}
    for run_id, labels in uses.runs.items():
        record = await reader.run(user_id, run_id)
        if record is None:
            unexplained.extend(label for label in labels if label not in unexplained)
            continue
        records.append((record, labels))
        for source in _source_records(record):
            behind.setdefault(str(source.descriptor.product), {})[source.id] = source
    numbers = {record.run.id: number for number, (record, _) in enumerate(records, start=1)}
    analyses: list[Analysis] = []
    entries: list[TraceEntry] = []
    for described, used in records:
        earlier = await reader.earlier(user_id, described)
        analyses.append(_analysis(described, used, earlier, numbers))
        entries.extend((*described.entries, *(entry for _, entry in earlier)))
    screening = _screening(entries)
    for product in uses.products:
        behind.setdefault(product, {})

    async def cite(product: str, made: Mapping[str, HandleRecord]) -> tuple[Mapping[str, Any] | None, bool]:
        retrieval = next((r for r in made.values() if r.origin == "retrieval"), None)
        if not is_catalogued(product) or retrieval is None:
            return None, True
        return await reader.citation(user_id, retrieval)

    cited = await asyncio.gather(*(cite(product, made) for product, made in behind.items()))
    references: list[str] = []
    sources: list[DataSource] = []
    without_doi: list[str] = []
    for number, ((product, made), (citation, answered)) in enumerate(zip(behind.items(), cited, strict=True), start=1):
        name = product_name(product)
        references.append(reference_text(product, citation, {r.created_at.date() for r in made.values()}))
        sources.append(DataSource(name, number, _source_detail(product, list(made.values()), screening)))
        if not answered and not has_doi(citation):
            without_doi.append(name)

    counts = Counter(note for analysis in analyses for note in analysis.notes)
    shared = tuple(note for note, count in counts.items() if count > 1)
    return Methods(
        references=tuple(references), sources=tuple(sources), notes=shared,
        analyses=tuple(
            dataclasses.replace(a, notes=tuple(n for n in a.notes if n not in shared)) for a in analyses
        ),
        unexplained=tuple(unexplained), without_doi=tuple(without_doi),
    )


__all__ = [
    "Analysis", "DataSource", "Methods", "MethodsReader", "StoresMethods", "Uses", "document_methods", "printed_uses",
    "reader_text",
]
