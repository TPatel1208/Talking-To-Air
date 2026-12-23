"""A report fixture: monitor-readings run twice on AirNow's recorded replies, and one section written over the runs."""
from __future__ import annotations

import dataclasses
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document as open_docx

from tests.test_harness_sources_airnow import KEY as AIRNOW_KEY
from tests.test_harness_sources_airnow import NOW as AIRNOW_NOW
from tests.test_harness_workflow_packs_run import EDL_SECRET, PackRun, use_airnow_fakes
from tta_backend.datasets.printing import printed_unit
from tta_backend.datasets.standards import load_standards, truncate_to_reporting_precision
from tta_backend.documents.checks import StoreReferenceReader
from tta_backend.documents.model import Document, DocumentStore, Section
from tta_backend.documents.nodes import (
    FigureAttrs,
    FigureRef,
    FindingAttrs,
    FindingRef,
    Paragraph,
    SectionAttrs,
    SectionBody,
    SectionRef,
    Text,
)
from tta_backend.documents.render_docx import StoresReader, render_docx
from tta_backend.documents.service import DocumentService
from tta_backend.harness.results import Result
from tta_backend.harness.storage import Stores
from tta_backend.harness.testing import FixedClock, MemoryArtifacts, StaticCredentials
from tta_backend.services.artifact_store import ArtifactStore

# The one daily file recorded is 2026-11-25, so both pollutants are read as AirNow daily values.
DATES = {"start": "2026-11-25", "end": "2026-11-25"}
AREA = "New Jersey"


@dataclass
class RecordedRuns:
    user_id: str
    stores: Stores
    artifacts: MemoryArtifacts
    ozone: Result
    pm25: Result


async def run_recorded(test: PackRun) -> RecordedRuns:
    """Run monitor-readings for o3 and for pm25 on AirNow and return both results with the stores they landed in."""
    test.f.context = dataclasses.replace(
        test.f.context, clock=FixedClock(AIRNOW_NOW),
        credentials=StaticCredentials({"earthdata": EDL_SECRET, "airnow": AIRNOW_KEY}),
    )
    use_airnow_fakes(test)
    results: list[Result] = []
    for pollutant in ("o3", "pm25"):
        inputs: dict[str, Any] = {"pollutant": pollutant, "area": AREA, "dates": DATES, "network": "airnow", "view": "series"}
        results.append(await test.f.start(inputs, name="monitor-readings", version=4))
    for result in results:
        test.assertEqual(result.status, "done", result.reason)
    return RecordedRuns(
        user_id=test.f.context.identity.user_id, stores=test.f.stores, artifacts=test.f.artifacts,
        ozone=results[0], pm25=results[1],
    )


class OwnedCharts:
    """Stands in for the chart service, which reads through the app's global pool: every stored chart is the user's."""

    def __init__(self, artifacts: MemoryArtifacts, user_id: str, *, others: dict[str, dict[str, Any]] | None = None) -> None:
        self._artifacts = artifacts
        self._user_id = user_id
        # Charts that exist and belong to the user but were made by no run in the fixture.
        self._others = others or {}

    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict[str, Any]]:
        if user_id != self._user_id:
            return {}
        known = {**self._artifacts.stored, **self._others}
        return {i: {**known[i], "chart_id": i} for i in chart_ids if i in known}


async def copy_into(runs: RecordedRuns, target: Stores) -> None:
    """Copy both results and the handles their findings stand on, parents first, into ``target``."""
    seen: set[str] = set()

    async def copy_handle(handle_id: str) -> None:
        if handle_id in seen:
            return
        seen.add(handle_id)
        record = await runs.stores.handles.get(runs.user_id, handle_id)
        for parent in record.parents:
            await copy_handle(parent)
        if record.origin == "retrieval":
            await target.handles.record_retrieval(record)
        else:
            await target.handles.mint(record)

    for result in (runs.ozone, runs.pm25):
        for finding in result.findings:
            await copy_handle(finding.source_handle)
        await target.results.put(runs.user_id, result)


# The section keys and titles of the fixture document.
MONITORING_KEY = "monitoring/daily/1"
MONITORING_TITLE = "Daily ozone and PM2.5 at New Jersey area monitors on 25 November 2026"
INTRO_KEY = "overview/introduction"
GAP_KEY = "emissions/q-over-d"


def _text(value: str) -> Text:
    return Text(text=value)


def _finding(result: Result, name: str) -> FindingRef:
    names = [f.name for f in result.findings]
    assert name in names, (name, names)
    return FindingRef(attrs=FindingAttrs(run_id=result.trace_id, name=name))


def monitoring_body(runs: RecordedRuns) -> SectionBody:
    """The monitoring section as a writer would give it: values by reference, dates and pollutants in text."""
    o3, pm = runs.ozone, runs.pm25
    return SectionBody(content=(
        Paragraph(content=(
            _text("On 25 November 2026, ozone at the monitors in the area averaged "), _finding(o3, "reading_mean"),
            _text(" and peaked at "), _finding(o3, "reading_max"),
            _text(" as the daily maximum 8-hour average, across "), _finding(o3, "monitors_found"), _text("."),
        )),
        FigureRef(attrs=FigureAttrs(charts=o3.charts, caption="One line per monitor.")),
        Paragraph(content=(
            _text("PM2.5 averaged "), _finding(pm, "reading_mean"), _text(" over the same day, with a highest monitor of "),
            _finding(pm, "reading_max"), _text(" at "), _finding(pm, "monitors_found"),
            _text("; the preliminary values are described further in "),
            SectionRef(attrs=SectionAttrs(key=INTRO_KEY)), _text("."),
        )),
        FigureRef(attrs=FigureAttrs(charts=pm.charts)),
    ))


def introduction_body() -> SectionBody:
    return SectionBody(content=(
        Paragraph(content=(
            _text("This report sets AirNow's preliminary readings beside the standards. Staff wrote this paragraph, "
                  "so it may state numbers directly, such as the 8-hour ozone level of 70 ppb."),
        )),
    ))


WRITER_RUN = "run-writer"
GAP_TITLE = "Emissions: Q over D"
GAP_MISSING = "q-over-d"
GAP_REASON = "No workflow for q-over-d is available yet."
WRITE_ENV = "TTA_WRITE_FIXTURE_DOCX"
OUTPUT = Path(__file__).parent / "output" / "report-documents-fixture.docx"


def references(stores: Stores, runs: RecordedRuns) -> StoreReferenceReader:
    """Checks over ``stores``; the chart service and the table store are stand-ins, no table being referred to."""
    charts = OwnedCharts(runs.artifacts, runs.user_id, others={OTHER_CHART: {"type": "timeseries", "title": "Elsewhere"}})
    return StoreReferenceReader.from_stores(stores, charts, ArtifactStore())  # type: ignore[arg-type]


def renderer(stores: Stores, runs: RecordedRuns) -> StoresReader:
    return StoresReader(stores, OwnedCharts(runs.artifacts, runs.user_id))  # type: ignore[arg-type]


OTHER_CHART = "chart-other"


@dataclass
class Report:
    document: Document
    intro: Section
    monitoring: Section
    gap: Section


async def build_report(service: DocumentService, runs: RecordedRuns) -> Report:
    """A document of a user's paragraph, the writer's monitoring section and a gap, each committed through ``service``."""
    user = runs.user_id
    document = await service.create_document(user, "Preliminary air quality, November 2026")
    intro = await service.add_section(user, document.id, key=INTRO_KEY, title="Introduction")
    monitoring = await service.add_section(user, document.id, key=MONITORING_KEY, title=MONITORING_TITLE, min_mode="draft")
    gap = await service.add_section(user, document.id, key=GAP_KEY, title=GAP_TITLE)
    ids = [runs.ozone.trace_id, runs.pm25.trace_id]
    await service.claim_lease(user, monitoring.id, run_id=WRITER_RUN, seconds=3600)

    first = await service.propose(user, intro.id, introduction_body(), base_version=0, author_kind="user")
    assert first.accepted, first.failures
    second = await service.propose(
        user, monitoring.id, monitoring_body(runs), base_version=0, author_kind="writer", run_ids=ids, lease_run_id=WRITER_RUN,
    )
    assert second.accepted, second.failures
    third = await service.section_gap(user, gap.id, missing=GAP_MISSING, reason=GAP_REASON)
    assert third.accepted, third.failures
    return Report(document=document, intro=intro, monitoring=monitoring, gap=gap)


def corrupted_body(runs: RecordedRuns) -> SectionBody:
    """The monitoring body with a typed number, a finding that does not exist and two charts the runs did not make."""
    good = monitoring_body(runs)
    first, figure, rest = good.content[0], good.content[1], good.content[2:]
    assert isinstance(first, Paragraph) and isinstance(figure, FigureRef)
    typed = Paragraph(content=(*first.content, Text(text=" Ozone reached 71 ppb at one monitor.")))
    missing = Paragraph(content=(
        Text(text="The median was "),
        FindingRef(attrs=FindingAttrs(run_id=runs.ozone.trace_id, name="reading_median")),
        Text(text="."),
    ))
    strangers = FigureRef(attrs=FigureAttrs(charts=(*figure.attrs.charts, OTHER_CHART, "chart-nowhere")))
    return SectionBody(content=(typed, missing, strangers, *rest))


def printed(result: Result, name: str, pollutant: str) -> str:
    """A finding as the export prints it: truncated to the pollutant's reporting decimals, with its unit as printed
    ("µg/m³" for "ug/m3")."""
    [found] = [f for f in result.findings if f.name == name]
    assert found.unit is not None
    decimals = load_standards()[pollutant].decimals
    return f"{truncate_to_reporting_precision(pollutant, float(found.value)):.{decimals}f} {printed_unit(found.unit)}"


async def check_refusals(test: unittest.TestCase, service: DocumentService, store: DocumentStore, runs: RecordedRuns, report: Report) -> None:
    """A corrupted copy of the monitoring section is refused with every failure, and nothing more is stored."""
    user = runs.user_id
    before = await store.revisions(user, report.monitoring.id)
    proposal = await service.propose(
        user, report.monitoring.id, corrupted_body(runs), base_version=1, author_kind="writer", lease_run_id=WRITER_RUN,
        run_ids=[runs.ozone.trace_id, runs.pm25.trace_id],
    )
    test.assertFalse(proposal.accepted)
    test.assertIsNone(proposal.revision)
    found = sorted((f.check, f.message) for f in proposal.failures)
    test.assertEqual([check for check, _ in found], ["numbers", "references", "references", "references"])
    messages = [message for _, message in found]
    test.assertTrue(any("71" in m for m in messages), messages)
    test.assertTrue(any("reading_median" in m for m in messages), messages)
    for chart in (OTHER_CHART, "chart-nowhere"):
        test.assertTrue(any(chart in m for m in messages), (chart, messages))
    test.assertEqual(await store.revisions(user, report.monitoring.id), before)
    test.assertEqual((await store.get_section(user, report.monitoring.id)).version, 1)


async def check_export(
    test: unittest.TestCase, store: DocumentStore, stores: Stores, runs: RecordedRuns, report: Report,
) -> None:
    """Render the document and read the Word file back."""
    user = runs.user_id
    sections = await store.sections(user, report.document.id)
    revisions = await store.current_revisions(user, report.document.id)
    data = await render_docx(report.document, sections, revisions, user_id=user, reader=renderer(stores, runs))
    with tempfile.TemporaryDirectory() as tmp:
        path = OUTPUT if os.environ.get(WRITE_ENV) == "1" else Path(tmp) / OUTPUT.name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        doc = open_docx(str(path))
    texts = [p.text for p in doc.paragraphs]
    headings = [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Heading 1"]
    # The gap section holds only a note for reviewers, so the Word file leaves it out.
    test.assertEqual(headings, ["1 Introduction", f"2 {MONITORING_TITLE}"])

    ozone_decimals, pm_decimals = load_standards()["o3"].decimals, load_standards()["pm25"].decimals
    test.assertEqual((ozone_decimals, pm_decimals), (3, 1))
    text = "\n".join(texts)
    for result, pollutant in ((runs.ozone, "o3"), (runs.pm25, "pm25")):
        for name in ("reading_mean", "reading_max"):
            shown = printed(result, name, pollutant)
            test.assertIn(shown, text)
            test.assertRegex(shown, rf"^\d+\.\d{{{load_standards()[pollutant].decimals}}} ")
    test.assertIn(f"across {runs.ozone.findings[0].value} monitors", text)
    test.assertNotIn("[missing", text)
    test.assertNotIn("[ambiguous", text)

    test.assertEqual(len(doc.inline_shapes), 2)
    captions = [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Caption"]
    # Each caption: its lineage's what, where and when, the writer's sentence, then the source; no chart title.
    test.assertEqual(captions, [
        "Figure 1. Ozone concentration at 5 monitors, New Jersey, November 25, 2026. One line per monitor. "
        "Source: AirNow (preliminary).",
        "Figure 2. PM2.5 concentration at 9 monitors, New Jersey, November 25, 2026. Source: AirNow (preliminary).",
    ])
    test.assertIn("described further in Section 1.", text)
    test.assertNotIn(GAP_TITLE, text)
    test.assertNotIn(GAP_REASON, text)
    test.assertIn("PM2.5", text)
    test.assertIn("25 November 2026", text)
