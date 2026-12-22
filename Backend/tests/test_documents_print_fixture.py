"""A report of print figures and tables from recorded workflow runs: AQS monitor maps as panels, a time series,
the monitor summary and exceedance tables, a smoke map and a satellite heatmap.

The runs are the workflow pack tests' recorded fakes. Sections are committed
through the document service, so the checks accept map tables in figures,
then the document is rendered and read back. With TTA_WRITE_FIXTURE_DOCX=1
the file is kept at tests/output/report-documents-print.docx; set
TTA_NATURAL_EARTH_DIR to draw the basemap.
"""
from __future__ import annotations

import io
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document as open_docx
from docx.oxml.ns import qn

from tests.test_harness_workflow_packs_run import JUNE, NO2, SMOKE_DATE, PackRun
from tta_backend.documents.store import InMemoryDocumentStore
from tta_backend.documents.nodes import (
    FigureAttrs,
    FigureRef,
    FindingAttrs,
    FindingRef,
    Paragraph,
    SectionBody,
    TableAttrs,
    TableRef,
    Text,
)
from tta_backend.documents.render_docx import StoresReader, render_docx
from tta_backend.documents.service import DocumentService
from tta_backend.harness.handles.errors import HandleError
from tta_backend.harness.results import Result
from tta_backend.services.artifact_store import is_table_id

WRITE_ENV = "TTA_WRITE_FIXTURE_DOCX"
OUTPUT = Path(__file__).parent / "output" / "report-documents-print.docx"
WRITER_RUN = "run-print-writer"


class Artifacts:
    """The fixture's stored charts and tables, read as the chart service and table store read them."""

    def __init__(self, stored: Mapping[str, dict[str, Any]], user_id: str) -> None:
        self.stored = stored
        self.user_id = user_id

    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict[str, Any]]:
        return {i: self.stored[i] for i in chart_ids if user_id == self.user_id and i in self.stored and not is_table_id(i)}

    async def owned_table(self, artifact_id: str, user_id: str) -> dict[str, Any]:
        if user_id != self.user_id or artifact_id not in self.stored or not is_table_id(artifact_id):
            raise KeyError(artifact_id)
        return self.stored[artifact_id]


class References:
    """What the checks read, over the fixture's stores."""

    def __init__(self, test: PackRun, artifacts: Artifacts) -> None:
        self.test = test
        self.artifacts = artifacts

    async def results(self, user_id: str, run_ids: Sequence[str]) -> Mapping[str, Result]:
        return await self.test.f.stores.results.for_runs(user_id, list(run_ids))

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> Mapping[str, Mapping[str, Any]]:
        return await self.artifacts.get_owned_charts(list(chart_ids), user_id)

    async def tables(self, user_id: str, table_ids: Sequence[str]) -> Mapping[str, Mapping[str, Any]]:
        found: dict[str, Mapping[str, Any]] = {}
        for table_id in table_ids:
            try:
                found[table_id] = await self.artifacts.owned_table(table_id, user_id)
            except KeyError:
                continue
        return found


class FixtureReader(StoresReader):
    """The renderer's reader, opening table handles through the fixture's resolver."""

    def __init__(self, test: PackRun, artifacts: Artifacts) -> None:
        super().__init__(test.f.stores, artifacts, artifacts)
        self.test = test

    async def table_frame(self, user_id: str, handle_id: str) -> pd.DataFrame | None:
        env = await self.test.f.env(WRITER_RUN)
        try:
            data = await env.resolver.open(user_id, handle_id, "table")
        except HandleError:
            return None
        return data if isinstance(data, pd.DataFrame) else None


def text(value: str) -> Text:
    return Text(text=value)


def finding(result: Result, name: str) -> FindingRef:
    assert name in [f.name for f in result.findings], (name, [f.name for f in result.findings])
    return FindingRef(attrs=FindingAttrs(run_id=result.trace_id, name=name))


def only(result: Result, *, tables: bool) -> str:
    [found] = [c for c in result.charts if is_table_id(c) == tables]
    return found


def all_texts(data: bytes) -> list[str]:
    body = open_docx(io.BytesIO(data)).element.body
    return ["".join(t.text or "" for t in p.iter(qn("w:t"))) for p in body.iter(qn("w:p"))]


class PrintFixtureTests(PackRun):
    ozone = {"pollutant": "o3", "area": "New Jersey"}

    async def monitors(self, view: str, start: str, end: str) -> Result:
        result = await self.f.start({**self.ozone, "dates": {"start": start, "end": end}, "view": view}, name="monitor-readings")
        self.assertEqual(result.status, "done", result.reason)
        return result

    async def test_a_report_of_maps_panels_and_tables_renders_and_reads_back(self):
        day_one = await self.monitors("map", "2024-06-01", "2024-06-01")
        day_two = await self.monitors("map", "2024-06-02", "2024-06-02")
        series = await self.monitors("series", "2024-06-01", "2024-06-02")
        summary = await self.monitors("table", "2024-06-01", "2024-06-02")
        exceedances = await self.monitors("exceedances", "2024-06-01", "2024-06-02")
        smoke = await self.f.start({"date": SMOKE_DATE, "area": "New Jersey"}, name="smoke-map")
        satellite = await self.f.start({"quantity": NO2, "area": "New Jersey", "dates": JUNE}, name="map")
        for result in (smoke, satellite):
            self.assertEqual(result.status, "done", result.reason)

        user = self.f.context.identity.user_id
        artifacts = Artifacts(self.f.artifacts.stored, user)
        store = InMemoryDocumentStore()
        service = DocumentService(store, References(self, artifacts))
        document = await service.create_document(user, "Ozone and smoke in New Jersey, June 2024")
        monitoring = await service.add_section(user, document.id, key="monitoring", title="Ozone at the monitors")
        context = await service.add_section(user, document.id, key="context", title="Smoke and satellite context")

        monitoring_runs = [r.trace_id for r in (day_one, day_two, series, summary, exceedances)]
        monitoring_body = SectionBody(content=(
            Paragraph(content=(
                text("Across "), finding(exceedances, "monitors_found"), text(", the highest daily value above the level was "),
                finding(exceedances, "highest_exceeding_value"), text("."),
            )),
            FigureRef(attrs=FigureAttrs(
                charts=(only(day_one, tables=True), only(day_two, tables=True)), caption="One panel per day.",
            )),
            FigureRef(attrs=FigureAttrs(charts=series.charts)),
            TableRef(attrs=TableAttrs(table=only(summary, tables=True))),
            TableRef(attrs=TableAttrs(table=only(exceedances, tables=True), caption="Every day above the level.")),
        ))
        context_body = SectionBody(content=(
            Paragraph(content=(text("Smoke and tropospheric NO2 over the same area are shown below."),)),
            FigureRef(attrs=FigureAttrs(charts=smoke.charts)),
            FigureRef(attrs=FigureAttrs(charts=satellite.charts)),
        ))
        for sec, body, runs in ((monitoring, monitoring_body, monitoring_runs), (context, context_body, [smoke.trace_id, satellite.trace_id])):
            await service.claim_lease(user, sec.id, run_id=WRITER_RUN, seconds=3600)
            proposal = await service.propose(
                user, sec.id, body, base_version=0, author_kind="writer", run_ids=runs, lease_run_id=WRITER_RUN,
            )
            self.assertTrue(proposal.accepted, proposal.failures)

        sections = await store.sections(user, document.id)
        revisions = await store.current_revisions(user, document.id)
        data = await render_docx(document, sections, revisions, user_id=user, reader=FixtureReader(self, artifacts))
        if os.environ.get(WRITE_ENV) == "1":
            OUTPUT.parent.mkdir(exist_ok=True)
            OUTPUT.write_bytes(data)

        doc = open_docx(io.BytesIO(data))
        texts = all_texts(data)
        self.assertFalse([t for t in texts if t.startswith(("Figure not", "Table not", "[missing"))], texts)
        # Two map panels, the time series, the smoke map and the heatmap.
        self.assertEqual(len(doc.inline_shapes), 5)
        panels, summary_table, exceedance_table = doc.tables
        self.assertEqual([c.paragraphs[0].text for c in panels.rows[0].cells], ["(a)", "(b)"])
        self.assertEqual(summary_table.rows[0].cells[0].text, "Site ID")
        self.assertEqual([c.text for c in exceedance_table.rows[0].cells][:4], ["Date", "Site ID", "Site name", "Value"])
        self.assertEqual(len(exceedance_table.rows), 3)
        captions = [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Caption"]
        self.assertEqual([c.split(".")[0] for c in captions], ["Figure 1", "Figure 2", "Table 1", "Table 2", "Figure 3", "Figure 4"])
        self.assertIn("(a) ", captions[0])
        self.assertIn("New Jersey", captions[0])
        self.assertIn("Source: EPA AQS", captions[0])
        # The writer's sentence comes before the source; no caption carries an ISO date.
        self.assertIn("(a) June 1; (b) June 2. One panel per day. Source: EPA AQS", captions[0])
        self.assertIn(". Every day above the level. Source: EPA AQS", captions[3])
        for caption in captions:
            self.assertNotRegex(caption, r"\d{4}-\d{2}-\d{2}")
