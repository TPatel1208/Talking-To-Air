"""A report of print figures and tables from recorded workflow runs: AQS monitor maps as panels, a time series,
the monitor summary and exceedance tables, a month of daily readings at twelve monitors (a summary in the body,
the day-by-day values in a landscape appendix), an exceedance table with no rows, a smoke map and a satellite
heatmap.

The runs are the workflow pack tests' recorded fakes. Sections are committed
through the document service, so the checks accept map tables in figures,
then the document is rendered and read back. With TTA_WRITE_FIXTURE_DOCX=1
the file is kept at tests/output/report-documents-print.docx, and the map
panel figure's pictures beside it as report-documents-panel-*.png (each panel,
its key, and the three put together as the page lays them out); set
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
from docx.document import Document as DocxDocument
from PIL import Image
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn

from tests.test_harness_sources_monitors import daily_row, monitor_row
from tests.test_harness_workflow_packs_run import JUNE, NO2, SMOKE_DATE, PackRun
from tta_backend.documents.methods import StoresMethods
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
from tta_backend.harness.testing import FakeEarthdata
from tta_backend.services.artifact_store import is_table_id

WRITE_ENV = "TTA_WRITE_FIXTURE_DOCX"
OUTPUT = Path(__file__).parent / "output" / "report-documents-print.docx"
PANELS = Path(__file__).parent / "output" / "report-documents-panel-{name}.png"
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

    async def points_frame(self, user_id: str, handle_id: str) -> pd.DataFrame | None:
        env = await self.test.f.env(WRITER_RUN)
        try:
            data = await env.resolver.open(user_id, handle_id, "points")
        except HandleError:
            return None
        return data if isinstance(data, pd.DataFrame) else None


# NASA's catalogue record of TEMPO_NO2's collection, as cite_dataset returns it.
TEMPO_CITATION = {
    "handle": "dataset_tempo", "concept_id": "C3685896708-LARC_CLOUD",
    "doi": "10.5067/IS-40e/TEMPO/NO2_L3.004", "doi_authority": "https://doi.org/",
    "collection_citations": [{
        "Version": "V04", "Title": "TEMPO gridded NO2 tropospheric and stratospheric columns V04 (PROVISIONAL)",
        "Creator": "Caroline R Nowlan, Gonzalo González Abad, Huiqun Wang, John C Houck, & Xiong Liu",
        "ReleaseDate": "2025-09-17T00:00:00.000Z",
    }],
    "reference_citation_count": 0,
}


def catalogue() -> FakeEarthdata:
    return FakeEarthdata({
        "get_provenance": lambda args: {
            "handle": args["handle"], "ancestors": [{"handle": "dataset_tempo", "depth": 1}], "events": [],
        },
        "cite_dataset": lambda args: TEMPO_CITATION,
    })


# Ten more New Jersey ozone monitors with readings from June 3 to June 30, 2024, so the month's table is wide;
# the readings take the first ten monitors listed.
MORE_SITES = [
    {"state_code": "34", "county_code": f"{21 + 2 * i:03d}", "site_number": f"{5 + i:04d}",
     "latitude": 39.6 + i * 0.15, "longitude": -74.9 + i * 0.08, "local_site_name": name}
    for i, name in enumerate(("Trenton", "Rutgers", "Flemington", "Chester", "Ramapo", "Columbia", "Brigantine",
                              "Clarksboro", "Millville", "Monmouth"))
]


def month_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The extra monitors and their daily values: a gentle cycle peaking above the level now and then, with one
    missing day each."""
    days = [f"2024-06-{day:02d}" for day in range(3, 31)]
    readings = [
        daily_row(site, day, round(0.040 + 0.004 * ((i + d) % 9) + 0.001 * i, 3))
        for i, site in enumerate(MORE_SITES) for d, day in enumerate(days) if d != 5 + i
    ]
    return [monitor_row(site) for site in MORE_SITES], readings


def text(value: str) -> Text:
    return Text(text=value)


def finding(result: Result, name: str) -> FindingRef:
    assert name in [f.name for f in result.findings], (name, [f.name for f in result.findings])
    return FindingRef(attrs=FindingAttrs(run_id=result.trace_id, name=name))


def only(result: Result, *, tables: bool) -> str:
    [found] = [c for c in result.charts if is_table_id(c) == tables]
    return found


def pictures(doc: DocxDocument, element: Any) -> list[bytes]:
    """The pictures inside ``element`` of ``doc``, in order."""
    blips = element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
    return [doc.part.related_parts[b.get(qn("r:embed"))].blob for b in blips]


def write_panels(doc: DocxDocument, table: Any) -> None:
    """The panel table's pictures as PNGs: each panel, the key, and all of them laid out as on the page."""
    found = [Image.open(io.BytesIO(blob)).convert("RGB") for blob in pictures(doc, table._tbl)]
    *panels, key = found
    for index, image in enumerate(panels):
        image.save(str(PANELS).format(name=chr(ord("a") + index)))
    key.save(str(PANELS).format(name="key"))
    gap = 60
    width = max(sum(p.width for p in panels) + gap * (len(panels) - 1), key.width)
    height = max(p.height for p in panels) + gap + key.height
    sheet = Image.new("RGB", (width, height), "white")
    x = 0
    for image in panels:
        sheet.paste(image, (x, 0))
        x += image.width + gap
    sheet.paste(key, ((width - key.width) // 2, max(p.height for p in panels) + gap))
    sheet.save(str(PANELS).format(name="figure"))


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
        none_above = await self.monitors("exceedances", "2024-06-02", "2024-06-02")
        monitors, readings = month_rows()
        self.aqs.rows["monitors"].extend(monitors)
        self.aqs.rows["dailyData"].extend(readings)
        month = await self.f.start(
            {**self.ozone, "dates": {"start": "2024-06-01", "end": "2024-06-30"}, "view": "table", "network": "aqs"},
            name="monitor-readings", version=5,
        )
        self.assertEqual(month.status, "done", month.reason)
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

        monitoring_runs = [r.trace_id for r in (day_one, day_two, series, summary, exceedances, none_above, month)]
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
            Paragraph(content=(text("No monitor was above the level on June 2."),)),
            TableRef(attrs=TableAttrs(table=only(none_above, tables=True), caption="Every day above the level on June 2.")),
            Paragraph(content=(
                text("Over the month, the highest daily value at the "), finding(month, "monitors_found"),
                text(" was "), finding(month, "reading_max"), text("."),
            )),
            TableRef(attrs=TableAttrs(table=only(month, tables=True), caption="One row per monitor.")),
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
        data = await render_docx(
            document, sections, revisions, user_id=user, reader=FixtureReader(self, artifacts),
            methods=StoresMethods(self.f.stores, catalogue()),
        )
        if os.environ.get(WRITE_ENV) == "1":
            OUTPUT.parent.mkdir(exist_ok=True)
            OUTPUT.write_bytes(data)

        doc = open_docx(io.BytesIO(data))
        texts = all_texts(data)
        self.assertFalse([t for t in texts if t.startswith(("Figure not", "Table not", "Key not", "[missing"))], texts)
        # Two map panels and their key, the time series, the smoke map and the heatmap.
        self.assertEqual(len(doc.inline_shapes), 6)
        # The exceedance table of June 2 has no rows, so it prints nothing and takes no number.
        panels, summary_table, exceedance_table, month_table, daily = doc.tables
        if os.environ.get(WRITE_ENV) == "1":
            write_panels(doc, panels)
        self.assertEqual([c.paragraphs[0].text for c in panels.rows[0].cells], ["(a)", "(b)"])
        self.assertEqual(len(panels.rows), 2)
        self.assertEqual(len(pictures(doc, panels.rows[1]._tr)), 1)
        # The summary's Min is missing at every monitor, so it is left out.
        self.assertEqual([c.text for c in summary_table.rows[0].cells], [
            "Site ID", "Site name", "Date", "Value (ppm)", "Mean (ppm)", "Max (ppm)", "Observations",
        ])
        self.assertEqual(
            [c.text for c in exceedance_table.rows[0].cells], ["Date", "Site ID", "Site name", "Value (ppm)", "AQI"],
        )
        self.assertEqual([c.text for c in exceedance_table.rows[1].cells][:4], ["Jun 1, 2024", "34-003-0010", "Bergen", "0.075"])
        self.assertEqual(len(exceedance_table.rows), 2)
        # The month at ten monitors: a summary in the body, the days in the landscape appendix.
        self.assertEqual([c.text for c in month_table.rows[0].cells], [
            "Site ID", "Site name", "Min (ppm)", "Mean (ppm)", "Max (ppm)", "Days with data", "Days above standard",
        ])
        self.assertEqual(len(month_table.rows), 11)
        self.assertEqual(month_table.rows[1].cells[1].text, "Monmouth")
        self.assertEqual([c.text for c in daily.rows[0].cells][:2], ["Date", "Monmouth\n34-039-0014"])
        self.assertEqual((len(daily.rows), len(daily.columns)), (31, 11))
        self.assertEqual(daily.rows[1].cells[0].text, "Jun 1, 2024")
        self.assertEqual([s.orientation for s in doc.sections], [WD_ORIENT.PORTRAIT, WD_ORIENT.LANDSCAPE, WD_ORIENT.PORTRAIT])
        self.assertFalse([t for t in texts if "no rows" in t or "on June 2." in t and t.startswith("Table")], texts)
        captions = [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Caption"]
        self.assertEqual(
            [c.split(".")[0] for c in captions],
            ["Figure 1", "Figure 2", "Table 1", "Table 2", "Table 3", "Figure 3", "Figure 4", "Table A1"],
        )
        self.assertTrue(captions[4].endswith("Daily values are in Appendix A, Table A1."))
        self.assertIn("Standard: 0.070 ppm (8-hour).", captions[3])
        self.assertIn("(a) ", captions[0])
        self.assertIn("New Jersey", captions[0])
        self.assertIn("Source: EPA AQS", captions[0])
        # The writer's sentence comes before the source; no caption carries an ISO date.
        self.assertIn("(a) June 1; (b) June 2. One panel per day. Source: EPA AQS", captions[0])
        self.assertIn(". Every day above the level. Source: EPA AQS", captions[3])
        for caption in captions:
            self.assertNotRegex(caption, r"\d{4}-\d{2}-\d{2}")
        # The front matter is filled when the file opens; the lists end with the appendix's table.
        paragraphs = [p.text for p in doc.paragraphs]
        front = paragraphs[1:paragraphs.index("1 Ozone at the monitors", 3)]
        lists = front.index("List of figures")
        self.assertEqual(front[:7], [
            "Contents", "1 Ozone at the monitors", "2 Smoke and satellite context", "References",
            "Appendix A. Daily values", "Appendix B. Methods", "Data sources",
        ])
        # The contents list every heading, in the file's order, as Word will when it updates them.
        headings = [p.text for p in doc.paragraphs if p.style is not None and p.style.name in ("Heading 1", "Heading 2")]
        self.assertEqual(front[1:lists], [h for h in headings if h not in ("Contents", "List of figures", "List of tables")])
        self.assertEqual([t.split(".")[0] for t in front[lists + 1:]], [
            "Figure 1", "Figure 2", "Figure 3", "Figure 4", "List of tables", "Table 1", "Table 2", "Table 3",
            "Table A1", "",
        ])
        self.assertEqual(front[-2], "Table A1. Daily values for Table 3, in ppm.")
        self.assertFalse([t for t in texts if "Update this field" in t])
        # Each source is cited once, however many analyses read it.
        self.assertEqual([t.split("\t")[0] for t in paragraphs if t.startswith("[")], ["[1]", "[2]", "[3]"])
        self.assertIn("EPA AQS [1].", paragraphs)
        used = [t.split(". ")[0] for t in paragraphs if t.startswith("Used for ")]
        self.assertEqual(used, [
            "Used for the text of Section 1, Table 2", "Used for the text of Section 1, Table 3", "Used for Figure 1",
            "Used for Figure 1", "Used for Figure 2", "Used for Table 1", "Used for Figure 3", "Used for Figure 4",
        ])
