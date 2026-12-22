"""Print figures and report tables in the Word file: map tables drawn as figures, panel figures, lineage captions,
and tables read in full from their source handles.

Handles and their payloads live in the in-memory stores and a temporary
payload store; charts and tables in dicts standing in for the chart service
and the table store. Drawing is patched to a small PNG where only layout is
tested, so no basemap or cartopy work runs there.
"""
from __future__ import annotations

import datetime
import io
import tempfile
import unittest
from typing import Any
from unittest import mock

import pandas as pd
from docx import Document as open_docx
from docx.oxml.ns import qn
from PIL import Image

from tta_backend.documents.model import Document, Revision, Section
from tta_backend.documents.nodes import FigureAttrs, FigureRef, SectionBody, TableAttrs, TableRef
from tta_backend.documents.render_docx import STORED_COPY_NOTICE, StoresReader, render_docx
from tta_backend.domain.charts.monitor_map import legend
from tta_backend.harness.handles.model import Descriptor, HandleRecord, Period
from tta_backend.harness.handles.payloads import PayloadStore
from tta_backend.harness.handles.resolver import HandleResolver
from tta_backend.harness.results import Mode, Result
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.testing import MemoryArtifacts
from tta_backend.harness.trace import new_run_id
from tta_backend.services.artifact_store import is_table_id

USER = "user-a"
NOW = datetime.datetime(2026, 7, 20, tzinfo=datetime.UTC)
NEW_JERSEY = {"name": "New Jersey", "bounds": [-75.6, 38.9, -73.9, 41.4], "region_type": "state"}


def small_png() -> bytes:
    image = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(image, format="PNG")
    return image.getvalue()


async def fake_print(payload: Any, **kwargs: Any) -> bytes:
    return small_png()


def map_rows(count: int) -> list[dict[str, Any]]:
    return [
        {
            "site_id": f"34-001-{i:04d}", "local_site_name": f"Site {i}", "latitude": 40.0 + i * 0.05,
            "longitude": -74.5 + i * 0.05, "value": 0.06 + i * 0.002, "units": "ppm", "averaging_period": "8-hour",
            "aqi_category": "Moderate", "aqi_low": 51, "aqi_high": 100, "color": "#FFFF00",
            "standard_level": 0.07, "above_standard_level": 0.06 + i * 0.002 > 0.07,
        }
        for i in range(count)
    ]


def map_table(source: HandleRecord, run_id: str, count: int = 3, day: str | None = None) -> dict[str, Any]:
    rows = map_rows(count)
    start, end = (day, day) if day is not None else ("2026-07-15", "2026-07-17")
    return {
        "title": "Ozone 8-hour by AQI category, New Jersey",
        "columns": list(rows[0]),
        "rows": rows,
        "metadata": {
            "has_coordinates": True,
            "source_handles": [source.id],
            "sources": [{"handle": source.id, "kind": "table", "product": "EPA AQS", "quantity": "Ozone MDA8",
                         "unit": "ppm", "period": {"start": start, "end": end}}],
            "colouring": {"method": "aqi_category", "pollutant": "o3", "averaging_period": "8-hour", "unit": "ppm",
                          "legend": legend("o3", "8-hour")},
            "run_id": run_id,
        },
    }


def exceedance_frame(rows: int) -> pd.DataFrame:
    return pd.DataFrame([
        {"date": f"2026-07-{15 + i % 3:02d}", "site_id": f"34-001-{i:04d}", "name": f"Site {i}", "lat": 40.0,
         "lon": -74.5, "value": 0.071 + (i % 5) * 0.001, "unit": "ppm", "measured": 0.0718, "level": 0.07, "aqi": 104}
        for i in range(rows)
    ])


class Charts:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows

    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict[str, Any]]:
        return {i: self.rows[i] for i in chart_ids if i in self.rows and user_id == USER}


class Tables:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows

    async def owned_table(self, artifact_id: str, user_id: str) -> dict[str, Any]:
        if user_id != USER or artifact_id not in self.rows:
            raise KeyError(artifact_id)
        return self.rows[artifact_id]


def section(key: str = "evidence") -> Section:
    return Section(id="sec_" + "1" * 32, document_id="doc_" + "0" * 32, key=key, position=0, title="Evidence",
                   status="draft")


def all_texts(data: bytes) -> list[str]:
    body = open_docx(io.BytesIO(data)).element.body
    return ["".join(t.text or "" for t in p.iter(qn("w:t"))) for p in body.iter(qn("w:p"))]


def captions(data: bytes) -> list[str]:
    return [p.text for p in open_docx(io.BytesIO(data)).paragraphs if p.style is not None and p.style.name == "Caption"]


class PrintTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.stores = memory_stores()
        self.payloads = PayloadStore(folder.name)
        self.resolver = HandleResolver(self.stores.handles, self.payloads, self._no_retrieval)
        self.run_id = new_run_id()
        await self.stores.results.put(USER, Result(
            status="done", mode=Mode.exploratory(), trace_id=self.run_id,
            disclosures=("Values after 2026-07-01 are preliminary and may change.",),
        ))
        self.exceedances = await self.table_handle(exceedance_frame(250))
        self.summary = await self.table_handle(pd.DataFrame([{"site_id": "34-001-0001"}]))
        self.charts: dict[str, dict[str, Any]] = {}
        self.tables: dict[str, dict[str, Any]] = {
            "tbl_000000000001": map_table(self.summary, self.run_id),
            "tbl_000000000002": map_table(self.summary, self.run_id, count=5),
            "tbl_000000000003": {
                "title": "Days above the ozone NAAQS",
                "columns": list(exceedance_frame(1).columns),
                "rows": exceedance_frame(200).to_dict("records"),
                "metadata": {"row_count": 250, "rows_shown": 200, "truncated": True, "unit": "ppm",
                             "source_handles": [self.exceedances.id], "run_id": self.run_id,
                             "sources": [{"handle": self.exceedances.id, "product": "EPA AQS",
                                          "quantity": "Ozone MDA8", "period": {"start": "2026-07-15", "end": "2026-07-17"}}]},
            },
        }

    @staticmethod
    async def _no_retrieval(user_id: str, record: HandleRecord) -> Any:
        raise AssertionError("no retrieval is opened")

    async def table_handle(self, frame: pd.DataFrame) -> HandleRecord:
        return await self.resolver.mint(
            user_id=USER, conversation_id="conv-1", kind="table", data=frame,
            descriptor=Descriptor(summary="Exceedance days", quantity="Ozone MDA8", unit="ppm", product="EPA AQS",
                                  region=NEW_JERSEY, period=Period(start="2026-07-15", end="2026-07-17")),
            operation="sources.monitors.exceedance_days", parameters={"pollutant": "o3"}, created_at=NOW,
        )

    def reader(self, *, payloads: bool = True) -> StoresReader:
        return StoresReader(self.stores, Charts(self.charts), Tables(self.tables), self.payloads if payloads else None)  # type: ignore[arg-type]

    async def render(self, *blocks: Any, payloads: bool = True) -> bytes:
        sec = section()
        body = SectionBody(content=blocks)
        rev = Revision(id="rev_" + "1" * 32, section_id=sec.id, version=1, base_version=0, body=body,
                       state="committed", author_kind="writer", run_ids=(self.run_id,), user_id=USER, created_at=NOW)
        document = Document(id="doc_" + "0" * 32, user_id=USER, title="Ozone, July 2026", created_at=NOW, updated_at=NOW)
        return await render_docx(document, [sec], {sec.id: rev}, user_id=USER, reader=self.reader(payloads=payloads))

    async def test_a_map_table_is_drawn_as_a_figure_with_a_lineage_caption(self):
        data = await self.render(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",), caption="Colours are AQI categories.")))
        self.assertEqual(len(open_docx(io.BytesIO(data)).inline_shapes), 1)
        # No chart title: lineage, the writer's sentence, then the source.
        self.assertEqual(captions(data), [
            "Figure 1. Ozone MDA8 at 3 monitors, New Jersey, July 15–17, 2026. Colours are AQI categories. "
            "Source: EPA AQS (preliminary).",
        ])

    async def test_a_map_table_figure_is_drawn_at_print_size(self):
        data = await self.render(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))))
        doc = open_docx(io.BytesIO(data))
        [shape] = doc.inline_shapes
        picture = doc.part.related_parts[shape._inline.graphic.graphicData.pic.blipFill.blip.embed]
        with Image.open(io.BytesIO(picture.blob)) as image:
            self.assertEqual(image.width, round(6.5 * 300))

    async def test_panels_sit_two_across_in_a_borderless_table_with_letters_and_one_extent(self):
        drawn: list[dict[str, Any]] = []

        async def record(payload: Any, **kwargs: Any) -> bytes:
            drawn.append(kwargs)
            return small_png()

        with mock.patch("tta_backend.documents.render_docx.print_png", record):
            data = await self.render(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001", "tbl_000000000002", "tbl_000000000001"))))
        doc = open_docx(io.BytesIO(data))
        [table] = doc.tables
        self.assertEqual((len(table.rows), len(table.columns)), (2, 2))
        self.assertEqual([table.cell(0, 0).paragraphs[0].text, table.cell(0, 1).paragraphs[0].text,
                          table.cell(1, 0).paragraphs[0].text], ["(a)", "(b)", "(c)"])
        borders = table._tbl.tblPr.find(qn("w:tblBorders"))
        self.assertEqual({b.get(qn("w:val")) for b in borders}, {"nil"})
        self.assertEqual(len(doc.inline_shapes), 3)
        # One extent for maps of one kind, each drawn at panel width; a repeated panel is drawn once.
        self.assertEqual(len(drawn), 2)
        self.assertEqual(len({d["extent"] for d in drawn}), 1)
        self.assertIsNotNone(drawn[0]["extent"])
        self.assertLess(drawn[0]["width_in"], 3.25)
        # Panels on the same days are keyed by their titles, after the lineage.
        self.assertEqual(captions(data)[0].split(". ")[1:3], [
            "Ozone MDA8 at 5 monitors, New Jersey, July 15–17, 2026",
            "(a) Ozone 8-hour by AQI category, New Jersey; (b) Ozone 8-hour by AQI category, New Jersey; "
            "(c) Ozone 8-hour by AQI category, New Jersey",
        ])

    async def test_panels_of_one_title_are_labelled_by_their_days(self):
        for index, day in enumerate(("2026-07-15", "2026-07-16", "2026-07-17"), start=4):
            self.tables[f"tbl_00000000000{index}"] = map_table(self.summary, self.run_id, day=day)

        with mock.patch("tta_backend.documents.render_docx.print_png", fake_print):
            data = await self.render(FigureRef(attrs=FigureAttrs(
                charts=("tbl_000000000004", "tbl_000000000005", "tbl_000000000006"), caption="One panel per day.",
            )))

        self.assertEqual(captions(data), [
            "Figure 1. Ozone MDA8 at 3 monitors, New Jersey, July 15–17, 2026. (a) July 15; (b) July 16; (c) July 17. "
            "One panel per day. Source: EPA AQS (preliminary).",
        ])

    async def test_panels_titled_with_their_own_day_share_the_title_without_it(self):
        for index, day in enumerate(("2026-07-15", "2026-07-16"), start=4):
            table = map_table(self.summary, self.run_id, day=day)
            table["title"] = f"{table['title']}, July {day[-2:]}, 2026"
            self.tables[f"tbl_00000000000{index}"] = table

        with mock.patch("tta_backend.documents.render_docx.print_png", fake_print):
            data = await self.render(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000004", "tbl_000000000005"))))

        self.assertEqual(captions(data)[0], (
            "Figure 1. Ozone MDA8 at 3 monitors, New Jersey, July 15–16, 2026. (a) July 15; (b) July 16. "
            "Source: EPA AQS (preliminary)."
        ))

    async def test_a_report_table_prints_every_row_of_its_source_handle(self):
        with mock.patch("tta_backend.documents.render_docx.print_png", fake_print):
            data = await self.render(TableRef(attrs=TableAttrs(table="tbl_000000000003")))
        doc = open_docx(io.BytesIO(data))
        [table] = doc.tables
        # Header, units, then all 250 rows, though the stored copy holds 200.
        self.assertEqual(len(table.rows), 252)
        self.assertEqual([c.text for c in table.rows[0].cells],
                         ["Date", "Site ID", "Site name", "Value", "NAAQS level", "Measured", "AQI"])
        self.assertEqual(table.rows[1].cells[3].text, "ppm")
        for row in table.rows[:2]:
            self.assertIsNotNone(row._tr.trPr.find(qn("w:tblHeader")))
        self.assertIsNone(table.rows[2]._tr.trPr.find(qn("w:tblHeader")))
        value = table.rows[2].cells[3]
        self.assertEqual(value.text, "0.071")
        self.assertTrue(value.paragraphs[0].runs[0].bold)
        self.assertIsNotNone(value._tc.tcPr.find(qn("w:shd")))
        self.assertEqual(captions(data), [
            "Table 1. Ozone MDA8, New Jersey, July 15–17, 2026. Source: EPA AQS (preliminary).",
        ])
        self.assertNotIn(STORED_COPY_NOTICE.split(",")[0], " ".join(all_texts(data)))

    async def test_a_table_whose_source_is_gone_prints_its_stored_rows_with_a_notice(self):
        data = await self.render(TableRef(attrs=TableAttrs(table="tbl_000000000003")), payloads=False)
        [table] = open_docx(io.BytesIO(data)).tables
        self.assertEqual(len(table.rows), 202)
        self.assertIn(STORED_COPY_NOTICE.format(shown=200, total=250), all_texts(data))

    async def test_rows_past_the_cap_are_left_out_with_a_notice(self):
        self.exceedances = await self.table_handle(exceedance_frame(2_050))
        metadata = self.tables["tbl_000000000003"]["metadata"]
        metadata["source_handles"] = [self.exceedances.id]
        metadata["sources"][0]["handle"] = self.exceedances.id
        data = await self.render(TableRef(attrs=TableAttrs(table="tbl_000000000003")))
        [table] = open_docx(io.BytesIO(data)).tables
        self.assertEqual(len(table.rows), 2_002)
        self.assertIn("The table shows the first 2,000 of 2,050 rows.", all_texts(data))

    async def test_a_plain_table_in_a_figure_and_a_missing_table_are_notices(self):
        data = await self.render(
            FigureRef(attrs=FigureAttrs(charts=("tbl_000000000003",))),
            TableRef(attrs=TableAttrs(table="tbl_00000000ffff")),
        )
        texts = all_texts(data)
        self.assertIn("Figure not drawn: a table that is not a map cannot be drawn for export.", texts)
        self.assertIn("Table not available: table tbl_00000000ffff was not found.", texts)

    async def test_rows_not_yet_certified_are_marked_preliminary(self):
        self.run_id = new_run_id()
        await self.stores.results.put(USER, Result(
            status="done", mode=Mode.exploratory(), trace_id=self.run_id,
            disclosures=("2 of 4 AQS rows are not yet certified by the reporting agency and may change.",),
        ))
        self.tables["tbl_000000000001"]["metadata"]["run_id"] = self.run_id
        with mock.patch("tta_backend.documents.render_docx.print_png", fake_print):
            data = await self.render(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))))
        self.assertIn("Source: EPA AQS (preliminary).", captions(data)[0])

    async def test_a_source_with_repeated_columns_prints_the_stored_rows(self):
        # The payload store refuses such a frame; a reader of another store might still return one.
        repeated = exceedance_frame(3)
        repeated.columns = ["date", "site_id", "name", "lat", "lon", "value", "unit", "value", "level", "aqi"]

        async def frame(user_id: str, handle_id: str) -> pd.DataFrame:
            return repeated

        with mock.patch.object(StoresReader, "table_frame", side_effect=frame):
            data = await self.render(TableRef(attrs=TableAttrs(table="tbl_000000000003")))
        [table] = open_docx(io.BytesIO(data)).tables
        self.assertEqual(len(table.rows), 202)

    async def test_times_print_as_dates_or_minutes(self):
        frame = pd.DataFrame({
            "day": pd.to_datetime(["2026-07-15", "2026-07-16"], utc=True),
            "time": pd.to_datetime(["2026-07-15T13:00:00Z", None], utc=True),
            "count": [1, 2],
        })
        handle = await self.table_handle(frame)
        self.tables["tbl_000000000004"] = {
            "title": "Times", "columns": list(frame.columns), "rows": [],
            "metadata": {"source_handles": [handle.id], "sources": [{"handle": handle.id}]},
        }
        data = await self.render(TableRef(attrs=TableAttrs(table="tbl_000000000004")))
        [table] = open_docx(io.BytesIO(data)).tables
        cells = [[c.text for c in row.cells] for row in table.rows]
        self.assertIn(["2026-07-15", "2026-07-15 13:00", "1"], cells)
        self.assertIn(["2026-07-16", "—", "2"], cells)

    async def test_tables_are_numbered_apart_from_figures(self):
        with mock.patch("tta_backend.documents.render_docx.print_png", fake_print):
            data = await self.render(
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))),
                TableRef(attrs=TableAttrs(table="tbl_000000000003")),
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000002",))),
            )
        self.assertEqual([c.split(".")[0] for c in captions(data)], ["Figure 1", "Table 1", "Figure 2"])


class MemoryArtifactsTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_stored_table_has_an_app_table_id(self):
        ref = await MemoryArtifacts().store_table("T", ["a"], [{"a": 1}])
        self.assertTrue(is_table_id(ref.id), ref.id)


if __name__ == "__main__":
    unittest.main()
