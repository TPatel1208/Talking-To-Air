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
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image

from tta_backend.documents.model import Document, Revision, Section
from tta_backend.documents.nodes import FigureAttrs, FigureRef, SectionBody, TableAttrs, TableRef
from tta_backend.documents.print_figures import KEY_TYPE
from tta_backend.documents.render_docx import STORED_COPY_NOTICE, StoresReader, render_docx
from tta_backend.documents.resolve import APPENDIX_TITLE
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


JUNE_DAYS = [f"2024-06-{day:02d}" for day in range(1, 31)]


def line_frame(sites: int, dates: list[str] = JUNE_DAYS) -> pd.DataFrame:
    """A line summary of daily ozone at ``sites`` monitors, highest first: each reads 0.080 ppm on the first day,
    0.050 + i/1000 after, and nothing on the last day."""
    rows = []
    for i in range(sites):
        values = [0.080] + [0.050 + i / 1000] * (len(dates) - 2) + [None]
        present = [v for v in values if v is not None]
        rows.append({
            "series": f"34-021-{i:04d}", **dict(zip(dates, values, strict=True)),
            "min": min(present), "mean": sum(present) / len(present), "max": max(present), "count": len(present),
        })
    return pd.DataFrame(rows)


def stored_table(handle: HandleRecord, run_id: str, frame: pd.DataFrame, start: str, end: str) -> dict[str, Any]:
    """A table artifact over ``handle``, its stored copy empty so the rows are read from the handle."""
    return {
        "title": "Ozone at each monitor", "columns": list(frame.columns), "rows": [],
        "metadata": {"unit": "ppm", "source_handles": [handle.id], "run_id": run_id,
                     "sources": [{"handle": handle.id, "product": "EPA AQS", "quantity": "Ozone concentration",
                                  "period": {"start": start, "end": end}}]},
    }


async def line_table(
    resolver: HandleResolver, run_id: str, sites: int, *, names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """A stored table over a line summary of the daily AQS ozone readings of ``sites`` monitors over June 2024, the
    monitors listed as points named ``names``."""
    parents: tuple[str, ...] = ()
    if names is not None:
        points = await resolver.mint(
            user_id=USER, conversation_id="conv-1", kind="points",
            data=pd.DataFrame({"id": list(names), "name": list(names.values()), "lat": 40.0, "lon": -74.5}),
            descriptor=Descriptor(summary="Monitors", region=NEW_JERSEY), operation="sources.monitors.find",
            created_at=NOW,
        )
        parents = (points.id,)
    series = await resolver.mint(
        user_id=USER, conversation_id="conv-1", kind="series",
        data=pd.DataFrame({"time": pd.to_datetime(["2024-06-01"], utc=True), "value": [0.08], "series": ["34-021-0000"]}),
        descriptor=Descriptor(summary="EPA AQS daily Ozone", quantity="Ozone concentration", unit="ppm",
                              product="EPA AQS", region=NEW_JERSEY, period=Period(start="2024-06-01", end="2024-06-30")),
        operation="sources.monitors.readings", parents=parents,
        parameters={"pollutant": "o3", "start": "2024-06-01", "end": "2024-06-30", "frequency": "daily"}, created_at=NOW,
    )
    frame = line_frame(sites)
    handle = await resolver.mint(
        user_id=USER, conversation_id="conv-1", kind="table", data=frame,
        descriptor=Descriptor(summary="Each line", quantity="Ozone concentration", unit="ppm", product="EPA AQS",
                              region=NEW_JERSEY, period=Period(start="2024-06-01", end="2024-06-30")),
        operation="operations.line_summary", parents=(series.id,), parameters={"data": series.id}, created_at=NOW,
    )
    return stored_table(handle, run_id, frame, "2024-06-01", "2024-06-30")


async def empty_table(resolver: HandleResolver, run_id: str) -> dict[str, Any]:
    """A stored table over exceedance days with no rows."""
    frame = pd.DataFrame(columns=list(exceedance_frame(1).columns))
    handle = await resolver.mint(
        user_id=USER, conversation_id="conv-1", kind="table", data=frame,
        descriptor=Descriptor(summary="Exceedance days", quantity="Ozone MDA8", unit="ppm", product="EPA AQS",
                              region=NEW_JERSEY, period=Period(start="2026-07-15", end="2026-07-17")),
        operation="sources.monitors.exceedance_days", parameters={"pollutant": "o3"}, created_at=NOW,
    )
    return stored_table(handle, run_id, frame, "2026-07-15", "2026-07-17")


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


def fields(paragraph: Any) -> list[str]:
    """The instructions of the fields in a paragraph."""
    return [code.text.strip() for code in paragraph._p.iter(qn("w:instrText"))]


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

    async def line_table(self, table_id: str, sites: int, *, names: dict[str, str] | None = None) -> None:
        self.tables[table_id] = await line_table(self.resolver, self.run_id, sites, names=names)

    async def empty_table(self, table_id: str) -> None:
        self.tables[table_id] = await empty_table(self.resolver, self.run_id)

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
        keys: list[tuple[Any, dict[str, Any]]] = []

        async def record(payload: Any, **kwargs: Any) -> bytes:
            if payload.get("type") == KEY_TYPE:
                keys.append((payload, kwargs))
            else:
                drawn.append(kwargs)
            return small_png()

        with mock.patch("tta_backend.documents.render_docx.print_png", record):
            data = await self.render(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001", "tbl_000000000002", "tbl_000000000001"))))
        doc = open_docx(io.BytesIO(data))
        [table] = doc.tables
        # Two rows of panels, then the key in a row of its own spanning both columns.
        self.assertEqual((len(table.rows), len(table.columns)), (3, 2))
        self.assertEqual([table.cell(0, 0).paragraphs[0].text, table.cell(0, 1).paragraphs[0].text,
                          table.cell(1, 0).paragraphs[0].text], ["(a)", "(b)", "(c)"])
        self.assertEqual(len(table.rows[2]._tr.tc_lst), 1)
        self.assertEqual(table.rows[2]._tr.tc_lst[0].tcPr.find(qn("w:gridSpan")).get(qn("w:val")), "2")
        borders = table._tbl.tblPr.find(qn("w:tblBorders"))
        self.assertEqual({b.get(qn("w:val")) for b in borders}, {"nil"})
        self.assertEqual(len(doc.inline_shapes), 4)
        # One extent for maps of one kind, covering the area, each drawn at panel width with no legend of its
        # own; a repeated panel is drawn once.
        self.assertEqual(len(drawn), 2)
        self.assertEqual(len({d["extent"] for d in drawn}), 1)
        west, east, south, north = drawn[0]["extent"]
        self.assertTrue(west < -75.6 and east > -73.9 and south < 38.9 and north > 41.4)
        self.assertEqual({d["legend"] for d in drawn}, {False})
        self.assertLess(drawn[0]["width_in"], 3.25)
        # The key, drawn once at the text width, lists the one category the panels show.
        [(key, how)] = keys
        self.assertEqual([e["label"].split(" (")[0] for e in key["entries"]], ["Moderate"])
        self.assertEqual(how["width_in"], 6.5)
        # Panels on the same days are keyed by their titles, after the lineage.
        self.assertEqual(captions(data)[0].split(". ")[1:3], [
            "Ozone MDA8 at 5 monitors, New Jersey, July 15–17, 2026",
            "(a) Ozone 8-hour by AQI category, New Jersey; (b) Ozone 8-hour by AQI category, New Jersey; "
            "(c) Ozone 8-hour by AQI category, New Jersey",
        ])

    async def test_without_a_recorded_area_a_lone_map_frames_its_own_sites(self):
        drawn: list[dict[str, Any]] = []

        async def record(payload: Any, **kwargs: Any) -> bytes:
            drawn.append(kwargs)
            return small_png()

        nowhere = await self.resolver.mint(
            user_id=USER, conversation_id="conv-1", kind="table", data=pd.DataFrame([{"site_id": "34-001-0001"}]),
            descriptor=Descriptor(summary="Monitors", quantity="Ozone MDA8", unit="ppm", product="EPA AQS"),
            operation="sources.monitors.exceedance_days", parameters={"pollutant": "o3"}, created_at=NOW,
        )
        self.tables["tbl_000000000009"] = map_table(nowhere, self.run_id)
        with mock.patch("tta_backend.documents.render_docx.print_png", record):
            await self.render(
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000009",))),
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))),
            )
        self.assertIsNone(drawn[0]["extent"])
        self.assertIsNotNone(drawn[1]["extent"])
        self.assertEqual([d["legend"] for d in drawn], [True, True])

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
        # One header row with the units in it, then all 250 rows, though the stored copy holds 200. The NAAQS
        # level is one value in every row, so the caption states it instead of a column.
        self.assertEqual(len(table.rows), 251)
        self.assertEqual([c.text for c in table.rows[0].cells],
                         ["Date", "Site ID", "Site name", "Value (ppm)", "Measured (ppm)", "AQI"])
        self.assertIsNotNone(table.rows[0]._tr.trPr.find(qn("w:tblHeader")))
        self.assertIsNone(table.rows[1]._tr.trPr.find(qn("w:tblHeader")))
        self.assertEqual(table.rows[1].cells[0].text, "Jul 15, 2026")
        value = table.rows[1].cells[3]
        self.assertEqual(value.text, "0.071")
        self.assertTrue(value.paragraphs[0].runs[0].bold)
        self.assertIsNotNone(value._tc.tcPr.find(qn("w:shd")))
        self.assertEqual(captions(data), [
            "Table 1. Ozone MDA8, New Jersey, July 15–17, 2026. Standard: 0.070 ppm (8-hour). "
            "Source: EPA AQS (preliminary).",
        ])
        self.assertNotIn(STORED_COPY_NOTICE.split(",")[0], " ".join(all_texts(data)))

    async def test_a_table_whose_source_is_gone_prints_its_stored_rows_with_a_notice(self):
        data = await self.render(TableRef(attrs=TableAttrs(table="tbl_000000000003")), payloads=False)
        [table] = open_docx(io.BytesIO(data)).tables
        self.assertEqual(len(table.rows), 201)
        self.assertIn(STORED_COPY_NOTICE.format(shown=200, total=250), all_texts(data))

    async def test_rows_past_the_cap_are_left_out_with_a_notice(self):
        self.exceedances = await self.table_handle(exceedance_frame(2_050))
        metadata = self.tables["tbl_000000000003"]["metadata"]
        metadata["source_handles"] = [self.exceedances.id]
        metadata["sources"][0]["handle"] = self.exceedances.id
        data = await self.render(TableRef(attrs=TableAttrs(table="tbl_000000000003")))
        [table] = open_docx(io.BytesIO(data)).tables
        self.assertEqual(len(table.rows), 2_001)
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
        self.assertEqual(len(table.rows), 201)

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
        self.assertIn(["Jul 15, 2026", "Jul 15, 2026 13:00", "1"], cells)
        self.assertIn(["Jul 16, 2026", "—", "2"], cells)

    async def test_tables_are_numbered_apart_from_figures(self):
        with mock.patch("tta_backend.documents.render_docx.print_png", fake_print):
            data = await self.render(
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))),
                TableRef(attrs=TableAttrs(table="tbl_000000000003")),
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000002",))),
            )
        self.assertEqual([c.split(".")[0] for c in captions(data)], ["Figure 1", "Table 1", "Figure 2"])

    async def test_a_wide_series_table_prints_a_summary_and_its_daily_values_in_a_landscape_appendix(self):
        await self.line_table("tbl_00000000000a", 12, names={"34-021-0000": "Camden", "34-021-0001": "Newark"})
        data = await self.render(TableRef(attrs=TableAttrs(table="tbl_00000000000a", caption="One row per monitor.")))
        doc = open_docx(io.BytesIO(data))

        summary, first, second = doc.tables
        self.assertEqual([c.text for c in summary.rows[0].cells], [
            "Site ID", "Site name", "Min (ppm)", "Mean (ppm)", "Max (ppm)", "Days with data", "Days above standard",
        ])
        self.assertEqual([c.text for c in summary.rows[1].cells], ["34-021-0000", "Camden", "0.050", "0.051", "0.080", "29", "1"])
        self.assertEqual(len(summary.rows), 13)
        found = captions(data)
        self.assertEqual(found[0], (
            "Table 1. Ozone concentration, New Jersey, June 1–30, 2024. Standard: 0.070 ppm (8-hour). "
            "One row per monitor. Source: EPA AQS (preliminary). Daily values are in Appendix A, Table A1."
        ))
        self.assertEqual(found[1:], [
            "Table A1. Daily values for Table 1, in ppm. Ozone concentration, New Jersey, June 1–30, 2024. "
            "Bold, shaded values are above the standard of 0.070 ppm (8-hour). Source: EPA AQS (preliminary).",
            "Table A1 (continued).",
        ])

        # Twelve monitors split six and six, each part a Date column and a column per monitor, a row per day,
        # headed by its name over its id when the name is known.
        self.assertEqual([c.text for c in first.rows[0].cells], [
            "Date", "Camden\n34-021-0000", "Newark\n34-021-0001", *(f"34-021-{i:04d}" for i in range(2, 6)),
        ])
        self.assertEqual([c.text for c in second.rows[0].cells][1], "34-021-0006")
        self.assertEqual(len(first.rows), 31)
        self.assertIsNotNone(first.rows[0]._tr.trPr.find(qn("w:tblHeader")))
        self.assertEqual([c.text for c in first.rows[1].cells][:2], ["Jun 1, 2024", "0.080"])
        exceeding = first.rows[1].cells[1]
        self.assertTrue(exceeding.paragraphs[0].runs[0].bold)
        self.assertIsNotNone(exceeding._tc.tcPr.find(qn("w:shd")))
        self.assertEqual(first.rows[30].cells[1].text, "—")

        # The appendix is its own landscape section after the last one, headed as a level-one heading.
        body, appendix = doc.sections
        self.assertEqual(body.orientation, WD_ORIENT.PORTRAIT)
        self.assertEqual(appendix.orientation, WD_ORIENT.LANDSCAPE)
        self.assertGreater(appendix.page_width, appendix.page_height)
        headings = [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Heading 1"]
        self.assertEqual(headings[-2:], ["1 Evidence", APPENDIX_TITLE])
        # The parts are laid out across the landscape text width.
        widths = sum(col.w for col in first._tbl.tblGrid.gridCol_lst)
        self.assertAlmostEqual(widths, Inches(9), delta=Inches(0.01))

    async def test_a_table_that_fits_the_page_keeps_its_days_and_has_no_appendix(self):
        frame = line_frame(2, JUNE_DAYS[:3])
        handle = await self.table_handle(frame)
        self.tables["tbl_00000000000a"] = stored_table(handle, self.run_id, frame, "2024-06-01", "2024-06-03")
        data = await self.render(TableRef(attrs=TableAttrs(table="tbl_00000000000a")))
        doc = open_docx(io.BytesIO(data))
        [table] = doc.tables
        self.assertEqual([c.text for c in table.rows[0].cells][:2], ["Site ID", "Jun 1, 2024 (ppm)"])
        self.assertEqual(len(doc.sections), 1)
        self.assertNotIn(APPENDIX_TITLE, all_texts(data))
        self.assertNotIn("Appendix", captions(data)[0])

    async def test_appendix_tables_are_numbered_in_the_order_their_tables_are(self):
        await self.line_table("tbl_00000000000a", 3)
        await self.line_table("tbl_00000000000b", 4)
        data = await self.render(
            TableRef(attrs=TableAttrs(table="tbl_00000000000a")),
            TableRef(attrs=TableAttrs(table="tbl_000000000003")),
            TableRef(attrs=TableAttrs(table="tbl_00000000000b")),
        )
        found = captions(data)
        self.assertEqual([c.split(".")[0] for c in found], ["Table 1", "Table 2", "Table 3", "Table A1", "Table A2"])
        self.assertTrue(found[0].endswith("Daily values are in Appendix A, Table A1."))
        self.assertNotIn("Appendix", found[1])
        self.assertTrue(found[2].endswith("Daily values are in Appendix A, Table A2."))
        self.assertTrue(found[3].startswith("Table A1. Daily values for Table 1, in ppm."))
        self.assertTrue(found[4].startswith("Table A2. Daily values for Table 3, in ppm."))

    async def test_an_appendix_table_is_counted_by_a_field_so_word_lists_it_once(self):
        await self.line_table("tbl_00000000000a", 12)
        await self.line_table("tbl_00000000000b", 3)
        data = await self.render(
            TableRef(attrs=TableAttrs(table="tbl_00000000000a")), TableRef(attrs=TableAttrs(table="tbl_00000000000b")),
        )
        found = [p for p in open_docx(io.BytesIO(data)).paragraphs if p.style is not None and p.style.name == "Caption"]
        self.assertEqual([(p.text.split(". ")[0], fields(p)) for p in found], [
            ("Table 1", ["SEQ Table \\* ARABIC"]),
            ("Table 2", ["SEQ Table \\* ARABIC"]),
            ("Table A1", ["SEQ Table \\* ARABIC \\r 1"]),
            ("Table A1 (continued).", []),
            ("Table A2", ["SEQ Table \\* ARABIC"]),
        ])
        self.assertTrue(found[2].text.startswith("Table A1. Daily values for Table 1, in ppm. "))

    async def test_an_empty_table_prints_nothing_and_takes_no_number(self):
        await self.empty_table("tbl_00000000000e")
        await self.line_table("tbl_00000000000a", 3)
        data = await self.render(
            TableRef(attrs=TableAttrs(table="tbl_00000000000e", caption="Every day above the level.")),
            TableRef(attrs=TableAttrs(table="tbl_000000000003")),
            TableRef(attrs=TableAttrs(table="tbl_00000000000a")),
        )
        texts = all_texts(data)
        self.assertFalse([t for t in texts if "no rows" in t or "Every day above the level" in t], texts)
        found = captions(data)
        self.assertEqual([c.split(".")[0] for c in found], ["Table 1", "Table 2", "Table A1"])
        self.assertTrue(found[2].startswith("Table A1. Daily values for Table 2,"))
        self.assertEqual(len(open_docx(io.BytesIO(data)).tables), 3)


class MemoryArtifactsTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_stored_table_has_an_app_table_id(self):
        ref = await MemoryArtifacts().store_table("T", ["a"], [{"a": 1}])
        self.assertTrue(is_table_id(ref.id), ref.id)


if __name__ == "__main__":
    unittest.main()
