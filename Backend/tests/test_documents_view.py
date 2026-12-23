"""The document view: sections as JSON with the Word export's captions and wordings, and figures drawn on request."""
from __future__ import annotations

import base64
import dataclasses
import io
import tempfile
import unittest
from typing import Any
from unittest import mock

import pandas as pd
from docx import Document as open_docx
from PIL import Image

from tests.test_documents_render_print import (
    NEW_JERSEY,
    NOW,
    USER,
    Charts,
    Tables,
    all_texts,
    captions,
    empty_table,
    exceedance_frame,
    line_table,
    map_table,
    section,
    small_png,
)
from tta_backend.documents import view
from tta_backend.documents.resolve import LEFT_OUT_NOTE
from tta_backend.documents.model import (
    Comment,
    Document,
    DocumentChange,
    ReviewConflict,
    ReviewJob,
    Revision,
    Section,
)
from tta_backend.documents.nodes import (
    ExternalFigure,
    ExternalFigureAttrs,
    FigureAttrs,
    FigureRef,
    FindingAttrs,
    FindingRef,
    GapAttrs,
    GapNode,
    Heading,
    HeadingAttrs,
    MarkNode,
    Paragraph,
    SectionAttrs,
    SectionBody,
    SectionRef,
    TableAttrs,
    TableRef,
    Text,
)
from tta_backend.documents.render_docx import StoresReader, render_docx
from tta_backend.documents.review_text import printed_sections
from tta_backend.harness.handles.model import Descriptor, HandleRecord, Period
from tta_backend.harness.handles.payloads import PayloadStore
from tta_backend.harness.handles.resolver import HandleResolver
from tta_backend.harness.results import Finding, Mode, Result
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.trace import new_run_id

DOCUMENT = Document(id="doc_" + "0" * 32, user_id=USER, title="Ozone, July 2026", created_at=NOW, updated_at=NOW)


def other_section() -> Section:
    return Section(
        id="sec_" + "2" * 32, document_id=DOCUMENT.id, key="later", position=1, title="Later", status="draft",
        guidance="What comes next.",
    )


class ViewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.stores = memory_stores()
        self.payloads = PayloadStore(folder.name)
        self.resolver = HandleResolver(self.stores.handles, self.payloads, self._no_retrieval)
        self.run_id = new_run_id()
        self.exceedances = await self.table_handle(exceedance_frame(250))
        self.summary = await self.table_handle(pd.DataFrame([{"site_id": "34-001-0001"}]))
        await self.stores.results.put(USER, Result(
            status="done", mode=Mode.exploratory(), trace_id=self.run_id,
            disclosures=("Values after 2026-07-01 are preliminary and may change.",),
            findings=(Finding(name="monitors_found", value=12, unit="monitors", source_handle=self.summary.id),),
        ))
        self.tables: dict[str, dict[str, Any]] = {
            "tbl_000000000001": map_table(self.summary, self.run_id),
            "tbl_000000000003": {
                "title": "Days above the ozone NAAQS",
                "columns": list(exceedance_frame(1).columns),
                "rows": exceedance_frame(200).to_dict("records"),
                "metadata": {"row_count": 250, "unit": "ppm", "source_handles": [self.exceedances.id],
                             "run_id": self.run_id,
                             "sources": [{"handle": self.exceedances.id, "product": "EPA AQS", "quantity": "Ozone MDA8",
                                          "period": {"start": "2026-07-15", "end": "2026-07-17"}}]},
            },
        }
        for index, day in enumerate(("2026-07-15", "2026-07-16"), start=4):
            daily = map_table(self.summary, self.run_id, day=day)
            daily["title"] = f"{daily['title']}, July {day[-2:]}, 2026"
            self.tables[f"tbl_00000000000{index}"] = daily
        self.cache = view.FigureCache()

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

    def reader(self) -> StoresReader:
        return StoresReader(self.stores, Charts({}), Tables(self.tables), self.payloads)  # type: ignore[arg-type]

    def revision(self, *blocks: Any) -> tuple[list[Section], dict[str, Revision]]:
        sec = section()
        rev = Revision(id="rev_" + "1" * 32, section_id=sec.id, version=1, base_version=0,
                       body=SectionBody(content=blocks), state="committed", author_kind="writer",
                       run_ids=(self.run_id,), user_id=USER, created_at=NOW)
        return [sec, other_section()], {sec.id: rev}

    async def view_of(self, *blocks: Any) -> dict[str, Any]:
        sections, revisions = self.revision(*blocks)
        return await view.document_view(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader())

    async def figure(
        self, *blocks: Any, index: int = 0, section_id: str | None = None, version: int | None = None,
    ) -> dict[str, Any] | None:
        sections, revisions = self.revision(*blocks)
        return await view.figure_view(
            sections, revisions, section_id or sections[0].id, index, user_id=USER, reader=self.reader(), cache=self.cache,
            version=version,
        )

    async def test_sections_carry_their_blocks_numbers_and_wordings(self):
        shown = await self.view_of(
            Paragraph(content=(
                Text(text="We found "),
                FindingRef(attrs=FindingAttrs(run_id=self.run_id, name="monitors_found")),
                Text(text=" and typed 7 more", marks=(MarkNode(type="unverified"),)),
                Text(text=", see "),
                SectionRef(attrs=SectionAttrs(key="later")),
                FindingRef(attrs=FindingAttrs(run_id=self.run_id, name="no_such_finding")),
            )),
            GapNode(attrs=GapAttrs(missing="Satellite NO2", reason="No granules covered the area")),
            ExternalFigure(attrs=ExternalFigureAttrs(asset="photo.png", source="State agency")),
        )

        self.assertEqual((shown["id"], shown["title"]), (DOCUMENT.id, "Ozone, July 2026"))
        first, later = shown["sections"]
        self.assertEqual((first["number"], first["title"], first["written"], first["flagged"]), (1, "Evidence", True, 1))
        self.assertEqual((first["version"], later["version"]), (1, None))
        self.assertIn("Highlighted numbers", first["notice"])
        self.assertEqual((later["number"], later["written"], later["blocks"]), (2, False, []))
        self.assertEqual((first["guidance"], later["guidance"]), ("", "What comes next."))
        self.assertEqual(later["notice"], "This section has not been written.")
        paragraph, gap, external = first["blocks"]
        found, typed, missing = paragraph["content"][1], paragraph["content"][2], paragraph["content"][5]
        self.assertEqual(found, {"type": "finding", "text": "12 monitors", "found": True,
                                 "run_id": self.run_id, "name": "monitors_found"})
        self.assertEqual((typed["text"], typed["unverified"], typed["bold"]), (" and typed 7 more", True, False))
        self.assertEqual(paragraph["content"][4], {"type": "section_ref", "key": "later", "found": True, "text": "Section 2"})
        self.assertEqual((missing["text"], missing["found"]), ("[missing finding: no_such_finding]", False))
        self.assertEqual(gap, {"type": "gap", "missing": "Satellite NO2.", "reason": "No granules covered the area."})
        self.assertEqual(external, {"type": "notice", "text": "External figures are not available yet."})

    async def test_the_editor_gets_the_stored_body_and_what_each_locked_part_shows(self):
        blocks = (
            Paragraph(content=(
                Text(text="We found "), FindingRef(attrs=FindingAttrs(run_id=self.run_id, name="monitors_found")),
                Text(text=", see "), SectionRef(attrs=SectionAttrs(key="later")), Text(text="."),
            )),
            FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))),
            TableRef(attrs=TableAttrs(table="tbl_000000000003")),
            GapNode(attrs=GapAttrs(missing="Satellite NO2", reason="No granules covered the area")),
        )
        sections, revisions = self.revision(*blocks)
        shown = await view.edit_view(sections, revisions, sections[0], user_id=USER, reader=self.reader())
        listed = (await self.view_of(*blocks))["sections"][0]["blocks"]

        # The section's own version, which a save is checked against.
        self.assertEqual((shown["section_id"], shown["version"], shown["title"]), (sections[0].id, sections[0].version, "Evidence"))
        self.assertEqual(shown["body"], revisions[sections[0].id].body.to_json())
        self.assertEqual(shown["findings"], [
            {"run_id": self.run_id, "name": "monitors_found", "text": "12 monitors", "found": True},
        ])
        self.assertEqual(shown["sections"], {"later": "Section 2"})
        self.assertEqual(shown["blocks"], [
            None, listed[1]["caption"], listed[2]["caption"], "Missing: Satellite NO2. No granules covered the area.",
        ])

    async def test_an_unwritten_section_is_edited_from_an_empty_body(self):
        sections, revisions = self.revision(Paragraph(content=(Text(text="Written."),)))
        shown = await view.edit_view(sections, revisions, sections[1], user_id=USER, reader=self.reader())
        self.assertEqual((shown["version"], shown["body"], shown["blocks"], shown["guidance"]),
                         (0, {"type": "doc", "content": []}, [], "What comes next."))

    async def test_figures_and_tables_have_the_word_exports_captions_and_no_pictures(self):
        blocks = (
            FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",), caption="Colours are AQI categories.")),
            TableRef(attrs=TableAttrs(table="tbl_000000000003")),
            FigureRef(attrs=FigureAttrs(charts=("tbl_000000000004", "tbl_000000000005"))),
        )
        shown = await self.view_of(*blocks)
        sections, revisions = self.revision(*blocks)
        with mock.patch("tta_backend.documents.render_docx.print_png", self._png):
            exported = captions(await render_docx(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader()))

        single, table, panels = shown["sections"][0]["blocks"]
        self.assertEqual([single["caption"], panels["caption"]], [exported[0], exported[2]])
        self.assertEqual(table["caption"], exported[1])
        self.assertEqual((single["number"], single["index"], panels["number"], panels["index"]), (1, 0, 2, 1))
        self.assertEqual(single["panels"], [{"label": None, "artifact_id": "tbl_000000000001",
                                             "title": "Ozone 8-hour by AQI category, New Jersey", "problem": None}])
        self.assertEqual([p["label"] for p in panels["panels"]], ["(a)", "(b)"])
        self.assertNotIn("image", single["panels"][0])
        # Lineage, the writer's sentence, then the source; no chart or table title, and dates in prose.
        self.assertEqual(single["caption"], (
            "Figure 1. Ozone MDA8 at 3 monitors, New Jersey, July 15–17, 2026. Colours are AQI categories. "
            "Source: EPA AQS (preliminary)."
        ))
        self.assertEqual(table["caption"], (
            "Table 1. Ozone MDA8, New Jersey, July 15–17, 2026. Standard: 0.070 ppm (8-hour). Source: EPA AQS (preliminary)."
        ))
        self.assertEqual(panels["caption"], (
            "Figure 2. Ozone MDA8 at 3 monitors, New Jersey, July 15–16, 2026. (a) July 15; (b) July 16. "
            "Source: EPA AQS (preliminary)."
        ))
        self.assertEqual(table["number"], 1)
        self.assertEqual(len(table["rows"]), 250)
        self.assertIsNone(table["problem"])
        self.assertTrue(any(cell["emphasis"] for row in table["rows"] for cell in row))
        self.assertEqual(table["headers"][0], "Date")
        self.assertNotIn("units", table)

    async def test_a_writer_sentence_repeating_a_title_or_the_lineage_is_left_out_in_word_and_view(self):
        blocks = (
            TableRef(attrs=TableAttrs(table="tbl_000000000003", caption="Days above the ozone NAAQS!")),
            FigureRef(attrs=FigureAttrs(
                charts=("tbl_000000000001",), caption="ozone MDA8 at 3 monitors, New Jersey, July 15-17, 2026",
            )),
        )
        table, figure = (await self.view_of(*blocks))["sections"][0]["blocks"]
        sections, revisions = self.revision(*blocks)
        with mock.patch("tta_backend.documents.render_docx.print_png", self._png):
            exported = captions(await render_docx(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader()))

        self.assertEqual([table["caption"], figure["caption"]], exported)
        self.assertEqual(exported, [
            "Table 1. Ozone MDA8, New Jersey, July 15–17, 2026. Standard: 0.070 ppm (8-hour). Source: EPA AQS (preliminary).",
            "Figure 1. Ozone MDA8 at 3 monitors, New Jersey, July 15–17, 2026. Source: EPA AQS (preliminary).",
        ])

    async def test_findings_print_the_same_legible_text_in_word_and_view(self):
        run_id = new_run_id()
        await self.stores.results.put(USER, Result(
            status="done", mode=Mode.exploratory(), trace_id=run_id,
            findings=(
                Finding(name="days", value="2024-06-03, 2024-06-04, 2024-06-20, 2024-06-21, 2024-06-26", unit="date",
                        source_handle=self.summary.id),
                Finding(name="exceedances", value=11, unit="count", source_handle=self.summary.id),
                Finding(name="area", value=138940.5, unit="km2", source_handle=self.summary.id),
            ),
        ))
        blocks = (Paragraph(content=(
            Text(text="Exceedances on "), FindingRef(attrs=FindingAttrs(run_id=run_id, name="days")),
            Text(text=" numbered "), FindingRef(attrs=FindingAttrs(run_id=run_id, name="exceedances")),
            Text(text=" over "), FindingRef(attrs=FindingAttrs(run_id=run_id, name="area")), Text(text="."),
        )),)
        [paragraph] = (await self.view_of(*blocks))["sections"][0]["blocks"]
        sections, revisions = self.revision(*blocks)
        exported = all_texts(await render_docx(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader()))

        printed = "".join(part["text"] for part in paragraph["content"])
        self.assertEqual(printed, "Exceedances on June 3, 4, 20, 21 and 26, 2024 numbered 11 over 138,941 km².")
        self.assertIn(printed, exported)

    async def test_a_missing_table_or_chart_is_a_visible_problem(self):
        shown = await self.view_of(
            FigureRef(attrs=FigureAttrs(charts=("chart_gone",))), TableRef(attrs=TableAttrs(table="tbl_00000000000f")),
        )
        figure, table = shown["sections"][0]["blocks"]
        self.assertEqual(figure["panels"][0]["problem"], "Figure not available: chart_gone was not found.")
        self.assertEqual(table["problem"], "Table not available: table tbl_00000000000f was not found.")

    async def test_a_figure_is_drawn_at_screen_size_once_and_then_cached(self):
        drawn: list[dict[str, Any]] = []
        real = view.print_png

        async def counting(payload: Any, **kwargs: Any) -> bytes | None:
            drawn.append(kwargs)
            return await real(payload, **kwargs)

        block = FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",)))
        with mock.patch("tta_backend.documents.view.print_png", counting):
            first = await self.figure(block)
            again = await self.figure(block)

        assert first is not None
        [panel] = first["panels"]
        self.assertIsNone(panel["problem"])
        self.assertTrue(panel["image"].startswith("data:image/png;base64,"))
        with Image.open(io.BytesIO(base64.b64decode(panel["image"].split(",", 1)[1]))) as image:
            self.assertEqual(image.width, round(6.5 * view.VIEW_DPI))
        self.assertEqual(again, first)
        self.assertEqual(len(drawn), 1)
        self.assertEqual(drawn[0]["dpi"], view.VIEW_DPI)

    async def test_panels_of_a_figure_come_together_with_their_labels(self):
        with mock.patch("tta_backend.documents.view.print_png", self._png):
            found = await self.figure(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000004", "tbl_000000000005", "chart_gone"))))
        assert found is not None
        self.assertEqual([p["label"] for p in found["panels"]], ["(a)", "(b)", "(c)"])
        self.assertEqual([p["image"] is not None for p in found["panels"]], [True, True, False])
        self.assertEqual(found["panels"][2]["problem"], "Figure not available: chart_gone was not found.")
        # The maps' shared key comes with them, as the Word file draws it below the panels.
        self.assertTrue(found["key"]["image"].startswith("data:image/png;base64,"))

    async def test_maps_are_framed_to_their_area_and_share_one_key(self):
        drawn: list[tuple[str | None, dict[str, Any]]] = []

        async def record(payload: Any, **kwargs: Any) -> bytes:
            drawn.append((payload.get("type"), kwargs))
            return small_png()

        with mock.patch("tta_backend.documents.view.print_png", record):
            single = await self.figure(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))))
            panels = await self.figure(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000004", "tbl_000000000005"))))
        assert single is not None and panels is not None
        self.assertIsNone(single["key"])
        (_, alone), (_, first), (_, second), (kind, key) = drawn
        # Every map covers New Jersey as its lineage records it; a lone map keeps its legend, panels leave theirs
        # to the key.
        for how in (alone, first, second):
            west, east, south, north = how["extent"]
            self.assertTrue(west < -75.6 and east > -73.9 and south < 38.9 and north > 41.4)
        self.assertEqual((alone["legend"], first["legend"], second["legend"]), (True, False, False))
        self.assertEqual((kind, key["dpi"]), ("map_key", view.VIEW_DPI))

    async def test_a_section_of_only_gaps_has_no_number_and_says_it_is_left_out_of_word(self):
        sec, later = section(), other_section()
        gaps = Revision(id="rev_" + "1" * 32, section_id=sec.id, version=1, base_version=0,
                        body=SectionBody(content=(GapNode(attrs=GapAttrs(missing="NO2", reason="No granules")),)),
                        state="committed", author_kind="writer", run_ids=(), user_id=USER, created_at=NOW)
        shown = await view.document_view(DOCUMENT, [sec, later], {sec.id: gaps}, user_id=USER, reader=self.reader())
        first, second = shown["sections"]
        self.assertEqual((first["number"], first["notice"]), (None, LEFT_OUT_NOTE))
        self.assertEqual(first["blocks"], [{"type": "gap", "missing": "NO2.", "reason": "No granules."}])
        self.assertEqual(second["number"], 1)

    async def test_a_section_of_only_headings_and_gaps_has_no_number_in_the_view_as_in_word(self):
        sections, revisions = self.revision(
            Heading(attrs=HeadingAttrs(level=2), content=(Text(text="Plumes"),)),
            GapNode(attrs=GapAttrs(missing="NO2", reason="No granules")),
        )
        shown = await view.document_view(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader())
        first, second = shown["sections"]
        self.assertEqual((first["number"], first["notice"], second["number"]), (None, LEFT_OUT_NOTE, 1))
        self.assertEqual([b["type"] for b in first["blocks"]], ["heading", "gap"])

    async def test_a_figure_that_failed_to_draw_says_so_and_is_tried_again_next_time(self):
        async def failing(payload: Any, **kwargs: Any) -> bytes | None:
            raise RuntimeError("no basemap")

        block = FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",)))
        with mock.patch("tta_backend.documents.view.print_png", failing):
            found = await self.figure(block)
        with mock.patch("tta_backend.documents.view.print_png", self._png):
            again = await self.figure(block)
        assert found is not None and again is not None
        self.assertEqual((found["panels"][0]["image"], found["panels"][0]["problem"]),
                         (None, "Figure not drawn: the monitor_map chart could not be drawn."))
        self.assertIsNotNone(again["panels"][0]["image"])

    async def test_a_figure_too_large_to_cache_is_still_shown(self):
        self.cache = view.FigureCache(max_bytes=1)
        with mock.patch("tta_backend.documents.view.print_png", self._png):
            found = await self.figure(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))))
        assert found is not None
        self.assertIsNotNone(found["panels"][0]["image"])

    async def test_a_figure_asked_for_from_an_older_version_of_its_section_is_stale(self):
        block = FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",)))
        with mock.patch("tta_backend.documents.view.print_png", self._png):
            self.assertIsNotNone(await self.figure(block, version=1))
            with self.assertRaises(view.StaleFigure):
                await self.figure(block, version=2)
            with self.assertRaises(view.StaleFigure):
                await self.figure(block, version=1, section_id=other_section().id)

    async def test_no_figure_past_the_sections_figures_or_in_an_unwritten_or_unknown_section(self):
        block = FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",)))
        self.assertIsNone(await self.figure(block, index=1))
        self.assertIsNone(await self.figure(block, index=-1))
        self.assertIsNone(await self.figure(block, section_id=other_section().id))
        self.assertIsNone(await self.figure(block, section_id="sec_" + "9" * 32))

    def suggestion(self, section_id: str, *blocks: Any, base_version: int = 0, state: str = "suggested") -> Revision:
        return Revision(id="rev_" + "5" * 32, section_id=section_id, version=None, base_version=base_version,
                        body=SectionBody(content=blocks), state=state, author_kind="writer",  # type: ignore[arg-type]
                        run_ids=(self.run_id,), user_id=USER, created_at=NOW, comment_id="cmt_" + "1" * 32)

    async def test_sections_carry_their_comments_and_suggestions_numbered_after_what_comes_before(self):
        sections, revisions = self.revision(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))))
        later = sections[1]
        comment = Comment(
            id="cmt_" + "1" * 32, section_id=later.id, revision_id=None, quote="the peak", author_kind="user",
            user_id=USER, category="wording", body="Say it plainly.", status="open", resolved_by_revision=None,
            created_at=NOW,
        )
        fresh = self.suggestion(
            later.id, Paragraph(content=(Text(text="Plainly."),)),
            FigureRef(attrs=FigureAttrs(charts=("tbl_000000000004",))), TableRef(attrs=TableAttrs(table="tbl_000000000003")),
        )
        stale = dataclasses.replace(fresh, id="rev_" + "6" * 32, base_version=3, comment_id=None)
        shown = await view.document_view(
            DOCUMENT, sections, revisions, user_id=USER, reader=self.reader(), comments=[comment],
            suggestions=[fresh, stale],
        )
        first, second = shown["sections"]
        self.assertEqual((first["comments"], first["suggestions"]), ([], []))
        self.assertEqual(second["comments"], [{
            "id": comment.id, "body": "Say it plainly.", "quote": "the peak", "category": "wording", "status": "open",
            "author_kind": "user", "resolved_by_revision": None, "created_at": NOW.isoformat(),
        }])
        made, old = second["suggestions"]
        self.assertEqual((made["id"], made["comment_id"], made["stale"], made["flagged"]), (fresh.id, comment.id, False, 0))
        self.assertTrue(old["stale"])
        paragraph, figure, table = made["blocks"]
        self.assertEqual(paragraph["content"][0]["text"], "Plainly.")
        # The first section has figure 1, so the suggestion's figure is 2; no table comes before it.
        self.assertEqual((figure["number"], figure["index"], table["number"]), (2, 0, 1))
        self.assertTrue(figure["caption"].startswith("Figure 2. "))

    async def test_the_document_carries_its_latest_review_or_none(self):
        sections, revisions = self.revision(Paragraph(content=(Text(text="Written."),)))
        none = await view.document_view(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader())
        self.assertIsNone(none["review"])
        conflict = ReviewConflict(
            section_id=sections[0].id, quote="June 7", other_section_id=sections[1].id, other_quote="June 6",
            reason="The dates differ.", fingerprint="f" * 64, comment_id="cmt_" + "1" * 32, note="Not sure.",
        )
        job = ReviewJob(
            id="rvw_" + "1" * 32, document_id=DOCUMENT.id, user_id=USER, status="done", run_id="run_x",
            versions={sections[0].id: 1}, conflicts=(conflict,), reason="1 disagreement was left out.",
            started_at=NOW, updated_at=NOW,
        )
        shown = await view.document_view(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader(), review=job)
        self.assertEqual(shown["review"], {
            "id": job.id, "status": "done", "active": False, "reason": "1 disagreement was left out.",
            "started_at": NOW.isoformat(), "updated_at": NOW.isoformat(),
            "conflicts": [{
                "section_id": sections[0].id, "other_section_id": sections[1].id, "quote": "June 7",
                "other_quote": "June 6", "reason": "The dates differ.", "comment_id": "cmt_" + "1" * 32,
                "rewrite_id": None, "note": "Not sure.",
            }],
        })
        self.assertTrue(view.review_view(dataclasses.replace(job, status="reviewing"))["active"])

    async def test_a_suggestions_figure_is_drawn_from_the_suggestion(self):
        sections, revisions = self.revision(Paragraph(content=(Text(text="No figure."),)))
        pending = self.suggestion(sections[0].id, FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))), base_version=1)
        with mock.patch("tta_backend.documents.view.print_png", self._png):
            found = await view.figure_view(
                sections, revisions, sections[0].id, 0, user_id=USER, reader=self.reader(), cache=self.cache,
                version=99, suggestion=pending,
            )
            assert found is not None
            self.assertIsNotNone(found["panels"][0]["image"])
            for other in (dataclasses.replace(pending, section_id=sections[1].id), dataclasses.replace(pending, state="rejected")):
                self.assertIsNone(await view.figure_view(
                    sections, revisions, sections[0].id, 0, user_id=USER, reader=self.reader(), cache=self.cache,
                    suggestion=other,
                ))

    def two_sections(self, first: Any, second: Any) -> tuple[list[Section], dict[str, Revision]]:
        sections, revisions = self.revision(first)
        later = sections[1]
        revisions[later.id] = Revision(
            id="rev_" + "2" * 32, section_id=later.id, version=1, base_version=0, body=SectionBody(content=(second,)),
            state="committed", author_kind="writer", run_ids=(self.run_id,), user_id=USER, created_at=NOW,
        )
        return sections, revisions

    async def test_a_wide_table_shows_its_summary_and_its_daily_values_in_the_appendix_as_word_prints_them(self):
        self.tables["tbl_00000000000a"] = await line_table(self.resolver, self.run_id, 12)
        blocks = (TableRef(attrs=TableAttrs(table="tbl_00000000000a")),)
        shown = await self.view_of(*blocks)
        sections, revisions = self.revision(*blocks)
        exported = captions(await render_docx(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader()))

        [summary] = shown["sections"][0]["blocks"]
        self.assertEqual(summary["headers"], [
            "Site ID", "Min (ppm)", "Mean (ppm)", "Max (ppm)", "Days with data", "Days above standard",
        ])
        self.assertEqual(len(summary["rows"]), 12)
        self.assertTrue(summary["caption"].endswith("Daily values are in Appendix A, Table A1."))
        appendix = shown["appendix"]
        self.assertEqual(appendix["title"], "Appendix A. Daily values")
        first, second = appendix["tables"]
        self.assertEqual([summary["caption"], first["caption"], second["caption"]], exported)
        self.assertEqual((first["label"], second["label"], first["number"]), ("Table A1", "Table A1", None))
        self.assertEqual(first["headers"], ["Date", *(f"34-021-{i:04d}" for i in range(6))])
        self.assertEqual(len(first["rows"]), 30)
        self.assertEqual(first["rows"][0][1], {"text": "0.080", "emphasis": True, "numeric": True})

    async def test_figures_and_tables_carry_their_lines_in_the_word_files_lists(self):
        self.tables["tbl_00000000000a"] = await line_table(self.resolver, self.run_id, 12)
        blocks = (
            FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",), caption="Colours are AQI categories.")),
            TableRef(attrs=TableAttrs(table="tbl_00000000000a")),
            TableRef(attrs=TableAttrs(table="tbl_000000000003")),
        )
        shown = await self.view_of(*blocks)
        sections, revisions = self.revision(*blocks)
        with mock.patch("tta_backend.documents.render_docx.print_png", self._png):
            data = await render_docx(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader())
        listed = [p.text for p in open_docx(io.BytesIO(data)).paragraphs if p.style and p.style.name == "Table of Figures"]

        entries = [b["entry"] for b in (*shown["sections"][0]["blocks"], *shown["appendix"]["tables"])]
        self.assertEqual([e for e in entries if e], listed)
        self.assertEqual(len(listed), 4)

    async def test_a_document_without_wide_tables_has_no_appendix(self):
        shown = await self.view_of(TableRef(attrs=TableAttrs(table="tbl_000000000003")))
        self.assertIsNone(shown["appendix"])

    async def test_an_empty_table_is_a_muted_note_and_takes_no_number(self):
        self.tables["tbl_00000000000e"] = await empty_table(self.resolver, self.run_id)
        blocks = (TableRef(attrs=TableAttrs(table="tbl_00000000000e")), TableRef(attrs=TableAttrs(table="tbl_000000000003")))
        note, table = (await self.view_of(*blocks))["sections"][0]["blocks"]
        self.assertEqual(note, {
            "type": "note",
            "text": "Table left out of the Word file: it has no rows. Ozone concentration, New Jersey, July 15–17, 2026.",
        })
        self.assertEqual(table["number"], 1)
        self.assertTrue(table["caption"].startswith("Table 1. "))

    async def test_tables_after_an_empty_one_are_numbered_alike_in_the_editor_and_suggestions(self):
        self.tables["tbl_00000000000e"] = await empty_table(self.resolver, self.run_id)
        self.tables["tbl_00000000000a"] = await line_table(self.resolver, self.run_id, 12)
        self.tables["tbl_00000000000b"] = await line_table(self.resolver, self.run_id, 3)
        sections, revisions = self.two_sections(
            TableRef(attrs=TableAttrs(table="tbl_00000000000a")), TableRef(attrs=TableAttrs(table="tbl_00000000000e")),
        )
        later = sections[1]
        edited = await view.edit_view(sections, revisions, later, user_id=USER, reader=self.reader())
        self.assertEqual(edited["blocks"], [
            "Table left out of the Word file: it has no rows. Ozone concentration, New Jersey, July 15–17, 2026.",
        ])

        pending = self.suggestion(
            later.id, TableRef(attrs=TableAttrs(table="tbl_00000000000e")), TableRef(attrs=TableAttrs(table="tbl_00000000000b")),
            base_version=1,
        )
        shown = await view.document_view(
            DOCUMENT, sections, revisions, user_id=USER, reader=self.reader(), suggestions=[pending],
        )
        note, table, daily = shown["sections"][1]["suggestions"][0]["blocks"]
        self.assertEqual(note["type"], "note")
        # The first section's table is Table 1 with daily values A1, so the suggestion's are Table 2 and A2,
        # its daily values right after it.
        self.assertEqual(table["number"], 2)
        self.assertTrue(table["caption"].endswith("Daily values are in Appendix A, Table A2."))
        self.assertTrue(daily["caption"].startswith("Table A2. Daily values for Table 2, in ppm."))
        self.assertEqual([t["label"] for t in shown["appendix"]["tables"]], ["Table A1", "Table A1"])

        edited = await view.edit_view(
            sections, {**revisions, later.id: dataclasses.replace(pending, version=2, state="committed")}, later,
            user_id=USER, reader=self.reader(),
        )
        self.assertEqual(edited["blocks"][0].split(".")[0], "Table left out of the Word file: it has no rows")
        self.assertTrue(edited["blocks"][1].startswith("Table 2. "))
        self.assertTrue(edited["blocks"][1].endswith("Daily values are in Appendix A, Table A2."))

    def proposed(self) -> tuple[list[Section], dict[str, Revision], Section]:
        """The first section with a figure, then a hidden proposed section with a finding and a figure, then a
        shown one."""
        sections, revisions = self.revision(FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",))))
        hidden = Section(
            id="sec_" + "3" * 32, document_id=DOCUMENT.id, key="s3", position=1, title="Wind", status="excluded",
            guidance="Where the smoke went.", version=1,
        )
        revisions[hidden.id] = Revision(
            id="rev_" + "3" * 32, section_id=hidden.id, version=1, base_version=0, state="committed",
            body=SectionBody(content=(
                Paragraph(content=(
                    Text(text="We found "), FindingRef(attrs=FindingAttrs(run_id=self.run_id, name="monitors_found")),
                    Text(text="."),
                )),
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000004",))),
            )),
            author_kind="writer", run_ids=(self.run_id,), user_id=USER, created_at=NOW,
        )
        later = dataclasses.replace(sections[1], position=2)
        return [sections[0], hidden, later], revisions, hidden

    def change(self, kind: str, section_id: str, **kwargs: Any) -> DocumentChange:
        return DocumentChange(
            id=f"chg_{len(kwargs)}{kind[0]}" + "0" * 30, document_id=DOCUMENT.id, user_id=USER, kind=kind,  # type: ignore[arg-type]
            section_id=section_id, state="pending", created_at=NOW, request=f"Please {kind}.", **kwargs,
        )

    async def test_pending_changes_name_their_sections_and_an_add_previews_its_hidden_section(self):
        sections, revisions, hidden = self.proposed()
        first, _, later = sections
        add = self.change("add", hidden.id, after_section_id=first.id, run_id="run_r")
        remove = self.change("remove", first.id)
        move = self.change("move", later.id, after_section_id=None)
        rename = self.change("rename", later.id, title="After")
        shown = await view.document_view(
            DOCUMENT, sections, revisions, user_id=USER, reader=self.reader(), changes=[add, remove, move, rename],
        )
        self.assertEqual([s["key"] for s in shown["sections"]], ["evidence", "later"])
        self.assertEqual([s["number"] for s in shown["sections"]], [1, 2])
        added, removed, moved, renamed = shown["changes"]
        self.assertEqual({k: v for k, v in added.items() if k != "section"}, {
            "id": add.id, "kind": "add", "section_key": "s3", "section_title": "Wind", "after_key": "evidence",
            "after_title": "Evidence", "title": None, "request": "Please add.", "created_at": NOW.isoformat(),
        })
        self.assertNotIn("section", removed)
        self.assertEqual((removed["section_key"], removed["after_key"], removed["after_title"]), ("evidence", None, None))
        self.assertEqual((moved["kind"], moved["section_key"], moved["after_key"]), ("move", "later", None))
        self.assertEqual((renamed["title"], renamed["section_title"]), ("After", "Later"))

        preview = added["section"]
        self.assertEqual(set(preview), set(shown["sections"][0]))
        self.assertEqual(
            (preview["id"], preview["key"], preview["version"], preview["number"], preview["title"],
             preview["guidance"], preview["written"], preview["notice"]),
            (hidden.id, "s3", 1, None, "Wind", "Where the smoke went.", True, None),
        )
        paragraph, figure = preview["blocks"]
        self.assertEqual(paragraph["content"][1]["text"], "12 monitors")
        # The shown section before it has figure 1, so its figure is numbered 2, first in the section.
        self.assertEqual((figure["number"], figure["index"]), (2, 0))
        self.assertEqual(figure["panels"][0]["artifact_id"], "tbl_000000000004")

    async def test_a_proposed_section_numbers_its_tables_as_the_export_would(self):
        self.tables["tbl_00000000000e"] = await empty_table(self.resolver, self.run_id)
        self.tables["tbl_00000000000a"] = await line_table(self.resolver, self.run_id, 12)
        sections, revisions, hidden = self.proposed()
        first = sections[0]
        wide = TableRef(attrs=TableAttrs(table="tbl_00000000000a"))
        revisions[first.id] = dataclasses.replace(revisions[first.id], body=SectionBody(content=(
            TableRef(attrs=TableAttrs(table="tbl_00000000000e")), wide,
        )))
        revisions[hidden.id] = dataclasses.replace(revisions[hidden.id], body=SectionBody(content=(wide,)))
        shown = await view.document_view(
            DOCUMENT, sections, revisions, user_id=USER, reader=self.reader(),
            changes=[self.change("add", hidden.id, after_section_id=first.id)],
        )
        table, *daily = shown["changes"][0]["section"]["blocks"]
        self.assertEqual(table["number"], 2)
        self.assertTrue(table["caption"].endswith("Daily values are in Appendix A, Table A2."))
        self.assertEqual([d["label"] for d in daily], ["Table A2", "Table A2"])
        self.assertEqual([t["label"] for t in shown["appendix"]["tables"]], ["Table A1", "Table A1"])

    async def test_a_document_with_no_pending_changes_lists_none(self):
        shown = await self.view_of(Paragraph(content=(Text(text="Written."),)))
        self.assertEqual(shown["changes"], [])

    async def test_a_hidden_sections_figure_is_drawn_only_while_its_add_is_pending(self):
        sections, revisions, hidden = self.proposed()
        with mock.patch("tta_backend.documents.view.print_png", self._png):
            self.assertIsNone(await view.figure_view(
                sections, revisions, hidden.id, 0, user_id=USER, reader=self.reader(), cache=self.cache,
            ))
            found = await view.figure_view(
                sections, revisions, hidden.id, 0, user_id=USER, reader=self.reader(), cache=self.cache, version=1,
                proposed={hidden.id},
            )
            assert found is not None
            self.assertIsNotNone(found["panels"][0]["image"])
            with self.assertRaises(view.StaleFigure):
                await view.figure_view(
                    sections, revisions, hidden.id, 0, user_id=USER, reader=self.reader(), cache=self.cache, version=2,
                    proposed={hidden.id},
                )

    async def test_a_hidden_section_stays_out_of_the_word_export_and_the_review_text(self):
        sections, revisions, hidden = self.proposed()
        with mock.patch("tta_backend.documents.render_docx.print_png", self._png):
            data = await render_docx(DOCUMENT, sections, revisions, user_id=USER, reader=self.reader())
        words = "\n".join(all_texts(data))
        self.assertNotIn("Wind", words)
        self.assertNotIn("We found", words)
        self.assertEqual(len(captions(data)), 1)
        printed = await printed_sections(sections, revisions, user_id=USER, reader=self.reader())
        self.assertEqual([p.key for p in printed], ["evidence"])

    @staticmethod
    async def _png(payload: Any, **kwargs: Any) -> bytes:
        return small_png()


class FigureCacheTests(unittest.TestCase):
    def test_the_least_recently_used_figures_go_first_past_the_budget(self):
        cache = view.FigureCache(max_bytes=10)
        cache.put(("a",), b"12345")
        cache.put(("b",), b"12345")
        cache.get(("a",))
        cache.put(("c",), b"12345")
        self.assertEqual([cache.get((k,))[0] for k in "abc"], [True, False, True])

    def test_a_figure_larger_than_the_budget_is_not_kept_and_none_is_remembered(self):
        cache = view.FigureCache(max_bytes=4)
        cache.put(("big",), b"12345")
        cache.put(("failed",), None)
        self.assertEqual(cache.get(("big",)), (False, None))
        self.assertEqual(cache.get(("failed",)), (True, None))

    def test_users_figures_are_kept_apart(self):
        cache = view.FigureCache()
        cache.for_user("user-a")[("tbl_1", 6.5, None)] = b"png"
        self.assertIn(("tbl_1", 6.5, None), cache.for_user("user-a"))
        self.assertNotIn(("tbl_1", 6.5, None), cache.for_user("user-b"))


if __name__ == "__main__":
    unittest.main()
