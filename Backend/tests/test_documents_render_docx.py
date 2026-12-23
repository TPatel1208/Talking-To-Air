"""A document rendered to Word: numbering, findings at the standards' precision, figures and notices.

Bodies are built by hand; results and handles live in the in-memory harness
stores, and charts in a dict standing in for the chart service. The bytes
are opened again with python-docx and read back.
"""
from __future__ import annotations

import datetime
import io

import os
import tempfile
import unittest
from typing import Any
from unittest import mock

from docx import Document as open_docx
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image

from tta_backend.documents.model import Document, Revision, Section
from tta_backend.documents.nodes import (
    BulletList,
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
    ListItem,
    MarkNode,
    OrderedList,
    Paragraph,
    SectionAttrs,
    SectionBody,
    SectionRef,
    TableAttrs,
    TableRef,
    Text,
)
from tta_backend.documents.render_docx import (
    EXTERNAL_FIGURE_PLACEHOLDER,
    NOT_WRITTEN,
    StoresReader,
    clean_text,
    format_value,
    render_docx,
)
from tta_backend.documents.resolve import UNVERIFIED_NOTE
from tta_backend.harness.handles.model import Descriptor, HandleRecord, InlineScalar, StoredPayload, new_handle_id
from tta_backend.harness.results import Finding, Mode, Result
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.trace import new_run_id

USER = "user-a"
NOW = datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC)

TIMESERIES = {
    "type": "timeseries",
    "title": "Hourly ozone at Newark",
    "variable": "ozone",
    "units": "ppm",
    "times": ["2026-05-01T00:00:00Z", "2026-05-01T01:00:00Z", "2026-05-01T02:00:00Z"],
    "values": [0.041, 0.055, 0.0705],
}
PM_SERIES = {
    **TIMESERIES, "title": "Daily PM2.5 at Camden", "units": "ug/m3", "values": [12.1, 35.46, 20.0],
}
# A chart type figure_png does not draw.
MONITOR_MAP = {"type": "monitor_map", "title": "Monitors near Newark"}


class FakeCharts:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows

    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict[str, Any]]:
        return {i: {**self.rows[i], "chart_id": i, "user_id": user_id} for i in chart_ids if i in self.rows}


def text(value: str, *marks: str) -> Text:
    return Text(text=value, marks=tuple(MarkNode(type=m) for m in marks))  # type: ignore[arg-type]


def finding(run_id: str, name: str) -> FindingRef:
    return FindingRef(attrs=FindingAttrs(run_id=run_id, name=name))


def para(*content: Any) -> Paragraph:
    return Paragraph(content=content)


def section(key: str, title: str, position: int, *, status: str = "draft") -> Section:
    return Section(
        id=f"sec_{position:032x}", document_id="doc_" + "0" * 32, key=key, position=position,
        title=title, status=status,  # type: ignore[arg-type]
    )


def revision(sec: Section, body: SectionBody, run_ids: tuple[str, ...] = ()) -> Revision:
    return Revision(
        id=f"rev_{sec.position:032x}", section_id=sec.id, version=1, base_version=0, body=body,
        state="committed", author_kind="writer", run_ids=run_ids, user_id=USER, created_at=NOW,
    )


def source_series(pollutant: str, quantity: str, unit: str) -> HandleRecord:
    return HandleRecord(
        id=new_handle_id("series"), kind="series", origin="derived", user_id=USER, conversation_id="conv-1",
        descriptor=Descriptor(summary=f"EPA AQS hourly {quantity}", quantity=quantity, unit=unit, product="EPA AQS"),
        operation="sources.monitors.readings", parameters={"pollutant": pollutant, "frequency": "hourly"},
        created_at=NOW, payload=StoredPayload(format="parquet", path="series.parquet"),
    )


def reduced(parent: HandleRecord, value: float) -> HandleRecord:
    # No quantity of its own, so the pollutant is found on its parent.
    d = parent.descriptor
    return HandleRecord(
        id=new_handle_id("scalar"), kind="scalar", origin="derived", user_id=USER, conversation_id="conv-1",
        descriptor=Descriptor(summary="Maximum", unit=d.unit, product=d.product),
        parents=(parent.id,), operation="operations.reduce", parameters={"statistic": "max"},
        created_at=NOW, payload=InlineScalar(value=value),
    )


def paragraph_texts(data: bytes) -> list[str]:
    return [p.text for p in open_docx(io.BytesIO(data)).paragraphs]


def all_texts(data: bytes) -> list[str]:
    """Every paragraph's text, table cells' included."""
    body = open_docx(io.BytesIO(data)).element.body
    return ["".join(t.text or "" for t in p.iter(qn("w:t"))) for p in body.iter(qn("w:p"))]


class RenderDocxTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.stores = memory_stores()
        ozone_series = source_series("o3", "Ozone concentration", "ppm")
        ozone_max = reduced(ozone_series, 0.0705)
        pm_series = source_series("pm25", "PM2.5 concentration", "ug/m3")
        for record in (ozone_series, ozone_max, pm_series):
            await self.stores.handles.mint(record)
        self.run_id = new_run_id()
        await self.stores.results.put(USER, Result(
            status="done", mode=Mode.exploratory(), trace_id=self.run_id,
            findings=(
                Finding(name="ozone_max", value=0.0705, unit="ppm", source_handle=ozone_max.id),
                Finding(name="pm25_mean", value=35.46, unit="ug/m3", source_handle=pm_series.id),
                Finding(name="days_counted", value=12.345, unit="days", source_handle=pm_series.id),
                Finding(name="monitors", value=7, source_handle=pm_series.id),
                Finding(name="worst_site", value="Camden Spruce St", source_handle=pm_series.id),
            ),
        ))
        self.reader = StoresReader(self.stores, FakeCharts({
            "chart-ozone": TIMESERIES, "chart-pm": PM_SERIES, "chart-map": MONITOR_MAP,
        }))
        self.document = Document(id="doc_" + "0" * 32, user_id=USER, title="Exceptional event demonstration",
                                 created_at=NOW, updated_at=NOW)

    def build(self) -> tuple[list[Section], dict[str, Revision]]:
        intro = section("intro", "Introduction", 0)
        skipped = section("tier/three", "Tier 3 analysis", 1, status="excluded")
        evidence = section("evidence", "Evidence", 2)
        empty = section("summary", "Summary", 3, status="empty")
        run = self.run_id
        intro_body = SectionBody(content=(
            para(text("Ozone reached "), finding(run, "ozone_max"), text(" and PM2.5 averaged "),
                 finding(run, "pm25_mean"), text("; see "), SectionRef(attrs=SectionAttrs(key="evidence")), text(".")),
            para(text("Counted ", "bold"), finding(run, "days_counted"), text(" at "), finding(run, "monitors"),
                 text(" monitors; worst at "), finding(run, "worst_site"), text(".", "italic")),
            para(text("Stale: "), finding(run, "gone"), text(" and "),
                 SectionRef(attrs=SectionAttrs(key="tier/three"))),
            BulletList(content=(ListItem(content=(para(text("first bullet")),)),)),
            OrderedList(content=(ListItem(content=(para(text("first step")),)),
                                 ListItem(content=(para(text("second step")),)))),
            para(text("Typed mean of "), text("49.8", "unverified"), text(" at Newark.")),
        ))
        evidence_body = SectionBody(content=(
            Heading(attrs=HeadingAttrs(level=2), content=(text("Monitor data"),)),
            FigureRef(attrs=FigureAttrs(charts=("chart-ozone",), caption="Values are hourly averages.")),
            FigureRef(attrs=FigureAttrs(charts=("chart-ozone", "chart-pm"))),
            FigureRef(attrs=FigureAttrs(charts=("chart-map", "chart-missing"))),
            TableRef(attrs=TableAttrs(table="table_1")),
            ExternalFigure(attrs=ExternalFigureAttrs(asset="asset_1", source="NOAA HMS")),
            GapNode(attrs=GapAttrs(missing="Satellite smoke imagery", reason="No HMS polygons for the period")),
        ))
        sections = [intro, skipped, evidence, empty]
        revisions = {
            intro.id: revision(intro, intro_body, (run,)),
            skipped.id: revision(skipped, SectionBody(content=(para(text("never shown")),))),
            evidence.id: revision(evidence, evidence_body),
        }
        return sections, revisions

    async def render(self) -> bytes:
        sections, revisions = self.build()
        return await render_docx(self.document, sections, revisions, user_id=USER, reader=self.reader)

    async def test_sections_are_numbered_among_those_rendered_and_excluded_ones_are_left_out(self):
        doc = open_docx(io.BytesIO(await self.render()))
        headings = [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Heading 1"]
        self.assertEqual(headings, ["1 Introduction", "2 Evidence", "3 Summary"])
        texts = [p.text for p in doc.paragraphs]
        self.assertEqual(texts[0], "Exceptional event demonstration")
        self.assertNotIn("never shown", "\n".join(texts))
        self.assertNotIn("Tier 3 analysis", "\n".join(texts))
        self.assertIn("Monitor data", [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Heading 2"])

    async def test_findings_print_at_the_pollutants_reporting_precision(self):
        texts = paragraph_texts(await self.render())
        # The pollutant's decimals hold, and its unit prints with a superscript.
        self.assertIn("Ozone reached 0.070 ppm and PM2.5 averaged 35.4 µg/m³; see Section 2.", texts)
        self.assertIn("Counted 12.35 days at 7 monitors; worst at Camden Spruce St.", texts)

    async def test_marks_become_bold_and_italic_runs(self):
        doc = open_docx(io.BytesIO(await self.render()))
        counted = next(p for p in doc.paragraphs if p.text.startswith("Counted"))
        self.assertTrue(counted.runs[0].bold)
        self.assertTrue(counted.runs[-1].italic)
        self.assertFalse(counted.runs[1].bold)

    async def test_typed_numbers_print_as_plain_text_with_no_note_for_reviewers(self):
        doc = open_docx(io.BytesIO(await self.render()))
        typed = next(p for p in doc.paragraphs if p.text.startswith("Typed mean"))
        self.assertEqual(typed.text, "Typed mean of 49.8 at Newark.")
        self.assertEqual([r.font.highlight_color for r in typed.runs], [None, None, None])
        self.assertNotIn(UNVERIFIED_NOTE, all_texts(await self.render()))

    async def test_stale_references_render_as_visible_notices(self):
        texts = all_texts(await self.render())
        self.assertIn("Stale: [missing finding: gone] and [missing section: tier/three]", texts)
        self.assertIn(NOT_WRITTEN, texts)
        self.assertIn("Table not available: table table_1 was not found.", texts)
        self.assertIn(EXTERNAL_FIGURE_PLACEHOLDER, texts)
        self.assertIn("Figure not drawn: a monitor_map chart cannot be drawn for export.", texts)
        self.assertIn("Figure not available: chart-missing was not found.", texts)

    async def test_a_gap_prints_nothing(self):
        texts = all_texts(await self.render())
        self.assertFalse([t for t in texts if "Missing" in t or "HMS polygons" in t], texts)
        # The external figure's notice before it still prints, and nothing follows it in the section.
        self.assertEqual(texts[texts.index(EXTERNAL_FIGURE_PLACEHOLDER) + 1], "3 Summary")

    async def test_a_section_of_only_gaps_is_left_out_and_the_rest_renumbered(self):
        intro = section("intro", "Introduction", 0)
        smoke = section("smoke", "Smoke", 1)
        empty = section("empty", "Nothing yet", 2)
        close = section("close", "Conclusion", 3)
        gap = GapNode(attrs=GapAttrs(missing="Smoke imagery", reason="None found"))
        revisions = {
            intro.id: revision(intro, SectionBody(content=(para(text("See "), SectionRef(attrs=SectionAttrs(key="close"))),))),
            smoke.id: revision(smoke, SectionBody(content=(gap, gap))),
            empty.id: revision(empty, SectionBody()),
            close.id: revision(close, SectionBody(content=(para(text("Done.")),))),
        }
        data = await render_docx(self.document, [intro, smoke, empty, close], revisions, user_id=USER, reader=self.reader)
        doc = open_docx(io.BytesIO(data))
        headings = [p.text for p in doc.paragraphs if p.style is not None and p.style.name == "Heading 1"]
        self.assertEqual(headings, ["1 Introduction", "2 Conclusion"])
        texts = all_texts(data)
        self.assertIn("See Section 2", texts)
        self.assertFalse([t for t in texts if "Smoke" in t or "Nothing yet" in t], texts)

    async def test_a_section_of_only_headings_and_gaps_is_left_out(self):
        smoke, close = section("smoke", "Smoke", 0), section("close", "Conclusion", 1)
        revisions = {
            smoke.id: revision(smoke, SectionBody(content=(
                Heading(attrs=HeadingAttrs(level=2), content=(text("Plumes"),)),
                GapNode(attrs=GapAttrs(missing="Smoke imagery", reason="None found")),
            ))),
            close.id: revision(close, SectionBody(content=(para(text("Done.")),))),
        }
        texts = all_texts(await render_docx(self.document, [smoke, close], revisions, user_id=USER, reader=self.reader))
        self.assertIn("1 Conclusion", texts)
        self.assertFalse([t for t in texts if "Smoke" in t or "Plumes" in t], texts)

    async def test_with_every_section_left_out_no_page_follows_the_title(self):
        smoke = section("smoke", "Smoke", 0)
        gaps = revision(smoke, SectionBody(content=(GapNode(attrs=GapAttrs(missing="Imagery", reason="None found")),)))
        doc = open_docx(io.BytesIO(
            await render_docx(self.document, [smoke], {smoke.id: gaps}, user_id=USER, reader=self.reader),
        ))
        self.assertEqual([p.text for p in doc.paragraphs], ["Exceptional event demonstration"])
        self.assertFalse(list(doc.element.body.iter(qn("w:br"))))

    async def test_lists_use_the_list_styles(self):
        doc = open_docx(io.BytesIO(await self.render()))
        styles = {p.text: p.style.name for p in doc.paragraphs if p.style is not None}
        self.assertEqual(styles["first bullet"], "List Bullet")
        self.assertEqual(styles["first step"], "List Number")
        self.assertEqual(styles["second step"], "List Number")

    async def test_each_chart_is_a_picture_and_each_figure_has_a_numbered_caption(self):
        data = await self.render()
        doc = open_docx(io.BytesIO(data))
        # One picture for the first figure, two for the panel, none for the undrawable and missing charts.
        self.assertEqual(len(doc.inline_shapes), 3)
        captions = [p for p in doc.paragraphs if p.style is not None and p.style.name == "Caption"]
        self.assertEqual([p.text for p in captions], [
            # A chart's own title is not printed; a panel figure keys its panels.
            "Figure 1. Values are hourly averages.",
            "Figure 2. (a) Hourly ozone at Newark; (b) Daily PM2.5 at Camden.",
            "Figure 3. (a) Monitors near Newark.",
            "Table 1.",
        ])
        codes = [c.text for c in captions[1]._p.iter(qn("w:instrText"))]
        self.assertEqual([c.strip() for c in codes], ["SEQ Figure \\* ARABIC"])

    async def test_contents_and_lists_are_toc_fields_filled_with_their_entries(self):
        data = await self.render()
        doc = open_docx(io.BytesIO(data))
        codes = [c.text.strip() for c in doc.element.body.iter(qn("w:instrText"))]
        self.assertIn('TOC \\o "1-3" \\h \\z \\u', codes)
        self.assertIn('TOC \\h \\z \\c "Figure"', codes)
        self.assertIn('TOC \\h \\z \\c "Table"', codes)
        self.assertEqual(sum(code.startswith("SEQ Figure") for code in codes), 3)
        texts = [p.text for p in doc.paragraphs]
        start = texts.index("Contents")
        self.assertEqual(texts[start:texts.index("1 Introduction", start + 2)], [
            "Contents", "1 Introduction", "2 Evidence", "Monitor data", "3 Summary",
            "List of figures",
            "Figure 1. Values are hourly averages.",
            "Figure 2. (a) Hourly ozone at Newark; (b) Daily PM2.5 at Camden.",
            "Figure 3. (a) Monitors near Newark.",
            "List of tables", "Table 1.",
            "",
        ])
        styles = {p.text: p.style.name for p in doc.paragraphs[start:start + 12] if p.style is not None}
        self.assertEqual((styles["1 Introduction"], styles["Monitor data"]), ("TOC 1", "TOC 2"))
        self.assertEqual(styles["Figure 1. Values are hourly averages."], "Table of Figures")
        # Each list is one field: begun in its first entry, ended in its last; Word is not asked to update on open.
        contents = doc.paragraphs[start + 1:start + 5]
        kinds = [[c.get(qn("w:fldCharType")) for c in p._p.iter(qn("w:fldChar"))] for p in contents]
        self.assertEqual(kinds, [["begin", "separate"], [], [], ["end"]])
        self.assertIsNone(doc.settings.element.find(qn("w:updateFields")))
        self.assertFalse([c for c in doc.element.body.iter(qn("w:fldChar")) if c.get(qn("w:dirty"))])
        self.assertFalse([t for t in all_texts(data) if "Update" in t])

    async def test_an_empty_list_is_left_out(self):
        intro = section("intro", "Introduction", 0)
        body = SectionBody(content=(para(text("Words only.")),))
        data = await render_docx(self.document, [intro], {intro.id: revision(intro, body)}, user_id=USER, reader=self.reader)
        texts = paragraph_texts(data)
        self.assertEqual(texts[:3], ["Exceptional event demonstration", "Contents", "1 Introduction"])
        self.assertNotIn("List of figures", texts)
        self.assertNotIn("List of tables", texts)

    async def test_margins_are_an_inch_so_the_text_is_six_and_a_half_inches_wide(self):
        doc = open_docx(io.BytesIO(await self.render()))
        for page in doc.sections:
            self.assertEqual(
                {page.left_margin, page.right_margin, page.top_margin, page.bottom_margin}, {Inches(1)},
            )
            self.assertEqual(page.page_width - page.left_margin - page.right_margin, Inches(6.5))

    async def test_the_file_opens_from_disk(self):
        data = await self.render()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "report.docx")
            with open(path, "wb") as handle:
                handle.write(data)
            reopened = open_docx(path)
        self.assertEqual(reopened.paragraphs[0].text, "Exceptional event demonstration")

    async def test_a_template_supplies_the_styles_and_its_body_is_replaced(self):
        template = open_docx()
        template.add_paragraph("Template boilerplate")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "agency.docx")
            template.save(path)
            sections, revisions = self.build()
            data = await render_docx(
                self.document, sections, revisions, user_id=USER, reader=self.reader, template_path=path,
            )
        texts = paragraph_texts(data)
        self.assertNotIn("Template boilerplate", texts)
        self.assertIn("1 Introduction", texts)

    async def test_another_users_results_and_charts_are_missing(self):
        sections, revisions = self.build()
        data = await render_docx(self.document, sections, revisions, user_id="user-b", reader=StoresReader(
            self.stores, FakeCharts({}),
        ))
        texts = paragraph_texts(data)
        self.assertIn("Ozone reached [missing finding: ozone_max] and PM2.5 averaged [missing finding: pm25_mean]; "
                      "see Section 2.", texts)
        self.assertEqual(len(open_docx(io.BytesIO(data)).inline_shapes), 0)

    async def test_characters_xml_cannot_hold_are_dropped_and_breaks_kept(self):
        intro = section("intro", "Intro\x1bduction", 0)
        body = SectionBody(content=(
            # Nodes refuse lone surrogates; a stored chart payload can still carry one.
            para(text("a\x0bb\x0cc\x01d\ufffeef\tg\r\nh")),
            # A panel figure keys its panels by their titles.
            FigureRef(attrs=FigureAttrs(charts=("chart-odd", "chart-plain"), caption="Hourly\x0b values\x02.")),
            GapNode(attrs=GapAttrs(missing="Smoke\x00 imagery", reason="None \uffff found")),
        ))
        reader = StoresReader(self.stores, FakeCharts({
            "chart-odd": {**TIMESERIES, "title": "Ozone\x1b at\ud800 Newark"},
            "chart-plain": {**TIMESERIES, "title": "Daily"},
        }))
        document = Document(id=self.document.id, user_id=USER, title="Report\x0b2026\x07",
                            created_at=NOW, updated_at=NOW)

        data = await render_docx(document, [intro], {intro.id: revision(intro, body)}, user_id=USER, reader=reader)

        texts = paragraph_texts(data)
        self.assertEqual(texts[0], "Report\n2026")
        self.assertIn("1 Introduction", texts)
        self.assertIn("a\nb\ncdef\tg\nh", texts)
        self.assertIn("Figure 1. (a) Ozone at Newark; (b) Daily. Hourly\n values.", texts)

    async def test_a_tall_picture_is_scaled_to_fit_the_page_keeping_its_shape(self):
        image = io.BytesIO()
        Image.new("RGB", (100, 2000), "white").save(image, format="PNG")

        async def tall(payload: dict[str, Any], **kwargs: Any) -> bytes:
            return image.getvalue()

        with mock.patch("tta_backend.documents.render_docx.print_png", tall):
            doc = open_docx(io.BytesIO(await self.render()))

        page = doc.sections[-1]
        usable = page.page_height - page.top_margin - page.bottom_margin
        for shape in doc.inline_shapes:
            self.assertLessEqual(shape.height, usable)
            self.assertAlmostEqual(shape.height / shape.width, 20, delta=0.1)

    async def test_a_template_without_a_numbering_part_keeps_the_plain_list_style(self):
        template = open_docx()
        numbering = next(r for r, rel in template.part.rels.items() if rel.reltype == RT.NUMBERING)
        del template.part.rels[numbering]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "agency.docx")
            template.save(path)
            sections, revisions = self.build()
            data = await render_docx(
                self.document, sections, revisions, user_id=USER, reader=self.reader, template_path=path,
            )
        doc = open_docx(io.BytesIO(data))
        styles = {p.text: p.style.name for p in doc.paragraphs if p.style is not None}
        self.assertEqual(styles["first step"], "List Number")


class FormatValueTests(unittest.TestCase):
    def test_a_pollutant_value_is_truncated_not_rounded(self):
        self.assertEqual(format_value(0.0709, "o3"), "0.070")
        self.assertEqual(format_value(35.49, "pm25"), "35.4")
        self.assertEqual(format_value(54, "no2"), "54")

    def test_a_tiny_negative_truncated_to_zero_prints_zero(self):
        self.assertEqual(format_value(-0.0004, "o3"), "0.000")
        self.assertEqual(format_value(-0.04, "pm25"), "0.0")
        self.assertEqual(format_value(-0.0, None), "0")

    def test_values_without_a_pollutant(self):
        self.assertEqual(format_value(7, None), "7")
        self.assertEqual(format_value(12.0, None), "12")
        self.assertEqual(format_value(12.345, None), "12.35")
        self.assertEqual(format_value(0.012345, None), "0.0123")
        self.assertEqual(format_value(0.0000123, None), "1.23e-05")
        self.assertEqual(format_value("high", None), "high")

    def test_large_floats_keep_every_integer_digit(self):
        self.assertEqual(format_value(1234567.0, None), "1,234,567")
        self.assertEqual(format_value(-25_000_000.4, None), "-25,000,000")
        self.assertEqual(format_value(3.2e15, None), "3,200,000,000,000,000")


class CleanTextTests(unittest.TestCase):
    def test_controls_noncharacters_and_lone_surrogates_are_dropped(self):
        self.assertEqual(clean_text("a\x00b\x1fc\ufffed\uffffe\udc00f"), "abcdef")

    def test_tabs_stay_and_other_breaks_become_newlines(self):
        self.assertEqual(clean_text("a\tb\r\nc\rd\x0be\x0cf"), "a\tb\nc\nd\ne\nf")

    def test_other_text_is_unchanged(self):
        self.assertEqual(clean_text("PM2.5 µg/m³ — 😀"), "PM2.5 µg/m³ — 😀")


if __name__ == "__main__":
    unittest.main()
