"""Each section's text for a reviewer: blocks as plain strings, as the page prints them, each saying if a person wrote it."""
from __future__ import annotations

import dataclasses
import unittest
from typing import Any

from tests import test_documents_view as view_tests
from tests.test_documents_render_print import NOW, USER, section
from tta_backend.documents import view
from tta_backend.documents.model import Revision, Section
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
    OrderedList,
    Paragraph,
    ParagraphAttrs,
    SectionAttrs,
    SectionBody,
    SectionRef,
    TableAttrs,
    TableRef,
    Text,
)
from tta_backend.documents.review_text import PrintedBlock, printed_sections


def para(*nodes: Any, edited: bool = False) -> Paragraph:
    return Paragraph(attrs=ParagraphAttrs(edited=edited), content=nodes)


class ReviewTextTests(unittest.IsolatedAsyncioTestCase):
    # The document view's tests' results, tables and reader, without collecting their tests again here.
    asyncSetUp = view_tests.ViewTests.asyncSetUp
    table_handle = view_tests.ViewTests.table_handle
    _no_retrieval = view_tests.ViewTests._no_retrieval
    reader = view_tests.ViewTests.reader

    def written(self, sec: Section, *blocks: Any, version: int = 1) -> Revision:
        return Revision(id="rev_" + sec.id[4:], section_id=sec.id, version=version, base_version=version - 1,
                        body=SectionBody(content=blocks), state="committed", author_kind="writer",
                        run_ids=(self.run_id,), user_id=USER, created_at=NOW)

    def sections(self) -> list[Section]:
        first = dataclasses.replace(section(), version=3)
        unwritten = view_tests.other_section()
        dropped = Section(id="sec_" + "3" * 32, document_id=first.document_id, key="dropped", position=2,
                          title="Dropped", status="excluded")
        last = Section(id="sec_" + "4" * 32, document_id=first.document_id, key="last", position=3,
                       title="Last", status="draft", version=1)
        return [first, unwritten, dropped, last]

    async def test_blocks_read_as_the_page_prints_them(self):
        first, unwritten, dropped, last = self.sections()
        revisions = {
            first.id: self.written(first,
                Heading(attrs=HeadingAttrs(level=2), content=(Text(text="Monitors"),)),
                para(
                    Text(text="We found "), FindingRef(attrs=FindingAttrs(run_id=self.run_id, name="monitors_found")),
                    Text(text=", see "), SectionRef(attrs=SectionAttrs(key="later")), Text(text=" and "),
                    SectionRef(attrs=SectionAttrs(key="last")), Text(text="."),
                ),
                FigureRef(attrs=FigureAttrs(charts=("tbl_000000000001",), caption="Colours are AQI categories.")),
                ExternalFigure(attrs=ExternalFigureAttrs(asset="photo.png", source="State agency")),
                TableRef(attrs=TableAttrs(table="tbl_000000000003")),
                GapNode(attrs=GapAttrs(missing="Satellite NO2", reason="No granules covered the area")),
                version=3,
            ),
            dropped.id: self.written(dropped, para(Text(text="Not in the document."))),
            last.id: self.written(last, FigureRef(attrs=FigureAttrs(charts=("tbl_000000000004",)))),
        }
        sections = [first, unwritten, dropped, last]
        printed = await printed_sections(sections, revisions, user_id=USER, reader=self.reader())
        page = await view.document_view(view_tests.DOCUMENT, sections, revisions, user_id=USER, reader=self.reader())
        shown_first, _, shown_last = page["sections"]

        # Unwritten and excluded sections are left out; the uploaded figure's notice too.
        self.assertEqual([(p.key, p.title, p.section_id, p.version) for p in printed], [
            ("evidence", "Evidence", first.id, 3), ("last", "Last", last.id, 1),
        ])
        heading, paragraph, figure, table, gap = printed[0].blocks
        self.assertEqual(heading, PrintedBlock(text="Monitors"))
        self.assertEqual(paragraph.text, "We found 12 monitors, see Section 2 and Section 3.")
        self.assertEqual(figure.text, shown_first["blocks"][2]["caption"])
        self.assertEqual(figure.text, (
            "Figure 1. Ozone MDA8 at 3 monitors, New Jersey, July 15–17, 2026. Colours are AQI categories. "
            "Source: EPA AQS (preliminary)."
        ))
        self.assertEqual(table.text, shown_first["blocks"][4]["caption"])
        self.assertTrue(table.text.startswith("Table 1. "))
        self.assertEqual(gap.text, "Missing: Satellite NO2. No granules covered the area.")
        # Figures are counted through the document.
        [later_figure] = printed[1].blocks
        self.assertEqual(later_figure.text, shown_last["blocks"][0]["caption"])
        self.assertTrue(later_figure.text.startswith("Figure 2. "))
        self.assertFalse(any(b.persons for p in printed for b in p.blocks))

    async def test_a_missing_finding_or_section_reads_as_the_page_shows_it(self):
        first = section()
        revisions = {first.id: self.written(first, para(
            FindingRef(attrs=FindingAttrs(run_id=self.run_id, name="no_such_finding")), Text(text=" in "),
            SectionRef(attrs=SectionAttrs(key="gone")),
        ))}
        [printed] = await printed_sections([first], revisions, user_id=USER, reader=self.reader())
        self.assertEqual(printed.blocks[0].text, "[missing finding: no_such_finding] in [missing section: gone]")

    async def test_a_list_is_one_block_an_item_to_a_line(self):
        first = section()
        revisions = {first.id: self.written(first,
            BulletList(content=(
                ListItem(content=(para(Text(text="Camden")), para(Text(text="and Trenton")))),
                ListItem(content=(para(Text(text="Newark has "), FindingRef(
                    attrs=FindingAttrs(run_id=self.run_id, name="monitors_found"))),)),
            )),
            OrderedList(content=(ListItem(content=(para(Text(text="First")),)),)),
        )}
        [printed] = await printed_sections([first], revisions, user_id=USER, reader=self.reader())
        self.assertEqual([b.text for b in printed.blocks], ["Camden and Trenton\nNewark has 12 monitors", "First"])

    async def test_paragraphs_and_lists_a_person_wrote_are_marked(self):
        first = section()
        revisions = {first.id: self.written(first,
            para(Text(text="Mine."), edited=True),
            para(Text(text="The writer's.")),
            BulletList(content=(
                ListItem(content=(para(Text(text="writer")),)), ListItem(content=(para(Text(text="mine"), edited=True),)),
            )),
            BulletList(content=(ListItem(content=(para(Text(text="writer")),)),)),
            GapNode(attrs=GapAttrs(missing="NO2", reason="None")),
        )}
        [printed] = await printed_sections([first], revisions, user_id=USER, reader=self.reader())
        self.assertEqual([b.persons for b in printed.blocks], [True, False, True, False, False])


if __name__ == "__main__":
    unittest.main()
