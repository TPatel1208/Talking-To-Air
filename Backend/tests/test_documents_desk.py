"""The service desk a document run is handed: draft conversion, refusals, leases and titles."""
import unittest

from tests.test_documents_checks import CHART, OTHER, TABLE, USER, FakeReader, result, run_id
from tta_backend.documents.desk import ServiceDesk, failure_text, to_body
from tta_backend.documents.checks import CheckFailure
from tta_backend.documents.model import DocumentNotFound, SectionNotFound
from tta_backend.documents.nodes import (
    BulletList,
    FigureRef,
    FindingRef,
    GapNode,
    Heading,
    Paragraph,
    TableRef,
    Text,
)
from tta_backend.documents.service import NO_LEASE, DocumentService
from tta_backend.documents.store import InMemoryDocumentStore
from tta_backend.harness.writing.draft import (
    BulletsBlock,
    Draft,
    FigureBlock,
    FindingPart,
    GapBlock,
    HeadingBlock,
    ParagraphBlock,
    TableBlock,
    TextPart,
)
from tta_backend.harness.writing.port import DeskArtifact, SectionBusy

WRITER = "run-writer"


def draft(*blocks) -> Draft:
    return Draft(blocks=blocks)


class DraftConversionTests(unittest.TestCase):
    def test_every_block_and_part_type_converts(self):
        run = run_id()
        body = to_body(draft(
            ParagraphBlock(parts=(TextPart(text="Ozone peaked at "), FindingPart(run_id=run, name="peak ozone"))),
            HeadingBlock(text="Detail"),
            BulletsBlock(items=((TextPart(text="First "), FindingPart(run_id=run, name="a")), (TextPart(text="Second"),))),
            FigureBlock(charts=(CHART, "chart-b"), caption="Hourly ozone"),
            TableBlock(table=TABLE),
            GapBlock(missing="Wind data", reason="No wind results were chosen."),
        ))
        paragraph, heading, bullets, figure, table, gap = body.content
        assert isinstance(paragraph, Paragraph) and isinstance(heading, Heading) and isinstance(bullets, BulletList)
        assert isinstance(figure, FigureRef) and isinstance(table, TableRef) and isinstance(gap, GapNode)
        first, second = paragraph.content
        assert isinstance(first, Text) and isinstance(second, FindingRef)
        self.assertEqual((first.text, second.attrs.run_id, second.attrs.name), ("Ozone peaked at ", run, "peak ozone"))
        self.assertEqual((heading.attrs.level, heading.content[0].text), (2, "Detail"))  # type: ignore[union-attr]
        self.assertEqual(len(bullets.content), 2)
        self.assertEqual([type(n) for n in bullets.content[0].content[0].content], [Text, FindingRef])
        self.assertEqual((figure.attrs.charts, figure.attrs.caption), ((CHART, "chart-b"), "Hourly ozone"))
        self.assertEqual((table.attrs.table, table.attrs.caption), (TABLE, None))
        self.assertEqual((gap.attrs.missing, gap.attrs.reason), ("Wind data", "No wind results were chosen."))

    def test_a_failure_reads_as_check_and_message_with_its_path(self):
        self.assertEqual(failure_text(CheckFailure("numbers", "typed 5")), "numbers: typed 5")
        self.assertEqual(failure_text(CheckFailure("references", "no chart", "/content/1")), "references: no chart (at /content/1)")


class DeskTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = InMemoryDocumentStore()
        self.reader = FakeReader()
        self.service = DocumentService(self.store, self.reader)
        self.desk = ServiceDesk(USER, self.service, self.store)
        self.run = self.reader.add(USER, result(run_id())).trace_id
        self.document_id = await self.desk.create("Wildfire ozone")
        self.section = await self.desk.add_section(
            self.document_id, key="s1", title="Hourly ozone", guidance="The highest hourly values.",
        )

    def paragraph(self, name: str = "peak ozone") -> Draft:
        return draft(ParagraphBlock(parts=(
            TextPart(text="Ozone peaked at "), FindingPart(run_id=self.run, name=name), TextPart(text=" on June 1, 2024."),
        )))

    async def claim(self, run: str = WRITER, seconds: float = 60):
        return await self.desk.claim(self.section.id, run_id=run, seconds=seconds)

    async def test_create_and_add_section_store_a_document_and_an_empty_section(self):
        self.assertEqual(await self.desk.title(self.document_id), "Wildfire ozone")
        self.assertEqual(self.section.version, 0)
        [stored] = await self.store.sections(USER, self.document_id)
        self.assertEqual((stored.id, stored.key, stored.title), (self.section.id, "s1", "Hourly ozone"))
        self.assertEqual(stored.guidance, "The highest hourly values.")
        brief = await self.desk.brief(self.section.id)
        assert brief is not None
        self.assertEqual(brief.guidance, "The highest hourly values.")

    async def test_a_draft_under_the_runs_lease_commits(self):
        claimed = await self.claim()
        self.assertEqual((claimed.id, claimed.version), (self.section.id, 0))
        proposed = await self.desk.propose(
            self.section.id, self.paragraph(), base_version=claimed.version, run_id=WRITER, run_ids=[self.run],
        )
        self.assertTrue(proposed.accepted, proposed.failures)
        self.assertEqual(proposed.failures, ())
        stored = await self.store.get_section(USER, self.section.id)
        self.assertEqual((stored.version, stored.status), (1, "draft"))
        [revision] = await self.store.revisions(USER, self.section.id)
        self.assertEqual((revision.author_kind, revision.run_ids), ("writer", (self.run,)))

    async def test_a_draft_without_the_runs_lease_is_refused_as_a_version_failure(self):
        proposed = await self.desk.propose(
            self.section.id, self.paragraph(), base_version=0, run_id=WRITER, run_ids=[self.run],
        )
        self.assertFalse(proposed.accepted)
        self.assertEqual(proposed.failures, (f"version: {NO_LEASE}",))
        await self.claim("run-other")
        other = await self.desk.propose(
            self.section.id, self.paragraph(), base_version=0, run_id=WRITER, run_ids=[self.run],
        )
        self.assertEqual(other.failures, (f"version: {NO_LEASE}",))
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_every_check_failure_comes_back_as_text(self):
        await self.claim()
        bad = draft(
            ParagraphBlock(parts=(FindingPart(run_id=self.run, name="absent"), TextPart(text=" reached 85 ppb."))),
            FigureBlock(charts=("chart-nowhere",)),
        )
        proposed = await self.desk.propose(
            self.section.id, bad, base_version=0, run_id=WRITER, run_ids=[self.run],
        )
        self.assertFalse(proposed.accepted)
        self.assertEqual(len(proposed.failures), 3)
        self.assertTrue(all(isinstance(f, str) for f in proposed.failures))
        self.assertTrue(any(f.startswith("references: ") and "absent" in f and "(at /content/0/content/0)" in f for f in proposed.failures))
        self.assertTrue(any(f.startswith("numbers: ") and "85" in f for f in proposed.failures))
        self.assertTrue(any("chart-nowhere" in f for f in proposed.failures))
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_draft_that_does_not_convert_is_refused_with_a_shape_failure(self):
        await self.claim()
        # A paragraph with no content passes the draft's own limits only by being built around them.
        broken = Draft.model_construct(blocks=(ParagraphBlock.model_construct(parts=(object(),)), HeadingBlock(text="x")))
        proposed = await self.desk.propose(
            self.section.id, broken, base_version=0, run_id=WRITER, run_ids=[self.run],
        )
        self.assertFalse(proposed.accepted)
        [failure] = proposed.failures
        self.assertTrue(failure.startswith("shape: "), failure)
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_text_the_store_cannot_hold_is_refused_not_raised(self):
        await self.claim()
        nul = draft(ParagraphBlock(parts=(TextPart(text="a\x00b"),)))
        proposed = await self.desk.propose(
            self.section.id, nul, base_version=0, run_id=WRITER, run_ids=[self.run],
        )
        self.assertEqual([f.split(":")[0] for f in proposed.failures], ["shape"])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_draft_too_large_for_a_body_is_refused_not_raised(self):
        await self.claim()
        huge = Draft.model_construct(blocks=tuple(
            ParagraphBlock.model_construct(parts=(TextPart.model_construct(type="text", text="x" * 2000),) * 60)
            for _ in range(40)
        ))
        proposed = await self.desk.propose(
            self.section.id, huge, base_version=0, run_id=WRITER, run_ids=[self.run],
        )
        self.assertEqual([f.split(":")[0] for f in proposed.failures], ["shape"])

    async def test_claim_and_release_pass_the_lease_through(self):
        await self.claim()
        stored = await self.store.get_section(USER, self.section.id)
        self.assertEqual(stored.lease_run_id, WRITER)
        with self.assertRaises(SectionBusy) as busy:
            await self.claim("run-other")
        self.assertEqual(busy.exception.section_id, self.section.id)
        await self.desk.release(self.section.id, run_id="run-other")
        self.assertEqual((await self.store.get_section(USER, self.section.id)).lease_run_id, WRITER)
        await self.desk.release(self.section.id, run_id=WRITER)
        self.assertIsNone((await self.store.get_section(USER, self.section.id)).lease_run_id)
        await self.claim("run-other")

    async def test_a_section_a_person_holds_is_busy(self):
        import dataclasses
        current = self.store._sections[self.section.id]
        self.store._sections[self.section.id] = dataclasses.replace(current, locked_by_user=USER)
        with self.assertRaises(SectionBusy):
            await self.claim()

    async def test_a_gap_is_stored_as_the_whole_section(self):
        proposed = await self.desk.gap(
            self.section.id, missing="Writer text", reason="The writer failed.", run_id=WRITER, run_ids=[self.run],
        )
        self.assertTrue(proposed.accepted)
        stored = await self.store.get_section(USER, self.section.id)
        self.assertEqual((stored.status, stored.version), ("gap", 1))
        [revision] = await self.store.revisions(USER, self.section.id)
        self.assertEqual((revision.author_kind, revision.run_ids), ("system", (self.run,)))

    async def test_describe_tells_figures_from_tables_and_leaves_out_unknown_ids(self):
        map_table, plain = "tbl_aaaaaaaaaaaa", "tbl_bbbbbbbbbbbb"
        self.reader.own_chart(CHART, USER)
        self.reader.own_table(map_table, USER, {"has_coordinates": True, "colouring": {"method": "aqi_category"}})
        self.reader.own_table(plain, USER, {})
        self.reader.own_table("tbl_cccccccccccc", OTHER)
        found = await self.desk.describe([CHART, map_table, plain, "tbl_cccccccccccc", "chart-unknown"])
        self.assertEqual(dict(found), {
            CHART: DeskArtifact(CHART, "figure", "timeseries", CHART),
            map_table: DeskArtifact(map_table, "figure", "monitor_map", map_table),
            plain: DeskArtifact(plain, "table", "table", plain),
        })

    async def test_titles_and_sections_belong_to_the_desks_user(self):
        other = ServiceDesk(OTHER, self.service, self.store)
        self.assertIsNone(await other.title(self.document_id))
        self.assertIsNone(await self.desk.title("doc_" + "0" * 32))
        with self.assertRaises(SectionNotFound):
            await other.claim(self.section.id, run_id=WRITER, seconds=60)
        with self.assertRaises(DocumentNotFound):
            await other.add_section(self.document_id, key="s2", title="Nope")
        self.assertEqual(len(await self.store.sections(USER, self.document_id)), 1)


if __name__ == "__main__":
    unittest.main()
