"""The desk as a chat revision uses it: the document outline, placed and hidden sections, keys and pending changes."""
import asyncio
import unittest

from tests.test_documents_checks import CHART, OTHER, USER, FakeReader, result, run_id
from tta_backend.documents.desk import EXCERPT_CHARS, ServiceDesk, excerpt, to_body
from tta_backend.documents.model import SectionNotFound
from tta_backend.documents.nodes import (
    Paragraph,
    SectionBody,
    SectionRef,
    SectionAttrs,
    Text,
)
from tta_backend.documents.service import DocumentService
from tta_backend.documents.store import InMemoryDocumentStore
from tta_backend.harness.writing.draft import (
    BulletsBlock,
    Draft,
    FigureBlock,
    FindingPart,
    GapBlock,
    HeadingBlock,
    ParagraphBlock,
    TextPart,
)

WRITER = "run-writer"


class ExcerptTests(unittest.TestCase):
    def test_each_block_reads_as_plain_text_a_line_each(self):
        body = to_body(Draft(blocks=(
            ParagraphBlock(parts=(TextPart(text="Ozone peaked at "), FindingPart(run_id=run_id(), name="peak ozone"))),
            HeadingBlock(text="Detail"),
            BulletsBlock(items=((TextPart(text="First"),), (TextPart(text="Second"),))),
            FigureBlock(charts=(CHART,), caption="Hourly ozone"),
            FigureBlock(charts=(CHART,)),
            GapBlock(missing="Wind data.", reason="None was chosen."),
        )))
        self.assertEqual(excerpt(body), "\n".join((
            "Ozone peaked at [peak ozone]", "Detail", "- First\n- Second", "[Figure: Hourly ozone]", "[Figure]",
            "Missing: Wind data. None was chosen.",
        )))

    def test_a_section_reference_reads_as_its_title(self):
        body = SectionBody(content=(Paragraph(content=(
            Text(text="See "), SectionRef(attrs=SectionAttrs(key="s2")), Text(text="."),
        )),))
        self.assertEqual(excerpt(body, {"s2": "Monitoring"}), 'See "Monitoring".')

    def test_a_long_text_is_cut_to_about_the_limit(self):
        body = SectionBody(content=tuple(Paragraph(content=(Text(text="word " * 100),)) for _ in range(3)))
        cut = excerpt(body)
        self.assertTrue(cut.endswith("…"))
        self.assertLessEqual(len(cut), EXCERPT_CHARS + 1)


class RevisionDeskTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = InMemoryDocumentStore()
        self.reader = FakeReader()
        self.service = DocumentService(self.store, self.reader)
        self.desk = ServiceDesk(USER, self.service, self.store)
        self.evidence_run = self.reader.add(USER, result(run_id())).trace_id
        self.document_id = await self.desk.create("Wildfire ozone")
        self.first = await self.desk.add_section(self.document_id, key="s1", title="Overview", guidance="The gist.")
        self.second = await self.desk.add_section(self.document_id, key="s2", title="Monitoring")

    async def keys(self) -> list[str]:
        return [s.key for s in await self.store.sections(USER, self.document_id)]

    async def write(self, section_id: str, text: str) -> None:
        await self.desk.claim(section_id, run_id=WRITER, seconds=60)
        section = await self.store.get_section(USER, section_id)
        proposed = await self.desk.propose(
            section_id, Draft(blocks=(ParagraphBlock(parts=(
                TextPart(text=text), FindingPart(run_id=self.evidence_run, name="peak ozone"), TextPart(text="."),
            )),)),
            base_version=section.version, run_id=WRITER, run_ids=[self.evidence_run],
        )
        assert proposed.accepted, proposed.failures
        await self.desk.release(section_id, run_id=WRITER)

    async def test_a_section_goes_at_the_end_first_or_right_after_another(self):
        await self.desk.add_section(self.document_id, key="s3", title="End")
        await self.desk.add_section(self.document_id, key="s4", title="Top", after="")
        await self.desk.add_section(self.document_id, key="s5", title="Middle", after=self.first.id)
        self.assertEqual(await self.keys(), ["s4", "s1", "s5", "s2", "s3"])
        with self.assertRaises(SectionNotFound):
            await self.desk.add_section(self.document_id, key="s6", title="Nowhere", after="sec_" + "0" * 32)

    async def test_a_hidden_section_is_excluded_at_its_place(self):
        hidden = await self.desk.add_section(self.document_id, key="s3", title="New", after=self.first.id, hidden=True)
        stored = await self.store.get_section(USER, hidden.id)
        self.assertEqual((stored.status, stored.position), ("excluded", 1))

    async def test_the_next_key_counts_hidden_sections_and_keys_already_handed_out(self):
        await self.desk.add_section(self.document_id, key="intro", title="Intro")
        await self.desk.add_section(self.document_id, key="s7", title="Hidden", hidden=True)
        self.assertEqual(await self.desk.next_key(self.document_id), "s8")
        both = await asyncio.gather(self.desk.next_key(self.document_id), self.desk.next_key(self.document_id))
        self.assertEqual(sorted(both), ["s10", "s9"])
        fresh = ServiceDesk(USER, self.service, self.store)
        self.assertEqual(await fresh.next_key(self.document_id), "s8")

    async def test_the_document_lists_shown_sections_in_order_with_their_text_and_runs(self):
        await self.write(self.second.id, "Ozone peaked at ")
        await self.desk.add_section(self.document_id, key="s3", title="Hidden", hidden=True)
        document = await self.desk.document(self.document_id)
        assert document is not None
        self.assertEqual((document.id, document.title), (self.document_id, "Wildfire ozone"))
        overview, monitoring = document.sections
        self.assertEqual(
            (overview.id, overview.key, overview.title, overview.guidance, overview.run_ids, overview.excerpt,
             overview.status),
            (self.first.id, "s1", "Overview", "The gist.", (), "", "empty"),
        )
        self.assertEqual((monitoring.key, monitoring.run_ids, monitoring.status), ("s2", (self.evidence_run,), "draft"))
        self.assertEqual(monitoring.excerpt, "Ozone peaked at [peak ozone].")

    async def test_the_document_names_new_sections_still_waiting_for_a_person(self):
        waiting = await self.desk.add_section(self.document_id, key="s3", title="Methods", hidden=True)
        await self.desk.add_section(self.document_id, key="s4", title="Left behind", hidden=True)
        await self.desk.propose_change(
            self.document_id, kind="add", section_id=waiting.id, run_id="run-revise", request="Add methods.",
        )
        document = await self.desk.document(self.document_id)
        assert document is not None
        self.assertEqual(document.proposed, ("Methods",))

    async def test_another_users_or_a_missing_document_reads_as_none(self):
        other = ServiceDesk(OTHER, self.service, self.store)
        self.assertIsNone(await other.document(self.document_id))
        self.assertIsNone(await self.desk.document("doc_" + "0" * 32))

    async def test_a_proposed_change_is_kept_pending_with_its_request_and_run(self):
        change_id = await self.desk.propose_change(
            self.document_id, kind="move", section_id=self.second.id, after=None, run_id="run-revise",
            request="Put monitoring first.",
        )
        rename_id = await self.desk.propose_change(
            self.document_id, kind="rename", section_id=self.first.id, title="Summary", run_id="run-revise",
            request="Call it a summary.",
        )
        moved, renamed = await self.store.changes(USER, self.document_id)
        self.assertEqual(
            (moved.id, moved.kind, moved.section_id, moved.after_section_id, moved.run_id, moved.request),
            (change_id, "move", self.second.id, None, "run-revise", "Put monitoring first."),
        )
        self.assertEqual((renamed.id, renamed.title), (rename_id, "Summary"))
        self.assertEqual(await self.keys(), ["s1", "s2"])

    async def test_a_suggestion_may_answer_no_comment(self):
        await self.write(self.first.id, "Ozone peaked at ")
        await self.desk.claim(self.first.id, run_id=WRITER, seconds=60)
        proposed = await self.desk.suggest(
            self.first.id, Draft(blocks=(ParagraphBlock(parts=(TextPart(text="A tighter overview."),)),)),
            base_version=1, run_id=WRITER, run_ids=[self.evidence_run], comment_id=None,
        )
        self.assertTrue(proposed.accepted, proposed.failures)
        [suggestion] = await self.store.suggestions(USER, self.document_id)
        self.assertEqual((suggestion.id, suggestion.comment_id, suggestion.state), (proposed.revision_id, None, "suggested"))
        self.assertEqual((await self.store.get_section(USER, self.first.id)).version, 1)


if __name__ == "__main__":
    unittest.main()
