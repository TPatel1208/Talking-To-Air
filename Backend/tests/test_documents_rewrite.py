"""Rewriting a section from a comment: a scripted writer, the real desk, checks and store, the result a suggestion."""
from __future__ import annotations

import datetime
import json
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage

from tests.test_harness_writing_run import Responder, TickingClock, human, seed
from tta_backend.documents.desk import ServiceDesk, draft_blocks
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
from tta_backend.documents.service import DocumentService
from tta_backend.documents.store import InMemoryDocumentStore
from tta_backend.harness.models import NO_BACKOFF, ModelChoice, NamedModel
from tta_backend.harness.results import Result
from tta_backend.harness.storage import Stores
from tta_backend.harness.testing import RecordingEvents, ScriptedModels, env_factory, make_run_context, tool_call
from tta_backend.harness.writing.evidence import REWRITE_STEP, eligible_runs, is_document_entries
from tta_backend.harness.writing.rewrite import (
    BUSY,
    NO_RESULTS,
    NO_SECTION,
    NOT_FINISHED,
    WRITER_FAILED,
    WRITER_REFUSED,
    RewriteAsk,
    RewriteRefused,
    rewrite_section,
)
from tta_backend.harness.writing.run import CHECK_STEP, NO_DESK
from tta_backend.harness.writing.writer import REVISING, WRITE_STEP

USER = "user-a"


class StoresReader:
    """Results as the run stores hold them; no charts or tables."""

    def __init__(self, stores: Stores) -> None:
        self._stores = stores

    async def results(self, user_id: str, run_ids: Sequence[str]) -> Mapping[str, Result]:
        return await self._stores.results.for_runs(user_id, list(run_ids))

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> dict[str, Any]:
        return {}

    async def tables(self, user_id: str, table_ids: Sequence[str]) -> dict[str, Any]:
        return {}


def prose(*nodes: Any) -> SectionBody:
    return SectionBody(content=(Paragraph(content=nodes),))


def cited_call(run_id: str) -> Any:
    return tool_call("Draft", {"blocks": [{"type": "paragraph", "parts": [
        {"type": "text", "text": "Ozone peaked at "}, {"type": "finding", "run_id": run_id, "name": "max ozone"},
        {"type": "text", "text": " in New Jersey."},
    ]}]})


def typed_number_call() -> Any:
    return tool_call("Draft", {"blocks": [{"type": "paragraph", "parts": [{"type": "text", "text": "Ozone hit 71 ppb."}]}]})


class RewriteCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = InMemoryDocumentStore()
        self.events = RecordingEvents()
        self.clock = TickingClock(datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC))
        self.context = make_run_context(events=self.events, clock=self.clock)
        self.service = DocumentService(self.store, StoresReader(self.context.storage))
        self.desk = ServiceDesk(USER, self.service, self.store)
        self.context = make_run_context(
            events=self.events, clock=self.clock, stores=self.context.storage, documents=self.desk,
        )
        self.drafts: list[Any] = []
        self.prompts: list[tuple[str, str]] = []
        self.model = Responder(respond=self.respond)
        self.build = env_factory(
            tmp.name, models=ScriptedModels({"agent_step": ModelChoice(NamedModel(self.model, "fake:writer"))}),
        )
        self.run_id = await seed(self.context)
        document = await self.service.create_document(USER, "Ozone report")
        self.document_id = document.id
        self.intro = await self.service.add_section(USER, document.id, key="s1", title="Introduction")
        self.section = await self.service.add_section(
            USER, document.id, key="s2", title="Ozone levels", guidance="Where and when ozone was highest.",
        )
        self.original = await self.store.add_revision(
            USER, self.section.id, body=prose(Text(text="Ozone peaked at "), FindingRef(
                attrs=FindingAttrs(run_id=self.run_id, name="max ozone"),
            ), Text(text=".")),
            base_version=0, author_kind="writer", run_ids=(self.run_id,),
        )
        self.comment = await self.service.add_comment(
            USER, self.section.id, body="Say where the peak was.", quote="Ozone peaked", category="missing-evidence",
        )

    def respond(self, messages: list[BaseMessage]) -> Any:
        system = next(m.text for m in messages if isinstance(m, SystemMessage))
        self.prompts.append((system, human(messages)))
        return self.drafts.pop(0) if self.drafts else cited_call(self.run_id)

    def ask(self, **overrides: Any) -> RewriteAsk:
        values = {
            "section_id": self.section.id, "comment_id": self.comment.id, "comment": self.comment.body,
            "quote": self.comment.quote, "category": self.comment.category,
        }
        return RewriteAsk(**{**values, **overrides})

    async def rewrite(self, **overrides: Any):
        return await rewrite_section(self.context, self.build, self.ask(**overrides), backoff=NO_BACKOFF)

    async def runs(self) -> list[Any]:
        return [
            run for run in await self.context.storage.traces.list_runs(USER, self.context.identity.conversation_id)
            if run.id != self.run_id
        ]

    async def runs_except(self, *run_ids: str) -> list[Any]:
        return [run for run in await self.runs() if run.id not in run_ids]


class RewriteTests(RewriteCase):
    async def test_the_draft_is_kept_as_a_suggestion_answering_the_comment(self):
        done = await self.rewrite()

        self.assertIsNotNone(done.suggestion_id, done.reason)
        self.assertEqual((done.reason, done.flagged), (None, 0))
        section = await self.store.get_section(USER, self.section.id)
        self.assertEqual((section.version, section.current_revision), (1, self.original.id))
        self.assertIsNone(section.lease_run_id)
        [suggestion] = await self.store.suggestions(USER, self.document_id)
        self.assertEqual(suggestion.id, done.suggestion_id)
        self.assertEqual(
            (suggestion.state, suggestion.author_kind, suggestion.base_version, suggestion.run_ids, suggestion.comment_id),
            ("suggested", "writer", 1, (self.run_id,), self.comment.id),
        )
        # The other section is not touched.
        self.assertIsNone((await self.store.get_section(USER, self.intro.id)).current_revision)

    async def test_the_writer_reads_the_current_text_the_comment_and_the_sections_results(self):
        await self.rewrite()
        [(system, prompt)] = self.prompts
        self.assertTrue(system.endswith(REVISING))
        self.assertIn("This section: Ozone levels", prompt)
        self.assertIn("Other sections: Introduction", prompt)
        self.assertIn("Guidance: Where and when ozone was highest.", prompt)
        current = json.dumps({"blocks": draft_blocks(self.original.body)}, ensure_ascii=False, separators=(", ", ": "))
        self.assertIn(current, prompt)
        self.assertIn("Comment:\nSay where the peak was.", prompt)
        self.assertIn("Kind of problem: missing-evidence", prompt)
        self.assertIn('The part it is about: "Ozone peaked"', prompt)
        self.assertIn(f'"run_id": "{self.run_id}"', prompt)

    async def test_the_writer_is_told_which_blocks_a_person_wrote(self):
        [written] = self.original.body.content
        theirs = Paragraph(content=(Text(text="Staff checked the monitors by hand."),))
        saved = await self.service.edit(USER, self.section.id, SectionBody(content=(written, theirs)), base_version=1)
        self.assertTrue(saved.accepted, saved.failures)
        await self.rewrite()
        [(_, prompt)] = self.prompts
        self.assertIn("A person wrote block(s) 2 (counted from 1); keep each word for word", prompt)

    async def test_runs_fetched_for_the_comment_are_written_from_and_join_the_sections_runs(self):
        fetched = await seed(self.context)
        unfinished = await seed(self.context, status="failed", reason="no granules")
        done = await self.rewrite(run_ids=(fetched, unfinished), unavailable=("TROPOMI NO2 maps: still downloading",))

        [(system, prompt)] = self.prompts
        self.assertIn(f'"run_id": "{fetched}"', prompt)
        self.assertNotIn(f'"run_id": "{unfinished}"', prompt)
        self.assertIn("could not be fetched; write a gap for each:\n- TROPOMI NO2 maps: still downloading", prompt)
        suggestion = await self.store.get_revision(USER, done.suggestion_id)
        self.assertEqual(suggestion.run_ids, (self.run_id, fetched))
        [run] = await self.runs_except(fetched, unfinished)
        entries = await self.context.storage.traces.entries(USER, run.id)
        self.assertEqual(entries[0].params["fetched"], [fetched, unfinished])

    async def test_fetched_runs_alone_are_enough_for_a_section_with_none(self):
        await self.store.add_revision(
            USER, self.section.id, body=prose(Text(text="Written by hand.")), base_version=1, author_kind="user",
        )
        fetched = await seed(self.context)
        self.drafts = [cited_call(fetched)]
        done = await self.rewrite(run_ids=(fetched,))
        self.assertIsNotNone(done.suggestion_id, done.reason)
        suggestion = await self.store.get_revision(USER, done.suggestion_id)
        self.assertEqual(suggestion.run_ids, (fetched,))

    async def test_the_run_is_recorded_beside_the_sections_runs_and_is_never_evidence(self):
        done = await self.rewrite()
        [run] = await self.runs()
        self.assertEqual((run.id, run.status, run.conversation_id), (done.run_id, "done", "conv-1"))
        entries = await self.context.storage.traces.entries(USER, run.id)
        self.assertEqual(entries[0].step, REWRITE_STEP)
        self.assertEqual(entries[0].params, {
            "section": "s2", "comment": "Say where the peak was.", "quote": "Ozone peaked",
            "category": "missing-evidence", "fetched": [],
        })
        self.assertIn(WRITE_STEP, [e.step for e in entries])
        self.assertTrue(is_document_entries(entries))
        saved = await self.context.storage.results.get(USER, run.id)
        self.assertEqual(saved.documents, (self.document_id,))
        self.assertEqual([e.run_id for e in await eligible_runs(self.context)], [self.run_id])
        self.assertEqual(
            [e["detail"]["status"] for e in self.events.progress_events if e["stage"] == "finished"], ["done"],
        )

    async def test_a_refused_draft_is_sent_back_once_then_kept_with_typed_numbers_marked(self):
        self.drafts = [typed_number_call(), typed_number_call()]
        done = await self.rewrite()
        self.assertIsNotNone(done.suggestion_id)
        self.assertGreater(done.flagged, 0)
        self.assertEqual(len(self.prompts), 2)
        self.assertNotIn("The document checks refused", self.prompts[0][1])
        self.assertIn("The document checks refused your last draft", self.prompts[1][1])
        entries = await self.context.storage.traces.entries(USER, done.run_id)
        checks = [e.result for e in entries if e.step == CHECK_STEP]
        self.assertEqual([c["accepted"] for c in checks], [False, True])

    async def test_a_writer_that_gives_no_draft_leaves_no_suggestion(self):
        self.drafts = ["no", "no", "no", "no"]
        done = await self.rewrite()
        self.assertEqual((done.suggestion_id, done.reason), (None, WRITER_FAILED))
        self.assertEqual(await self.store.suggestions(USER, self.document_id), [])
        [run] = await self.runs()
        self.assertEqual(run.status, "failed")
        self.assertIsNone((await self.store.get_section(USER, self.section.id)).lease_run_id)

    async def test_a_draft_refused_on_its_last_try_too_leaves_no_suggestion(self):
        missing = tool_call("Draft", {"blocks": [{"type": "paragraph", "parts": [
            {"type": "text", "text": "Ozone peaked at "}, {"type": "finding", "run_id": self.run_id, "name": "nope"},
        ]}]})
        self.drafts = [missing, missing]
        done = await self.rewrite()
        self.assertEqual((done.suggestion_id, done.reason), (None, WRITER_REFUSED))
        self.assertEqual(await self.store.suggestions(USER, self.document_id), [])

    async def test_accepting_the_suggestion_rewrites_only_that_section_and_resolves_the_comment(self):
        done = await self.rewrite()
        assert done.suggestion_id is not None
        await self.service.accept_suggestion(USER, done.suggestion_id)
        section = await self.store.get_section(USER, self.section.id)
        self.assertEqual((section.version, section.current_revision), (2, done.suggestion_id))
        comment = await self.store.get_comment(USER, self.comment.id)
        self.assertEqual((comment.status, comment.resolved_by_revision), ("resolved", done.suggestion_id))


class RefusedTests(RewriteCase):
    async def check_refused(self, reason: str, **overrides: Any) -> None:
        with self.assertRaises(RewriteRefused) as refused:
            await self.rewrite(**overrides)
        self.assertEqual(refused.exception.reason, reason)
        self.assertEqual(await self.runs(), [])
        self.assertEqual(self.prompts, [])

    async def test_a_section_never_written_or_written_by_hand_has_no_results(self):
        await self.check_refused(NO_RESULTS, section_id=self.intro.id)
        await self.store.add_revision(USER, self.section.id, body=prose(Text(text="By hand.")), base_version=1,
                                      author_kind="user")
        await self.check_refused(NO_RESULTS)

    async def test_results_that_did_not_finish_are_refused(self):
        failed = await seed(self.context, status="failed", findings=0, gaps=["The retrieval failed."])
        await self.store.add_revision(USER, self.section.id, body=prose(Text(text="Nothing.")), base_version=1,
                                      author_kind="writer", run_ids=(failed,))
        with self.assertRaises(RewriteRefused) as refused:
            await self.rewrite()
        self.assertEqual(refused.exception.reason, NOT_FINISHED)

    async def test_a_section_another_run_holds_is_busy(self):
        await self.store.claim_lease(USER, self.section.id, run_id="run_" + "9" * 32, seconds=60)
        await self.check_refused(BUSY)

    async def test_another_users_section_and_no_desk_are_refused(self):
        await self.check_refused(NO_SECTION, section_id="sec_" + "0" * 32)
        self.context = make_run_context(stores=self.context.storage, clock=self.clock)
        await self.check_refused(NO_DESK)


class DraftBlocksTests(unittest.TestCase):
    def test_a_body_reads_as_the_blocks_a_writer_writes(self):
        run = "run_" + "2" * 32
        body = SectionBody(content=(
            Heading(attrs=HeadingAttrs(level=2), content=(Text(text="Peaks"),)),
            Paragraph(content=(
                Text(text="Ozone hit "), Text(text="71", marks=(MarkNode(type="unverified"),)), Text(text=" ppb; "),
                FindingRef(attrs=FindingAttrs(run_id=run, name="max ozone")), Text(text=" as in "),
                SectionRef(attrs=SectionAttrs(key="s1")), Text(text="."),
            )),
            Paragraph(content=()),
            OrderedList(content=(ListItem(content=(Paragraph(content=(Text(text="first"),)),)),)),
            BulletList(content=(ListItem(content=(Paragraph(content=(Text(text="second"),)),)),)),
            FigureRef(attrs=FigureAttrs(charts=("chart_1", "chart_2"), caption="Both days.")),
            TableRef(attrs=TableAttrs(table="tbl_1")),
            ExternalFigure(attrs=ExternalFigureAttrs(asset="a", source="NOAA")),
            GapNode(attrs=GapAttrs(missing="Trajectories", reason="No workflow yet.")),
        ))
        self.assertEqual(draft_blocks(body, {"s1": "Introduction"}), (
            {"type": "heading", "text": "Peaks"},
            {"type": "paragraph", "parts": [
                {"type": "text", "text": "Ozone hit 71 ppb; "},
                {"type": "finding", "run_id": run, "name": "max ozone"},
                {"type": "text", "text": ' as in "Introduction".'},
            ]},
            {"type": "bullets", "items": [[{"type": "text", "text": "first"}]]},
            {"type": "bullets", "items": [[{"type": "text", "text": "second"}]]},
            {"type": "figure", "charts": ["chart_1", "chart_2"], "caption": "Both days."},
            {"type": "table", "table": "tbl_1", "caption": None},
            {"type": "gap", "missing": "Trajectories", "reason": "No workflow yet."},
        ))


if __name__ == "__main__":
    unittest.main()
