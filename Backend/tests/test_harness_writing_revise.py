"""Revising a document from chat on scripted models and an in-memory desk: the plan, its checks, each operation."""
from __future__ import annotations

from dataclasses import replace

import time
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage

from tests.test_harness_writing_run import SECTION, FakeDesk, WritingCase, human, seed
from tta_backend.harness.models import NO_BACKOFF
from tta_backend.harness.results import Mode, Result
from tta_backend.harness.run_context import RunContext
from tta_backend.harness.testing import make_run_context, tool_call
from tta_backend.harness.trace import Run, StepRecorder, new_run_id
from tta_backend.harness.writing.evidence import DOCUMENT_STEP, REVISE_STEP, eligible_runs
from tta_backend.harness.writing.port import DeskDocument, DeskOutlineSection
from tta_backend.harness.writing.revise import (
    ADD_FIRST_ITEM,
    ADD_ITEM,
    BUSY,
    CHANGE_FAILED,
    CHANGE_STEP,
    DOCUMENT_GONE,
    MOVE_FIRST_ITEM,
    MOVE_ITEM,
    NEW_SECTION_GAP,
    NO_CHANGE,
    NO_DOCUMENT,
    NO_RESULTS,
    NOT_A_DOCUMENT,
    NOT_FINISHED,
    NOTHING_PROPOSED,
    PLAN_FAILED,
    PLAN_INVALID,
    REMOVE_ITEM,
    RENAME_ITEM,
    REVISE_PLAN_STEP,
    SYSTEM,
    TEXT_ITEM,
    WAITING,
    WRITER_REFUSED,
    AddOp,
    MoveOp,
    RemoveOp,
    RenameOp,
    RevisionPlan,
    RewriteOp,
    plan_problems,
    start_revision,
)
from tta_backend.harness.writing.run import (
    CHECK_STEP,
    FLAGGED,
    MAX_PARALLEL_SECTIONS,
    NO_DESK,
    NO_RUNS_REASON,
    SECTION_GAP,
    STAFF_TEXT,
    DocumentRefused,
)
from tta_backend.harness.writing.writer import REVISING
from tta_backend.infrastructure.llm_usage import current_charge


def plan_call(*operations: dict[str, Any]) -> Any:
    return tool_call("RevisionPlan", {"operations": list(operations)})


def outline_section(document_id: str, key: str, title: str, run_ids: Sequence[str] = (), excerpt: str = "") -> DeskOutlineSection:
    return DeskOutlineSection(
        id=f"{document_id}-{key}", key=key, title=title, guidance=f"About {title.lower()}.", run_ids=tuple(run_ids),
        excerpt=excerpt, status="draft" if excerpt else "gap",
    )


async def made_document(
    context: RunContext, desk: FakeDesk, document_id: str, title: str, sections: Sequence[DeskOutlineSection],
) -> str:
    """A finished document run in the context's conversation that made ``document_id``, which the desk holds."""
    identity, traces = context.identity, context.storage.traces
    run_id = new_run_id()
    await traces.start_run(Run(
        id=run_id, user_id=identity.user_id, conversation_id=identity.conversation_id, mode=Mode.exploratory(),
        started=context.clock.now(),
    ))
    recorder = StepRecorder(traces, identity.user_id, run_id, now=context.clock.now, monotonic=time.monotonic)
    async with recorder.step(kind="agent", step=DOCUMENT_STEP, params={"request": "Write it up."}):
        pass
    await context.storage.results.put(identity.user_id, Result(
        status="done", mode=Mode.exploratory(), trace_id=run_id, documents=(document_id,),
    ))
    await traces.finish_run(identity.user_id, run_id, "done", context.clock.now())
    desk.documents[document_id] = DeskDocument(id=document_id, title=title, sections=tuple(sections))
    desk.titles[document_id] = title
    return run_id


class RevisionCase(WritingCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.charges: list[tuple[str, str]] = []

    def respond(self, messages: list[BaseMessage]) -> Any:
        text = human(messages)
        if SECTION.search(text) is None:
            self.prompts.append(text)
            self.systems.append(next(m.text for m in messages if isinstance(m, SystemMessage)))
            self.charges.append(current_charge())
        return super().respond(messages)

    async def made(
        self, document_id: str, title: str, *sections: DeskOutlineSection, context: RunContext | None = None,
    ) -> str:
        return await made_document(context or self.context, self.desk, document_id, title, sections)

    async def ozone(self) -> tuple[str, str]:
        """The ozone report, its sections s1 to s3, and a newer run that is not yet in it."""
        own = await seed(self.context)
        await self.made(
            "doc_1", "Ozone report",
            outline_section("doc_1", "s1", "Summary", [own], "Ozone peaked."),
            outline_section("doc_1", "s2", "Monitoring", [own], "Monitors reported."),
            outline_section("doc_1", "s3", "Background", [], "Some history."),
        )
        fresh = await seed(self.context)
        return own, fresh

    async def revise(self, request: str = "Tighten the summary.", document_id: str | None = None) -> Result:
        return await start_revision(self.context, self.build, request, document_id, backoff=NO_BACKOFF)

    async def runs(self) -> list[Run]:
        return await self.context.storage.traces.list_runs(
            self.context.identity.user_id, self.context.identity.conversation_id,
        )


class RefusalTests(RevisionCase):
    async def test_nothing_starts_without_a_desk_a_document_or_with_another_conversations_document(self):
        await self.ozone()
        before = len(await self.runs())
        cases: list[tuple[RunContext, str | None, str]] = [
            (make_run_context(stores=self.context.storage, clock=self.clock), None, NO_DESK),
            (make_run_context(conversation_id="conv-2", stores=self.context.storage, clock=self.clock,
                              documents=self.desk), None, NO_DOCUMENT),
            (self.context, "doc_9", NOT_A_DOCUMENT),
        ]
        other = make_run_context(conversation_id="conv-3", stores=self.context.storage, clock=self.clock,
                                 documents=self.desk)
        await self.made("doc_2", "Other report", context=other)
        cases.append((self.context, "doc_2", NOT_A_DOCUMENT))
        for context, document_id, reason in cases:
            with self.subTest(reason=reason, document_id=document_id):
                with self.assertRaises(DocumentRefused) as refused:
                    await start_revision(context, self.build, "Tighten it.", document_id, backoff=NO_BACKOFF)
                self.assertEqual(refused.exception.reason, reason)
        self.assertEqual(len(await self.runs()), before)
        self.assertEqual(self.model.calls, 0)

    async def test_a_document_the_desk_no_longer_has_is_refused(self):
        await self.ozone()
        del self.desk.documents["doc_1"]
        with self.assertRaises(DocumentRefused) as refused:
            await self.revise()
        self.assertEqual(refused.exception.reason, DOCUMENT_GONE)


class PlanTests(RevisionCase):
    async def test_the_latest_document_still_there_is_revised_when_a_later_one_was_deleted(self):
        await self.ozone()
        await self.made("doc_2", "PM2.5 report", outline_section("doc_2", "s1", "Overview", [], "Fine particles."))
        del self.desk.documents["doc_2"]
        self.outlines.append(plan_call({"op": "remove", "key": "s3"}))
        result = await self.revise("Drop the background.")
        self.assertEqual(result.documents, ("doc_1",), result.reason)

    async def test_a_request_is_kept_without_nul_characters_or_lone_surrogates(self):
        await self.ozone()
        self.outlines.append(plan_call({"op": "remove", "key": "s3"}))
        await self.revise("Drop\x00 the background \ud800.")
        request = self.desk.made("propose_change")[-1][7]
        self.assertEqual(request, "Drop the background ?.")

    async def test_new_sections_already_waiting_are_shown_to_the_planner(self):
        await self.ozone()
        self.desk.documents["doc_1"] = replace(self.desk.documents["doc_1"], proposed=("Methods",))
        self.outlines.append(plan_call({"op": "remove", "key": "s3"}))
        await self.revise("Drop the background.")
        self.assertIn('New sections already proposed, waiting for the user to accept:\n"Methods"', self.prompts[0])

    async def test_the_latest_document_is_revised_when_none_is_named_and_a_named_one_when_given(self):
        await self.ozone()
        await self.made("doc_2", "PM2.5 report", outline_section("doc_2", "s1", "Overview", [], "Fine particles."))
        self.outlines.append(plan_call({"op": "remove", "key": "s1"}))
        result = await self.revise("Drop the overview.")
        self.assertEqual((result.status, result.documents), ("done", ("doc_2",)), result.reason)
        self.assertEqual(result.disclosures, (
            WAITING.format(document="PM2.5 report", changes=REMOVE_ITEM.format(title="Overview")),
        ))

        self.outlines.append(plan_call({"op": "remove", "key": "s3"}))
        result = await self.revise("Drop the background.", "doc_1")
        self.assertEqual(result.documents, ("doc_1",))
        self.assertEqual(self.desk.made("propose_change")[-1][1:4], ("doc_1", "remove", "doc_1-s3"))

    async def test_the_planner_sees_the_request_the_sections_and_the_runs_and_is_charged_to_the_document(self):
        own, fresh = await self.ozone()
        self.outlines.append(plan_call({"op": "remove", "key": "s3"}))
        result = await self.revise("Drop the background.")
        self.assertEqual(result.status, "done", result.reason)

        [prompt] = self.prompts
        self.assertTrue(prompt.startswith("Request: Drop the background.\n\nDocument: Ozone report\nSections, in order:\n"))
        self.assertIn(
            f'{{"key": "s1", "title": "Summary", "guidance": "About summary.", "runs": ["{own}"], "text": "Ozone peaked."}}',
            prompt,
        )
        self.assertIn('"key": "s3", "title": "Background", "guidance": "About background.", "runs": []', prompt)
        self.assertIn(f'"run_id": "{fresh}"', prompt)
        self.assertEqual(self.systems, [SYSTEM])
        self.assertEqual(self.charges, [("document", "revision_plan")])

        entries = await self.entries(result.trace_id)
        self.assertEqual((entries[0].kind, entries[0].step), ("agent", REVISE_STEP))
        self.assertEqual(entries[0].params, {"request": "Drop the background.", "document_id": "doc_1"})
        [plan] = [e for e in entries if e.step == REVISE_PLAN_STEP]
        self.assertEqual(plan.result["operations"], ["remove"])
        self.assertEqual(plan.result["problems"], [])
        # A revision run is a document run: never evidence for another document.
        self.assertNotIn(result.trace_id, [e.run_id for e in await eligible_runs(self.context)])

    async def test_a_plan_with_problems_is_asked_for_again_once_with_them(self):
        await self.ozone()
        self.outlines.extend([
            plan_call({"op": "remove", "key": "s7"}, {"op": "rewrite", "key": "s1", "instruction": "Shorter.",
                                                      "run_ids": ["run_" + "9" * 32]}),
            plan_call({"op": "remove", "key": "s3"}),
        ])
        result = await self.revise()
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(len(self.prompts), 2)
        self.assertIn("That plan had problems:\n- Operation 1 names section s7, which is not listed.\n"
                      f"- Operation 2 names run_{'9' * 32}, which is not a listed run.", self.prompts[1])
        self.assertEqual(self.desk.made("suggest"), [])

    async def test_two_bad_plans_an_empty_plan_and_no_plan_fail_with_fixed_wording(self):
        await self.ozone()
        bad = plan_call({"op": "move", "key": "s1", "after": None})
        for script, reason in (
            ([bad, bad], PLAN_INVALID),
            ([plan_call()], NO_CHANGE),
            ([tool_call("Nothing", {}), tool_call("Nothing", {}), tool_call("Nothing", {})], PLAN_FAILED),
        ):
            with self.subTest(reason=reason):
                self.outlines.extend(script)
                result = await self.revise()
                self.assertEqual((result.status, result.reason), ("failed", reason))
                self.assertEqual(await self.status(result.trace_id), "failed")
        self.assertEqual([c for c in self.desk.writes() if c[0] not in ("document",)], [])


class PlannerRuleTests(RevisionCase):
    def test_a_comparing_section_draws_on_the_runs_of_what_it_compares_with(self):
        self.assertIn("draws on those sections' runs too", SYSTEM)
        self.assertIn("never put a cause or claim in them that no listed run holds", SYSTEM)


class ProblemTests(RevisionCase):
    def document(self) -> DeskDocument:
        return DeskDocument(id="doc_1", title="Ozone report", sections=(
            outline_section("doc_1", "s1", "Summary"), outline_section("doc_1", "s2", "Monitoring"),
            outline_section("doc_1", "s3", "Background"),
        ))

    def problems(self, *operations: Any) -> list[str]:
        return plan_problems(RevisionPlan(operations=operations), self.document(), {"run_a"})

    def test_a_good_plan_has_none(self):
        self.assertEqual(self.problems(
            RewriteOp(op="rewrite", key="s1", instruction="Shorter.", run_ids=("run_a",)),
            RenameOp(op="rename", key="s1", title="Key points"),
            MoveOp(op="move", key="s3", after=None),
            AddOp(op="add", title="Trends", after="s2", run_ids=("run_a",)),
            AddOp(op="add", title="Methods", after=None),
            RemoveOp(op="remove", key="s2"),
        ), ["Operation 4 places it after section s2, which this plan removes."])
        self.assertEqual(self.problems(
            RewriteOp(op="rewrite", key="s1", instruction="Shorter.", run_ids=("run_a",)),
            RenameOp(op="rename", key="s1", title="Key points"),
            MoveOp(op="move", key="s3", after=None),
            AddOp(op="add", title="Trends", after="s2"),
        ), [])

    def test_each_rule_has_its_wording(self):
        self.assertEqual(self.problems(
            RewriteOp(op="rewrite", key="s1", instruction="Shorter."),
            MoveOp(op="move", key="s1", after="s2"),
            RemoveOp(op="remove", key="s2"),
            RenameOp(op="rename", key="s2", title="Monitors"),
            MoveOp(op="move", key="s3", after="s3"),
            MoveOp(op="move", key="s2", after="s1"),
            AddOp(op="add", title="summary"),
            AddOp(op="add", title="Trends", after="s9"),
            AddOp(op="add", title="trends"),
            RenameOp(op="rename", key="s3", title="Background"),
        ), [
            "Operation 2 places it after section s2, which this plan removes.",
            "Operation 5 moves section s3 after itself.",
            "Operation 6 moves section s2 to where it already is.",
            "Operation 7 gives the title of section s1.",
            "Operation 8 places it after s9, which is not a listed section; use a listed key, or null to put it first.",
            "Operations 8 and 9 give the same title.",
            "Operation 10 renames section s3 to the title it already has.",
            "Section s2 is removed, so it takes no other operation.",
        ])

    def test_a_new_section_may_not_repeat_one_already_waiting(self):
        document = replace(self.document(), proposed=("Methods",))
        self.assertEqual(
            plan_problems(RevisionPlan(operations=(AddOp(op="add", title="methods"),)), document, {"run_a"}),
            ["Operation 1 gives the title of a new section already proposed and waiting."],
        )

    def test_a_section_takes_each_operation_once(self):
        self.assertEqual(self.problems(
            RewriteOp(op="rewrite", key="s3", instruction="Shorter."),
            RewriteOp(op="rewrite", key="s3", instruction="Longer."),
        ), ["Section s3 has the same operation twice; give it once."])


class ApplyTests(RevisionCase):
    async def test_every_kind_of_change_waits_for_a_person(self):
        own, fresh = await self.ozone()
        self.outlines.append(plan_call(
            {"op": "rewrite", "key": "s2", "instruction": "Add the new PM2.5 results.", "run_ids": [fresh]},
            {"op": "rename", "key": "s2", "title": "Monitoring results"},
            {"op": "add", "title": "Trends", "guidance": "The trend.", "run_ids": [fresh], "after": "s1"},
            {"op": "remove", "key": "s3"},
            {"op": "move", "key": "s1", "after": "s2"},
        ))
        request = "Add the new PM2.5 results to monitoring, call it Monitoring results, add trends, summary last."
        result = await self.revise(request)

        self.assertEqual((result.status, result.documents, result.gaps), ("done", ("doc_1",), ()), result.reason)
        self.assertEqual(result.disclosures, (WAITING.format(document="Ozone report", changes="; ".join([
            TEXT_ITEM.format(title="Monitoring"),
            RENAME_ITEM.format(title="Monitoring", new="Monitoring results"),
            ADD_ITEM.format(title="Trends", after="Summary"),
            REMOVE_ITEM.format(title="Background"),
            MOVE_ITEM.format(title="Summary", after="Monitoring"),
        ])),))
        run_id = result.trace_id
        # The rewrite is a suggestion answering no comment, citing the section's run and the fresh one.
        [suggested] = self.desk.made("suggest")
        self.assertEqual(suggested, ("suggest", "doc_1-s2", 2, run_id, (own, fresh), None))
        # The new section is made hidden right after Summary, written, and proposed.
        self.assertEqual(self.desk.made("add_section"), [("add_section", "doc_1", "s4", "Trends", "The trend.")])
        self.assertEqual(self.desk.placed["doc_1-s4"], ("doc_1-s1", True))
        [proposed] = self.desk.made("propose")
        self.assertEqual(proposed[1:5], ("doc_1-s4", 2, run_id, (fresh,)))
        self.assertEqual(self.desk.made("propose_change"), [
            ("propose_change", "doc_1", "rename", "doc_1-s2", None, "Monitoring results", run_id, request),
            ("propose_change", "doc_1", "remove", "doc_1-s3", None, None, run_id, request),
            ("propose_change", "doc_1", "move", "doc_1-s1", "doc_1-s2", None, run_id, request),
            ("propose_change", "doc_1", "add", "doc_1-s4", "doc_1-s1", None, run_id, request),
        ])
        self.assertEqual(self.desk.leases, {})
        self.assertEqual(self.desk.active, 0)

        entries = await self.entries(run_id)
        changes = [e for e in entries if e.step == CHANGE_STEP]
        self.assertEqual([(e.params["op"], e.result["proposed"]) for e in changes], [
            ("rewrite", True), ("rename", True), ("add", True), ("remove", True), ("move", True),
        ])
        self.assertEqual(changes[0].result["id"], "rev_1")
        self.assertEqual(changes[2].params["title"], "Trends")

    async def test_a_rewrite_with_a_rename_is_written_under_the_new_title_from_the_instruction(self):
        await self.ozone()
        seen: list[tuple[str, str]] = []
        respond = self.respond

        def watching(messages: list[BaseMessage]) -> Any:
            found = SECTION.search(human(messages))
            if found is not None:
                system = next(m.text for m in messages if isinstance(m, SystemMessage))
                seen.append((found.group(1), human(messages)))
                self.assertTrue(system.endswith(REVISING))
            return respond(messages)

        self.model.respond = watching
        self.outlines.append(plan_call(
            {"op": "rewrite", "key": "s1", "instruction": "Make it one sentence."},
            {"op": "rename", "key": "s1", "title": "Key points"},
        ))
        result = await self.revise()
        self.assertEqual(result.status, "done", result.reason)
        [(title, prompt)] = seen
        self.assertEqual(title, "Key points")
        self.assertIn("Comment:\nMake it one sentence.", prompt)
        self.assertIn("Ozone peaked.", prompt)

    async def test_operations_that_cannot_be_made_are_gaps_and_the_rest_go_ahead(self):
        own = await seed(self.context)
        unfinished = await seed(self.context, status="failed", findings=0, gaps=["The retrieval failed."])
        await self.made(
            "doc_1", "Ozone report",
            outline_section("doc_1", "s1", "Summary", [own], "Ozone peaked."),
            outline_section("doc_1", "s2", "Monitoring", [own], "Monitors reported."),
            outline_section("doc_1", "s3", "Background", [], "Some history."),
            outline_section("doc_1", "s4", "Episodes", [unfinished], "An episode."),
            outline_section("doc_1", "s5", "Notes", [own], "A note."),
        )
        self.desk.busy.add("s2")
        self.desk.refuse["s5"] = 1
        self.desk.flags["s5"] = 3
        self.outlines.append(plan_call(
            {"op": "rewrite", "key": "s1", "instruction": "Shorter."},
            {"op": "rewrite", "key": "s2", "instruction": "Shorter."},
            {"op": "rewrite", "key": "s3", "instruction": "Shorter."},
            {"op": "rewrite", "key": "s4", "instruction": "Shorter."},
            {"op": "rewrite", "key": "s5", "instruction": "Shorter."},
        ))
        result = await self.revise()

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual([g.reason for g in result.gaps], [
            SECTION_GAP.format(title="Monitoring", reason=BUSY),
            SECTION_GAP.format(title="Background", reason=NO_RESULTS),
            SECTION_GAP.format(title="Episodes", reason=NOT_FINISHED),
        ])
        # s5 was refused once, then kept with its typed numbers marked unverified.
        self.assertEqual(result.disclosures, (
            WAITING.format(document="Ozone report", changes="; ".join([
                TEXT_ITEM.format(title="Summary"), TEXT_ITEM.format(title="Notes"),
            ])),
            FLAGGED.format(title="Notes", numbers="3 numbers"),
        ))
        checks = [e for e in await self.entries(result.trace_id) if e.step == CHECK_STEP]
        self.assertEqual([(c.params["section"], c.result["accepted"]) for c in checks], [("s5", False), ("s5", True)])
        self.assertEqual(self.desk.leases, {})

    async def test_a_draft_refused_twice_is_a_gap_and_nothing_proposed_fails_the_run(self):
        await self.ozone()
        self.desk.refuse["s1"] = 2
        self.desk.change_error = RuntimeError("the store is down")
        self.outlines.append(plan_call(
            {"op": "rewrite", "key": "s1", "instruction": "Shorter."}, {"op": "remove", "key": "s3"},
        ))
        result = await self.revise()
        self.assertEqual((result.status, result.reason), (
            "failed", NOTHING_PROPOSED.format(document="Ozone report"),
        ))
        self.assertEqual([g.reason for g in result.gaps], [
            SECTION_GAP.format(title="Summary", reason=WRITER_REFUSED),
            SECTION_GAP.format(title="Background", reason=CHANGE_FAILED),
        ])
        self.assertEqual(result.documents, ())
        self.assertEqual(await self.status(result.trace_id), "failed")

    async def test_adds_after_one_section_follow_one_another_and_one_with_no_runs_is_a_gap_still_proposed(self):
        await self.ozone()
        self.outlines.append(plan_call(
            {"op": "add", "title": "Staff notes", "after": "s1"},
            {"op": "add", "title": "Methods", "after": "s1"},
            {"op": "add", "title": "Highlights", "after": None},
        ))
        result = await self.revise("Add staff notes and methods after the summary, and highlights at the top.")
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual([c[2] for c in self.desk.made("add_section")], ["s4", "s5", "s6"])
        self.assertEqual(self.desk.placed, {
            "doc_1-s4": ("doc_1-s1", True), "doc_1-s5": ("doc_1-s4", True), "doc_1-s6": ("", True),
        })
        self.assertEqual(
            [(c[2], c[3], c[4]) for c in self.desk.made("propose_change")],
            [("add", "doc_1-s4", "doc_1-s1"), ("add", "doc_1-s5", "doc_1-s1"), ("add", "doc_1-s6", None)],
        )
        gaps = self.desk.made("gap")
        self.assertEqual({(g[1], g[2], g[3]) for g in gaps}, {
            (f"doc_1-s{n}", STAFF_TEXT, NO_RUNS_REASON) for n in (4, 5, 6)
        })
        self.assertEqual([g.reason for g in result.gaps], [
            NEW_SECTION_GAP.format(title=title, reason=NO_RUNS_REASON) for title in ("Staff notes", "Methods", "Highlights")
        ])
        self.assertIn(ADD_FIRST_ITEM.format(title="Highlights"), result.disclosures[0])

    async def test_at_most_three_sections_are_written_at_once(self):
        own = await seed(self.context)
        sections = [outline_section("doc_1", f"s{n}", f"Part {n}", [own], "Text.") for n in range(1, 6)]
        await self.made("doc_1", "Ozone report", *sections)
        self.outlines.append(plan_call(*(
            {"op": "rewrite", "key": f"s{n}", "instruction": "Shorter."} for n in range(1, 6)
        )))
        result = await self.revise()
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(len(self.desk.made("suggest")), 5)
        self.assertLessEqual(self.desk.most_active, MAX_PARALLEL_SECTIONS)
        self.assertEqual(self.desk.leases, {})

    async def test_a_move_to_the_top_names_no_section_to_follow(self):
        await self.ozone()
        self.outlines.append(plan_call({"op": "move", "key": "s3", "after": None}))
        result = await self.revise("Put the background first.")
        self.assertEqual(result.disclosures, (
            WAITING.format(document="Ozone report", changes=MOVE_FIRST_ITEM.format(title="Background")),
        ))
        [change] = self.desk.made("propose_change")
        self.assertEqual(change[2:6], ("move", "doc_1-s3", None, None))
