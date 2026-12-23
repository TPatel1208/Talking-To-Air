"""Revising a document through the supervisor: revise_document, its refusals, one document action a turn, the answer."""
from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage

from tests.test_harness_specialists import Model
from tests.test_harness_supervisor import last_tool, ledger_text
from tests.test_harness_writing_revise import made_document
from tests.test_harness_writing_run import SECTION, draft_call, human, outline_call, seed
from tests.test_harness_writing_supervisor import REQUEST, DocumentCase
from tta_backend.harness.supervisor.tools import (
    DOCUMENT_ID,
    GATHERING_LEFT_OUT,
    ONE_DOCUMENT,
    REVISE_REQUEST,
    TOOL_NAMES,
)
from tta_backend.harness.testing import answer, tool_call
from tta_backend.harness.writing.port import DeskOutlineSection
from tta_backend.harness.writing.revise import NO_DOCUMENT, NOT_A_DOCUMENT, REMOVE_ITEM, TEXT_ITEM, WAITING

CHANGE = "Tighten the summary and drop the background."


def plan_call(*operations: dict[str, Any]) -> Any:
    return tool_call("RevisionPlan", {"operations": list(operations)})


class ReviseDocumentToolTests(DocumentCase):
    def respond(self, messages: list[BaseMessage]) -> Any:
        if SECTION.search(human(messages)) is None:
            return self.outlines.pop(0)
        return draft_call()

    async def ozone(self) -> str:
        own = await seed(self.context)
        await made_document(self.context, self.desk, "doc_1", "Ozone report", (
            DeskOutlineSection(id="doc_1-s1", key="s1", title="Summary", guidance="", run_ids=(own,),
                               excerpt="Ozone peaked.", status="draft"),
            DeskOutlineSection(id="doc_1-s2", key="s2", title="Background", guidance="", run_ids=(),
                               excerpt="Some history.", status="draft"),
        ))
        return own

    async def test_the_latest_document_is_revised_and_the_answer_says_what_waits(self):
        await self.ozone()
        self.outlines.append(plan_call(
            {"op": "rewrite", "key": "s1", "instruction": "Make it shorter."}, {"op": "remove", "key": "s2"},
        ))
        model = Model(script=[tool_call("revise_document", {"request": CHANGE}), answer("The changes wait for you.")])
        turn = await self.doc_turn(self.supervisor(model), CHANGE)

        # The ledger shows the document by its id for the model to name.
        self.assertIn('Documents written:\n- doc_1: "Ozone report" (run ', ledger_text(model.received[0]))
        [result] = turn.results
        self.assertEqual((result.status, result.documents), ("done", ("doc_1",)), result.reason)
        self.assertEqual(last_tool(model)["documents"], ["doc_1"])
        waiting = WAITING.format(document="Ozone report", changes="; ".join([
            TEXT_ITEM.format(title="Summary"), REMOVE_ITEM.format(title="Background"),
        ]))
        self.assertIn(waiting, turn.text)
        self.assertTrue(turn.text.startswith("The changes wait for you."), turn.text)
        [suggested] = self.desk.made("suggest")
        self.assertIsNone(suggested[-1])

    async def test_a_named_document_must_be_one_the_conversation_made(self):
        await self.ozone()
        self.outlines.append(plan_call({"op": "remove", "key": "s2"}))
        model = Model(script=[
            tool_call("revise_document", {"request": CHANGE, "document_id": "doc_7"}),
            tool_call("revise_document", {"request": CHANGE, "document_id": "doc_1"}),
            answer("Done."),
        ])
        turn = await self.doc_turn(self.supervisor(model), CHANGE)
        self.assertEqual(last_tool(model, 1), {"status": "refused", "reason": NOT_A_DOCUMENT})
        [result] = turn.results
        self.assertEqual(result.documents, ("doc_1",))

    async def test_bad_arguments_no_document_and_a_second_document_action_are_refused(self):
        model = Model(script=[
            tool_call("revise_document", {"request": "  "}),
            tool_call("revise_document", {"request": CHANGE, "document_id": 7}),
            tool_call("revise_document", {"request": CHANGE}),
            answer("Nothing to change."),
        ])
        await self.doc_turn(self.supervisor(model), CHANGE)
        self.assertEqual(last_tool(model, 1), {"status": "refused", "reason": REVISE_REQUEST})
        self.assertEqual(last_tool(model, 2), {"status": "refused", "reason": DOCUMENT_ID})
        self.assertEqual(last_tool(model, 3), {"status": "refused", "reason": NO_DOCUMENT})

        await self.ozone()
        self.outlines.append(outline_call("PM2.5 report", ("Summary", [], "")))
        model = Model(script=[
            tool_call("write_document", {"request": REQUEST}),
            tool_call("revise_document", {"request": CHANGE}),
            answer("Here is the outline."),
        ])
        turn = await self.doc_turn(self.supervisor(model), REQUEST)
        self.assertEqual(last_tool(model), {"status": "refused", "reason": ONE_DOCUMENT})
        self.assertEqual(len(turn.results), 1)
        self.assertEqual(self.desk.made("propose_change"), [])

    def test_a_gathering_turn_has_no_revise_document(self):
        self.assertIn("revise_document", TOOL_NAMES)
        self.assertIn("revise_document", GATHERING_LEFT_OUT)
