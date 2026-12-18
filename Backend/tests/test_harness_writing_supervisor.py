"""Document runs through the supervisor: write_document, resuming and cancelling them, the ledger and the answer."""
from __future__ import annotations

import dataclasses
import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from tests.test_harness_specialists import Model
from tests.test_harness_supervisor import SupervisorCase, last_tool, ledger_text
from tests.test_harness_writing_run import SECTION, FakeDesk, Responder, draft_call, human, outline_call, seed
from tta_backend.harness.context.ledger import DOCUMENT_ADVICE, LedgerDocument, build_ledger, render_ledger
from tta_backend.harness.models import ModelChoice, NamedModel
from tta_backend.harness.results import Mode, Result
from tta_backend.harness.run_context import RunContext
from tta_backend.harness.supervisor.answer import appended
from tta_backend.harness.supervisor.supervisor import ANSWER_GONE, AppAnswer, Turn
from tta_backend.harness.supervisor.tools import DOCUMENT_REQUEST, ONE_DOCUMENT
from tta_backend.harness.testing import ScriptedModels, answer, env_factory, tool_call
from tta_backend.harness.workflows.runner import EXPIRED_REASON
from tta_backend.harness.writing.outline import OUTLINE_STEP
from tta_backend.harness.writing.run import BAD_REPLY, NO_DESK, NOTHING_TO_WRITE, OUTLINE_PROMPT, WRITE_IT

REQUEST = "Write this up as a report."


class DocumentCase(SupervisorCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.desk = FakeDesk()
        self.context = dataclasses.replace(self.f.context, documents=self.desk)
        self.outlines: list[Any] = []
        self.writer = Responder(respond=self.respond)
        self.writing = env_factory(
            self.root, models=ScriptedModels({"agent_step": ModelChoice(NamedModel(self.writer, "fake:writer"))}),
        )

    def respond(self, messages: list[BaseMessage]) -> Any:
        if SECTION.search(human(messages)) is None:
            return self.outlines.pop(0)
        return draft_call()

    async def doc_turn(self, supervisor: Any, message: str, *, context: RunContext | None = None,
                       answer: AppAnswer | None = None) -> Turn:
        return await self.turn(supervisor, message, context=context or self.context, build=self.writing, answer=answer)

    async def outlined(self, model: Model) -> tuple[Any, Turn, str]:
        """A supervisor and the turn that started a document run paused on its outline, with a run to draw on."""
        evidence = await seed(self.context)
        self.outlines.append(outline_call("Ozone report", ("Summary", [evidence], "Lead with the peak."), ("Notes", [], "")))
        model.script.extend([tool_call("write_document", {"request": REQUEST}), answer("Here is the outline.")])
        supervisor = self.supervisor(model)
        turn = await self.doc_turn(supervisor, REQUEST)
        [result] = turn.results
        self.assertEqual(result.status, "needs_input", result.reason)
        return supervisor, turn, result.trace_id


class WriteDocumentToolTests(DocumentCase):
    async def test_the_outline_question_reaches_the_user_with_the_outline(self):
        model = Model(script=[])
        _, turn, run_id = await self.outlined(model)

        view = last_tool(model, 1)
        self.assertEqual(view["run_id"], run_id)
        self.assertEqual(view["question"]["outline"]["title"], "Ozone report")
        assert turn.question is not None
        self.assertEqual((turn.question["step"], turn.question["kind"]), (OUTLINE_STEP, "pick_one"))
        self.assertEqual(turn.variable_choice, {
            "run_id": run_id, "prompt": OUTLINE_PROMPT, "options": [WRITE_IT], "step": OUTLINE_STEP,
            "kind": "pick_one", "question": OUTLINE_PROMPT,
        })
        self.assertIn(
            "Outline: Ozone report\n1. Summary (1 result)\n2. Notes (no results)\n"
            f"Question: {OUTLINE_PROMPT}\nOptions: {WRITE_IT}",
            turn.text,
        )
        self.assertTrue(turn.text.startswith("Here is the outline."), turn.text)

    async def test_without_a_desk_or_anything_to_draw_on_it_is_refused(self):
        await seed(self.f.context)
        model = Model(script=[tool_call("write_document", {"request": REQUEST}), answer("I cannot.")])
        turn = await self.doc_turn(self.supervisor(model), REQUEST, context=self.f.context)
        self.assertEqual(last_tool(model), {"status": "refused", "reason": NO_DESK})
        self.assertEqual(turn.results, ())

        other = dataclasses.replace(self.context, identity=dataclasses.replace(self.context.identity, conversation_id="conv-9"))
        model = Model(script=[tool_call("write_document", {"request": REQUEST}), answer("Nothing yet.")])
        await self.doc_turn(self.supervisor(model), REQUEST, context=other)
        self.assertEqual(last_tool(model), {"status": "refused", "reason": NOTHING_TO_WRITE})
        self.assertEqual(self.writer.calls, 0)

    async def test_a_bad_request_and_a_second_report_in_one_turn_are_refused(self):
        await seed(self.context)
        self.outlines.append(outline_call("Ozone report", ("Summary", [], "")))
        model = Model(script=[
            tool_call("write_document", {"request": "  "}),
            tool_call("write_document", {"request": REQUEST}),
            tool_call("write_document", {"request": REQUEST}),
            answer("Done."),
        ])
        turn = await self.doc_turn(self.supervisor(model), REQUEST)
        self.assertEqual(last_tool(model, 1), {"status": "refused", "reason": DOCUMENT_REQUEST})
        self.assertEqual(last_tool(model), {"status": "refused", "reason": ONE_DOCUMENT})
        self.assertEqual(len(turn.results), 1)


class ResumeTests(DocumentCase):
    async def test_the_ledger_shows_the_waiting_run_and_resume_run_writes_it(self):
        model = Model(script=[])
        supervisor, _, run_id = await self.outlined(model)
        calls = model.calls
        model.script.extend([tool_call("resume_run", {"run_id": run_id, "answer": "Write it"}), answer("It is written.")])
        turn = await self.doc_turn(supervisor, "Looks good, write it.")

        ledger = ledger_text(model.received[calls])
        self.assertIn(f"- {run_id} needs_input, Exploratory document run:", ledger)
        self.assertIn(DOCUMENT_ADVICE.format(run_id=run_id, write=WRITE_IT), ledger)
        self.assertIn('Outline "Ozone report": 1. Summary (runs ', ledger)
        self.assertIn("2. Notes (no runs)", ledger)
        [result] = turn.results
        self.assertEqual((result.status, result.documents), ("done", ("doc_1",)), result.reason)
        self.assertEqual(last_tool(model)["documents"], ["doc_1"])
        self.assertIn("Gaps:\n- Section \"Notes\": No results were chosen for this section.", turn.text)
        self.assertIsNone(turn.question)

        # The next turn's ledger lists the document by its title.
        model.script.append(answer("Anything else?"))
        await self.doc_turn(supervisor, "Thanks.")
        self.assertIn(f'Documents written:\n- doc_1: "Ozone report" (run {run_id})', ledger_text(model.received[-1]))

    async def test_changes_through_resume_run_revise_the_outline(self):
        model = Model(script=[])
        supervisor, _, run_id = await self.outlined(model)
        self.outlines.append(outline_call("Ozone report", ("Summary", [], ""), ("Monitors", [], "")))
        model.script.extend([
            tool_call("resume_run", {"run_id": run_id, "answer": "Add a monitors section."}), answer("Revised."),
        ])
        turn = await self.doc_turn(supervisor, "Add a monitors section.")
        [result] = turn.results
        self.assertEqual(result.status, "needs_input", result.reason)
        self.assertIn("2. Monitors (no results)", turn.text)
        self.assertEqual(self.desk.calls, [])

    async def test_an_answer_from_the_app_resumes_the_document_run_before_any_model_call(self):
        model = Model(script=[])
        supervisor, _, run_id = await self.outlined(model)
        calls = model.calls
        model.script.append(answer("The report is written."))
        turn = await self.doc_turn(supervisor, WRITE_IT, answer=AppAnswer(run_id=run_id, step=OUTLINE_STEP, value=WRITE_IT))

        self.assertEqual(model.calls, calls + 1)
        sent = model.received[-1]
        call = next(m for m in reversed(sent) if isinstance(m, AIMessage) and m.tool_calls)
        self.assertEqual(call.tool_calls[0]["args"], {"run_id": run_id, "answer": WRITE_IT})
        [result] = turn.results
        self.assertEqual((result.trace_id, result.status, result.documents), (run_id, "done", ("doc_1",)))

    async def test_an_answer_from_the_app_that_does_not_fit_is_refused_without_a_model_call(self):
        model = Model(script=[])
        supervisor, asked, run_id = await self.outlined(model)
        calls = model.calls
        turn = await self.doc_turn(supervisor, "7", answer=AppAnswer(run_id=run_id, step=OUTLINE_STEP, value=7))
        self.assertEqual(model.calls, calls)
        self.assertTrue(turn.text.startswith(BAD_REPLY), turn.text)
        self.assertIn("Outline: Ozone report", turn.text)
        self.assertEqual(turn.question, asked.question)

        gone = await self.doc_turn(supervisor, WRITE_IT, answer=AppAnswer(run_id=run_id, step="days", value=WRITE_IT))
        self.assertTrue(gone.text.startswith(ANSWER_GONE), gone.text)
        self.assertEqual(self.desk.calls, [])


class CancelTests(DocumentCase):
    async def test_cancel_run_drops_a_paused_document_run(self):
        model = Model(script=[])
        supervisor, _, run_id = await self.outlined(model)
        model.script.extend([tool_call("cancel_run", {"run_id": run_id}), answer("Dropped.")])
        turn = await self.doc_turn(supervisor, "Never mind the report.")
        [result] = turn.results
        self.assertEqual((result.trace_id, result.status), (run_id, "cancelled"))

    async def test_the_app_cancels_or_expires_a_paused_document_run(self):
        model = Model(script=[])
        supervisor, _, run_id = await self.outlined(model)
        result = await supervisor.cancel_paused_run(self.context, self.writing, run_id)
        self.assertEqual((result.status, result.question), ("cancelled", None))

        model = Model(script=[])
        supervisor, _, expiring = await self.outlined(model)
        clock = self.context.clock
        clock._now += datetime.timedelta(days=31)  # type: ignore[attr-defined]
        await supervisor.expire(self.context, self.writing)
        saved = await self.f.stores.results.get("user-a", expiring)
        self.assertEqual((saved.status, saved.reason), ("cancelled", EXPIRED_REASON))
        self.assertEqual(self.desk.calls, [])


class LedgerAndAnswerTests(DocumentCase):
    async def test_documents_are_listed_by_title_and_a_missing_title_by_id(self):
        run = await seed(self.context)
        document_run = Result(status="done", mode=Mode.exploratory(), trace_id=run, documents=("doc_1", "doc_9"))
        self.desk.titles["doc_1"] = "Ozone report"
        await self.f.stores.results.put("user-a", document_run)
        ledger = await build_ledger(self.context)
        self.assertEqual(ledger.documents, (
            LedgerDocument(id="doc_1", title="Ozone report", run_id=run),
            LedgerDocument(id="doc_9", title=None, run_id=run),
        ))
        rendered = render_ledger(ledger)
        self.assertIn(f'Documents written:\n- doc_1: "Ozone report" (run {run})\n- doc_9: untitled (run {run})', rendered)

    def test_an_outline_question_is_shown_with_its_sections_before_the_question_line(self):
        run_id = "run_" + "a" * 32
        question = {
            "run_id": run_id, "step": OUTLINE_STEP, "kind": "pick_one", "question": OUTLINE_PROMPT,
            "prompt": OUTLINE_PROMPT, "options": [WRITE_IT],
            "outline": {"title": "Ozone  report", "sections": [
                {"title": "Summary", "run_ids": ["run_" + "b" * 32, "run_" + "c" * 32], "guidance": ""},
                {"title": "Notes", "run_ids": [], "guidance": ""},
            ]},
        }
        result = Result(status="needs_input", mode=Mode.exploratory(), trace_id=run_id, question=question)
        self.assertEqual(appended([result]), "\n".join([
            "Outline: Ozone report", "1. Summary (2 results)", "2. Notes (no results)",
            f"Question: {OUTLINE_PROMPT}", f"Options: {WRITE_IT}",
        ]))
