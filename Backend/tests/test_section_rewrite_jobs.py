"""Rewrites in the background: the agent fetches a comment's data, waiting runs are continued, a question stops it."""
from __future__ import annotations

import asyncio
import datetime
import os
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

TESTS_DIR = os.path.dirname(__file__)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from harness_chat_helpers import make_chat, make_turn  # noqa: E402
from tests.test_documents_checks import FakeReader, para, text  # noqa: E402
from tta_backend.documents.model import RewriteBusy  # noqa: E402
from tta_backend.documents.nodes import SectionBody  # noqa: E402
from tta_backend.documents.service import DocumentService  # noqa: E402
from tta_backend.documents.store import InMemoryDocumentStore  # noqa: E402
from tta_backend.harness.results import Mode, Result  # noqa: E402
from tta_backend.harness.supervisor.supervisor import AppAnswer  # noqa: E402
from tta_backend.harness.trace import Run, new_run_id  # noqa: E402
from tta_backend.harness.writing.rewrite import Rewritten  # noqa: E402
from tta_backend.infrastructure.llm_usage import current_charge  # noqa: E402
from tta_backend.services import section_rewrite  # noqa: E402
from tta_backend.services.section_rewrite import RewriteJobs, RewriteRefusedNow  # noqa: E402

USER = "user-a"
CONVERSATION = "thread-9"
START = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
QUESTION = {"kind": "pick_one", "step": "pick", "question": "Which monitors?", "options": ["All", "Urban"]}


class FakeSupervisor:
    """Starts scripted runs when asked for data; continues and answers them as a test says."""

    def __init__(self) -> None:
        self.chat: Any = None
        self.to_start: list[tuple[str, dict[str, Any] | None]] = []
        self.to_read: list[str] = []
        self.states: dict[str, str] = {}
        self.messages: list[tuple[str, str | None, bool]] = []
        self.charges: list[tuple[str, str]] = []
        self.answers: list[AppAnswer] = []
        self.continued: list[str] = []
        self.answer_refusal: str | None = None
        self.turn_status = "answered"
        self.gate: asyncio.Event | None = None

    async def put(self, run_id: str, status: str, question: dict[str, Any] | None = None) -> Result:
        traces = self.chat.stores.traces
        try:
            await traces.get_run(USER, run_id)
        except Exception:
            await traces.start_run(Run(
                id=run_id, user_id=USER, conversation_id=CONVERSATION, mode=Mode.validated("aqs_map", 1), started=START,
            ))
        if status != "running":
            await traces.finish_run(USER, run_id, status, START)
        result = Result(
            status=status, mode=Mode.validated("aqs_map", 1), trace_id=run_id,
            question={**question, "run_id": run_id} if question else None,
            reason="no granules" if status == "failed" else None,
        )
        await self.chat.stores.results.put(USER, result)
        return result

    async def turn(self, context, build_env, earthdata, message, answer=None, resume=None, *, thread=None, gathering=False):
        self.messages.append((message, thread, gathering))
        self.charges.append(current_charge())
        if self.gate is not None:
            await self.gate.wait()
        results = [await self.put(new_run_id(), status, question) for status, question in self.to_start]
        recalled = tuple([await self.put(new_run_id(), status) for status in self.to_read])
        return make_turn("Started.", results=tuple(results), recalled=recalled, status=self.turn_status)

    async def job_states(self, context, earthdata):
        return dict(self.states)

    async def continue_ready(self, context, build_env, run_id):
        self.continued.append(run_id)
        self.states.pop(run_id, None)
        return await self.put(run_id, "done")

    async def answer_run(self, context, build_env, answer):
        self.answers.append(answer)
        if self.answer_refusal is not None:
            return self.answer_refusal
        return await self.put(answer.run_id, "done")


class RewriteJobsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = InMemoryDocumentStore()
        self.service = DocumentService(self.store, FakeReader())
        self.supervisor = FakeSupervisor()
        self.chat = make_chat(self.supervisor, tmp.name, documents=(self.service, self.store))
        self.supervisor.chat = self.chat
        self.jobs = RewriteJobs(self.chat, poll_seconds=0.01, heartbeat_seconds=0.01)
        self.addAsyncCleanup(self.jobs.close)
        self.source_run = "run_" + "2" * 32
        await self.chat.stores.traces.start_run(Run(
            id=self.source_run, user_id=USER, conversation_id=CONVERSATION, mode=Mode.exploratory(), started=START,
        ))
        self.document = await self.service.create_document(USER, "Smoke report")
        section = await self.service.add_section(USER, self.document.id, key="s1", title="Smoke map")
        await self.store.add_revision(
            USER, section.id, body=SectionBody(content=(para(text("Smoke over New Jersey.")),)), base_version=0,
            author_kind="writer", run_ids=(self.source_run,),
        )
        self.section_id = section.id
        self.comment = await self.service.add_comment(USER, section.id, body="Make the smoke map for the full U.S.")
        self.made = Rewritten(run_id="run_" + "1" * 32, suggestion_id="rev_" + "1" * 32)
        self.rewrite = self.enterContext(
            mock.patch.object(section_rewrite, "rewrite_section", mock.AsyncMock(return_value=self.made)),
        )

    async def settled(self, rewrite_id: str, statuses: tuple[str, ...] = ("done", "failed", "cancelled", "asking")):
        for _ in range(500):
            job = await self.store.get_rewrite(USER, rewrite_id)
            if job.status in statuses:
                return job
            await asyncio.sleep(0.01)
        self.fail(f"the rewrite stayed {job.status}")

    async def test_the_agent_fetches_the_comments_data_and_the_writer_draws_on_it(self):
        self.supervisor.to_start = [("done", None)]
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        self.assertEqual(job.status, "fetching")
        done = await self.settled(job.id)

        self.assertEqual((done.status, done.suggestion_id, done.reason), ("done", self.made.suggestion_id, None))
        [(message, thread, gathering)] = self.supervisor.messages
        self.assertEqual((thread, gathering), (f"rewrite/{job.id}", True))
        self.assertEqual(self.supervisor.charges, [("rewrite", "unknown")])
        self.assertIn("Comment:\nMake the smoke map for the full U.S.", message)
        self.assertIn("Smoke over New Jersey.", message)
        self.assertIn("Section: Smoke map", message)
        context, _, ask = self.rewrite.await_args.args
        self.assertEqual((context.identity.user_id, context.identity.conversation_id), (USER, CONVERSATION))
        self.assertEqual((ask.run_ids, ask.unavailable, ask.comment_id), (done.run_ids, (), self.comment.id))
        self.assertEqual(len(done.run_ids), 1)

    async def test_a_finished_run_the_agent_only_read_back_is_drawn_on_too(self):
        self.supervisor.to_read = ["done", "failed"]
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        done = await self.settled(job.id)
        ask = self.rewrite.await_args.args[2]
        self.assertEqual((len(ask.run_ids), ask.unavailable), (1, ()))
        read = await self.chat.stores.results.get(USER, ask.run_ids[0])
        self.assertEqual((read.status, done.status), ("done", "done"))

    async def test_waiting_runs_are_continued_once_their_jobs_are_ready(self):
        self.supervisor.to_start = [("waiting", None)]
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        waiting = await self.settled(job.id, ("waiting",))
        [run_id] = waiting.run_ids
        self.supervisor.states[run_id] = "running"
        await asyncio.sleep(0.05)
        self.assertEqual((await self.store.get_rewrite(USER, job.id)).status, "waiting")
        self.supervisor.states[run_id] = "ready"
        done = await self.settled(job.id)
        self.assertEqual((done.status, self.supervisor.continued), ("done", [run_id]))
        self.assertEqual(self.rewrite.await_args.args[2].unavailable, ())

    async def test_runs_still_waiting_when_the_wait_runs_out_are_written_around(self):
        self.jobs = RewriteJobs(self.chat, poll_seconds=0.01, wait_limit=datetime.timedelta(0))
        self.addAsyncCleanup(self.jobs.close)
        self.supervisor.to_start = [("waiting", None), ("failed", None)]
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        done = await self.settled(job.id)
        unavailable = self.rewrite.await_args.args[2].unavailable
        self.assertEqual(unavailable, (
            f"The aqs_map run: {section_rewrite.TIMED_OUT}", "The aqs_map run: no granules",
        ))
        self.assertEqual(done.reason, " ".join(f"{line}." for line in unavailable))

    async def test_a_question_stops_the_rewrite_until_it_is_answered(self):
        self.supervisor.to_start = [("needs_input", QUESTION)]
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        asking = await self.settled(job.id)
        self.assertEqual(asking.status, "asking")
        [run_id] = asking.run_ids
        self.assertEqual(asking.question, {**QUESTION, "run_id": run_id})
        self.rewrite.assert_not_awaited()

        with self.assertRaises(RewriteRefusedNow):
            await self.jobs.answer(USER, self.document.id, job.id, AppAnswer(run_id=run_id, step="other", value="All"))
        answered = await self.jobs.answer(USER, self.document.id, job.id, AppAnswer(run_id=run_id, step="pick", value="All"))
        self.assertEqual(answered.status, "waiting")
        done = await self.settled(job.id, ("done", "failed"))
        self.assertEqual(done.status, "done")
        self.assertEqual(self.supervisor.answers, [AppAnswer(run_id=run_id, step="pick", value="All")])
        self.assertEqual(len(self.supervisor.messages), 1)

    async def test_two_answers_at_once_continue_the_rewrite_once(self):
        self.supervisor.to_start = [("needs_input", QUESTION)]
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        asking = await self.settled(job.id)
        answer = AppAnswer(run_id=asking.run_ids[0], step="pick", value="All")
        outcomes = await asyncio.gather(
            self.jobs.answer(USER, self.document.id, job.id, answer),
            self.jobs.answer(USER, self.document.id, job.id, answer),
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(o, RewriteRefusedNow) for o in outcomes), 1)
        self.assertEqual((await self.settled(job.id, ("done", "failed"))).status, "done")
        self.assertEqual(self.supervisor.answers, [answer])

    async def test_an_answer_the_run_refuses_asks_again_with_why(self):
        self.supervisor.to_start = [("needs_input", QUESTION)]
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        asking = await self.settled(job.id)
        self.supervisor.answer_refusal = "Pick one of the options."
        answer = AppAnswer(run_id=asking.run_ids[0], step="pick", value="Rural")
        await self.jobs.answer(USER, self.document.id, job.id, answer)
        again = await self.settled(job.id, ("asking",))
        self.assertEqual((again.question, again.reason), (asking.question, "Pick one of the options."))

    async def test_a_comment_that_needs_no_data_is_written_from_the_sections_results(self):
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        done = await self.settled(job.id)
        self.assertEqual((done.status, done.run_ids), ("done", ()))
        self.assertEqual(self.rewrite.await_args.args[2].run_ids, ())

    async def test_a_rewrite_without_fetching_goes_straight_to_the_writer(self):
        gate = asyncio.Event()
        writing_seen: list[str] = []

        async def write(context: Any, build_env: Any, ask: Any) -> Rewritten:
            writing_seen.append((await self.store.get_rewrite(USER, job.id)).status)
            await gate.wait()
            return self.made

        self.rewrite.side_effect = write
        job = await self.jobs.start(USER, self.document.id, self.comment.id, fetch=False)
        self.assertEqual(job.status, "writing")
        self.assertEqual((await self.store.get_rewrite(USER, job.id)).status, "writing")
        gate.set()
        done = await self.settled(job.id)

        self.assertEqual((done.status, done.suggestion_id, done.reason, done.run_ids), ("done", self.made.suggestion_id, None, ()))
        self.assertEqual(writing_seen, ["writing"])
        self.assertEqual(self.supervisor.messages, [])
        context, _, ask = self.rewrite.await_args.args
        self.assertEqual((context.identity.conversation_id, ask.comment_id, ask.comment), (CONVERSATION, self.comment.id, self.comment.body))
        self.assertEqual((ask.run_ids, ask.unavailable), ((), ()))

    async def test_a_rewrite_without_fetching_needs_no_supervisor_that_fetches(self):
        self.chat.supervisor = object()
        job = await self.jobs.start(USER, self.document.id, self.comment.id, fetch=False)
        self.assertEqual((await self.settled(job.id)).status, "done")
        with self.assertRaises(section_rewrite.RewriteUnavailable):
            await self.jobs.start(USER, self.document.id, self.comment.id)

    async def test_a_writer_that_makes_no_suggestion_without_fetching_fails_with_its_reason(self):
        self.rewrite.return_value = Rewritten(run_id="run_" + "1" * 32, suggestion_id=None, reason="Refused twice.")
        job = await self.jobs.start(USER, self.document.id, self.comment.id, fetch=False)
        done = await self.settled(job.id)
        self.assertEqual((done.status, done.reason), ("failed", "Refused twice."))
        self.assertEqual(self.supervisor.messages, [])

    async def test_an_agent_that_fails_is_noted_and_the_section_still_rewritten(self):
        self.supervisor.turn_status = "failed"
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        done = await self.settled(job.id)
        self.assertEqual(self.rewrite.await_args.args[2].unavailable, (section_rewrite.NOTHING_FETCHED,))
        self.assertEqual(done.status, "done")

    async def test_a_writer_that_makes_no_suggestion_fails_the_rewrite_with_its_reason(self):
        self.rewrite.return_value = Rewritten(run_id="run_" + "1" * 32, suggestion_id=None, reason="Refused twice.")
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        done = await self.settled(job.id)
        self.assertEqual((done.status, done.reason), ("failed", "Refused twice."))

    async def test_one_rewrite_at_a_time_and_cancel_stops_it(self):
        self.supervisor.gate = asyncio.Event()
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        other = await self.service.add_comment(USER, self.section_id, body="Shorter.")
        with self.assertRaises(RewriteBusy):
            await self.jobs.start(USER, self.document.id, other.id)
        cancelled = await self.jobs.cancel(USER, self.document.id, job.id)
        self.assertEqual(cancelled.status, "cancelled")
        await asyncio.sleep(0.05)
        self.assertEqual((await self.store.get_rewrite(USER, job.id)).status, "cancelled")
        self.rewrite.assert_not_awaited()
        with self.assertRaises(RewriteRefusedNow):
            await self.jobs.cancel(USER, self.document.id, job.id)
        self.assertEqual((await self.jobs.start(USER, self.document.id, other.id)).status, "fetching")

    async def test_another_users_comment_or_rewrite_is_gone(self):
        job = await self.jobs.start(USER, self.document.id, self.comment.id)
        await self.settled(job.id)
        with self.assertRaises(section_rewrite.CommentGone):
            await self.jobs.start("user-b", self.document.id, self.comment.id)
        with self.assertRaises(section_rewrite.CommentGone):
            await self.jobs.cancel("user-b", self.document.id, job.id)
        with self.assertRaises(section_rewrite.CommentGone):
            await self.jobs.start(USER, "doc_" + "0" * 32, self.comment.id)

    async def test_a_resolved_comment_and_a_document_no_chat_holds_are_refused(self):
        await self.service.resolve_comment(USER, self.comment.id)
        with self.assertRaises(RewriteRefusedNow) as caught:
            await self.jobs.start(USER, self.document.id, self.comment.id)
        self.assertEqual(caught.exception.reason, section_rewrite.RESOLVED)
        fresh = await self.service.add_comment(USER, self.section_id, body="Again.")
        await self.chat.stores.traces.delete_conversation(USER, CONVERSATION)
        job = await self.jobs.start(USER, self.document.id, fresh.id)
        self.assertEqual((job.status, job.reason), ("failed", section_rewrite.NO_CONVERSATION))

    async def test_a_rewrite_whose_process_went_quiet_is_failed_when_listed(self):
        # Started by a process that has gone: no task works on it.
        job = await self.store.start_rewrite(USER, self.comment.id)
        self.assertEqual([j.status for j in await self.jobs.rewrites(USER, self.document.id)], ["fetching"])
        later = datetime.datetime.now(datetime.UTC) + section_rewrite.STALE_AFTER + datetime.timedelta(seconds=1)
        with mock.patch.object(section_rewrite, "_utcnow", return_value=later):
            [listed] = await self.jobs.rewrites(USER, self.document.id)
        self.assertEqual((listed.id, listed.status, listed.reason), (job.id, "failed", section_rewrite.GONE))


if __name__ == "__main__":
    unittest.main()
