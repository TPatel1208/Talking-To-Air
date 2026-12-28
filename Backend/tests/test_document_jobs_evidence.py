"""Evidence steps on the real workflow runner: every state a claimed step's run can be found in."""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import datetime
import inspect
import tempfile
import unittest
from typing import Any
from unittest import mock

from tests.document_jobs_helpers import (
    CREDENTIALS,
    FETCH_INPUTS,
    FETCH_STEP,
    INPUTS,
    SPECS,
    USER,
    Death,
    Dying,
    Engine,
    Places,
    evidence,
    spec,
)
from tests.test_document_jobs_end_to_end_postgres import MEAN
from tta_backend.document_jobs.evidence import (
    BAD_INPUTS,
    GAVE_UP,
    GIVE_UP_AFTER,
    NO_WORKFLOW,
    RESTART_AFTER,
    TOO_MANY,
    EvidenceRequest,
    cancel_run,
    check_interval,
    evidence_request,
)
from tta_backend.document_jobs.model import Claim, ClaimLost, JobStep, StepOutcome, document_conversation, question_key
from tta_backend.document_jobs.worker import Worker
from tta_backend.harness.results import Result
from tta_backend.harness.testing import FakeToolError
from tta_backend.harness.trace import new_run_id
from tta_backend.infrastructure.llm_usage import current_charge
from tta_backend.utils.streaming import current_user_id, get_call_budget


class EvidenceCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = Engine(tmp.name)

    async def assert_one_finished_run(self, step: JobStep, *, submitted: int = 1) -> None:
        """The step is done on its own run, whose result is saved, with no run left open."""
        self.assertEqual((step.status, step.reason), ("done", None))
        assert step.run_id is not None
        self.assertEqual((await self.engine.stores.results.get(USER, step.run_id)).status, "done")
        statuses = {run.id: run.status for run in await self.engine.runs()}
        self.assertEqual(statuses.pop(step.run_id), "done")
        self.assertLessEqual(set(statuses), set(step.past_run_ids))
        self.assertLessEqual(set(statuses.values()), {"cancelled", "done"})
        self.assertEqual(len(self.engine.provider.jobs), submitted)


class ShapeTests(EvidenceCase):
    def test_a_request_names_a_workflow_its_version_and_its_inputs(self) -> None:
        self.assertEqual(evidence_request(evidence("map", {"a": 1})), EvidenceRequest("map", 1, {"a": 1}))
        good = evidence()
        for bad in (
            {}, {**good, "extra": 1}, {**good, "workflow": " "}, {**good, "workflow": 3}, {**good, "version": "1"},
            {**good, "version": True}, {**good, "version": 0}, {**good, "inputs": None}, {**good, "inputs": []},
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(evidence_request(bad))

    def test_checks_start_fifteen_seconds_apart_and_slow_to_five_minutes(self) -> None:
        waited = datetime.timedelta(0)
        gaps: list[float] = []
        while waited < datetime.timedelta(hours=1):
            gap = check_interval(waited)
            gaps.append(gap.total_seconds())
            waited += gap
        self.assertEqual((gaps[0], gaps[-1]), (15, 300))
        self.assertEqual(gaps, sorted(gaps))

    async def test_a_wrong_shape_is_a_gap(self) -> None:
        await self.engine.create(step_inputs={"workflow": "fetch"})
        _, step = await self.engine.carry()
        self.assertEqual((step.status, step.reason, step.run_id), ("gap", BAD_INPUTS, None))

    async def test_a_workflow_that_is_not_there_is_a_gap_naming_it(self) -> None:
        await self.engine.create("trajectories")
        _, step = await self.engine.carry()
        self.assertEqual((step.status, step.reason), ("gap", NO_WORKFLOW.format(name="trajectories", version=1)))
        self.assertEqual(await self.engine.runs(), [])


class RunningTests(EvidenceCase):
    async def test_a_step_runs_its_workflow_in_the_documents_conversation_and_is_done(self) -> None:
        await self.engine.create()
        seen: list[Any] = []
        start = self.engine.stores.traces.start_run

        async def start_run(run: Any) -> None:
            # Saved on the step before the run exists.
            seen.append(((await self.engine.step()).run_id == run.id, current_user_id(), current_charge()[0]))
            await start(run)

        with mock.patch.object(self.engine.stores.traces, "start_run", start_run):
            _, step = await self.engine.carry()
        await self.assert_one_finished_run(step)
        self.assertEqual(seen, [(True, USER, "document_job")])
        self.assertEqual(step.attempts, 0)

    async def test_a_download_still_running_leaves_the_step_waiting_until_it_is_ready(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        _, step = await engine.carry()
        run_id = step.run_id
        self.assertEqual(step.status, "waiting")
        self.assertEqual(step.next_check_at, engine.clock.now() + datetime.timedelta(seconds=15))

        await engine.due()
        before = engine.provider.checks
        _, step = await engine.carry()
        self.assertEqual((step.status, step.run_id, engine.provider.checks - before), ("waiting", run_id, 1))

        engine.provider.state = "ready"
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual(step.run_id, run_id)
        await self.assert_one_finished_run(step)

    async def test_a_failed_download_is_requested_again_by_its_run(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        engine.provider.state = "failed"
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual(step.status, "waiting")
        engine.provider.state = "ready"
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.past_run_ids), ("done", ()))
        self.assertGreater(len(engine.provider.jobs), 1)

    async def test_a_run_paused_by_an_outage_is_resumed_with_no_job_to_ask_about(self) -> None:
        engine = self.engine
        engine.provider.down = "provider_unavailable"
        await engine.create()
        _, step = await engine.carry()
        run_id = step.run_id
        self.assertEqual(step.status, "waiting")
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.run_id), ("waiting", run_id))
        engine.provider.down = None
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual(step.run_id, run_id)
        await self.assert_one_finished_run(step)

    async def test_a_status_call_that_fails_leaves_the_step_waiting(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        for error in (FakeToolError("provider_unavailable"), RuntimeError("secret-text")):
            with self.subTest(error=type(error).__name__):
                engine.provider.status_error = error
                await engine.due()
                with mock.patch.object(engine.chat.runner, "resume") as resume:
                    _, step = await engine.carry()
                self.assertEqual((step.status, step.reason), ("waiting", None))
                resume.assert_not_called()

    async def test_a_download_not_ready_after_three_days_is_a_gap_and_its_run_is_cancelled(self) -> None:
        for state in ("running", "failed"):
            with self.subTest(state=state):
                engine = self.engine = Engine(self.engine.root)
                engine.provider.state = "running"
                await engine.create()
                await engine.carry()
                engine.clock.advance(days=3)
                _, step = await engine.carry()
                self.assertEqual(step.status, "waiting")
                engine.provider.state = state
                await engine.due()
                _, step = await engine.carry()
                self.assertEqual((step.status, step.reason, len(engine.provider.jobs)), ("gap", GAVE_UP, 1))
                self.assertEqual(await engine.run_status(step.run_id), "cancelled")

    async def test_a_download_found_ready_after_three_days_is_still_used(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        engine.clock.advance(days=5)
        engine.provider.state = "ready"
        _, step = await engine.carry()
        await self.assert_one_finished_run(step)

    async def test_a_run_that_found_nothing_or_failed_is_a_gap_with_its_reason(self) -> None:
        for status in ("insufficient_evidence", "failed"):
            with self.subTest(status=status):
                engine = self.engine = Engine(self.engine.root)
                engine.provider.days_with_data = set()
                await engine.create(inputs=None if status == "insufficient_evidence" else {**INPUTS, "quantity": "none"})
                _, step = await engine.carry()
                result = await engine.stores.results.get(USER, step.run_id or "")
                self.assertEqual((result.status, step.status, step.reason), (status, "gap", result.reason))


class QuestionTests(EvidenceCase):
    async def asking(self, name: str = "first") -> JobStep:
        step = await self.engine.step()
        self.assertEqual(step.status, "asking")
        assert step.question is not None
        self.assertEqual((step.question["run_id"], step.question["step"]), (step.run_id, name))
        self.assertIsNone(step.next_check_at)
        return step

    async def answer(self, value: Any) -> None:
        step = await self.engine.step()
        await self.engine.store.answer_step(
            USER, step.job_id, step.id, value, run_id=step.run_id or "", asked=question_key(step.question or {}),
            now=self.engine.clock.now(),
        )

    async def test_each_question_is_asked_and_its_answer_continues_the_run(self) -> None:
        await self.engine.create("ask-twice")
        await self.engine.carry()
        first = await self.asking()
        self.assertIsNone(first.reason)
        await self.answer("one")
        await self.engine.carry()
        self.assertEqual((await self.asking("second")).run_id, first.run_id)
        await self.answer("New Jersey")
        _, step = await self.engine.carry()
        await self.assert_one_finished_run(step, submitted=0)

    async def test_a_refused_answer_asks_again_with_why(self) -> None:
        await self.engine.create("ask-twice")
        await self.engine.carry()
        question = (await self.asking()).question
        for value in ("", None):
            with self.subTest(value=value):
                await self.answer(value)
                await self.engine.carry()
                again = await self.asking()
                self.assertEqual(again.question, question)
                self.assertTrue(again.reason)

    async def test_an_answer_is_never_given_to_a_later_question(self) -> None:
        engine = self.engine
        await engine.create("ask-twice")
        await engine.carry()
        await self.answer("one")
        # The run took the answer and asked its second question; the worker died before saying so.
        await engine.handler()(await engine.claim())
        engine.lapse()
        await engine.carry()
        await self.asking("second")

    async def test_an_answer_not_used_yet_survives_a_workers_death(self) -> None:
        engine = self.engine
        await engine.create("ask-twice")
        await engine.carry()
        await self.answer("one")
        await engine.claim()
        engine.lapse()
        await engine.carry()
        await self.asking("second")

    async def test_a_question_about_the_inputs_is_a_gap(self) -> None:
        await self.engine.create(inputs={"quantity": "NO2"})
        _, step = await self.engine.carry()
        self.assertEqual(step.status, "gap")
        self.assertIn("Which area?", step.reason or "")
        self.assertEqual(await self.engine.run_status(step.run_id), "cancelled")

    async def test_a_run_started_again_is_given_the_answers_it_had(self) -> None:
        engine = self.engine
        await engine.create("ask-twice")
        await engine.carry()
        await self.answer("one")
        await engine.carry()
        await self.answer("New Jersey")
        first = await engine.step()
        holding = asyncio.Event()
        worker = Worker(engine.store, {"evidence": engine.handler()}, now=engine.clock.now)
        with mock.patch("tests.document_jobs_helpers.FakePlaces.resolve", side_effect=LostRunTests.held(holding)):
            worker.start()
            await asyncio.wait_for(holding.wait(), 5)
            await worker.close()
        _, step = await engine.carry()
        self.assertEqual(step.past_run_ids, (first.run_id,))
        await self.assert_one_finished_run(step, submitted=0)

    async def test_a_question_asked_again_after_its_answer_goes_to_the_person(self) -> None:
        """A run that takes an answer and asks the same thing is given it once, not in a loop."""
        engine = self.engine
        await engine.create("ask-twice")
        await engine.carry()
        asked = await self.asking()
        await self.answer("one")
        stopped = await engine.stores.results.get(USER, asked.run_id or "")
        with mock.patch.object(engine.chat.runner, "resume", return_value=stopped) as resume:
            _, step = await engine.carry()
        self.assertEqual((resume.call_count, step.status, step.question), (1, "asking", asked.question))
        self.assertEqual(step.answers, {})


class ConnectorTests(EvidenceCase):
    CONNECT = {"kind": "connect", "connector": "earthdata"}

    async def test_a_missing_connector_is_asked_for_until_it_is_there(self) -> None:
        engine = self.engine
        engine.credentials.clear()
        await engine.create()
        _, first = await engine.carry()
        self.assertEqual((first.status, first.question), ("asking", self.CONNECT))
        self.assertEqual(first.next_check_at, engine.clock.now() + datetime.timedelta(minutes=5))

        await engine.due()
        _, again = await engine.carry()
        self.assertEqual((again.status, again.question, again.run_id), ("asking", self.CONNECT, first.run_id))
        self.assertEqual(len(await engine.runs()), 1)

        engine.credentials.update(CREDENTIALS)
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.past_run_ids, step.attempts), ((first.run_id,), 0))
        await self.assert_one_finished_run(step)

    async def test_a_rejected_connector_waits_for_a_person(self) -> None:
        self.engine.provider.down = "token_expired"
        await self.engine.create()
        _, step = await self.engine.carry()
        self.assertEqual((step.status, step.question, step.next_check_at), ("asking", self.CONNECT, None))
        self.assertIn("expired", step.reason or "")

    async def test_a_connector_rejected_once_connected_does_not_start_runs_in_a_loop(self) -> None:
        engine = self.engine
        engine.credentials.clear()
        await engine.create()
        await engine.carry()
        engine.credentials.update(CREDENTIALS)
        engine.provider.down = "token_invalid"
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.next_check_at, len(await engine.runs())), ("asking", None, 2))

    async def test_a_connector_lost_during_a_download_is_asked_for_and_the_run_goes_on(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        _, waiting = await engine.carry()
        engine.credentials.clear()
        engine.provider.status_error = FakeToolError("token_expired")
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.question), ("asking", self.CONNECT))
        engine.credentials.update(CREDENTIALS)
        engine.provider.status_error, engine.provider.state = None, "ready"
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual(step.run_id, waiting.run_id)
        await self.assert_one_finished_run(step)


    async def refused(self, category: str) -> JobStep:
        """The step after its provider refused the credential during a download."""
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        engine.provider.status_error = FakeToolError(category)
        await engine.due()
        _, step = await engine.carry()
        return step

    async def test_a_credential_refused_during_a_download_is_asked_for_and_not_tried_again(self) -> None:
        for category in ("token_expired", "token_invalid"):
            with self.subTest(category=category):
                engine = self.engine = Engine(self.engine.root)
                step = await self.refused(category)
                self.assertEqual(step.status, "asking")
                assert step.question is not None
                self.assertEqual({**step.question, "refused": None}, {**self.CONNECT, "refused": None})
                self.assertNotIn(CREDENTIALS["earthdata"], str(step))
                self.assertIn("Reconnect", step.reason or "")
                checks = engine.provider.checks
                for _ in range(3):
                    await engine.due()
                    _, again = await engine.carry()
                    self.assertEqual((again.question, again.reason), (step.question, step.reason))
                self.assertEqual((engine.provider.checks, len(await engine.runs())), (checks, 1))

                # Another that is refused too is asked about once; one that works lets the same run finish.
                engine.credentials.update({"earthdata": "another"})
                await engine.due()
                _, again = await engine.carry()
                self.assertEqual((again.status, engine.provider.checks), ("asking", checks + 1))
                self.assertNotEqual(again.question, step.question)
                engine.credentials.update({"earthdata": "a third"})
                engine.provider.status_error, engine.provider.state = None, "ready"
                await engine.due()
                _, done = await engine.carry()
                self.assertEqual(done.run_id, step.run_id)
                await self.assert_one_finished_run(done)

    async def test_a_license_not_accepted_waits_for_the_person_and_a_retry_uses_the_same_download(self) -> None:
        engine = self.engine
        step = await self.refused("eula_not_accepted")
        self.assertEqual((step.status, step.question, step.next_check_at), ("asking", self.CONNECT, None))
        engine.provider.status_error, engine.provider.state = None, "ready"
        await engine.store.retry_step(USER, step.job_id, step.id, now=engine.clock.now())
        _, done = await engine.carry()
        self.assertEqual((done.status, len(engine.provider.jobs)), ("done", 1))

    async def test_a_connector_there_again_is_used_however_the_step_was_claimed(self) -> None:
        for died in (False, True):
            with self.subTest(died=died):
                engine = self.engine = Engine(self.engine.root)
                engine.credentials.clear()
                await engine.create()
                await engine.carry()
                engine.credentials.update(CREDENTIALS)
                await engine.due()
                claim = await engine.claim()
                if died:
                    engine.lapse()
                else:
                    await engine.store.leave(claim, StepOutcome(status="pending"), now=engine.clock.now())
                _, step = await engine.carry()
                await self.assert_one_finished_run(step)

    async def test_a_run_that_failed_for_a_missing_connector_is_replaced_once_it_is_there(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        engine.credentials.clear()
        engine.provider.state = "ready"
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.question), ("asking", self.CONNECT))
        self.assertEqual(await engine.run_status(step.run_id), "failed")
        engine.credentials.update(CREDENTIALS)
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.attempts, len(engine.provider.jobs)), ("done", 0, 1))

    async def test_a_refusal_read_back_after_a_death_starts_no_run(self) -> None:
        engine = self.engine
        engine.provider.down = "token_expired"
        await engine.create()
        await engine.handler()(await engine.claim())
        engine.lapse()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.next_check_at, len(await engine.runs())), ("asking", None, 1))


class WaitTests(EvidenceCase):
    async def test_a_second_download_has_a_wait_of_its_own(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create("fetch-twice")
        _, first = await engine.carry()
        engine.clock.advance(days=2.9)
        engine.provider.states["job_1"] = "ready"
        _, second = await engine.carry()
        now = engine.clock.now()
        self.assertEqual((second.status, second.run_id, len(engine.provider.jobs)), ("waiting", first.run_id, 2))
        self.assertEqual((second.waiting_since, second.next_check_at), (now, now + datetime.timedelta(seconds=15)))
        # It has three days of its own, and no more.
        engine.clock.advance(days=2.9)
        _, step = await engine.carry()
        self.assertEqual((step.status, step.waiting_since), ("waiting", now))
        engine.clock.advance(days=0.2)
        _, step = await engine.carry()
        self.assertEqual((step.status, step.reason), ("gap", GAVE_UP))

    async def test_a_second_download_has_one_too_when_the_step_is_done_again(self) -> None:
        engine = self.engine
        await engine.create("fetch-twice")
        _, done = await engine.carry()
        self.assertEqual(done.status, "done")
        # Too long ago for its downloads to be used again.
        engine.clock.advance(days=5)
        await engine.store.retry_step(USER, done.job_id, done.id, now=engine.clock.now())
        engine.provider.state = "running"
        await engine.carry()
        engine.clock.advance(days=2)
        engine.provider.states.update(dict.fromkeys(engine.provider.jobs, "ready"))
        _, second = await engine.carry()
        self.assertEqual((second.status, second.waiting_since), ("waiting", engine.clock.now()))
        engine.clock.advance(days=2)
        engine.provider.state = "ready"
        _, step = await engine.carry()
        self.assertEqual((step.status, step.reason), ("done", None))

    async def test_a_second_download_begun_by_a_worker_that_died_has_one_too(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create("fetch-twice")
        await engine.carry()
        engine.clock.advance(days=2.9999)
        engine.provider.states["job_1"] = "ready"
        await engine.handler()(await engine.claim())
        engine.lapse()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.waiting_since), ("waiting", engine.clock.now()))

    async def test_a_download_that_fails_each_time_it_is_requested_ends(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        _, step = await engine.carry()
        began = step.waiting_since
        engine.provider.state = "failed"
        for _ in range(2000):
            if step.status != "waiting":
                break
            self.assertEqual(step.waiting_since, began)
            await engine.due()
            _, step = await engine.carry()
        self.assertEqual(step.status, "gap")
        self.assertGreater(len(engine.provider.jobs), 2)


class DeadWorkerTests(EvidenceCase):
    """What the next claim finds after a worker died, one test for each place it can have died."""

    async def test_before_the_run_id_was_saved(self) -> None:
        await self.engine.create()
        await self.engine.claim()
        self.engine.lapse()
        _, step = await self.engine.carry()
        self.assertEqual((step.attempts, step.past_run_ids), (1, ()))
        await self.assert_one_finished_run(step)

    async def test_before_the_run_started(self) -> None:
        engine = self.engine
        await engine.create()
        run_id = new_run_id()
        await engine.store.set_run(await engine.claim(), run_id, now=engine.clock.now())
        engine.lapse()
        _, step = await engine.carry()
        self.assertEqual((step.run_id, step.past_run_ids, step.attempts), (run_id, (), 1))
        await self.assert_one_finished_run(step)

    async def test_a_step_cancelled_as_it_was_claimed_never_starts_its_run(self) -> None:
        engine = self.engine
        await engine.create()
        run_id = new_run_id()
        await engine.store.set_run(await engine.claim(), run_id, now=engine.clock.now())
        engine.lapse()
        claim = await engine.claim()
        await engine.store.cancel_job(USER, engine.job_id, now=engine.clock.now())
        with self.assertRaises(ClaimLost):
            await engine.handler()(claim)
        self.assertEqual((await engine.runs(), engine.provider.jobs), ([], {}))

    async def died_during_a_run(self) -> str:
        engine = self.engine
        run_id = new_run_id()
        await engine.store.set_run(await engine.claim(), run_id, now=engine.clock.now())
        await engine.start_run(run_id)
        engine.lapse()
        return run_id

    async def test_during_a_run(self) -> None:
        engine = self.engine
        await engine.create()
        run_id = await self.died_during_a_run()
        _, step = await engine.carry()
        # The store counted the death once; cancelling and replacing the run does not count it again.
        self.assertEqual((step.past_run_ids, step.attempts), ((run_id,), 1))
        self.assertEqual(await engine.run_status(run_id), "cancelled")
        await self.assert_one_finished_run(step)

    async def test_during_a_run_whose_workflow_is_no_longer_loaded(self) -> None:
        engine = self.engine
        await engine.create()
        run_id = await self.died_during_a_run()
        del engine.specs["fetch"]
        engine.chat = engine.new_chat()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.reason), ("gap", NO_WORKFLOW.format(name="fetch", version=1)))
        self.assertEqual(await engine.run_status(run_id), "cancelled")
        self.assertEqual((await engine.stores.results.get(USER, run_id)).status, "cancelled")

    async def test_while_the_run_waited(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        # The run paused; the worker died before giving the step back.
        await engine.handler()(await engine.claim())
        engine.lapse()
        _, step = await engine.carry()
        # Only a check was lost, so the death is not counted.
        self.assertEqual((step.status, step.attempts, len(await engine.runs())), ("waiting", 0, 1))
        engine.provider.state = "ready"
        await engine.due()
        _, step = await engine.carry()
        await self.assert_one_finished_run(step)

    async def test_a_waiting_run_whose_workflow_is_no_longer_loaded_is_cancelled(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        del engine.specs["fetch"]
        engine.chat = engine.new_chat()
        engine.provider.state = "ready"
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.reason), ("gap", NO_WORKFLOW.format(name="fetch", version=1)))
        self.assertEqual(await engine.run_status(step.run_id), "cancelled")

    async def test_after_the_run_before_saving(self) -> None:
        engine = self.engine
        await engine.create()
        await engine.handler()(await engine.claim())
        engine.lapse()
        with mock.patch.object(engine.chat.runner, "start") as start:
            _, step = await engine.carry()
        start.assert_not_called()
        await self.assert_one_finished_run(step)

    async def test_after_a_run_whose_result_was_not_saved(self) -> None:
        engine = self.engine
        await engine.create()
        await engine.handler()(await engine.claim())
        lost = (await engine.step()).run_id
        await engine.stores.results.delete_runs(USER, [lost or ""])
        engine.lapse()
        _, step = await engine.carry()
        self.assertEqual((step.past_run_ids, step.attempts), ((lost,), 1))
        await self.assert_one_finished_run(step)

    async def test_a_result_the_run_could_not_save_is_saved_by_the_step(self) -> None:
        engine = self.engine
        await engine.create()
        put = engine.stores.results.put
        with mock.patch.object(engine.stores.results, "put", self.failing_once(put)):
            _, step = await engine.carry()
        await self.assert_one_finished_run(step)

    @staticmethod
    def failing_once(put: Any) -> Any:
        calls: list[Result] = []

        async def failing(user_id: str, result: Result) -> None:
            calls.append(result)
            if len(calls) == 1:
                raise RuntimeError("down")
            await put(user_id, result)

        return failing

    async def test_wherever_it_died_the_step_finishes_on_one_download(self) -> None:
        """A process stops for good after its nth write, for every n until none stops it; the next one finishes."""
        for at in range(1, 100):
            engine = self.engine = Engine(self.engine.root)
            await engine.create()
            death = Death(at)
            stores = dataclasses.replace(
                engine.stores,
                traces=Dying(engine.stores.traces, death, "start_run", "finish_run", "resume_run", "reserve_seq", "append"),
                results=Dying(engine.stores.results, death, "put"),
                jobs=Dying(engine.stores.jobs, death, "save", "forget"),
                handles=Dying(engine.stores.handles, death, "mint", "record_retrieval"),
            )
            store = Dying(engine.store, death, "set_run", "leave")
            handler = engine.handler(engine.new_chat(stores), store)
            claim = await engine.claim()

            async def work(handler: Any = handler, store: Any = store, claim: Claim = claim, engine: Engine = engine) -> None:
                await store.leave(claim, await handler(claim), now=engine.clock.now())

            working = asyncio.create_task(work())
            died = asyncio.create_task(death.died.wait())
            await asyncio.wait({working, died}, return_when=asyncio.FIRST_COMPLETED)
            if not death.died.is_set():
                died.cancel()
                await working
                self.assertEqual(death.writes[-1], "leave")
                break
            with self.subTest(at=at, after=death.writes[-1]):
                if (await engine.step()).status != "done":
                    engine.lapse()
                    await engine.carry()
                step = await engine.step()
                await self.assert_one_finished_run(step)
                self.assertLessEqual(step.attempts, 1)
            death.over.set()
            await asyncio.gather(working, return_exceptions=True)
        self.assertGreater(at, 6)


class OutageTests(EvidenceCase):
    """A source that is down, with the retries the app has."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.engine.retry_as_deployed()

    def down(self, what: str, down: bool) -> None:
        if what == "places":
            self.engine.provider.places_down = down
        else:
            self.engine.provider.down = "provider_unavailable" if down else None

    async def test_an_hour_without_a_source_is_waited_out(self) -> None:
        for what in ("places", "downloads"):
            for restarted in (False, True):
                with self.subTest(what=what, restarted=restarted):
                    engine = self.engine = Engine(self.engine.root)
                    engine.retry_as_deployed()
                    self.down(what, True)
                    await engine.create()
                    began = engine.clock.now()
                    _, step = await engine.carry()
                    while engine.clock.now() - began < datetime.timedelta(hours=1):
                        self.assertEqual((step.status, step.attempts), ("waiting", 0), step.reason)
                        await engine.due()
                        claim = await engine.claim()
                        if restarted:
                            engine.chat = engine.new_chat()
                            await engine.store.leave(claim, StepOutcome(status="pending"), now=engine.clock.now())
                            claim = await engine.claim()
                        _, step = await engine.carry(claim)
                    self.down(what, False)
                    await engine.due()
                    _, step = await engine.carry()
                    self.assertEqual((step.status, step.attempts, len(engine.provider.jobs)), ("done", 0, 1), step.reason)

    async def test_a_worker_that_died_as_the_run_failed_for_an_outage_starts_another(self) -> None:
        engine = self.engine
        self.down("places", True)
        await engine.create()
        await engine.handler()(await engine.claim())
        engine.lapse()
        self.down("places", False)
        _, step = await engine.carry()
        await self.assert_one_run_after_failures(step)

    async def assert_one_run_after_failures(self, step: JobStep) -> None:
        self.assertEqual(step.status, "done")
        self.assertEqual([await self.engine.run_status(run) for run in step.past_run_ids], ["failed"])

    async def test_a_place_lookup_down_for_three_days_is_a_gap(self) -> None:
        engine = self.engine
        self.down("places", True)
        await engine.create()
        began = engine.clock.now()
        _, step = await engine.carry()
        for _ in range(2000):
            if step.status != "waiting":
                break
            await engine.due()
            _, step = await engine.carry()
        self.assertEqual((step.status, step.reason, step.attempts), ("gap", GAVE_UP, 0))
        waited = engine.clock.now() - began
        self.assertGreater(waited, datetime.timedelta(days=3))
        self.assertLess(waited, datetime.timedelta(days=3, minutes=10))

    async def test_downloads_the_provider_fails_are_a_gap_within_minutes(self) -> None:
        engine = self.engine
        engine.provider.state = "failed"
        await engine.create()
        _, step = await engine.carry()
        for _ in range(20):
            if step.status != "waiting":
                break
            await engine.due()
            _, step = await engine.carry()
        self.assertEqual((step.status, len(await engine.runs())), ("gap", 1))
        self.assertIn("failed the retrieval", step.reason or "")


class LostRunTests(EvidenceCase):
    async def broken(self, times: int) -> JobStep:
        """The step after a trace write inside each of its first ``times`` runs lost its connection."""
        engine = self.engine
        await engine.create()
        append, failures = engine.stores.traces.append, 0

        async def flaky(*args: Any, **kwargs: Any) -> Any:
            nonlocal failures
            if failures < times:
                failures += 1
                raise ConnectionError("secret-text")
            return await append(*args, **kwargs)

        self.delays: list[datetime.timedelta] = []
        with mock.patch.object(engine.stores.traces, "append", flaky):
            _, step = await engine.carry()
            while step.status == "waiting":
                assert step.next_check_at is not None
                self.delays.append(step.next_check_at - engine.clock.now())
                # As after a restart of the process.
                engine.chat = engine.new_chat()
                await engine.due()
                _, step = await engine.carry()
        return step

    async def test_a_run_ended_by_an_internal_error_is_replaced_and_counted(self) -> None:
        step = await self.broken(1)
        self.assertEqual((step.status, step.attempts, len(step.past_run_ids)), ("done", 1, 1))

    async def test_a_run_ended_by_an_internal_error_every_time_is_a_gap(self) -> None:
        step = await self.broken(100)
        self.assertEqual((step.status, step.reason, len(await self.engine.runs())), ("gap", TOO_MANY, 3))
        self.assertEqual(self.delays, list(RESTART_AFTER))

    async def fails_once(self, workflow: str, at: int) -> tuple[str | None, JobStep]:
        """The store or credential call that failed, the ``at``-th made for the step, and how the step ended."""
        engine = Engine(self.engine.root, {**SPECS, "mean": MEAN})
        engine.retry_as_deployed()
        calls, hit = 0, None

        class Failing:
            def __init__(self, target: Any, name: str) -> None:
                self._target, self._name = target, name

            def __getattr__(self, method: str) -> Any:
                real = getattr(self._target, method)
                if not inspect.iscoroutinefunction(real):
                    return real

                async def call(*args: Any, **kwargs: Any) -> Any:
                    nonlocal calls, hit
                    calls += 1
                    if calls == at:
                        hit = f"{self._name}.{method}"
                        raise ConnectionError("secret-text")
                    return await real(*args, **kwargs)

                return call

        names = [field.name for field in dataclasses.fields(engine.stores)]
        engine.credentials = Failing(engine.credentials, "credentials")  # type: ignore[assignment]
        engine.chat = engine.new_chat(dataclasses.replace(
            engine.stores, **{name: Failing(getattr(engine.stores, name), name) for name in names},
        ))
        await engine.create(step_inputs={**evidence(), "workflow": workflow})
        for _ in range(6):
            claim = await engine.claim()
            try:
                outcome = await engine.handler()(claim)
            except ConnectionError:
                engine.lapse()
                continue
            if (await engine.store.leave(claim, outcome, now=engine.clock.now())).status != "waiting":
                break
            await engine.due()
        return hit, await engine.step()

    async def test_one_failed_call_at_any_point_of_a_run_costs_no_evidence(self) -> None:
        failed: set[str] = set()
        at = 1
        with self.assertLogs("tta_backend", "WARNING") as logs:
            while True:
                hit, step = await self.fails_once("mean", at)
                self.assertEqual((step.status, step.reason), ("done", None), (at, hit))
                self.assertLessEqual(step.attempts, 1, (at, hit))
                if hit is None:
                    break
                failed.add(hit)
                at += 1
        self.assertNotIn("secret-text", "".join(logs.output))
        # The sweep reached the calls capabilities make, not only the runner's.
        self.assertLessEqual({"handles.get", "handles.mint", "credentials.secret", "traces.append"}, failed)

    async def test_a_lost_run_is_counted_when_the_step_is_handed_back_before_the_next(self) -> None:
        engine = self.engine
        await engine.create()
        with mock.patch.object(engine.provider, "estimate", side_effect=RuntimeError("down")):
            engine.chat = engine.new_chat()
            _, step = await engine.carry()
        self.assertEqual((step.status, step.attempts), ("waiting", 0))
        await engine.due()
        await engine.store.leave(await engine.claim(), StepOutcome(status="pending"), now=engine.clock.now())
        engine.chat = engine.new_chat()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.attempts), ("done", 1))

    async def test_a_run_lost_after_an_interrupted_check_keeps_the_attempt_counted(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        _, first = await engine.carry()
        await engine.due()
        await engine.claim()
        engine.lapse()
        engine.provider.state = "ready"
        with mock.patch.object(engine.stores.traces, "append", side_effect=ConnectionError("down")):
            outcome, step = await engine.carry()
        self.assertEqual((step.status, step.attempts, outcome.excused), ("waiting", 1, False))
        # Nor does the wait begin again.
        self.assertEqual((outcome.new_wait, step.waiting_since), (False, first.waiting_since))

    async def test_deaths_during_checks_do_not_end_a_healthy_download(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        for _ in range(5):
            await engine.due()
            await engine.claim()
            engine.lapse()
            _, step = await engine.carry()
            self.assertEqual((step.status, step.attempts), ("waiting", 0))
        # Three in a row, with no check finished between them.
        await engine.due()
        for _ in range(3):
            await engine.claim()
            engine.lapse()
        engine.provider.state = "ready"
        _, step = await engine.carry()
        self.assertEqual(step.past_run_ids, ())
        await self.assert_one_finished_run(step)

    async def test_a_step_whose_process_dies_once_its_download_is_there_ends(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        await engine.carry()
        engine.provider.state = "ready"
        await engine.due()
        deaths = 0

        async def dies(run_id: str) -> None:
            nonlocal deaths
            deaths += 1
            raise KeyboardInterrupt  # stands for the process going

        async def resume(env: Any, answer: Any = None, *, step: str | None = None) -> None:
            await engine.stores.traces.resume_run(USER, env.run_id)
            await dies(env.run_id)

        async def start(context: Any, build_env: Any, name: str, version: int, inputs: Any, *, run_id: str) -> None:
            await engine.start_run(run_id)
            await dies(run_id)

        with mock.patch.object(engine.chat.runner, "resume", resume), mock.patch.object(engine.chat.runner, "start", start):
            for _ in range(10):
                claim = await engine.claim()
                try:
                    outcome = await engine.handler()(claim)
                except KeyboardInterrupt:
                    engine.lapse()
                    continue
                step = await engine.store.leave(claim, outcome, now=engine.clock.now())
                break
        self.assertEqual((step.status, step.reason, deaths), ("gap", TOO_MANY, 3))

    async def test_a_step_is_started_three_times_at_most_when_its_workers_die(self) -> None:
        engine = self.engine
        await engine.create()
        started: list[str] = []

        async def dies(claim: Claim) -> None:
            """A worker that starts the run and dies during it."""
            async def start(context: Any, build_env: Any, name: str, version: int, inputs: Any, *, run_id: str) -> Any:
                started.append(run_id)
                await engine.start_run(run_id)
                raise KeyboardInterrupt  # stands for the process going

            with mock.patch.object(engine.chat.runner, "start", start), self.assertRaises(KeyboardInterrupt):
                await engine.handler()(claim)

        for _ in range(3):
            await dies(await engine.claim())
            engine.lapse()
        _, step = await engine.carry()
        self.assertEqual((step.status, step.reason, step.attempts, len(started)), ("gap", TOO_MANY, 3, 3))
        self.assertEqual({run.status for run in await engine.runs()}, {"cancelled"})

    async def test_a_third_death_after_the_run_finished_still_reads_its_result(self) -> None:
        engine = self.engine
        await engine.create()
        for _ in range(2):
            await engine.claim()
            engine.lapse()
        await engine.handler()(await engine.claim())
        engine.lapse()
        _, step = await engine.carry()
        self.assertEqual(step.attempts, 3)
        await self.assert_one_finished_run(step)

    async def test_a_result_that_cannot_be_read_is_replaced_by_another_run(self) -> None:
        engine = self.engine
        await engine.create()
        await engine.handler()(await engine.claim())
        lost = (await engine.step()).run_id
        engine.lapse()
        read = engine.stores.results.for_runs

        async def for_runs(user_id: str, run_ids: Any) -> Any:
            if lost in run_ids:
                raise ValueError("secret-text")
            return await read(user_id, run_ids)

        with mock.patch.object(engine.stores.results, "for_runs", for_runs), \
                self.assertLogs("tta_backend.document_jobs.evidence") as logs:
            _, step = await engine.carry()
            self.assertEqual((step.past_run_ids, step.attempts), ((lost,), 1))
            await self.assert_one_finished_run(step)
        self.assertNotIn("secret-text", "".join(logs.output))

    async def test_a_step_given_up_on_is_a_gap_whatever_goes_wrong(self) -> None:
        for broken in ("traces.get_run", "results.for_runs"):
            with self.subTest(broken=broken):
                engine = self.engine = Engine(self.engine.root)
                await engine.create()
                await engine.handler()(await engine.claim())
                engine.lapse()
                for _ in range(2):
                    await engine.claim()
                    engine.lapse()
                store, method = broken.split(".")
                with mock.patch.object(getattr(engine.stores, store), method, side_effect=RuntimeError("secret-text")), \
                        self.assertLogs("tta_backend.document_jobs.evidence") as logs:
                    _, step = await engine.carry()
                self.assertEqual((step.status, step.reason, step.attempts), ("gap", TOO_MANY, 3))
                self.assertNotIn("secret-text", "".join(logs.output))

    async def test_a_run_cancelled_elsewhere_is_replaced_and_counted(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        cancelled = 0
        _, step = await engine.carry()
        while step.status == "waiting":
            await engine.stores.traces.finish_run(USER, step.run_id or "", "cancelled", engine.clock.now())
            cancelled += 1
            await engine.due()
            _, step = await engine.carry()
        self.assertEqual((step.status, step.reason, cancelled, len(await engine.runs())), ("gap", TOO_MANY, 3, 3))

    async def test_a_waiting_run_with_nothing_saved_to_go_on_from_is_replaced(self) -> None:
        engine = self.engine
        engine.provider.down = "provider_unavailable"
        await engine.create()
        _, first = await engine.carry()
        engine.provider.down = None
        await engine.saver.adelete_thread(first.run_id or "")
        await engine.due()
        _, step = await engine.carry()
        self.assertEqual((step.past_run_ids, step.attempts), ((first.run_id,), 1))
        self.assertEqual(await engine.run_status(first.run_id), "cancelled")
        await self.assert_one_finished_run(step)

    async def test_a_run_cancelled_by_a_shutdown_is_replaced_and_not_counted(self) -> None:
        engine = self.engine
        await engine.create()
        for _ in range(5):
            holding = asyncio.Event()
            worker = Worker(engine.store, {"evidence": engine.handler()}, now=engine.clock.now)
            with mock.patch("tests.document_jobs_helpers.FakePlaces.resolve", side_effect=self.held(holding)):
                worker.start()
                await asyncio.wait_for(holding.wait(), 5)
                await worker.close()
            step = await engine.step()
            self.assertEqual((step.status, step.attempts, step.claim_token), ("pending", 0, None))
            self.assertEqual(await engine.run_status(step.run_id), "cancelled")
        _, step = await engine.carry()
        self.assertEqual((step.attempts, len(step.past_run_ids)), (0, 5))
        await self.assert_one_finished_run(step)

    @staticmethod
    def held(holding: asyncio.Event) -> Any:
        async def resolve(wording: str) -> None:
            holding.set()
            await asyncio.Event().wait()

        return resolve


class OutcomeTypeTests(EvidenceCase):
    async def test_the_tasks_a_run_starts_share_one_call_budget_of_the_steps_own(self) -> None:
        engine = self.engine
        await engine.create()
        budgets: list[Any] = []

        async def look() -> None:
            budgets.append(get_call_budget())

        async def start(*args: Any, run_id: str, **kwargs: Any) -> Result:
            await asyncio.gather(look(), look())
            raise RuntimeError("stop here")

        with mock.patch.object(engine.chat.runner, "start", start), self.assertRaises(RuntimeError):
            # In a context of its own, with no budget yet, as the worker's tasks are.
            await asyncio.create_task(engine.handler()(await engine.claim()), context=contextvars.Context())  # type: ignore[arg-type]
        self.assertEqual(len(budgets), 2)
        self.assertIs(budgets[0], budgets[1])

    async def test_no_exception_text_reaches_the_step(self) -> None:
        engine = self.engine
        await engine.create()
        with mock.patch.object(engine.provider, "estimate", side_effect=RuntimeError("secret-text")):
            engine.chat = engine.new_chat()
            _, step = await engine.carry()
            while step.status == "waiting":
                await engine.due()
                _, step = await engine.carry()
        self.assertEqual((step.status, step.reason), ("gap", "sources.satellite.get_data hit an internal error."))


class RestartedWaitTests(EvidenceCase):
    async def test_a_download_collected_again_by_each_run_does_not_put_off_giving_up(self) -> None:
        """Each run collects its download, then fails on an outage it cannot be resumed from."""
        two = {
            **spec("two", [
                FETCH_STEP, {"id": "place", "use": "sources.areas.resolve", "after": ["data"], "with": {"place": "Gone"}},
            ], {"data": ["$data"]}, FETCH_INPUTS),
            "products": {"quantity": "registry_default"},
        }
        engine = Engine(self.engine.root, {**SPECS, "two": two})
        known = engine.capabilities._capabilities
        known["sources.areas.resolve"] = dataclasses.replace(known["sources.areas.resolve"], retry_safe=False)
        engine.chat = engine.new_chat()
        resolve = Places.resolve

        async def gone(places: Places, wording: str) -> Any:
            if wording == "Gone":
                raise FakeToolError("provider_unavailable")
            return await resolve(places, wording)

        with mock.patch.object(Places, "resolve", gone):
            await engine.create(step_inputs={**evidence(), "workflow": "two"})
            _, step = await engine.carry()
            while step.status == "waiting" and len(step.past_run_ids) < 20:
                engine.clock.advance(hours=12)
                _, step = await engine.carry()
        self.assertEqual((step.status, step.reason, len(step.past_run_ids)), ("gap", GAVE_UP, 7))

    async def test_shutdowns_do_not_put_off_giving_up_on_a_download(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await engine.create()
        _, step = await engine.carry()
        for _ in range(5):
            engine.clock.advance(days=1)
            claim = await engine.claim()
            await engine.store.leave(claim, StepOutcome(status="pending"), now=engine.clock.now())
            context, ports = engine.chat.quiet_context(document_conversation(claim.step.document_id), USER)
            assert engine.chat.runner is not None and step.run_id is not None
            # As a shutdown leaves the run it stopped.
            await cancel_run(context, engine.chat.runner, ports.build_env, step.run_id)
            _, step = await engine.carry()
            if step.status != "waiting":
                break
        self.assertEqual((step.status, step.reason, step.attempts), ("gap", GAVE_UP, 0))
        self.assertGreater(engine.clock.now() - step.created_at, GIVE_UP_AFTER)


class QuestionTextTests(EvidenceCase):
    async def test_an_answer_reaches_a_question_whose_text_is_changed_by_saving_it(self) -> None:
        odd = spec(
            "odd",
            [
                {"id": "first", "ask": {"kind": "text", "question": "Which \ud800 one?"}},
                {"id": "area", "use": "sources.areas.resolve", "with": {"place": "$first"}},
            ],
            {"data": ["$area"]}, {},
        )
        engine = Engine(self.engine.root, {**SPECS, "odd": odd})
        await engine.create("odd", {})
        _, step = await engine.carry()
        assert step.question is not None and step.run_id is not None
        await engine.store.answer_step(
            USER, step.job_id, step.id, "New Jersey", run_id=step.run_id, asked=question_key(step.question),
            now=engine.clock.now(),
        )
        _, step = await engine.carry()
        self.assertEqual((step.status, step.reason), ("done", None))


if __name__ == "__main__":
    unittest.main()
