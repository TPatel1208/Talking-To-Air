"""Document jobs as the app uses them, from create to done, on the real worker and workflow runner."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from typing import Any
from unittest import mock

from tests.document_jobs_helpers import DOCUMENT, USER, Engine, evidence
from tta_backend.document_jobs.model import InvalidPlan, JobClosed, JobNotFound, JobStep, NewStep
from tta_backend.document_jobs.service import SKIPPED, DocumentJobs, JobView
from tta_backend.document_jobs.worker import Worker
from tta_backend.utils.streaming import current_user_id, user_id_context


class ServiceCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = Engine(tmp.name)
        self.jobs = self.service()

    def service(self) -> DocumentJobs:
        engine = self.engine
        jobs = DocumentJobs(
            engine.chat, engine.store, now=engine.clock.now,
            worker=Worker(engine.store, {"evidence": engine.handler()}, now=engine.clock.now, poll_seconds=0.02),
        )
        self.addAsyncCleanup(jobs.close)
        return jobs

    async def create(self, *workflows: str) -> str:
        steps = [NewStep(key=f"s{n}", kind="evidence", inputs=evidence(name)) for n, name in enumerate(workflows)]
        job = await self.jobs.create(USER, DOCUMENT, steps, outline="test", outline_version=1)
        self.job_id = self.engine.job_id = job.id
        return job.id

    async def view(self) -> JobView:
        return await self.jobs.get(USER, self.job_id)

    async def until(self, *statuses: str) -> tuple[JobStep, ...]:
        """The steps, once they have these statuses in order."""
        for _ in range(500):
            steps = (await self.view()).steps
            if tuple(step.status for step in steps) == statuses:
                return steps
            await asyncio.sleep(0.01)
        self.fail(f"the steps stayed {[step.status for step in steps]}")


class CarryingTests(ServiceCase):
    async def test_a_job_runs_to_done_with_an_unknown_workflow_as_a_gap(self) -> None:
        self.jobs.start()
        await self.create("fetch", "trajectories")
        steps = await self.until("done", "gap")
        self.assertIn("trajectories", steps[1].reason or "")
        self.assertEqual((await self.view()).job.status, "done")
        latest = await self.jobs.latest(USER, DOCUMENT)
        assert latest is not None
        self.assertEqual(latest.job.id, self.job_id)
        self.assertIsNone(await self.jobs.latest("user-b", DOCUMENT))

    async def test_a_misshapen_evidence_step_is_refused(self) -> None:
        with self.assertRaises(InvalidPlan):
            await self.jobs.create(
                USER, DOCUMENT, [NewStep(key="a", kind="evidence", inputs={"workflow": "fetch"})], outline="t", outline_version=1,
            )
        self.assertIsNone(await self.jobs.latest(USER, DOCUMENT))

    async def test_questions_are_answered_through_to_done(self) -> None:
        self.jobs.start()
        await self.create("ask-twice")
        for value in ("one", "New Jersey"):
            [step] = await self.until("asking")
            with self.assertRaises(JobClosed):
                await self.jobs.answer(
                    USER, self.job_id, step.id, value, run_id="run_" + "0" * 32, asked=(await self.view()).asked[step.id],
                )
            asked = (await self.view()).asked[step.id]
            await self.jobs.answer(USER, self.job_id, step.id, value, run_id=step.run_id or "", asked=asked)
            if value == "one":
                await self.asked_again(step)
                # Sent twice, as from a second window still showing the first question.
                with self.assertRaises(JobClosed):
                    await self.jobs.answer(USER, self.job_id, step.id, value, run_id=step.run_id or "", asked=asked)
        await self.until("done")
        self.assertEqual((await self.view()).asked, {})

    async def test_a_step_asking_for_a_connector_takes_no_answer(self) -> None:
        self.engine.credentials.clear()
        self.jobs.start()
        await self.create("fetch")
        await self.until("asking")
        self.assertEqual((await self.view()).asked, {})

    async def asked_again(self, before: JobStep) -> None:
        for _ in range(500):
            [step] = (await self.view()).steps
            if step.status == "asking" and step.question != before.question:
                return
            await asyncio.sleep(0.01)
        self.fail("the second question was not asked")

    async def test_a_restart_goes_on_from_what_was_saved(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        self.jobs.start()
        await self.create("fetch")
        [waiting] = await self.until("waiting")
        await self.jobs.close()
        engine.chat = engine.new_chat()
        self.jobs = self.service()
        self.jobs.start()
        engine.provider.state = "ready"
        await engine.due()
        [step] = await self.until("done")
        self.assertEqual((step.run_id, step.attempts, len(engine.provider.jobs)), (waiting.run_id, 0, 1))


class ControlTests(ServiceCase):
    async def test_a_paused_job_starts_nothing_until_resumed(self) -> None:
        await self.create("fetch")
        self.assertEqual((await self.jobs.pause(USER, self.job_id, reason="lunch")).reason, "lunch")
        self.jobs.start()
        await asyncio.sleep(0.1)
        await self.until("pending")
        await self.jobs.resume(USER, self.job_id)
        await self.until("done")

    async def test_cancel_stops_a_step_being_worked_on_and_its_run(self) -> None:
        holding = asyncio.Event()

        stopped = asyncio.Event()

        async def resolve(wording: str) -> None:
            holding.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        with mock.patch("tests.document_jobs_helpers.FakePlaces.resolve", side_effect=resolve):
            self.jobs.start()
            await self.create("fetch")
            await asyncio.wait_for(holding.wait(), 5)
            job = await self.jobs.cancel(USER, self.job_id)
            # At once, rather than when its claim is next renewed.
            self.assertTrue(stopped.is_set())
        [step] = (await self.view()).steps
        self.assertEqual((job.status, step.status), ("cancelled", "cancelled"))
        self.assertEqual(await self.engine.run_status(step.run_id), "cancelled")

    async def test_cancel_ends_paused_runs_and_runs_whose_worker_died(self) -> None:
        self.engine.provider.state = "running"
        self.jobs.start()
        await self.create("fetch", "ask-twice")
        steps = await self.until("waiting", "asking")
        await self.jobs.close()
        await self.engine.stores.traces.resume_run(USER, steps[0].run_id or "")
        await self.jobs.cancel(USER, self.job_id)
        self.assertEqual({run.status for run in await self.engine.runs()}, {"cancelled"})

    async def test_a_run_is_ended_as_the_jobs_own_user(self) -> None:
        self.jobs.start()
        await self.create("ask-twice")
        await self.until("asking")
        users: list[str | None] = []

        async def cancel_run(*args: Any) -> bool:
            users.append(current_user_id())
            return True

        with mock.patch("tta_backend.document_jobs.service.cancel_run", cancel_run), user_id_context("user-b"):
            await self.jobs.cancel(USER, self.job_id)
            self.assertEqual(current_user_id(), "user-b")
        self.assertEqual(users, [USER])

    async def test_the_worker_state_is_the_workers(self) -> None:
        self.assertEqual(self.jobs.worker_state, "off")
        self.jobs.start()
        self.assertEqual(self.jobs.worker_state, "running")
        await self.jobs.close()
        self.assertEqual(self.jobs.worker_state, "stopped")

    async def test_a_run_that_cannot_be_cancelled_does_not_undo_the_change(self) -> None:
        self.jobs.start()
        await self.create("ask-twice")
        await self.until("asking")
        with mock.patch("tta_backend.document_jobs.service.cancel_run", side_effect=RuntimeError("secret-text")), \
                self.assertLogs("tta_backend.document_jobs.service") as logs:
            self.assertEqual((await self.jobs.cancel(USER, self.job_id)).status, "cancelled")
        self.assertNotIn("secret-text", "".join(logs.output))

    async def test_skip_leaves_a_gap_and_cancels_the_run(self) -> None:
        self.jobs.start()
        await self.create("ask-twice")
        [step] = await self.until("asking")
        skipped = await self.jobs.skip(USER, self.job_id, step.id)
        self.assertEqual((skipped.status, skipped.reason), ("gap", SKIPPED))
        self.assertEqual(await self.engine.run_status(step.run_id), "cancelled")
        self.assertEqual((await self.view()).job.status, "done")

    async def test_retry_runs_a_step_again_and_cancels_the_run_it_left(self) -> None:
        self.jobs.start()
        await self.create("ask-twice")
        [first] = await self.until("asking")
        await self.jobs.retry(USER, self.job_id, first.id)
        await self.asked_by_another(first)
        self.assertEqual(await self.engine.run_status(first.run_id), "cancelled")

    async def asked_by_another(self, before: JobStep) -> None:
        for _ in range(500):
            [step] = (await self.view()).steps
            if step.status == "asking" and step.run_id != before.run_id:
                self.assertEqual(step.past_run_ids, (before.run_id,))
                return
            await asyncio.sleep(0.01)
        self.fail("the step was not run again")

    async def test_another_users_job_is_missing(self) -> None:
        await self.create("fetch")
        [step] = (await self.view()).steps
        jobs: Any = self.jobs
        for call in (
            jobs.get("user-b", self.job_id), jobs.pause("user-b", self.job_id), jobs.resume("user-b", self.job_id),
            jobs.cancel("user-b", self.job_id), jobs.retry("user-b", self.job_id, step.id),
            jobs.skip("user-b", self.job_id, step.id),
            jobs.answer("user-b", self.job_id, step.id, "x", run_id="run_" + "0" * 32, asked="0" * 32),
        ):
            with self.assertRaises(JobNotFound):
                await call


if __name__ == "__main__":
    unittest.main()
