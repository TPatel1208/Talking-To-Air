"""The worker's loop: claiming, renewing, losing claims, errors and shutdown, on a clock the test moves."""
from __future__ import annotations

import asyncio
import datetime
import time
import unittest
from typing import Any
from unittest import mock

from tests.document_jobs_helpers import START
from tta_backend.document_jobs.model import Claim, ClaimLost, JobStep, NewStep, StepOutcome
from tta_backend.document_jobs.store import InMemoryDocumentJobStore
from tta_backend.document_jobs.worker import Worker
from tta_backend.infrastructure import metrics

USER = "user-a"
DONE = StepOutcome(status="done")


class FakeTime:
    """A clock whose sleepers wake only when a test moves it."""

    def __init__(self) -> None:
        self.time = START
        self._sleepers: list[tuple[datetime.datetime, asyncio.Future[None]]] = []

    def now(self) -> datetime.datetime:
        return self.time

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._sleepers.append((self.time + datetime.timedelta(seconds=seconds), waiter))
        await waiter

    async def advance(self, seconds: float) -> None:
        """Move on ``seconds`` from one sleeper's time to the next, letting whatever wakes run."""
        end = self.time + datetime.timedelta(seconds=seconds)
        while True:
            self._sleepers = [(at, w) for at, w in self._sleepers if not w.done()]
            next_at = min((at for at, _ in self._sleepers), default=end)
            if next_at > end:
                next_at = end
            self.time = max(self.time, next_at)
            due = [w for at, w in self._sleepers if at <= self.time]
            for waiter in due:
                waiter.set_result(None)
            await settle()
            if not due:
                return


async def settle() -> None:
    for _ in range(25):
        await asyncio.sleep(0)


class Holding:
    """A handler that holds each step until told how to leave it."""

    def __init__(self) -> None:
        self.claims: list[Claim] = []
        self.cancelled: list[str] = []
        self.answers: dict[str, asyncio.Future[StepOutcome]] = {}

    async def __call__(self, claim: Claim) -> StepOutcome:
        self.claims.append(claim)
        self.answers[claim.step.key] = asyncio.get_running_loop().create_future()
        try:
            return await self.answers[claim.step.key]
        except asyncio.CancelledError:
            self.cancelled.append(claim.step.key)
            raise

    @property
    def keys(self) -> list[str]:
        return [claim.step.key for claim in self.claims]


class WorkerCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.time = FakeTime()
        self.store = InMemoryDocumentJobStore()
        self.holding = Holding()

    def worker(self, handlers: Any = None, **options: Any) -> Worker:
        worker = Worker(
            self.store, handlers or {"evidence": self.holding}, now=self.time.now, sleep=self.time.sleep,
            stop_seconds=0.1, close_seconds=0.4, **options,
        )
        self.addAsyncCleanup(worker.close)
        return worker

    async def started(self, handlers: Any = None, **options: Any) -> Worker:
        worker = self.worker(handlers, **options)
        worker.start()
        await settle()
        return worker

    async def job(self, *keys: str, document: str = "doc_1", user: str = USER, kind: Any = "evidence") -> str:
        job = await self.store.create_job(
            user, document, [NewStep(key=key, kind=kind) for key in keys], outline="t", outline_version=1,
            now=self.time.now(),
        )
        return job.id

    async def steps(self, job_id: str, user: str = USER) -> dict[str, JobStep]:
        return {step.key: step for step in await self.store.steps(user, job_id)}


class ClaimingTests(WorkerCase):
    async def test_steps_run_two_at_a_time_and_the_next_starts_as_one_ends(self) -> None:
        job = await self.job("a", "b", "c")
        await self.started()
        self.assertEqual(self.holding.keys, ["a", "b"])
        self.holding.answers["a"].set_result(DONE)
        await settle()
        self.assertEqual(self.holding.keys, ["a", "b", "c"])
        self.assertEqual((await self.steps(job))["a"].status, "done")

    async def test_a_new_step_is_found_when_woken_or_at_the_next_poll(self) -> None:
        worker = await self.started(poll_seconds=5.0)
        await self.job("a")
        await settle()
        self.assertEqual(self.holding.keys, [])
        worker.wake()
        await settle()
        self.assertEqual(self.holding.keys, ["a"])
        await self.job("b", document="doc_2")
        await self.time.advance(5)
        self.assertEqual(self.holding.keys, ["a", "b"])

    async def test_a_wake_during_a_look_is_not_missed(self) -> None:
        claim, looks = self.store.claim, 0

        async def look(**kwargs: Any) -> Claim | None:
            nonlocal looks
            looks += 1
            found = await claim(**kwargs)
            if looks == 1:
                # The step is saved just after the look found nothing.
                await self.job("a")
                worker.wake()
            return found

        with mock.patch.object(self.store, "claim", look):
            worker = self.worker()
            worker.start()
            await settle()
        self.assertEqual(self.holding.keys, ["a"])

    async def test_kinds_without_a_handler_are_never_claimed_and_slots_are_per_kind(self) -> None:
        await self.job("s", document="doc_1", kind="section")
        await self.job("a", "b", "c", document="doc_2")
        section = Holding()
        with self.subTest("no handler"):
            worker = await self.started()
            self.assertEqual(self.holding.keys, ["a", "b"])
            await worker.close()
        with self.subTest("a handler"):
            await self.started({"evidence": self.holding, "section": section})
            self.assertEqual((section.keys, len(self.holding.keys)), (["s"], 4))

    async def test_a_user_has_at_most_two_jobs_worked_on(self) -> None:
        for n in range(3):
            await self.job(f"j{n}", document=f"doc_{n}")
            self.time.time += datetime.timedelta(seconds=1)
        await self.job("other", document="doc_9", user="user-b")
        await self.started(slots={"evidence": 9})
        self.assertEqual(sorted(self.holding.keys), ["j0", "j1", "other"])

    async def test_a_store_that_fails_is_tried_again_ever_more_slowly(self) -> None:
        await self.job("a")
        claim, tries = self.store.claim, 0

        async def failing(**kwargs: Any) -> Claim | None:
            nonlocal tries
            tries += 1
            if tries <= 3:
                raise ConnectionError("secret-text")
            return await claim(**kwargs)

        with mock.patch.object(self.store, "claim", failing), self.assertLogs("tta_backend.document_jobs.worker") as logs:
            worker = await self.started(poll_seconds=1.0)
            worker.wake()
            await settle()
            self.assertEqual(tries, 1)
            # The last look claims the step, then looks for another.
            for seconds, expected in ((2, 2), (4, 3), (8, 5)):
                await self.time.advance(seconds)
                self.assertEqual(tries, expected)
        self.assertEqual(self.holding.keys, ["a"])
        self.assertNotIn("secret-text", "".join(logs.output))


class ClaimKeepingTests(WorkerCase):
    async def test_a_claim_is_renewed_for_as_long_as_the_step_is_worked_on(self) -> None:
        job = await self.job("a")
        await self.started()
        await self.time.advance(600)
        step = (await self.steps(job))["a"]
        self.assertEqual((step.attempts, self.holding.keys), (0, ["a"]))
        assert step.claimed_until is not None
        self.assertGreater(step.claimed_until, self.time.now() + datetime.timedelta(seconds=85))

    async def test_a_step_whose_claim_is_lost_is_stopped_and_not_written(self) -> None:
        job = await self.job("a")
        await self.started()
        await self.store.cancel_job(USER, job, now=self.time.now())
        with mock.patch.object(self.store, "leave") as leave:
            await self.time.advance(30)
        self.assertEqual(self.holding.cancelled, ["a"])
        leave.assert_not_called()

    async def test_a_step_is_stopped_once_its_claim_lapses_unrenewed(self) -> None:
        await self.job("a")
        await self.started()
        with mock.patch.object(self.store, "renew", side_effect=ConnectionError("down")), \
                mock.patch.object(self.store, "leave") as leave:
            await self.time.advance(119)
            self.assertEqual(self.holding.cancelled, [])
            await self.time.advance(1)
            self.assertEqual(self.holding.cancelled, ["a"])
        leave.assert_not_called()

    async def test_a_renewal_that_fails_for_a_while_does_not_stop_the_step(self) -> None:
        await self.job("a")
        await self.started()
        with mock.patch.object(self.store, "renew", side_effect=ConnectionError("down")):
            await self.time.advance(100)
        await self.time.advance(300)
        self.assertEqual((self.holding.cancelled, self.holding.keys), ([], ["a"]))

    async def test_a_renewal_cancelled_in_mid_call_ends_whatever_the_store_raises(self) -> None:
        job = await self.job("a")
        await self.started()
        calls = 0

        async def renew(claim: Claim, *, until: datetime.datetime) -> None:
            nonlocal calls
            calls += 1
            if calls > 1:
                return
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise RuntimeError("the connection is in a transaction") from None

        with mock.patch.object(self.store, "renew", renew):
            await self.time.advance(30)
            self.assertEqual(calls, 1)
            self.holding.answers["a"].set_exception(RuntimeError("bug"))
            with self.assertLogs("tta_backend.document_jobs.worker"):
                await settle()
            await self.time.advance(89)
            self.assertEqual(calls, 1)
        self.assertEqual((await self.steps(job))["a"].attempts, 0)
        # Nothing renews it, so it is taken over once its claim lapses.
        await self.time.advance(6)
        self.assertEqual((await self.steps(job))["a"].attempts, 1)

    async def test_a_handler_that_lost_its_claim_writes_nothing(self) -> None:
        await self.job("a")

        async def lost(claim: Claim) -> StepOutcome:
            raise ClaimLost(claim.step.id)

        with mock.patch.object(self.store, "leave") as leave:
            await self.started({"evidence": lost})
        leave.assert_not_called()


class Stubborn:
    """A handler that goes on until ``release`` is set, however often it is cancelled."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.claims: list[Claim] = []

    async def __call__(self, claim: Claim) -> StepOutcome:
        self.claims.append(claim)
        while not self.release.is_set():
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                continue
        return DONE


class TooLongTests(WorkerCase):
    async def test_a_handler_that_hangs_is_stopped_and_counted_and_others_go_on(self) -> None:
        job = await self.job("a", "b")
        with self.assertLogs("tta_backend.document_jobs.worker", "ERROR"):
            await self.started(handler_seconds=300)
            await self.job("other", document="doc_2", user="user-b")
            await self.time.advance(299)
            self.assertEqual((self.holding.keys, self.holding.cancelled), (["a", "b"], []))
            await self.time.advance(2)
        self.assertEqual((sorted(self.holding.cancelled), self.holding.keys[2:]), (["a", "b"], ["other"]))
        self.assertEqual((await self.steps(job))["a"].attempts, 0)
        # Their claims lapse as a dead worker's do.
        self.holding.answers["other"].set_result(DONE)
        await self.time.advance(130)
        self.assertEqual((await self.steps(job))["a"].attempts, 1)

    async def test_a_handler_that_ignores_being_stopped_gives_up_its_slot_and_writes_nothing(self) -> None:
        job = await self.job("a")
        stubborn = Stubborn()
        self.addCleanup(stubborn.release.set)
        with self.assertLogs("tta_backend.document_jobs.worker"):
            await self.started({"evidence": stubborn}, handler_seconds=60, slots={"evidence": 1}, end_seconds=0.05)
            await self.time.advance(61)
            await self.job("b", document="doc_2")
            await asyncio.sleep(0.1)
            await self.time.advance(6)
            self.assertEqual([c.step.key for c in stubborn.claims], ["a", "b"])
        stubborn.release.set()
        await settle()
        self.assertEqual((await self.steps(job))["a"].status, "running")

    async def test_a_step_stopped_for_running_too_long_is_not_handed_back_uncounted(self) -> None:
        job = await self.job("a")
        stubborn = Stubborn()
        self.addCleanup(stubborn.release.set)
        with self.assertLogs("tta_backend.document_jobs.worker"):
            worker = await self.started({"evidence": stubborn}, handler_seconds=60, end_seconds=0.1)
            await self.time.advance(61)
            await worker.close()
        self.assertEqual((await self.steps(job))["a"].status, "running")

    async def test_a_step_taken_again_by_the_worker_that_holds_it_has_one_handler(self) -> None:
        """The process stalls past the lease, and the claim is ready before the renewal has noticed."""
        await self.job("a")
        at_once = most = 0

        async def handler(claim: Claim) -> StepOutcome:
            nonlocal at_once, most
            at_once += 1
            most = max(most, at_once)
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                at_once -= 1
            return DONE

        worker = await self.started({"evidence": handler})
        self.time.time += datetime.timedelta(minutes=5)
        worker.wake()
        await settle()
        self.assertEqual((at_once, most, len(worker._held)), (1, 1, 1))
        [held] = worker._held.values()
        self.assertEqual((held.claim.step.attempts, held.why), (1, None))


class SilentStoreTests(WorkerCase):
    """Calls on a dead connection, which never answer and do not end when cancelled."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.answered = asyncio.Event()
        self.addCleanup(self.answered.set)

    def silent(self, method: str, *, first: int = 1, saved: bool = False) -> Any:
        """``method`` with its first calls never answering until ``answered``; ``saved`` ones did their work.
        ``given_up`` is set as one of them is cancelled."""
        self.given_up = asyncio.Event()
        real, calls = getattr(self.store, method), 0

        async def call(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls > first:
                return await real(*args, **kwargs)
            result = await real(*args, **kwargs) if saved else None
            while not self.answered.is_set():
                try:
                    await self.answered.wait()
                except asyncio.CancelledError:
                    self.given_up.set()
            return result

        async def give_up() -> None:
            await asyncio.wait_for(self.given_up.wait(), 10)
            self.given_up.clear()
            await settle()

        self.give_up = give_up

        return mock.patch.object(self.store, method, call)

    async def test_a_claim_that_never_answers_does_not_stop_claiming(self) -> None:
        await self.job("a")
        with self.silent("claim"), self.assertLogs("tta_backend.document_jobs.worker") as logs:
            await self.started(store_seconds=0.02)
            await self.give_up()
            await self.time.advance(20)
        self.assertEqual(self.holding.keys, ["a"])
        self.assertIn("TimeoutError", "".join(logs.output))

    async def test_a_step_claimed_too_late_is_handed_back(self) -> None:
        job = await self.job("a")
        with self.silent("claim", saved=True):
            await self.started(store_seconds=0.02)
            await self.give_up()
            self.assertEqual((await self.steps(job))["a"].status, "running")
            self.answered.set()
            await settle()
            self.assertEqual((await self.steps(job))["a"].status, "pending")
            await self.time.advance(20)
        self.assertEqual([(c.step.key, c.step.attempts) for c in self.holding.claims], [("a", 0)])

    async def test_a_save_that_never_answers_is_made_again_whether_or_not_it_was_kept(self) -> None:
        for saved in (False, True):
            with self.subTest(saved=saved):
                self.store, self.holding = InMemoryDocumentJobStore(), Holding()
                job = await self.job("a", "b")
                with self.silent("leave", saved=saved):
                    worker = await self.started(store_seconds=0.02, slots={"evidence": 1})
                    self.holding.answers["a"].set_result(DONE)
                    await self.give_up()
                    await self.time.advance(2)
                    self.assertEqual((await self.steps(job))["a"].status, "done")
                    self.assertEqual(self.holding.keys, ["a", "b"])
                    await worker.close()

    async def test_a_renewal_that_never_answers_is_made_again_or_stops_the_step(self) -> None:
        for first, cancelled in ((1, []), (1000, ["a"])):
            with self.subTest(first=first):
                self.store, self.holding = InMemoryDocumentJobStore(), Holding()
                await self.job("a")
                with self.silent("renew", first=first):
                    worker = await self.started(store_seconds=0.01, slots={"evidence": 1})
                    for _ in range(min(first, 4)):
                        await self.time.advance(30)
                        await self.give_up()
                    await self.time.advance(30)
                    self.assertEqual(self.holding.cancelled, cancelled)
                    await worker.close()


class WatchingTests(WorkerCase):
    def value(self, metric: Any, **labels: str) -> float:
        return (metric.labels(**labels) if labels else metric)._value.get()

    async def test_the_state_says_whether_steps_are_claimed(self) -> None:
        worker = self.worker()
        self.assertEqual(worker.state, "off")
        with self.assertLogs("tta_backend.document_jobs.worker", "INFO") as logs:
            worker.start()
            self.assertEqual(worker.state, "running")
            await worker.close()
        self.assertEqual(worker.state, "stopped")
        self.assertIn("evidence=2", logs.output[0])
        self.assertIn("closing", logs.output[1])

    async def test_a_loop_that_ends_by_itself_is_reported(self) -> None:
        worker = self.worker()
        with mock.patch.object(worker, "_pause", side_effect=RuntimeError("secret-text")), \
                self.assertLogs("tta_backend.document_jobs.worker", "ERROR") as logs:
            worker.start()
            await settle()
        self.assertEqual(worker.state, "stopped")
        self.assertIn("RuntimeError", logs.output[0])
        self.assertNotIn("secret-text", logs.output[0])

    async def test_steps_are_counted_as_they_are_worked_on_and_left(self) -> None:
        job = await self.job("a")
        await self.store.claim(
            kinds=("evidence",), now=self.time.now(), until=self.time.now(), max_jobs_per_user=1,
        )
        working = metrics.DOCUMENT_JOB_STEPS_IN_PROGRESS
        done, deaths = metrics.DOCUMENT_JOB_STEPS_LEFT_TOTAL, metrics.DOCUMENT_JOB_CLAIMS_AFTER_DEATH_TOTAL
        before = (
            self.value(working, kind="evidence"), self.value(done, kind="evidence", status="done"),
            self.value(deaths, kind="evidence"),
        )
        metrics.DOCUMENT_JOBS_LAST_LOOK.set(0)
        await self.started()
        self.assertGreater(self.value(metrics.DOCUMENT_JOBS_LAST_LOOK), 0)
        self.assertEqual(self.value(working, kind="evidence"), before[0] + 1)
        self.holding.answers["a"].set_result(DONE)
        await settle()
        self.assertEqual((await self.steps(job))["a"].status, "done")
        self.assertEqual(
            (self.value(working, kind="evidence"), self.value(done, kind="evidence", status="done"),
             self.value(deaths, kind="evidence")),
            (before[0], before[1] + 1, before[2] + 1),
        )

    async def test_a_worker_with_every_slot_busy_goes_on_looking(self) -> None:
        await self.job("a")
        await self.started(slots={"evidence": 1})
        self.assertEqual(self.holding.keys, ["a"])
        metrics.DOCUMENT_JOBS_LAST_LOOK.set(0)
        with mock.patch.object(self.store, "claim", side_effect=AssertionError("no slot is free")):
            await self.time.advance(20)
        self.assertGreater(self.value(metrics.DOCUMENT_JOBS_LAST_LOOK), 0)

    async def test_a_failed_look_is_not_a_look(self) -> None:
        metrics.DOCUMENT_JOBS_LAST_LOOK.set(0)
        with mock.patch.object(self.store, "claim", side_effect=ConnectionError("down")), \
                self.assertLogs("tta_backend.document_jobs.worker"):
            await self.started()
        self.assertEqual(self.value(metrics.DOCUMENT_JOBS_LAST_LOOK), 0)


class ErrorTests(WorkerCase):
    async def test_a_handler_that_raises_is_tried_again_as_its_claim_lapses_and_counted(self) -> None:
        job = await self.job("a")
        seen: list[int] = []

        async def failing(claim: Claim) -> StepOutcome:
            seen.append(claim.step.attempts)
            if claim.step.attempts >= 3:
                return StepOutcome(status="gap", reason="too many")
            raise ValueError("secret-text")

        with self.assertLogs("tta_backend.document_jobs.worker", "ERROR") as logs:
            await self.started({"evidence": failing})
            await self.time.advance(400)
        self.assertEqual(seen, [0, 1, 2, 3])
        self.assertEqual((await self.steps(job))["a"].status, "gap")
        self.assertIn("ValueError", logs.output[0])
        self.assertNotIn("secret-text", "".join(logs.output))

    async def test_a_save_that_fails_is_tried_again(self) -> None:
        job = await self.job("a")
        leave, tries = self.store.leave, 0

        async def failing(*args: Any, **kwargs: Any) -> JobStep:
            nonlocal tries
            tries += 1
            if tries == 1:
                raise ConnectionError("down")
            return await leave(*args, **kwargs)

        with mock.patch.object(self.store, "leave", failing):
            await self.started()
            self.holding.answers["a"].set_result(DONE)
            await settle()
            await self.time.advance(2)
        self.assertEqual(((await self.steps(job))["a"].status, tries), ("done", 2))


class StoppingTests(WorkerCase):
    async def test_closing_hands_steps_back_at_once_uncounted(self) -> None:
        job = await self.job("a", "b", "c")
        worker = await self.started()
        await worker.close()
        steps = await self.steps(job)
        self.assertEqual([(s.status, s.attempts, s.claim_token) for s in steps.values()], [("pending", 0, None)] * 3)
        self.assertEqual(sorted(self.holding.cancelled), ["a", "b"])
        self.assertEqual(len(self.holding.keys), 2)
        # Another worker takes them without waiting for a claim to lapse.
        await self.started()
        self.assertEqual([claim.was for claim in self.holding.claims[2:]], ["pending", "pending"])

    async def test_closing_does_not_wait_on_a_handler_that_will_not_stop(self) -> None:
        job = await self.job("a")
        release = asyncio.Event()

        async def stubborn(claim: Claim) -> StepOutcome:
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return DONE

        worker = await self.started({"evidence": stubborn})
        began = time.monotonic()
        await worker.close()
        self.assertLess(time.monotonic() - began, 2)
        self.assertEqual((await self.steps(job))["a"].status, "pending")
        release.set()
        await settle()
        self.assertEqual((await self.steps(job))["a"].status, "pending")

    async def test_a_step_that_ends_as_the_worker_closes_keeps_its_outcome(self) -> None:
        job = await self.job("a")

        async def finishing(claim: Claim) -> StepOutcome:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return DONE
            return DONE

        worker = await self.started({"evidence": finishing})
        await worker.close()
        self.assertEqual((await self.steps(job))["a"].status, "done")

    async def test_a_save_under_way_is_finished_when_the_worker_closes(self) -> None:
        job = await self.job("a")
        leave, saving, go = self.store.leave, asyncio.Event(), asyncio.Event()

        async def slow(*args: Any, **kwargs: Any) -> JobStep:
            saving.set()
            await go.wait()
            return await leave(*args, **kwargs)

        with mock.patch.object(self.store, "leave", slow):
            worker = await self.started()
            self.holding.answers["a"].set_result(DONE)
            await saving.wait()
            # Closing gives up on the save, which goes on by itself.
            await worker.close()
            go.set()
            await settle()
        self.assertEqual((await self.steps(job))["a"].status, "done")

    async def test_a_step_claimed_as_the_worker_closes_is_handed_back(self) -> None:
        job = await self.job("a")
        claim, claiming, go = self.store.claim, asyncio.Event(), asyncio.Event()

        async def slow(**kwargs: Any) -> Claim | None:
            claiming.set()
            await go.wait()
            return await claim(**kwargs)

        with mock.patch.object(self.store, "claim", slow):
            worker = await self.started()
            await claiming.wait()
            closing = asyncio.create_task(worker.close())
            await settle()
            go.set()
            await closing
        step = (await self.steps(job))["a"]
        self.assertEqual((step.status, step.attempts, self.holding.keys), ("pending", 0, []))

    async def test_closing_leaves_a_step_whose_claim_was_lost_alone(self) -> None:
        job = await self.job("a")
        worker = await self.started()
        await self.store.cancel_job(USER, job, now=self.time.now())
        await worker.close()
        self.assertEqual((await self.steps(job))["a"].status, "cancelled")

    async def test_stopping_a_step_waits_for_it_and_writes_nothing(self) -> None:
        job = await self.job("a", "b")
        worker = await self.started()
        with mock.patch.object(self.store, "leave") as leave:
            await worker.stop([(await self.steps(job))["a"].id])
        self.assertEqual(self.holding.cancelled, ["a"])
        leave.assert_not_called()


if __name__ == "__main__":
    unittest.main()
