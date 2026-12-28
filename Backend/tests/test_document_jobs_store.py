"""The document job store's behaviour, written once and run against each store."""
import dataclasses
import datetime
import unittest
from typing import Any

from tta_backend.document_jobs.model import (
    JOB_ID_PATTERN,
    MAX_REASON_CHARS,
    MAX_STEPS,
    STEP_ID_PATTERN,
    Claim,
    ClaimLost,
    DocumentJob,
    InvalidPlan,
    JobClosed,
    JobExists,
    JobNotFound,
    JobStep,
    NewStep,
    StepOutcome,
    question_key,
)
from tta_backend.document_jobs.store import InMemoryDocumentJobStore
from tta_backend.documents.store import InMemoryDocumentStore

START = datetime.datetime(2026, 1, 5, 12, tzinfo=datetime.UTC)
USER = "user-a"
KINDS = ("evidence", "confirm", "section", "closing", "staff")
ASK = question_key({"ask": "Which?"})
DONE = StepOutcome(status="done")
GAP = StepOutcome(status="gap", reason="no data")
PENDING = StepOutcome(status="pending")


def at(seconds: float) -> datetime.datetime:
    return START + datetime.timedelta(seconds=seconds)


def waiting(until: float, reason: str | None = None) -> StepOutcome:
    return StepOutcome(status="waiting", next_check_at=at(until), reason=reason)


def asking(until: float | None = None, **question: Any) -> StepOutcome:
    return StepOutcome(
        status="asking", question=question or {"ask": "Which?"}, next_check_at=None if until is None else at(until),
    )


def step(key: str, *depends_on: str, kind: Any = "evidence", **rest: Any) -> NewStep:
    return NewStep(key=key, kind=kind, depends_on=depends_on, **rest)


class DocumentJobStoreContract:
    """Mixed into a test case that sets ``self.store`` and ``self.documents``."""

    async def make_job(self, *steps: NewStep, user: str = USER, now: float = 0) -> DocumentJob:
        document = await self.documents.create_document(user, "Report")
        return await self.store.create_job(
            user, document.id, steps or (step("a"),), outline="smoke", outline_version=1, now=at(now),
        )

    async def claim(self, now: float = 0, *, lease: float = 120, kinds=KINDS, jobs: int = 10) -> Claim | None:
        return await self.store.claim(kinds=kinds, now=at(now), until=at(now + lease), max_jobs_per_user=jobs)

    async def claimed(self, now: float = 0, **options: Any) -> Claim:
        claim = await self.claim(now, **options)
        assert claim is not None
        return claim

    async def claimed_keys(self, now: float = 0, **options: Any) -> list[str]:
        """Every step claimable at once, in the order it is given out."""
        keys = []
        while (claim := await self.claim(now, **options)) is not None:
            keys.append(claim.step.key)
        return keys

    async def step_of(self, job: DocumentJob, key: str = "a") -> JobStep:
        return next(s for s in await self.store.steps(job.user_id, job.id) if s.key == key)

    async def status_of(self, job: DocumentJob) -> str:
        return (await self.store.get_job(job.user_id, job.id)).status

    async def left(self, outcome: StepOutcome, now: float = 0) -> JobStep:
        return await self.store.leave(await self.claimed(now), outcome, now=at(now))

    # Creating and reading.

    async def test_a_created_job_reads_back_with_its_steps_in_plan_order(self):
        document = await self.documents.create_document(USER, "Report")
        job = await self.store.create_job(
            USER, document.id,
            [
                step("z", inputs={"days": ["2023-07-12"], "n": 1.5}),
                step("a", "z", kind="section", section_id="sec_1"),
                step("m", "z", "a", kind="closing"),
            ],
            outline="smoke", outline_version=3, now=START,
        )
        self.assertRegex(job.id, JOB_ID_PATTERN)
        self.assertEqual(
            (job.document_id, job.user_id, job.outline, job.outline_version, job.status, job.reason),
            (document.id, USER, "smoke", 3, "running", None),
        )
        self.assertEqual((job.created_at, job.updated_at), (START, START))
        self.assertEqual(await self.store.get_job(USER, job.id), job)
        self.assertEqual(await self.store.latest_job(USER, document.id), job)
        steps = await self.store.steps(USER, job.id)
        self.assertEqual([(s.position, s.key, s.kind) for s in steps], [
            (0, "z", "evidence"), (1, "a", "section"), (2, "m", "closing"),
        ])
        self.assertEqual(steps[0].inputs, {"days": ["2023-07-12"], "n": 1.5})
        self.assertEqual([s.depends_on for s in steps], [(), ("z",), ("z", "a")])
        self.assertEqual((steps[0].section_id, steps[1].section_id), (None, "sec_1"))
        for saved in steps:
            self.assertRegex(saved.id, STEP_ID_PATTERN)
            self.assertEqual((saved.status, saved.attempts, saved.run_id, saved.past_run_ids), ("pending", 0, None, ()))
            self.assertEqual((saved.job_id, saved.document_id, saved.user_id), (job.id, document.id, USER))

    async def test_a_job_needs_a_document_of_the_users(self):
        document = await self.documents.create_document(USER, "Report")
        for user, wanted in (("user-b", document.id), (USER, "doc_missing"), (USER, "doc\x00")):
            with self.assertRaises(JobNotFound):
                await self.store.create_job(user, wanted, [step("a")], outline="o", outline_version=1, now=START)
        self.assertIsNone(await self.store.latest_job(USER, document.id))

    async def test_a_document_has_one_unfinished_job(self):
        job = await self.make_job()

        async def again(now: float) -> DocumentJob:
            return await self.store.create_job(
                USER, job.document_id, [step("a")], outline="o", outline_version=1, now=at(now),
            )

        with self.assertRaises(JobExists):
            await again(1)
        await self.store.pause_job(USER, job.id, reason=None, now=at(1))
        with self.assertRaises(JobExists):
            await again(2)
        await self.store.cancel_job(USER, job.id, now=at(3))
        second = await again(4)
        self.assertEqual((await self.store.latest_job(USER, job.document_id)).id, second.id)
        await self.left(DONE, 5)
        self.assertEqual(await self.status_of(second), "done")
        third = await again(6)
        self.assertEqual((await self.store.latest_job(USER, job.document_id)).id, third.id)

    async def test_the_latest_job_is_the_unfinished_one_else_the_newest(self):
        old = await self.make_job()
        done = await self.left(DONE)

        async def another() -> DocumentJob:
            # All at one instant: the order they were saved in decides.
            return await self.store.create_job(
                USER, old.document_id, [step("a")], outline="o", outline_version=1, now=START,
            )

        async def latest() -> str:
            return (await self.store.latest_job(USER, old.document_id)).id

        for _ in range(3):
            newer = await another()
            self.assertEqual(await latest(), newer.id)
            await self.store.cancel_job(USER, newer.id, now=START)
            self.assertEqual(await latest(), newer.id)
        await self.store.retry_step(USER, old.id, done.id, now=at(1))
        self.assertEqual(await latest(), old.id)
        await self.store.pause_job(USER, old.id, reason=None, now=at(2))
        self.assertEqual(await latest(), old.id)
        await self.store.cancel_job(USER, old.id, now=at(3))
        self.assertEqual(await latest(), newer.id)

    async def test_a_value_nested_too_deeply_is_refused(self):
        document = await self.documents.create_document(USER, "Report")
        job, asked = await self.asked()
        for depth in (101, 500, 100_000):
            value: Any = 1
            for _ in range(depth):
                value = [value]
            with self.subTest(depth), self.assertRaises(ValueError):
                await self.store.answer_step(USER, job.id, asked.id, value, run_id="run_1", asked=ASK, now=START)
            with self.subTest(depth), self.assertRaises(InvalidPlan):
                await self.store.create_job(
                    USER, document.id, [step("a", inputs={"x": value})], outline="o", outline_version=1, now=START,
                )
        value = 1
        for _ in range(100):
            value = {"in": value}
        await self.store.answer_step(USER, job.id, asked.id, value, run_id="run_1", asked=ASK, now=START)
        self.assertEqual((await self.step_of(job)).answers, {ASK: value})

    async def test_a_plan_that_does_not_hold_together_saves_nothing(self):
        document = await self.documents.create_document(USER, "Report")
        plans = {
            "empty": [],
            "repeated key": [step("a"), step("a")],
            "later dependency": [step("a", "b"), step("b")],
            "own dependency": [step("a", "a")],
            "too many": [step(str(n)) for n in range(MAX_STEPS + 1)],
            "NUL key": [step("a\x00")],
            "surrogate key": [step("a\ud800")],
            "unknown kind": [step("a", kind="nonsense")],
            "NUL input": [step("a", inputs={"x": ["a\x00"]})],
            "surrogate input": [step("a", inputs={"\ud800": 1})],
            "NaN input": [step("a", inputs={"x": float("nan")})],
            "input that is not JSON": [step("a", inputs={"x": object()})],
        }
        for name, plan in plans.items():
            with self.subTest(name), self.assertRaises(InvalidPlan):
                await self.store.create_job(USER, document.id, plan, outline="o", outline_version=1, now=START)
        self.assertIsNone(await self.store.latest_job(USER, document.id))

    async def test_another_users_job_behaves_as_a_missing_one(self):
        job = await self.make_job()
        one = await self.step_of(job)
        other = await self.make_job()
        self.assertIsNone(await self.store.latest_job("user-b", job.document_id))
        self.assertIsNone(await self.store.latest_job(USER, "doc_missing"))
        for user, job_id in (("user-b", job.id), (USER, "job_missing"), (USER, "job\x00")):
            for call in (
                self.store.get_job(user, job_id), self.store.steps(user, job_id),
                self.store.pause_job(user, job_id, reason=None, now=START),
                self.store.resume_job(user, job_id, now=START), self.store.cancel_job(user, job_id, now=START),
            ):
                with self.assertRaises(JobNotFound):
                    await call
        for user, job_id, step_id in (
            ("user-b", job.id, one.id), (USER, other.id, one.id), (USER, job.id, "stp_missing"), (USER, job.id, "\x00"),
        ):
            for call in (
                self.store.answer_step(user, job_id, step_id, 1, run_id="r", asked=ASK, now=START),
                self.store.retry_step(user, job_id, step_id, now=START),
                self.store.skip_step(user, job_id, step_id, reason="no", now=START),
            ):
                with self.assertRaises(JobNotFound):
                    await call
        self.assertEqual(await self.step_of(job), one)

    async def test_callers_share_nothing_with_the_store(self):
        inputs: dict[str, Any] = {"days": ["one"]}
        job = await self.make_job(step("a", inputs=inputs))
        inputs["days"].append("two")
        (await self.step_of(job)).inputs["days"].append("three")
        claim = await self.claimed()
        self.assertEqual(claim.step.inputs, {"days": ["one"]})
        claim.step.inputs.clear()
        question: dict[str, Any] = {"options": ["x"]}
        await self.store.set_run(claim, "run_1", now=START)
        left = await self.store.leave(claim, StepOutcome(status="asking", question=question), now=START)
        question["options"].append("y")
        assert left.question is not None
        left.question["options"].append("z")
        self.assertEqual((await self.step_of(job)).question, {"options": ["x"]})
        value = ["yes"]
        asked = question_key({"options": ["x"]})
        await self.store.answer_step(USER, job.id, left.id, value, run_id="run_1", asked=asked, now=START)
        value.append("no")
        cancelled = await self.store.cancel_job(USER, job.id, now=START)
        cancelled[0].inputs.clear()
        saved = await self.step_of(job)
        self.assertEqual(saved.inputs, {"days": ["one"]})
        self.assertEqual(cancelled[0].answers, {asked: ["yes"]})

    # Claiming.

    async def test_a_claim_holds_the_step_as_saved(self):
        job = await self.make_job()
        claim = await self.claimed(5, lease=60)
        self.assertEqual(claim.was, "pending")
        self.assertEqual(claim.step, await self.step_of(job))
        self.assertEqual(
            (claim.step.status, claim.step.claim_token, claim.step.claimed_until, claim.step.attempts),
            ("running", claim.token, at(65), 0),
        )
        self.assertEqual(claim.step.updated_at, at(5))
        self.assertIsNone(await self.claim(5))

    async def test_only_the_kinds_asked_for_are_claimed(self):
        await self.make_job(step("e"), step("s", kind="section"), step("c", kind="closing"))
        self.assertIsNone(await self.claim(kinds=()))
        self.assertEqual((await self.claimed(kinds=("closing", "staff"))).step.key, "c")
        self.assertIsNone(await self.claim(kinds={"closing"}))
        self.assertEqual(await self.claimed_keys(kinds=("section", "evidence")), ["e", "s"])

    async def test_a_step_waits_until_all_it_depends_on_is_settled(self):
        job = await self.make_job(step("a"), step("b"), step("c", "a", "b"))
        first, second = await self.claimed(), await self.claimed()
        self.assertIsNone(await self.claim())
        await self.store.leave(first, DONE, now=at(1))
        self.assertIsNone(await self.claim(1))
        await self.store.leave(second, waiting(10), now=at(2))
        self.assertIsNone(await self.claim(3))
        await self.store.leave(await self.claimed(10), GAP, now=at(11))
        self.assertEqual((await self.claimed(11)).step.key, "c")
        self.assertEqual(await self.status_of(job), "running")

    async def test_a_pending_step_is_not_claimed_before_its_next_check(self):
        await self.make_job()
        await self.left(StepOutcome(status="pending", next_check_at=at(30)), 1)
        self.assertIsNone(await self.claim(29))
        self.assertEqual((await self.claimed(30)).was, "pending")

    async def test_waiting_and_asking_steps_are_claimed_once_their_check_is_due(self):
        for outcome in (waiting(30), asking(30, ask="connect")):
            with self.subTest(outcome.status):
                job = await self.make_job()
                await self.left(outcome)
                self.assertIsNone(await self.claim(29))
                claim = await self.claimed(30)
                self.assertEqual((claim.was, claim.step.attempts), (outcome.status, 0))
                self.assertEqual(claim.step.question, outcome.question)
                await self.store.cancel_job(USER, job.id, now=at(31))

    async def test_a_step_asking_only_a_person_is_never_claimed(self):
        await self.make_job()
        await self.left(asking())
        self.assertIsNone(await self.claim(10**8))

    async def test_a_lapsed_claim_is_taken_over_and_counted(self):
        await self.make_job()
        first = await self.claimed(0, lease=60)
        self.assertIsNone(await self.claim(59))
        second = await self.claimed(60, lease=60)
        self.assertEqual((second.was, second.step.id, second.step.attempts), ("running", first.step.id, 1))
        self.assertNotEqual(second.token, first.token)
        self.assertEqual((await self.claimed(120)).step.attempts, 2)

    async def test_a_lapsed_claim_can_no_longer_write(self):
        job = await self.make_job()
        first = await self.claimed(0, lease=60)
        second = await self.claimed(60)
        for call in (
            self.store.renew(first, until=at(500)), self.store.set_run(first, "run_x", now=at(61)),
            self.store.leave(first, DONE, now=at(61)), self.store.leave(first, waiting(70), now=at(61)),
        ):
            with self.assertRaises(ClaimLost):
                await call
        self.assertEqual(await self.step_of(job), second.step)
        self.assertEqual(await self.status_of(job), "running")

    async def test_a_claim_lapsed_but_not_taken_over_still_writes(self):
        job = await self.make_job()
        claim = await self.claimed(0, lease=60)
        await self.store.leave(claim, DONE, now=at(90))
        self.assertEqual(await self.status_of(job), "done")

    async def test_a_renewed_claim_is_held_longer(self):
        await self.make_job()
        claim = await self.claimed(0, lease=60)
        await self.store.renew(claim, until=at(200))
        self.assertIsNone(await self.claim(199))
        self.assertEqual((await self.claimed(200)).was, "running")

    async def test_the_step_ready_longest_goes_first(self):
        await self.make_job(step("wait"), step("died"), step("slow"), step("needs", "slow"), step("late"))
        await self.make_job(step("fresh"), now=20)
        order = {}
        for _ in range(4):
            claim = await self.claimed(0, lease=40)
            order[claim.step.key] = claim
        await self.store.leave(order["wait"], waiting(30), now=at(1))
        await self.store.leave(order["slow"], DONE, now=at(35))
        await self.store.leave(order["late"], StepOutcome(status="pending", next_check_at=at(45)), now=at(2))
        # "fresh" is among those never claimed and "wait", "died" and "late" among the others, which take turns.
        keys = [(await self.claimed(50 + n)).step.key for n in range(5)]
        self.assertEqual(keys, ["wait", "fresh", "died", "needs", "late"])

    async def test_steps_claimed_before_take_turns_with_those_never_claimed(self):
        job = await self.make_job(step("wait"), step("ask"), step("back"), step("died"), *(step(f"f{n}") for n in range(6)))
        held = {}
        for n in range(4):
            claim = await self.claimed(n, lease=40 - n)
            held[claim.step.key] = claim
        self.assertEqual(set(held), {"wait", "ask", "back", "died"})
        await self.store.leave(held["back"], PENDING, now=at(50))
        await self.store.leave(held["wait"], waiting(60), now=at(4))
        await self.store.leave(held["ask"], asking(55), now=at(4))
        # The last one claimed was new, so one claimed before is next; with none of those left, the new ones follow.
        keys = [(await self.claimed(60 + n, lease=500)).step.key for n in range(10)]
        self.assertEqual(keys, ["died", "f0", "back", "f1", "ask", "f2", "wait", "f3", "f4", "f5"])
        # Run again on a person's word, a step is one claimed before.
        await self.store.cancel_job(USER, job.id, now=at(71))
        again = await self.make_job(step("x"), step("y"), step("z"), now=80)
        claim = await self.claimed(80)
        await self.store.leave(claim, StepOutcome(status="gap", reason="none"), now=at(81))
        await self.store.retry_step(USER, again.id, claim.step.id, now=at(82))
        self.assertEqual([(await self.claimed(90 + n)).step.key for n in range(3)], ["x", "y", "z"])

    async def test_turns_are_taken_over_all_the_users_jobs(self):
        await self.make_job(step("a"), step("b"))
        await self.make_job(step("c"), step("d"), now=1)
        await self.left(waiting(5), 2)
        await self.left(waiting(6), 3)
        self.assertEqual([(await self.claimed(10 + n)).step.key for n in range(4)], ["a", "c", "b", "d"])

    async def test_three_hundred_new_steps_do_not_hold_back_due_downloads(self):
        await self.make_job(step("d0"), step("d1"), *(step(f"e{n}") for n in range(300)))
        for n in range(2):
            await self.left(waiting(15), n)
        keys = [(await self.claimed(15 + n, lease=900)).step.key for n in range(4)]
        self.assertEqual(sorted(k for k in keys if k[0] == "d"), ["d0", "d1"])

    async def test_checks_always_due_do_not_hold_back_new_steps(self):
        """Every check outlasts the interval to the next, so with two slots some check is always due."""
        await self.make_job(*(step(f"dead{n}") for n in range(4)), *(step(f"ok{n}") for n in range(5)))
        for n in range(4):
            await self.left(waiting(4), n)
        held, keys = [], []
        for n in range(12):
            if len(held) == 2:
                await self.store.leave(held.pop(0), waiting(100 * n), now=at(100 * n))
            held.append(await self.claimed(100 * n + 5, lease=900))
            keys.append(held[-1].step.key)
        self.assertEqual([k for k in dict.fromkeys(keys) if k.startswith("ok")], [f"ok{n}" for n in range(5)])
        self.assertEqual({k for k in keys if k.startswith("dead")}, {f"dead{n}" for n in range(4)})

    async def test_a_long_job_does_not_hold_up_another_users_short_one(self):
        """Two slots, each freed 20 seconds after it is filled."""
        for user in ("user-a", "user-c"):
            await self.make_job(*(step(f"e{n}") for n in range(300)), user=user)
        held, served = [], []
        for turn in range(12):
            if turn == 5:
                await self.make_job(step("only"), user="user-b", now=20 * turn - 1)
            if len(held) == 2:
                await self.store.leave(held.pop(0), waiting(5000), now=at(20 * turn))
            claim = await self.claimed(20 * turn)
            held.append(claim)
            served.append(claim.step.user_id[-1])
        self.assertEqual(served[5], "b")
        self.assertLessEqual(abs(served.count("a") - served.count("c")), 1)

    async def test_the_user_with_the_fewest_steps_running_goes_first(self):
        paused = await self.make_job(step("p"), user="user-b")
        await self.claimed(0, lease=100)
        await self.store.pause_job("user-b", paused.id, reason=None, now=at(1))
        await self.make_job(step("b"), user="user-b", now=1)
        await self.make_job(step("a1"), step("a2"), now=2)
        # The step still running in the paused job counts against its user.
        self.assertEqual([(await self.claimed(n, lease=300)).step.key for n in (3, 4)], ["a1", "b"])
        # A lapsed claim is nobody's work: user-b's one live claim equals user-a's, who was served longer ago.
        self.assertEqual((await self.claimed(101)).step.key, "a2")

    async def test_the_user_least_recently_given_a_step_goes_first(self):
        for user in ("user-a", "user-b"):
            await self.make_job(step("1"), step("2"), user=user)
        for n, user in enumerate(("user-a", "user-b", "user-a", "user-b")):
            claim = await self.claimed(n)
            self.assertEqual(claim.step.user_id, user)
            await self.store.leave(claim, DONE, now=at(n))
        # Counted over finished jobs too.
        await self.make_job(step("new"), user="user-b", now=5)
        await self.make_job(step("new"), user="user-a", now=6)
        self.assertEqual((await self.claimed(7)).step.user_id, "user-a")

    async def test_a_claim_keeps_when_it_was_made(self):
        job = await self.make_job()
        self.assertIsNone((await self.step_of(job)).claimed_at)
        claim = await self.claimed(3)
        self.assertEqual((claim.step.claimed_at, (await self.step_of(job)).claimed_at), (at(3), at(3)))
        self.assertEqual((await self.store.leave(claim, waiting(9), now=at(5))).claimed_at, at(3))
        again = (await self.claimed(9)).step
        self.assertEqual((again.claimed_at, again.first_claimed_at), (at(9), at(3)))
        self.assertEqual(await self.step_of(job), again)

    async def test_an_excused_death_takes_back_the_attempt_its_claim_counted(self):
        excused = StepOutcome(status="waiting", next_check_at=at(20), excused=True)
        job = await self.make_job()
        await self.claimed(0, lease=1)
        await self.claimed(1, lease=1)
        self.assertEqual((await self.left(excused, 2)).attempts, 1)
        # Claimed from waiting, so there is nothing to take back.
        self.assertEqual((await self.left(excused, 20)).attempts, 1)
        await self.claimed(20, lease=1)
        claim = await self.claimed(21)
        self.assertEqual(claim.step.attempts, 2)
        # A run lost under the claim is still counted.
        await self.store.set_run(claim, "run_1", unexpected=True, now=at(21))
        left = await self.store.leave(claim, StepOutcome(status="done", excused=True), now=at(22))
        self.assertEqual((left.attempts, (await self.step_of(job)).attempts), (2, 2))

    async def test_steps_ready_together_go_in_plan_order_oldest_job_first(self):
        await self.make_job(step("z"), step("b"), step("m"))
        await self.make_job(step("a"), step("c"))
        self.assertEqual(await self.claimed_keys(), ["z", "b", "m", "a", "c"])

    async def test_only_a_users_oldest_running_jobs_are_worked_on(self):
        jobs = [await self.make_job(step(f"a{n}"), now=n) for n in range(3)]
        await self.make_job(step("other"), user="user-b", now=9)
        self.assertIsNone(await self.claim(10, jobs=0))
        self.assertEqual(await self.claimed_keys(10, jobs=2), ["a0", "other", "a1"])
        # A paused job gives its place to the next.
        await self.store.pause_job(USER, jobs[0].id, reason=None, now=at(11))
        self.assertEqual(await self.claimed_keys(11, jobs=2), ["a2"])

    async def test_a_job_held_up_only_by_people_takes_no_other_jobs_place(self):
        """What each older job is left with decides whether the next one is worked on."""
        cases = {
            "asking": (asking(), True),
            "asking, to be checked later": (asking(5000), True),
            "waiting": (waiting(5000), False),
            "pending, not yet due": (StepOutcome(status="pending", next_check_at=at(5000)), False),
            "running": (None, False),
        }
        for name, (outcome, passes) in cases.items():
            with self.subTest(name):
                old = await self.make_job(step("a"), step("needs", "a"))
                claim = await self.claimed()
                if outcome is not None:
                    await self.store.leave(claim, outcome, now=START)
                new = await self.make_job(step("b"), now=1)
                self.assertEqual(await self.claimed_keys(2, jobs=1), ["b"] if passes else [])
                for job in (old, new):
                    await self.store.cancel_job(USER, job.id, now=at(3))

    async def test_an_asking_step_due_a_check_is_claimed_whatever_the_limit(self):
        for n in range(3):
            await self.make_job(step(f"q{n}"), step("needs", f"q{n}"), now=n)
            await self.store.leave(await self.claimed(n), asking(50), now=at(n))
        # The jobs hold up nobody while they ask, and each counts again once its step is being checked.
        await self.make_job(step("work"), now=9)
        self.assertEqual((await self.claimed(10, jobs=1)).step.key, "work")
        self.assertEqual(await self.claimed_keys(50, jobs=1), ["q0", "q1", "q2"])
        await self.make_job(step("later"), now=51)
        self.assertIsNone(await self.claim(52, jobs=1))

    async def test_nothing_of_a_job_that_is_not_running_is_claimed(self):
        job = await self.make_job(step("a"), step("b"), step("c"))
        await self.left(waiting(1))
        await self.claimed(0, lease=1)
        await self.store.pause_job(USER, job.id, reason=None, now=START)
        self.assertIsNone(await self.claim(100))
        await self.store.cancel_job(USER, job.id, now=at(1))
        self.assertIsNone(await self.claim(100))

    # A worker's writes.

    async def test_a_new_run_moves_the_old_one_to_the_past(self):
        job = await self.make_job()
        claim = await self.claimed()
        saved = await self.store.set_run(claim, "run_1", now=at(1))
        self.assertEqual((saved.run_id, saved.past_run_ids, saved.attempts, saved.updated_at), ("run_1", (), 0, at(1)))
        await self.store.set_run(claim, "run_2", unexpected=True, now=at(2))
        saved = await self.store.set_run(claim, "run_3", now=at(3))
        self.assertEqual((saved.run_id, saved.past_run_ids, saved.attempts), ("run_3", ("run_1", "run_2"), 1))
        self.assertEqual((saved.status, saved.claim_token), ("running", claim.token))
        self.assertEqual(await self.step_of(job), saved)
        same = await self.store.set_run(claim, "run_3", now=at(4))
        self.assertEqual((same.run_id, same.past_run_ids), ("run_3", ("run_1", "run_2")))
        with self.assertRaises(ValueError):
            await self.store.set_run(claim, "run\x00", now=at(5))

    async def test_leaving_gives_up_the_claim(self):
        for outcome in (PENDING, waiting(9, "downloading"), asking(9, ask="Which?"), DONE, GAP):
            with self.subTest(outcome.status):
                job = await self.make_job(step("a"), step("b", "a"))
                claim = await self.claimed()
                left = await self.store.leave(claim, outcome, now=at(1))
                self.assertEqual(
                    (left.status, left.reason, left.question, left.next_check_at),
                    (outcome.status, outcome.reason, outcome.question, outcome.next_check_at),
                )
                self.assertEqual((left.claim_token, left.claimed_until, left.updated_at), (None, None, at(1)))
                self.assertEqual(await self.step_of(job), left)
                with self.assertRaises(ClaimLost):
                    await self.store.leave(claim, DONE, now=at(2))
                with self.assertRaises(ClaimLost):
                    await self.store.renew(claim, until=at(99))
                await self.store.cancel_job(USER, job.id, now=at(3))

    async def test_a_wait_is_counted_from_when_it_began(self):
        await self.make_job()
        self.assertEqual((await self.left(waiting(10), 1)).waiting_since, at(1))
        claim = await self.claimed(10)
        self.assertEqual(claim.step.waiting_since, at(1))
        self.assertEqual((await self.store.leave(claim, waiting(20), now=at(11))).waiting_since, at(1))
        self.assertEqual((await self.left(PENDING, 20)).waiting_since, at(1))
        self.assertEqual((await self.left(waiting(30), 21)).waiting_since, at(1))
        # On something else than before, though it never stopped waiting.
        claim = await self.claimed(30)
        fresh = await self.store.leave(
            claim, StepOutcome(status="waiting", next_check_at=at(32), new_wait=True), now=at(31),
        )
        self.assertEqual(fresh.waiting_since, at(31))
        self.assertEqual((await self.left(waiting(33), 32)).waiting_since, at(31))
        self.assertIsNone((await self.left(asking(40), 33)).waiting_since)
        self.assertEqual((await self.left(waiting(50), 40)).waiting_since, at(40))
        self.assertIsNone((await self.left(DONE, 50)).waiting_since)

    async def test_the_job_is_done_when_its_last_step_is_settled(self):
        job = await self.make_job(step("a"), step("b"), step("c"))
        await self.left(DONE, 1)
        await self.left(GAP, 2)
        self.assertEqual(await self.status_of(job), "running")
        await self.left(DONE, 3)
        saved = await self.store.get_job(USER, job.id)
        self.assertEqual((saved.status, saved.updated_at), ("done", at(3)))

    async def test_a_paused_job_whose_last_step_finishes_is_done(self):
        job = await self.make_job()
        claim = await self.claimed()
        await self.store.pause_job(USER, job.id, reason="over the limit", now=at(1))
        await self.store.renew(claim, until=at(300))
        await self.store.leave(claim, DONE, now=at(2))
        saved = await self.store.get_job(USER, job.id)
        self.assertEqual((saved.status, saved.reason), ("done", None))

    async def test_reasons_are_cut_and_cleaned(self):
        job = await self.make_job(step("a"), step("b"))
        long = "a\x00b\ud800" + "x" * 2 * MAX_REASON_CHARS
        paused = await self.store.pause_job(USER, job.id, reason=long, now=START)
        self.assertEqual(paused, await self.store.get_job(USER, job.id))
        await self.store.resume_job(USER, job.id, now=START)
        left = await self.left(StepOutcome(status="gap", reason=long))
        skipped = await self.store.skip_step(USER, job.id, (await self.step_of(job, "b")).id, reason=long, now=START)
        for reason in (paused.reason, left.reason, skipped.reason):
            assert reason is not None
            self.assertEqual(len(reason), MAX_REASON_CHARS)
            self.assertTrue(reason.startswith("ab?x"))
        self.assertEqual(await self.step_of(job, "b"), skipped)

    async def test_a_question_is_cleaned_rather_than_refused(self):
        job = await self.make_job()
        await self.left(asking(ask="Which\x00?", options=["a\ud800"]))
        self.assertEqual((await self.step_of(job)).question, {"ask": "Which?", "options": ["a?"]})

    # Pausing, resuming and cancelling.

    async def test_only_a_running_job_is_paused_and_only_a_paused_one_resumed(self):
        job = await self.make_job()
        with self.assertRaises(JobClosed) as caught:
            await self.store.resume_job(USER, job.id, now=START)
        self.assertEqual(caught.exception.status, "running")
        paused = await self.store.pause_job(USER, job.id, reason="lunch", now=at(1))
        self.assertEqual((paused.status, paused.reason, paused.updated_at), ("paused", "lunch", at(1)))
        with self.assertRaises(JobClosed) as caught:
            await self.store.pause_job(USER, job.id, reason=None, now=at(2))
        self.assertEqual(caught.exception.status, "paused")
        resumed = await self.store.resume_job(USER, job.id, now=at(3))
        self.assertEqual((resumed.status, resumed.reason, resumed.updated_at), ("running", None, at(3)))
        self.assertEqual(await self.store.get_job(USER, job.id), resumed)
        await self.left(DONE, 4)
        for change in (
            self.store.pause_job(USER, job.id, reason=None, now=at(5)), self.store.resume_job(USER, job.id, now=at(5)),
            self.store.cancel_job(USER, job.id, now=at(5)),
        ):
            with self.assertRaises(JobClosed) as caught:
                await change
            self.assertEqual(caught.exception.status, "done")

    async def test_resuming_checks_waiting_steps_at_once_and_restarts_their_wait(self):
        job = await self.make_job(step("wait"), step("ask"), step("back"), step("checked"), step("idle", "ask"))
        for outcome in (waiting(5000), asking(5000)):
            await self.left(outcome, 1)
        for _ in range(2):
            await self.left(waiting(2), 1)
        await self.store.leave(await self.claimed(2), PENDING, now=at(3))
        checking = await self.claimed(3)
        self.assertEqual(checking.step.key, "checked")
        idle = await self.step_of(job, "idle")
        await self.store.pause_job(USER, job.id, reason=None, now=at(4))
        await self.store.resume_job(USER, job.id, now=at(1000))
        steps = {s.key: s for s in await self.store.steps(USER, job.id)}
        self.assertEqual((steps["wait"].next_check_at, steps["wait"].waiting_since), (at(1000), at(1000)))
        self.assertEqual((steps["ask"].next_check_at, steps["ask"].waiting_since), (at(5000), None))
        self.assertEqual(steps["idle"], idle)
        # A wait handed back or being checked is still the same wait.
        self.assertEqual((steps["back"].status, steps["back"].waiting_since), ("pending", at(1000)))
        self.assertEqual((steps["checked"].status, steps["checked"].waiting_since), ("running", at(1000)))
        left = await self.store.leave(checking, waiting(2000), now=at(1001))
        self.assertEqual(left.waiting_since, at(1000))

    async def test_cancelling_takes_every_unfinished_step(self):
        job = await self.make_job(step("done"), step("run"), step("wait"), step("ask"), step("idle", "run"))
        await self.left(DONE)
        held = await self.claimed()
        await self.store.set_run(held, "run_1", now=START)
        await self.left(waiting(50))
        await self.left(asking(50))
        before = {s.key: s for s in await self.store.steps(USER, job.id)}
        cancelled = await self.store.cancel_job(USER, job.id, now=at(9))
        self.assertEqual(cancelled, [before[key] for key in ("run", "wait", "ask", "idle")])
        self.assertEqual((cancelled[0].status, cancelled[0].run_id), ("running", "run_1"))
        after = {s.key: s for s in await self.store.steps(USER, job.id)}
        self.assertEqual(after["done"], before["done"])
        for key in ("run", "wait", "ask", "idle"):
            self.assertEqual(
                (after[key].status, after[key].claim_token, after[key].next_check_at, after[key].question),
                ("cancelled", None, None, None),
            )
        self.assertEqual(after["run"].run_id, "run_1")
        for call in (
            self.store.renew(held, until=at(99)), self.store.set_run(held, "run_2", now=at(10)),
            self.store.leave(held, DONE, now=at(10)),
        ):
            with self.assertRaises(ClaimLost):
                await call
        self.assertEqual(await self.status_of(job), "cancelled")
        with self.assertRaises(JobClosed):
            await self.store.cancel_job(USER, job.id, now=at(11))

    async def test_a_paused_job_can_be_cancelled(self):
        job = await self.make_job()
        await self.store.pause_job(USER, job.id, reason="x", now=START)
        self.assertEqual(len(await self.store.cancel_job(USER, job.id, now=START)), 1)
        self.assertEqual(await self.status_of(job), "cancelled")

    # Answering, retrying and skipping.

    async def asked(self, *rest: NewStep, until: float | None = None) -> tuple[DocumentJob, JobStep]:
        """A job whose first step's run_1 asks a question."""
        job = await self.make_job(step("a"), *rest)
        claim = await self.claimed()
        await self.store.set_run(claim, "run_1", now=START)
        return job, await self.store.leave(claim, asking(until), now=START)

    async def test_an_answer_makes_the_step_pending_and_is_kept(self):
        job, one = await self.asked(until=5000)
        value = {"monitors": ["09-011-0124"], "all": False}
        answered = await self.store.answer_step(USER, job.id, one.id, value, run_id="run_1", asked=ASK, now=at(1))
        self.assertEqual((answered.status, answered.answers, answered.next_check_at), ("pending", {ASK: value}, None))
        self.assertEqual((answered.run_id, answered.question), ("run_1", None))
        self.assertEqual(await self.step_of(job), answered)
        # Whatever becomes of its worker and its run, the person is not to be asked twice.
        self.assertEqual((await self.left(PENDING, 2)).answers, {ASK: value})
        await self.claimed(3, lease=10)
        claim = await self.claimed(13)
        self.assertEqual(claim.step.answers, {ASK: value})
        self.assertEqual((await self.store.set_run(claim, "run_1", now=at(13))).answers, {ASK: value})
        self.assertEqual((await self.store.set_run(claim, "run_2", now=at(13))).answers, {ASK: value})
        self.assertEqual((await self.store.leave(claim, waiting(20), now=at(14))).answers, {ASK: value})
        left = await self.left(DONE, 20)
        self.assertEqual((left.answers, await self.step_of(job)), ({ASK: value}, left))

    async def test_asking_a_question_again_drops_only_its_own_answer(self):
        job, one = await self.asked()
        await self.store.answer_step(USER, job.id, one.id, None, run_id="run_1", asked=ASK, now=at(1))
        second = question_key({"ask": "Where?"})
        self.assertEqual((await self.left(asking(ask="Where?"), 2)).answers, {ASK: None})
        both = await self.store.answer_step(USER, job.id, one.id, "NJ", run_id="run_1", asked=second, now=at(3))
        self.assertEqual(both.answers, {ASK: None, second: "NJ"})
        # Whichever run asks it.
        again = await self.left(asking(ask="Where?", run_id="run_9"), 4)
        self.assertEqual((again.answers, await self.step_of(job)), ({ASK: None}, again))

    async def test_an_answer_to_a_question_already_answered_is_refused(self):
        job, one = await self.asked()
        await self.store.answer_step(USER, job.id, one.id, "x", run_id="run_1", asked=ASK, now=at(1))
        second = await self.left(asking(ask="Where?"), 2)
        with self.assertRaises(JobClosed):
            await self.store.answer_step(USER, job.id, one.id, "x", run_id="run_1", asked=ASK, now=at(3))
        self.assertEqual(await self.step_of(job), second)

    async def test_a_question_has_one_key_as_left_as_saved_and_as_asked_again(self):
        questions: dict[str, dict[str, Any]] = {
            "nested, in any order": {"z": [{"b": 1, "a": None}], "a": True, "run_id": "run_1"},
            "unicode": {"ask": "\u00bfD\u00f3nde? \u2028 \U0001f30e"},
            "NUL and a surrogate": {"ask": "a\x00b\ud800", "k\x00": ["\udc00"]},
            "small and plain floats": {"options": [0.1, 1.0, 1e-7, 1.5e-300, 5e-324, 123456789.125, 2.5e15]},
            "large floats": {"options": [1e16, 1.2345678901234568e17, 1e20, 1.7e308, -3e22]},
            "zeros": {"options": [0, 0.0, -0.0]},
            "large whole numbers": {"options": [2**53 + 1, -(10**40)]},
            "a tuple": {"options": ("x", ("y",))},
        }
        for name, question in questions.items():
            with self.subTest(name):
                job = await self.make_job()
                claim = await self.claimed()
                await self.store.set_run(claim, "run_1", now=START)
                left = await self.store.leave(claim, StepOutcome(status="asking", question=question), now=START)
                saved = await self.step_of(job)
                assert left.question is not None and saved.question is not None
                key = question_key(left.question)
                self.assertEqual((repr(saved.question["options"]) if "options" in question else "", question_key(saved.question)),
                                 (repr(left.question["options"]) if "options" in question else "", key))
                await self.store.answer_step(USER, job.id, saved.id, "x", run_id="run_1", asked=key, now=START)
                again = await self.left(StepOutcome(status="asking", question={**question, "run_id": "run_2"}))
                self.assertEqual(again.answers, {})
                await self.store.cancel_job(USER, job.id, now=START)

    async def test_an_answer_reads_back_as_it_was_returned(self):
        value = {"numbers": [1e20, -0.0, 0.1, 1.2345678901234568e17, 7], "text": "\u00e9"}
        job, one = await self.asked()
        returned = await self.store.answer_step(USER, job.id, one.id, value, run_id="run_1", asked=ASK, now=at(1))
        self.assertEqual(returned.answers, {ASK: value})
        self.assertEqual(repr((await self.step_of(job)).answers[ASK]["numbers"]), repr(returned.answers[ASK]["numbers"]))

    async def test_only_the_question_being_asked_is_answered(self):
        job, one = await self.asked(step("b"))

        async def answer(step_id: str = one.id, run_id: str = "run_1", value: Any = 1, asked: str = ASK) -> JobStep:
            return await self.store.answer_step(USER, job.id, step_id, value, run_id=run_id, asked=asked, now=at(1))

        with self.assertRaises(JobClosed):
            await answer(run_id="run_0")
        with self.assertRaises(JobClosed):
            await answer(asked=question_key({"ask": "Which one?"}))
        for bad in ("a\x00", ["\ud800"], float("inf"), object()):
            with self.assertRaises(ValueError):
                await answer(value=bad)
        with self.assertRaises(JobClosed) as caught:
            await answer((await self.step_of(job, "b")).id)
        self.assertEqual(caught.exception.status, "pending")
        self.assertEqual(await self.step_of(job), one)
        # A paused job takes an answer and works on it once resumed.
        await self.store.pause_job(USER, job.id, reason=None, now=at(1))
        await answer()
        with self.assertRaises(JobClosed):
            await answer()
        self.assertIsNone(await self.claim(2))
        await self.store.cancel_job(USER, job.id, now=at(3))
        with self.assertRaises(JobClosed) as caught:
            await answer()
        self.assertEqual(caught.exception.status, "cancelled")

    async def test_a_retried_step_starts_clean(self):
        for outcome in (DONE, GAP, asking(50)):
            with self.subTest(outcome.status):
                job = await self.make_job(step("a", inputs={"n": 1}), step("b", "a"))
                await self.claimed(0, lease=1)
                claim = await self.claimed(1)
                await self.store.set_run(claim, "run_0", now=at(1))
                await self.store.leave(claim, asking(ask="Before?"), now=at(1))
                one = await self.step_of(job)
                await self.store.answer_step(
                    USER, job.id, one.id, "x", run_id="run_0", asked=question_key({"ask": "Before?"}), now=at(1),
                )
                claim = await self.claimed(1)
                await self.store.set_run(claim, "run_1", now=at(1))
                await self.store.set_run(claim, "run_2", unexpected=True, now=at(1))
                left = await self.store.leave(claim, outcome, now=at(2))
                retried = await self.store.retry_step(USER, job.id, left.id, now=at(3))
                self.assertEqual(retried, dataclasses.replace(
                    left, status="pending", run_id=None, past_run_ids=("run_0", "run_1", "run_2"), attempts=0, question=None,
                    answers={}, reason=None, next_check_at=None, waiting_since=None, retried_at=at(3), updated_at=at(3),
                ))
                self.assertEqual(await self.step_of(job), retried)
                self.assertEqual((await self.claimed(3)).step.key, "a")
                self.assertIsNone(await self.claim(3))
                await self.store.cancel_job(USER, job.id, now=at(4))

    async def test_retrying_runs_a_done_job_again(self):
        job = await self.make_job()
        done = await self.left(DONE)
        await self.store.retry_step(USER, job.id, done.id, now=at(1))
        self.assertEqual(await self.status_of(job), "running")
        await self.left(DONE, 2)
        self.assertEqual(await self.status_of(job), "done")

    async def test_retrying_leaves_a_paused_job_paused(self):
        job = await self.make_job(step("a"), step("b"))
        done = await self.left(DONE)
        await self.store.pause_job(USER, job.id, reason="x", now=at(1))
        await self.store.retry_step(USER, job.id, done.id, now=at(2))
        saved = await self.store.get_job(USER, job.id)
        self.assertEqual((saved.status, saved.reason), ("paused", "x"))

    async def test_a_done_job_is_not_run_again_beside_another(self):
        job = await self.make_job()
        done = await self.left(DONE)
        await self.store.create_job(USER, job.document_id, [step("a")], outline="o", outline_version=1, now=at(1))
        with self.assertRaises(JobExists):
            await self.store.retry_step(USER, job.id, done.id, now=at(2))
        self.assertEqual(await self.status_of(job), "done")
        self.assertEqual(await self.step_of(job), done)

    async def test_what_may_not_be_retried(self):
        job = await self.make_job(step("p"), step("r"), step("w"), step("later", "p"))
        claims = {c.step.key: c for c in [await self.claimed() for _ in range(3)]}
        await self.store.leave(claims["p"], PENDING, now=START)
        await self.store.leave(claims["w"], waiting(50), now=START)
        for key, status in (("p", "pending"), ("r", "running"), ("w", "waiting")):
            with self.assertRaises(JobClosed) as caught:
                await self.store.retry_step(USER, job.id, (await self.step_of(job, key)).id, now=at(1))
            self.assertEqual(caught.exception.status, status)
        done = await self.store.leave(claims["r"], DONE, now=at(1))
        await self.store.cancel_job(USER, job.id, now=at(2))
        with self.assertRaises(JobClosed) as caught:
            await self.store.retry_step(USER, job.id, done.id, now=at(3))
        self.assertEqual(caught.exception.status, "cancelled")

    async def test_skipping_turns_a_step_into_a_gap(self):
        job = await self.make_job(step("a"), step("w"), step("q"), step("p", "a"), step("end", "w", "q", "p"))
        held = await self.claimed()
        await self.left(waiting(50))
        await self.left(asking(50))
        for key in ("w", "q", "p"):
            one = await self.step_of(job, key)
            skipped = await self.store.skip_step(USER, job.id, one.id, reason="not needed", now=at(1))
            self.assertEqual(
                (skipped.status, skipped.reason, skipped.question, skipped.next_check_at, skipped.waiting_since),
                ("gap", "not needed", None, None, None),
            )
            self.assertEqual(await self.step_of(job, key), skipped)
            with self.assertRaises(JobClosed):
                await self.store.skip_step(USER, job.id, one.id, reason="again", now=at(1))
        with self.assertRaises(JobClosed) as caught:
            await self.store.skip_step(USER, job.id, held.step.id, reason="x", now=at(1))
        self.assertEqual(caught.exception.status, "running")
        self.assertEqual((await self.claimed(1)).step.key, "end")

    async def test_skipping_the_last_step_finishes_the_job(self):
        for paused in (False, True):
            with self.subTest(paused=paused):
                job = await self.make_job(step("a"), step("b"))
                await self.left(DONE)
                last = await self.step_of(job, "b")
                if paused:
                    await self.store.pause_job(USER, job.id, reason="x", now=at(1))
                with self.assertRaises(ValueError):
                    await self.store.skip_step(USER, job.id, last.id, reason=" \x00", now=at(2))
                await self.store.skip_step(USER, job.id, last.id, reason="no", now=at(2))
                self.assertEqual(await self.status_of(job), "done")
                with self.assertRaises(JobClosed) as caught:
                    await self.store.skip_step(USER, job.id, last.id, reason="no", now=at(3))
                self.assertEqual(caught.exception.status, "done")


class InMemoryDocumentJobStoreTests(DocumentJobStoreContract, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.documents = InMemoryDocumentStore()
        self.store = InMemoryDocumentJobStore(self.documents)

    async def test_without_a_document_store_any_document_will_do(self):
        store = InMemoryDocumentJobStore()
        job = await store.create_job(USER, "doc_x", [step("a")], outline="o", outline_version=1, now=START)
        self.assertEqual(await store.latest_job(USER, "doc_x"), job)


if __name__ == "__main__":
    unittest.main()
