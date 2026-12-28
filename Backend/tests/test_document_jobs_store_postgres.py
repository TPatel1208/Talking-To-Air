"""The document job store on a real Postgres: the same behaviour as in memory, and what happens when callers meet."""
import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest import mock

import psycopg
from psycopg_pool import AsyncConnectionPool

from tests.postgres_helpers import TEST_DATABASE_URL, PostgresTestCase, isolated_schema
from tests.test_document_jobs_store import ASK, DONE, GAP, KINDS, START, USER, DocumentJobStoreContract, at, step, waiting
from tta_backend.document_jobs import store as job_store
from tta_backend.document_jobs.model import Claim, ClaimLost, JobClosed, JobExists, JobNotFound, StepOutcome
from tta_backend.document_jobs.store import PostgresDocumentJobStore
from tta_backend.documents import store as document_store
from tta_backend.documents.store import PostgresDocumentStore
from tta_backend.utils import db


class _Watched:
    """A connection that calls ``after`` once each statement has run, inside the store's transaction."""

    def __init__(self, conn: Any, after: Callable[[str], Awaitable[None]]) -> None:
        self._conn, self._after = conn, after

    async def execute(self, query: str, params: Any = None) -> Any:
        cur = await self._conn.execute(query, params)
        await self._after(query)
        return cur

    def cursor(self) -> Any:
        return self._conn.cursor()


class PostgresDocumentJobStoreTests(DocumentJobStoreContract, PostgresTestCase):
    async def asyncSetUp(self) -> None:
        schema = isolated_schema()
        connect = await schema.__aenter__()
        self.addAsyncCleanup(schema.__aexit__, None, None, None)
        async with connect() as conn:
            cur = await conn.execute("SELECT current_setting('search_path')")
            self.schema = (await cur.fetchone())[0]  # type: ignore[index]
        # Open connections are kept, so callers meet in the database rather than queue to connect.
        pool = AsyncConnectionPool(
            TEST_DATABASE_URL, min_size=1, max_size=12, open=False, kwargs={"options": f"-c search_path={self.schema}"},
        )
        await pool.open()
        self.addAsyncCleanup(pool.close)
        # Through the app's own helper, on this test's pool.
        self.enterContext(mock.patch.object(db, "_pool", pool))
        self.connect = db.pg_connection
        await document_store.ensure_tables(self.connect)
        await job_store.ensure_tables(self.connect)
        self.documents = PostgresDocumentStore(self.connect)
        self.store = PostgresDocumentJobStore(self.connect)

    def interrupted(self, statement: str, then: Callable[[], Awaitable[None]]) -> PostgresDocumentJobStore:
        """A store that calls ``then`` the first time it has run a statement containing ``statement``."""
        waiting_for = [statement]

        async def after(query: str) -> None:
            if waiting_for and waiting_for[0] in query:
                waiting_for.clear()
                await then()

        @asynccontextmanager
        async def connect() -> AsyncIterator[Any]:
            async with self.connect() as conn:
                yield _Watched(conn, after)

        self.addCleanup(lambda: self.assertEqual(waiting_for, [], "the interruption never happened"))
        return PostgresDocumentJobStore(connect)

    async def blocked(self, count: int = 1) -> None:
        """Return once ``count`` of this schema's connections wait for a lock."""
        for _ in range(500):
            async with self.connect() as conn:
                # Only this test's connections can wait on rows of this test's tables.
                cur = await conn.execute(
                    """
                    SELECT count(DISTINCT w.pid) FROM pg_locks w WHERE NOT w.granted AND EXISTS (
                        SELECT 1 FROM pg_locks t JOIN pg_class c ON c.oid = t.relation
                        JOIN pg_namespace n ON n.oid = c.relnamespace
                        WHERE t.pid = w.pid AND n.nspname = %s
                    )
                    """,
                    (self.schema,),
                )
                if (await cur.fetchone())[0] >= count:  # type: ignore[index]
                    return
            await asyncio.sleep(0.01)
        self.fail(f"{count} callers never waited for a lock")

    # The tables.

    async def test_ensure_tables_may_run_again(self):
        job = await self.make_job()
        await job_store.ensure_tables(self.connect)
        self.assertEqual(await self.store.get_job(USER, job.id), job)

    async def test_ensure_tables_holds_no_table_while_it_waits_for_another(self):
        """A transaction that has the steps and then wants the jobs gets them, whatever ensure_tables waits for."""
        await self.make_job()
        async with self.connect() as conn:
            await conn.execute("UPDATE document_job_steps SET reason = 'x'")
            ensuring = asyncio.create_task(job_store.ensure_tables(self.connect))
            await self.blocked()
            await conn.execute("UPDATE document_jobs SET reason = 'x'")
        await ensuring

    async def test_deleting_a_document_removes_its_jobs_and_steps(self):
        job = await self.make_job()
        claim = await self.claimed()
        async with self.connect() as conn:
            await conn.execute("DELETE FROM documents WHERE id = %s", (job.document_id,))
        async with self.connect() as conn:
            for table in ("document_jobs", "document_job_steps"):
                cur = await conn.execute(f"SELECT count(*) FROM {table}")  # type: ignore[call-overload]
                self.assertEqual(await cur.fetchone(), (0,))
        for outcome in (DONE, waiting(5)):
            with self.assertRaises(ClaimLost):
                await self.store.leave(claim, outcome, now=START)

    async def test_the_database_refuses_what_the_store_would_not_write(self):
        job = await self.make_job()
        for error, statement in (
            (psycopg.errors.CheckViolation, "UPDATE document_jobs SET status = 'nonsense'"),
            (psycopg.errors.CheckViolation, "UPDATE document_job_steps SET status = 'nonsense'"),
            (psycopg.errors.CheckViolation, "UPDATE document_job_steps SET kind = 'nonsense'"),
            (
                psycopg.errors.UniqueViolation,
                "INSERT INTO document_job_steps (id, job_id, position, key, kind, status, inputs, created_at, updated_at)"
                " SELECT 'stp_x', job_id, 9, key, kind, status, inputs, created_at, updated_at FROM document_job_steps",
            ),
            (
                psycopg.errors.UniqueViolation,
                "INSERT INTO document_jobs (id, document_id, user_id, outline, outline_version, status, created_at,"
                " updated_at) SELECT 'job_x', document_id, user_id, outline, 1, 'paused', created_at, updated_at"
                " FROM document_jobs",
            ),
        ):
            with self.subTest(statement), self.assertRaises(error):
                async with self.connect() as conn:
                    await conn.execute(statement)  # type: ignore[call-overload]
        self.assertEqual(await self.status_of(job), "running")

    # Workers competing.

    async def test_workers_competing_never_get_the_same_step(self):
        for user in (USER, "user-b"):
            await self.make_job(*(step(f"s{n}") for n in range(60)), user=user)

        async def worker() -> list[str]:
            mine = []
            while (claim := await self.claim()) is not None:
                mine.append(claim.step.id)
            return mine

        taken = [one for mine in await asyncio.gather(*(worker() for _ in range(6))) for one in mine]
        self.assertEqual(len(taken), 120)
        self.assertEqual(len(set(taken)), 120)

    async def test_workers_racing_for_one_step_have_one_winner(self):
        for died in (False, True):
            with self.subTest(died=died):
                job = await self.make_job()
                if died:
                    await self.claimed(0, lease=1)
                claims = await asyncio.gather(*(self.claim(5) for _ in range(8)))
                won = [c for c in claims if c is not None]
                self.assertEqual(len(won), 1)
                self.assertEqual(won[0].step.attempts, int(died))
                await self.store.cancel_job(USER, job.id, now=at(6))

    async def test_workers_carry_a_plan_through_in_order(self):
        layers = 5
        plan = [
            step(f"{layer}.{n}", *(f"{layer - 1}.{m}" for m in range(6) if layer)) for layer in range(layers) for n in range(6)
        ]
        job = await self.make_job(*plan)
        settled: list[str] = []

        async def worker() -> None:
            while await self.status_of(job) == "running":
                claim = await self.claim()
                if claim is None:
                    await asyncio.sleep(0.005)
                    continue
                self.assertLessEqual(set(claim.step.depends_on), set(settled))
                # Noted before it is saved: once saved, another worker may claim what needed it.
                settled.append(claim.step.key)
                await self.store.leave(claim, DONE, now=START)

        await asyncio.wait_for(asyncio.gather(*(worker() for _ in range(5))), 60)
        self.assertEqual(sorted(settled), sorted(s.key for s in plan))
        self.assertEqual(await self.status_of(job), "done")

    async def test_a_claim_passes_over_a_locked_step_without_waiting(self):
        job = await self.make_job(step("a"), step("b"))
        async with self.connect() as conn:
            await conn.execute("SELECT 1 FROM document_job_steps WHERE key = 'a' FOR UPDATE")
            self.assertEqual((await asyncio.wait_for(self.claimed(), 5)).step.key, "b")
            self.assertIsNone(await asyncio.wait_for(self.claim(), 5))
        self.assertEqual((await self.step_of(job, "a")).status, "pending")

    async def test_a_claim_needs_no_lock_on_the_job(self):
        await self.make_job()
        async with self.connect() as conn:
            await conn.execute("SELECT 1 FROM document_jobs FOR UPDATE")
            self.assertIsNotNone(await asyncio.wait_for(self.claim(), 5))

    # A claim against what a person does.

    async def test_a_job_paused_while_a_step_is_being_claimed_is_left_alone(self):
        paused = await self.make_job(step("a"))
        other = await self.make_job(step("b"), now=1)

        async def pause() -> None:
            await self.store.pause_job(USER, paused.id, reason=None, now=at(2))

        store = self.interrupted("SKIP LOCKED", pause)
        claim = await store.claim(kinds=KINDS, now=at(2), until=at(9), max_jobs_per_user=5)
        assert claim is not None
        self.assertEqual(claim.step.job_id, other.id)
        self.assertEqual((await self.step_of(paused)).status, "pending")

    async def test_cancelling_waits_for_a_claim_under_way_and_takes_the_step(self):
        job = await self.make_job()
        tasks: list[asyncio.Task[Any]] = []

        async def cancel() -> None:
            tasks.append(asyncio.create_task(self.store.cancel_job(USER, job.id, now=at(1))))
            await self.blocked()

        store = self.interrupted("SELECT status FROM document_jobs", cancel)
        claim = await store.claim(kinds=KINDS, now=START, until=at(9), max_jobs_per_user=5)
        assert claim is not None
        self.assertEqual(await tasks[0], [claim.step])
        self.assertEqual((await self.step_of(job)).status, "cancelled")
        with self.assertRaises(ClaimLost):
            await self.store.set_run(claim, "run_1", now=at(2))

    async def test_a_change_to_a_step_being_claimed_finds_it_running(self):
        for change in ("skip", "answer", "retry"):
            with self.subTest(change):
                job, asked = await self.asked(until=5)
                tasks: list[asyncio.Task[Any]] = []

                async def begin(
                    change: str = change, job_id: str = job.id, step_id: str = asked.id,
                    tasks: list[asyncio.Task[Any]] = tasks,
                ) -> None:
                    calls: dict[str, Callable[[], Any]] = {
                        "skip": lambda: self.store.skip_step(USER, job_id, step_id, reason="no", now=at(6)),
                        "answer": lambda: self.store.answer_step(USER, job_id, step_id, 1, run_id="run_1", asked=ASK, now=at(6)),
                        "retry": lambda: self.store.retry_step(USER, job_id, step_id, now=at(6)),
                    }
                    tasks.append(asyncio.create_task(calls[change]()))
                    await self.blocked()

                store = self.interrupted("SELECT status FROM document_jobs", begin)
                claim = await store.claim(kinds=KINDS, now=at(6), until=at(9), max_jobs_per_user=5)
                assert claim is not None
                with self.assertRaises(JobClosed) as caught:
                    await tasks[0]
                self.assertEqual(caught.exception.status, "running")
                self.assertEqual(await self.step_of(job), claim.step)
                await self.store.cancel_job(USER, job.id, now=at(7))

    async def test_claims_racing_what_a_person_does_leave_a_consistent_job(self):
        for round_ in range(12):
            job, asked = await self.asked(step("b"), step("c"), until=5)
            change = (
                lambda job=job: self.store.cancel_job(USER, job.id, now=at(6)),
                lambda job=job: self.store.pause_job(USER, job.id, reason=None, now=at(6)),
                lambda job=job, asked=asked: self.store.skip_step(USER, job.id, asked.id, reason="no", now=at(6)),
                lambda job=job, asked=asked: self.store.retry_step(USER, job.id, asked.id, now=at(6)),
            )[round_ % 4]
            *claims, result = await asyncio.gather(*(self.claim(6) for _ in range(4)), change(), return_exceptions=True)
            for one in (*claims, result):
                self.assertFalse(isinstance(one, Exception) and not isinstance(one, JobClosed), one)
            held = [c for c in claims if isinstance(c, Claim)]
            self.assertEqual(len({c.step.id for c in held}), len(held))
            steps = {s.id: s for s in await self.store.steps(USER, job.id)}
            for claim in held:
                saved = steps[claim.step.id]
                if await self.status_of(job) == "cancelled":
                    self.assertEqual((saved.status, saved.claim_token), ("cancelled", None))
                else:
                    self.assertEqual((saved.status, saved.claim_token), ("running", claim.token))
            if round_ % 4 != 0:
                await self.store.cancel_job(USER, job.id, now=at(7))

    # A worker against the one that replaced it.

    async def test_a_lapsed_worker_leaving_as_its_step_is_taken_over_writes_nothing(self):
        for outcome in (DONE, waiting(50)):
            with self.subTest(outcome.status):
                job = await self.make_job()
                lapsed = await self.claimed(0, lease=1)
                tasks: list[asyncio.Task[Any]] = []

                async def leave(
                    lapsed: Claim = lapsed, outcome: StepOutcome = outcome, tasks: list[asyncio.Task[Any]] = tasks,
                ) -> None:
                    tasks.append(asyncio.create_task(self.store.leave(lapsed, outcome, now=at(2))))
                    await self.blocked()

                store = self.interrupted("SELECT status FROM document_jobs", leave)
                claim = await store.claim(kinds=KINDS, now=at(2), until=at(99), max_jobs_per_user=5)
                with self.assertRaises(ClaimLost):
                    await tasks[0]
                assert claim is not None
                self.assertEqual(await self.step_of(job), claim.step)
                self.assertEqual(await self.status_of(job), "running")
                await self.store.cancel_job(USER, job.id, now=at(3))

    async def test_a_step_being_left_is_not_taken_over(self):
        job = await self.make_job()
        lapsed = await self.claimed(0, lease=1)
        found: list[Claim | None] = []

        async def claim() -> None:
            found.append(await self.claim(2))

        await self.interrupted("s.claim_token = %s", claim).leave(lapsed, DONE, now=at(2))
        self.assertEqual(found, [None])
        self.assertEqual(await self.status_of(job), "done")

    async def test_renewing_as_the_step_is_taken_over_has_one_winner(self):
        await self.make_job()
        claim = await self.claimed(0, lease=1)
        for round_ in range(1, 10):
            now = round_ * 10
            renewed, taken = await asyncio.gather(
                self.store.renew(claim, until=at(now + 5)), self.claim(now, lease=5), return_exceptions=True,
            )
            if taken is None:
                self.assertIsNone(renewed)
            else:
                assert isinstance(taken, Claim)
                self.assertIsInstance(renewed, ClaimLost)
                claim = taken

    async def test_renewing_waits_for_a_takeover_and_is_refused(self):
        await self.make_job()
        lapsed = await self.claimed(0, lease=1)
        tasks: list[asyncio.Task[Any]] = []

        async def renew() -> None:
            tasks.append(asyncio.create_task(self.store.renew(lapsed, until=at(500))))
            await self.blocked()

        store = self.interrupted("SELECT status FROM document_jobs", renew)
        self.assertIsNotNone(await store.claim(kinds=KINDS, now=at(2), until=at(99), max_jobs_per_user=5))
        with self.assertRaises(ClaimLost):
            await tasks[0]

    # Finishing.

    async def test_the_last_two_steps_settling_together_finish_the_job(self):
        job = await self.make_job(step("a"), step("b"))
        first, second = await self.claimed(), await self.claimed()
        tasks: list[asyncio.Task[Any]] = []

        async def other() -> None:
            tasks.append(asyncio.create_task(self.store.leave(second, GAP, now=at(2))))
            await self.blocked()

        # The first has looked for unfinished steps and found the second, but has not committed.
        await self.interrupted("SELECT 1 FROM document_job_steps", other).leave(first, DONE, now=at(1))
        await tasks[0]
        self.assertEqual(await self.status_of(job), "done")

    async def test_a_leave_and_a_skip_of_the_last_two_steps_finish_the_job(self):
        for _ in range(4):
            job = await self.make_job(step("a"), step("b"))
            claim = await self.claimed()
            last = await self.step_of(job, "b")
            await asyncio.gather(
                self.store.leave(claim, DONE, now=at(1)),
                self.store.skip_step(USER, job.id, last.id, reason="no", now=at(1)),
            )
            self.assertEqual(await self.status_of(job), "done")

    async def test_a_cancelled_job_stays_cancelled_when_its_last_step_was_being_left(self):
        for _ in range(4):
            job = await self.make_job()
            claim = await self.claimed()
            left, cancelled = await asyncio.gather(
                self.store.leave(claim, DONE, now=at(1)), self.store.cancel_job(USER, job.id, now=at(1)),
                return_exceptions=True,
            )
            if isinstance(left, ClaimLost):
                self.assertIsInstance(cancelled, list)
                self.assertEqual(await self.status_of(job), "cancelled")
            else:
                self.assertIsInstance(cancelled, JobClosed)
                self.assertEqual(await self.status_of(job), "done")

    async def test_everything_at_once_on_one_job_never_deadlocks(self):
        job = await self.make_job(*(step(f"s{n}") for n in range(30)))

        async def worker(number: int) -> None:
            for turn in range(15):
                claim = await self.claim(turn, lease=0)
                if claim is None:
                    continue
                try:
                    await self.store.renew(claim, until=at(turn))
                    await self.store.leave(claim, (DONE, waiting(turn), GAP)[(turn + number) % 3], now=at(turn))
                except ClaimLost:
                    pass

        async def person() -> None:
            for turn in range(15):
                for change in (
                    lambda turn=turn: self.store.pause_job(USER, job.id, reason=None, now=at(turn)),
                    lambda turn=turn: self.store.resume_job(USER, job.id, now=at(turn)),
                ):
                    try:
                        await change()
                    except JobClosed:
                        pass

        await asyncio.wait_for(asyncio.gather(*(worker(n) for n in range(4)), person()), 60)
        await self.store.cancel_job(USER, job.id, now=at(99))
        self.assertNotIn("running", {s.status for s in await self.store.steps(USER, job.id)})

    # One unfinished job per document.

    async def test_two_jobs_created_at_once_leave_one(self):
        document = await self.documents.create_document(USER, "Report")
        made = await asyncio.gather(
            *(
                self.store.create_job(USER, document.id, [step("a"), step("b")], outline="o", outline_version=1, now=START)
                for _ in range(5)
            ),
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(one, JobExists) for one in made), 4)
        async with self.connect() as conn:
            cur = await conn.execute(
                "SELECT (SELECT count(*) FROM document_jobs), (SELECT count(*) FROM document_job_steps)"
            )
            self.assertEqual(await cur.fetchone(), (1, 2))

    async def test_a_retry_and_a_new_job_at_once_leave_one_running(self):
        for _ in range(4):
            job = await self.make_job()
            done = await self.left(DONE)
            results = await asyncio.gather(
                self.store.retry_step(USER, job.id, done.id, now=at(1)),
                self.store.create_job(USER, job.document_id, [step("a")], outline="o", outline_version=1, now=at(1)),
                return_exceptions=True,
            )
            self.assertEqual(sum(isinstance(one, JobExists) for one in results), 1, results)
            latest = await self.store.latest_job(USER, job.document_id)
            assert latest is not None
            await self.store.cancel_job(USER, latest.id, now=at(2))

    async def test_a_document_deleted_as_its_job_is_created_leaves_nothing(self):
        document = await self.documents.create_document(USER, "Report")
        async with self.connect() as conn:
            await conn.execute("DELETE FROM documents WHERE id = %s", (document.id,))
            task = asyncio.create_task(
                self.store.create_job(USER, document.id, [step("a")], outline="o", outline_version=1, now=START)
            )
            await self.blocked()
        with self.assertRaises(JobNotFound):
            await task
