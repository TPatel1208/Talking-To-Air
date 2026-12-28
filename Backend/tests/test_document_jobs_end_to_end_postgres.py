"""Document jobs with everything they save in Postgres: the app's use of them, and processes killed and restarted."""
from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import re
import tempfile
from collections.abc import Callable
from typing import Any
from unittest import mock

from psycopg_pool import AsyncConnectionPool

from tests import test_document_jobs_service as service
from tests.document_jobs_helpers import DOCUMENT, FETCH_INPUTS, FETCH_STEP, SPECS, START, USER, Engine, evidence, spec
from tests.postgres_helpers import TEST_DATABASE_URL, PostgresTestCase, isolated_schema
from tests.test_harness_workflow_runner_postgres import saver_in
from tta_backend.document_jobs import store as job_store
from tta_backend.document_jobs.evidence import EvidenceSteps
from tta_backend.document_jobs.model import JobStep, NewStep, question_key
from tta_backend.document_jobs.service import DocumentJobs
from tta_backend.document_jobs.store import PostgresDocumentJobStore
from tta_backend.document_jobs.worker import Worker
from tta_backend.documents import store as document_store
from tta_backend.harness.storage import ensure_tables, postgres_stores
from tta_backend.harness.testing import FakePlaces
from tta_backend.services.harness_chat import TurnPorts
from tta_backend.utils import db

# A download, then two steps that work on it, with findings to compare.
MEAN = {
    **spec(
        "mean",
        [
            FETCH_STEP,
            {"id": "average", "use": "operations.aggregate_time", "with": {"data": "$data", "stat": "mean"}},
            {"id": "level", "use": "operations.statistic", "with": {"data": "$average", "stat": "mean"}},
        ],
        {
            "findings": [{"name": "level", "value": "$level.summary.value", "unit": "$data.unit"}],
            "data": ["$data", "$average"],
        },
        FETCH_INPUTS,
    ),
    "products": {"quantity": "registry_default"},
}
FETCH = evidence("fetch")["inputs"]
_IDS = re.compile(r"\b([a-z]+)_[0-9a-f]{12,}\b")


class OnPostgres(PostgresTestCase):
    """``self.engine`` with every store, and the workflow checkpoints, in a schema of its own."""

    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        schema = isolated_schema()
        connect = await schema.__aenter__()
        self.addAsyncCleanup(schema.__aexit__, None, None, None)
        async with connect() as conn:
            row = await (await conn.execute("SELECT current_schema()")).fetchone()
        assert row is not None
        pool = AsyncConnectionPool(
            TEST_DATABASE_URL, min_size=2, max_size=10, open=False, kwargs={"options": f"-c search_path={row[0]}"},
        )
        await pool.open()
        self.addAsyncCleanup(pool.close)
        # Through the app's own helper, on this test's pool.
        self.enterContext(mock.patch.object(db, "_pool", pool))
        self.connect = db.pg_connection
        await ensure_tables(self.connect)
        await document_store.ensure_tables(self.connect)
        await job_store.ensure_tables(self.connect)
        async with self.connect() as conn:
            await conn.execute(
                "INSERT INTO documents (id, user_id, title, created_at, updated_at) VALUES (%s, %s, 'Report', %s, %s)",
                (DOCUMENT, USER, START, START),
            )
        saver = saver_in(self.connect)
        self.engine = Engine(tmp.name, {**SPECS, "mean": MEAN})
        self.engine.stores = postgres_stores(self.connect)
        self.engine.saver = await saver.__aenter__()  # type: ignore[assignment]
        self.addAsyncCleanup(saver.__aexit__, None, None, None)
        self.engine.store = PostgresDocumentJobStore(self.connect)  # type: ignore[assignment]
        self.engine.chat = self.engine.new_chat()


class PostgresCarryingTests(OnPostgres, service.CarryingTests):
    # Refused before the database is reached.
    test_a_misshapen_evidence_step_is_refused = None  # type: ignore[assignment]

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.jobs = self.service()


class PostgresControlTests(OnPostgres, service.ControlTests):
    # Nothing here depends on the database that the store's own tests do not cover.
    test_another_users_job_is_missing = None  # type: ignore[assignment]

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.jobs = self.service()


class Process:
    """A backend process that can be killed: from then on nothing it calls returns, so nothing it holds is cleaned up
    or written. ``bury`` ends what is left of it."""

    def __init__(self) -> None:
        self.killed = asyncio.Event()
        self._buried = asyncio.Event()
        self._watch: Callable[[str, tuple[Any, ...]], bool] = lambda name, args: False

    def kill(self) -> None:
        self.killed.set()

    def kill_after(self, when: Callable[[str, tuple[Any, ...]], bool]) -> None:
        """Kill it as soon as a call for which ``when(method, arguments)`` holds has taken effect."""
        self._watch = when

    def bury(self) -> None:
        self._buried.set()

    async def _alive(self) -> None:
        if self.killed.is_set():
            await self._buried.wait()
            raise RuntimeError("the process was killed")

    def owns(self, target: Any) -> Any:
        """``target`` as this process reaches it."""
        process = self

        class Reached:
            def __getattr__(self, name: str) -> Any:
                method = getattr(target, name)
                if not inspect.iscoroutinefunction(method):
                    return method

                async def call(*args: Any, **kwargs: Any) -> Any:
                    await process._alive()
                    result = await method(*args, **kwargs)
                    if process._watch(name, args):
                        process.kill()
                    await process._alive()
                    return result

                return call

        return Reached()


class RestartTests(OnPostgres):
    """One job whose process is killed or closed, and a fresh process finishing it."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.uninterrupted = await self.finished_without_interruption()

    def started(self, process: Process | None = None, *, wait: float = 0.02) -> DocumentJobs:
        """A process's jobs, being carried out: everything it reaches outside itself goes through ``process``."""
        engine, process = self.engine, process or Process()
        stores = dataclasses.replace(
            engine.stores, **{f.name: process.owns(getattr(engine.stores, f.name)) for f in dataclasses.fields(engine.stores)}
        )
        chat = engine.new_chat(stores)
        ports = chat._ports

        def reached(user_id: str, report: Any) -> TurnPorts:
            real = ports(user_id, report)

            async def build(context: Any, run_id: str) -> Any:
                env = await real.build_env(context, run_id)
                return dataclasses.replace(env, earthdata=process.owns(env.earthdata))

            return TurnPorts(build_env=build, earthdata=process.owns(real.earthdata))

        chat._ports = reached
        store = process.owns(engine.store)
        handler = EvidenceSteps(chat, store, now=engine.clock.now, retrieval_wait_seconds=wait)
        jobs = DocumentJobs(
            chat, store, now=engine.clock.now,
            worker=Worker(store, {"evidence": handler}, now=engine.clock.now, poll_seconds=0.02),
        )

        async def end() -> None:
            process.bury()
            await jobs.close()

        self.addAsyncCleanup(end)
        jobs.start()
        return jobs

    async def create(self, workflow: str = "mean", inputs: Any = FETCH) -> None:
        job = await self.engine.store.create_job(
            USER, DOCUMENT, [NewStep(key="only", kind="evidence", inputs=evidence(workflow, inputs))], outline="t",
            outline_version=1, now=self.engine.clock.now(),
        )
        self.engine.job_id = job.id

    async def until(self, status: str) -> JobStep:
        for _ in range(1000):
            step = await self.engine.step()
            if step.status == status:
                return step
            await asyncio.sleep(0.01)
        self.fail(f"the step stayed {step.status}: {step.reason}")

    async def polling(self) -> None:
        """Return once a download has been submitted and asked about."""
        for _ in range(1000):
            if self.engine.provider.checks:
                return
            await asyncio.sleep(0.01)
        self.fail("the download was never asked about")

    @staticmethod
    async def result_of(engine: Engine, step: JobStep) -> dict[str, Any]:
        """The step's saved result, with the ids that differ from run to run left out."""
        assert step.run_id is not None
        saved = (await engine.stores.results.get(USER, step.run_id)).model_dump_json()
        found: dict[str, Any] = json.loads(_IDS.sub(r"\1_*", saved))
        return found

    async def finished_without_interruption(self) -> dict[str, Any]:
        engine = Engine(self.engine.root, self.engine.specs)
        await engine.create("mean", FETCH)
        _, step = await engine.carry()
        self.assertEqual(step.status, "done", step.reason)
        result = await self.result_of(engine, step)
        self.assertTrue(result["findings"])
        return result

    async def assert_finished(self, *, attempts: int, lost: int) -> None:
        """The step ended as it would have undisturbed, on one download, with no run left open."""
        engine = self.engine
        step = await self.until("done")
        self.assertEqual((step.attempts, len(step.past_run_ids), step.claim_token), (attempts, lost, None))
        self.assertEqual((await engine.store.get_job(USER, engine.job_id)).status, "done")
        self.assertEqual(await self.result_of(engine, step), self.uninterrupted)
        self.assertEqual(len(engine.provider.jobs), 1)
        statuses = {run.id: run.status for run in await engine.runs()}
        self.assertEqual(statuses, {step.run_id: "done", **dict.fromkeys(step.past_run_ids, "cancelled")})

    async def test_killed_while_polling_a_download(self) -> None:
        engine, process = self.engine, Process()
        engine.provider.state = "running"
        await self.create()
        self.started(process, wait=30)
        await self.polling()
        process.kill()
        held = await engine.step()
        self.assertEqual((held.status, await engine.run_status(held.run_id)), ("running", "running"))
        engine.provider.state = "ready"
        # Until the claim lapses nobody else takes the step.
        self.started()
        await asyncio.sleep(0.2)
        self.assertEqual((await engine.step()).claim_token, held.claim_token)
        engine.lapse()
        await self.assert_finished(attempts=1, lost=1)

    async def test_killed_after_the_run_was_saved_as_waiting(self) -> None:
        engine, process = self.engine, Process()
        engine.provider.state = "running"
        await self.create()
        process.kill_after(lambda name, args: name == "finish_run" and args[2] == "waiting")
        self.started(process)
        await asyncio.wait_for(process.killed.wait(), 60)
        self.assertEqual((await engine.step()).status, "running")
        engine.provider.state = "ready"
        engine.lapse()
        self.started()
        await self.assert_finished(attempts=1, lost=0)

    async def test_killed_in_the_middle_of_the_workflow(self) -> None:
        engine, process = self.engine, Process()
        await self.create()
        process.kill_after(
            lambda name, args: name == "append" and getattr(args[1], "capability", "") == "operations.aggregate_time"
        )
        self.started(process)
        await asyncio.wait_for(process.killed.wait(), 60)
        held = await engine.step()
        self.assertEqual((held.status, await engine.run_status(held.run_id)), ("running", "running"))
        engine.lapse()
        self.started()
        await self.assert_finished(attempts=1, lost=1)

    async def test_killed_twice_in_one_job(self) -> None:
        engine, first, second = self.engine, Process(), Process()
        engine.provider.state = "running"
        await self.create()
        self.started(first, wait=30)
        await self.polling()
        first.kill()
        engine.lapse()
        engine.provider.state = "ready"
        second.kill_after(lambda name, args: name == "mint")
        self.started(second)
        await asyncio.wait_for(second.killed.wait(), 60)
        engine.lapse()
        self.started()
        await self.assert_finished(attempts=2, lost=2)

    async def test_closed_during_a_download_and_started_again(self) -> None:
        engine = self.engine
        engine.provider.state = "running"
        await self.create()
        jobs = self.started(wait=30)
        await self.polling()
        await jobs.close()
        step = await engine.step()
        self.assertEqual((step.status, step.attempts, step.claim_token), ("pending", 0, None))
        self.assertEqual(await engine.run_status(step.run_id), "cancelled")
        engine.provider.state = "ready"
        # The clock has not moved: the step is taken up at once.
        self.started()
        await self.assert_finished(attempts=0, lost=1)

    async def test_closed_after_two_answers_asks_nothing_again(self) -> None:
        engine, working = self.engine, asyncio.Event()

        async def resolve(*args: Any) -> Any:
            working.set()
            await asyncio.Event().wait()

        await self.create("ask-twice", {})
        jobs = self.started()
        given: dict[str, str] = {}
        with mock.patch.object(FakePlaces, "resolve", side_effect=resolve):
            for name, value in (("first", "one"), ("second", "New Jersey")):
                asking = await self.until("asking")
                assert asking.question is not None and asking.run_id is not None
                self.assertEqual(asking.question["step"], name)
                key = question_key(asking.question)
                await jobs.answer(USER, asking.job_id, asking.id, value, run_id=asking.run_id, asked=key)
                given[key] = value
            await asyncio.wait_for(working.wait(), 60)
            await jobs.close()
        closed = await engine.step()
        self.assertEqual((closed.status, closed.answers, closed.attempts), ("pending", given, 0))
        # Every status the step is left in from here on.
        left: list[str] = []
        leave = engine.store.leave

        async def watched(claim: Any, outcome: Any, **kwargs: Any) -> JobStep:
            left.append(outcome.status)
            return await leave(claim, outcome, **kwargs)

        with mock.patch.object(engine.store, "leave", watched):
            self.started()
            done = await self.until("done")
        self.assertEqual((left, done.attempts, done.answers), (["done"], 0, given))
        assert done.run_id is not None
        self.assertEqual(done.past_run_ids, (closed.run_id,))
        statuses = {run.id: run.status for run in await engine.runs()}
        self.assertEqual(statuses, {done.run_id: "done", closed.run_id: "cancelled"})

    async def test_two_processes_share_a_job_without_doing_a_step_twice(self) -> None:
        engine = self.engine
        job = await engine.store.create_job(
            USER, DOCUMENT, [NewStep(key=f"s{n}", kind="evidence", inputs=evidence("mean", FETCH)) for n in range(4)],
            outline="t", outline_version=1, now=engine.clock.now(),
        )
        self.started()
        self.started()
        for _ in range(1500):
            if (await engine.store.get_job(USER, job.id)).status == "done":
                break
            await asyncio.sleep(0.01)
        steps = await engine.store.steps(USER, job.id)
        self.assertEqual([(s.status, s.attempts, s.past_run_ids) for s in steps], [("done", 0, ())] * 4)
        self.assertEqual({r.id for r in await engine.runs()}, {s.run_id for s in steps})
