"""``scripts/try_document_job.py``: the job it makes is one the shipped workflows can run, and it removes only that."""
import contextlib
import importlib.util
import io
import unittest
from collections.abc import Awaitable
from pathlib import Path

from tests.document_jobs_helpers import CLAIM, DOCUMENT, USER
from tests.test_document_jobs_end_to_end_postgres import OnPostgres
from tests.test_harness_workflow_packs import CATALOGUE, DATASETS
from tta_backend.document_jobs.evidence import evidence_request
from tta_backend.document_jobs.model import StepOutcome
from tta_backend.document_jobs.store import PostgresDocumentJobStore

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "try_document_job.py"
_spec = importlib.util.spec_from_file_location("try_document_job", _PATH)
assert _spec is not None and _spec.loader is not None
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


class StepsTests(unittest.TestCase):
    def test_the_steps_are_ones_the_shipped_workflows_take(self) -> None:
        for step in script.steps_for(script.FIRST_DAY):
            with self.subTest(step.key):
                request = evidence_request(step.inputs)
                assert request is not None
                declared = CATALOGUE.get(step.inputs["workflow"], step.inputs["version"]).inputs
                given = step.inputs["inputs"]
                self.assertLessEqual(set(given), set(declared))
                self.assertLessEqual({name for name, one in declared.items() if not one.optional}, set(given))
                self.assertIn(given["quantity"], {config.quantity for config in DATASETS.values()})


class TryDocumentJobTests(OnPostgres):
    async def printed(self, work: Awaitable[None]) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            await work
        return out.getvalue()

    async def test_a_job_is_made_watched_and_removed(self) -> None:
        store = PostgresDocumentJobStore(self.connect)
        self.assertEqual(await script._the_user(), USER)
        await self.printed(script.start(store, USER, script.FIRST_DAY))
        job = await script._newest(store, USER)
        self.assertEqual([step.key for step in await store.steps(USER, job.id)], [step.key for step in script.steps_for(script.FIRST_DAY)])
        self.assertIn("Still going", await self.printed(script.watch(store, USER, 0)))

        now = script._now()
        for _ in script.steps_for(script.FIRST_DAY):
            claim = await store.claim(kinds={"evidence"}, now=now, until=now + CLAIM, max_jobs_per_user=1)
            assert claim is not None
            await store.leave(claim, StepOutcome(status="done"), now=now)
        self.assertIn("The job is done.", await self.printed(script.watch(store, USER, 0)))

        await self.printed(script.remove(store, USER))
        async with self.connect() as conn:
            left = await (await conn.execute("SELECT id FROM documents")).fetchall()
            jobs = await (await conn.execute("SELECT count(*) FROM document_jobs")).fetchone()
        self.assertEqual([row[0] for row in left], [DOCUMENT])
        self.assertEqual(jobs[0], 0)

    async def test_an_unfinished_job_is_removed_too(self) -> None:
        store = PostgresDocumentJobStore(self.connect)
        await self.printed(script.start(store, USER, script.FIRST_DAY))
        self.assertIn("Removed", await self.printed(script.remove(store, USER)))
        with self.assertRaises(SystemExit):
            await script._newest(store, USER)
