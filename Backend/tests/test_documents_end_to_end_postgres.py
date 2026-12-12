"""The report flow on a real Postgres: document tables and harness results in one isolated schema.

The workflows run on in-memory stores, because their fixture only runs there;
the two results and the handles under their findings are then copied into the
Postgres stores, and everything after that reads and writes Postgres.
"""
import inspect

from tests.documents_fixture import (
    RecordedRuns,
    build_report,
    check_export,
    check_refusals,
    copy_into,
    references,
    run_recorded,
)
from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tests.test_harness_workflow_packs_run import PackRun
from tta_backend.documents import store as document_store
from tta_backend.documents.service import DocumentService
from tta_backend.documents.store import PostgresDocumentStore
from tta_backend.harness.storage import ensure_tables, postgres_stores


class _Recorder(PackRun):
    """Runs the workflows in memory; it has no tests of its own."""


async def recorded() -> RecordedRuns:
    case = _Recorder()
    await case.asyncSetUp()
    try:
        return await run_recorded(case)
    finally:
        await _clean_up(case)


async def _clean_up(case: _Recorder) -> None:
    """Run the case's cleanups here, newest first, raising on any failure.

    The case never ran under unittest's runner, so its doCleanups would find no
    asyncio runner, record every cleanup as failed and leave the AirNow and AQS
    patches in place for every later test.
    """
    while case._cleanups:
        function, args, kwargs = case._cleanups.pop()
        outcome = function(*args, **kwargs)
        if inspect.isawaitable(outcome):
            await outcome


class ReportEndToEndPostgres(PostgresTestCase):
    async def asyncSetUp(self) -> None:
        self.runs = await recorded()
        schema = isolated_schema()
        self.connect = await schema.__aenter__()
        self.addAsyncCleanup(schema.__aexit__, None, None, None)
        await ensure_tables(self.connect)
        await document_store.ensure_tables(self.connect)
        self.stores = postgres_stores(self.connect)
        await copy_into(self.runs, self.stores)
        self.store = PostgresDocumentStore(self.connect)
        self.service = DocumentService(self.store, references(self.stores, self.runs))

    async def test_a_checked_section_commits_and_a_corrupted_copy_is_refused(self):
        report = await build_report(self.service, self.runs)
        stored = await self.store.get_section(self.runs.user_id, report.monitoring.id)
        self.assertEqual((stored.version, stored.status), (1, "draft"))
        await check_refusals(self, self.service, self.store, self.runs, report)

    async def test_the_export_reads_back_from_postgres(self):
        report = await build_report(self.service, self.runs)
        await check_export(self, self.store, self.stores, self.runs, report)
