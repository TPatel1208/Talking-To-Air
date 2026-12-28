"""The shared connection helper on a real pool: a cancelled task stays cancelled and leaves nothing open."""
import asyncio
from unittest import mock

from psycopg_pool import AsyncConnectionPool

from tests.postgres_helpers import TEST_DATABASE_URL, PostgresTestCase
from tta_backend.utils import db


class CancelledInsideAConnectionTests(PostgresTestCase):
    async def asyncSetUp(self) -> None:
        self.pool = AsyncConnectionPool(TEST_DATABASE_URL, min_size=1, max_size=1, open=False)
        await self.pool.open()
        self.addAsyncCleanup(self.pool.close)
        self.enterContext(mock.patch.object(db, "_pool", self.pool))

    async def _cancelled(self, statement: str | None) -> None:
        inside = asyncio.Event()

        async def work() -> None:
            async with db.pg_connection() as conn:
                await conn.execute("SELECT pg_advisory_xact_lock(7291)")
                inside.set()
                if statement is None:
                    await asyncio.Event().wait()
                else:
                    await conn.execute(statement)

        task = asyncio.create_task(work())
        await inside.wait()
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.wait({task}, timeout=10)
        self.assertTrue(task.cancelled())
        async with db.pg_connection() as conn:
            cur = await conn.execute("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND objid = 7291")
            self.assertEqual(await cur.fetchone(), (0,))

    async def test_between_statements(self) -> None:
        await self._cancelled(None)

    async def test_during_a_statement(self) -> None:
        await self._cancelled("SELECT pg_sleep(30)")
