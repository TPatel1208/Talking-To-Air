"""``sql/init_document_jobs.sql``, which sets up a new database, makes the tables the app makes when it starts."""
from pathlib import Path
from typing import Any

from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tta_backend.document_jobs import store as job_store
from tta_backend.documents import store as document_store
from tta_backend.harness.database import Connect

SCHEMA_SQL = Path(__file__).resolve().parents[2] / "sql" / "init_document_jobs.sql"
_TABLES = ["documents", "document_jobs", "document_job_steps"]


async def _described(connect: Connect) -> dict[str, list[Any]]:
    async with connect() as conn:
        async def rows(query: str) -> list[Any]:
            return await (await conn.execute(query, (_TABLES,))).fetchall()

        return {
            "columns": await rows(
                "SELECT table_name, column_name, udt_name, is_nullable, "
                "replace(column_default, current_schema() || '.', '') FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = ANY(%s) ORDER BY table_name, ordinal_position"
            ),
            "indexes": await rows(
                "SELECT tablename, replace(indexdef, current_schema() || '.', '') FROM pg_indexes "
                "WHERE schemaname = current_schema() AND tablename = ANY(%s) ORDER BY 1, 2"
            ),
            "constraints": await rows(
                "SELECT c.relname, k.conname, pg_get_constraintdef(k.oid) FROM pg_constraint k "
                "JOIN pg_class c ON c.oid = k.conrelid WHERE c.relnamespace = current_schema()::regnamespace "
                "AND c.relname = ANY(%s) ORDER BY 1, 2"
            ),
        }


async def _run_setup(connect: Connect) -> None:
    async with connect() as conn:
        await conn.execute(SCHEMA_SQL.read_text(encoding="utf-8"))


class SetupScriptTests(PostgresTestCase):
    async def test_it_makes_the_tables_the_app_makes(self) -> None:
        async with isolated_schema() as by_script, isolated_schema() as by_app:
            await _run_setup(by_script)
            await document_store.ensure_tables(by_app)
            await job_store.ensure_tables(by_app)
            made, expected = await _described(by_script), await _described(by_app)
        self.assertTrue(all(expected.values()))
        self.assertEqual(made, expected)

    async def test_the_app_starts_on_a_database_it_set_up_and_it_can_run_again(self) -> None:
        async with isolated_schema() as connect:
            await _run_setup(connect)
            await document_store.ensure_tables(connect)
            await job_store.ensure_tables(connect)
            before = await _described(connect)
            await _run_setup(connect)
            self.assertEqual(await _described(connect), before)
