"""Grafana's Postgres role reads outcomes and model usage, never who ran them.

Runs observability/postgres/grafana-grants.sql against the real trace and usage tables,
then every Postgres panel's query as a role holding exactly those grants. A
panel that names a column the role may not read fails here instead of on the
dashboard.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from contextlib import AsyncExitStack
from typing import Any

import psycopg
from psycopg import errors, sql

from tests.postgres_helpers import TEST_DATABASE_URL, PostgresTestCase, isolated_schema
from tta_backend.harness.trace import ensure_tables
from tta_backend.infrastructure.llm_usage import ensure_usage_table

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "observability"))
_GRANTS = os.path.join(_ROOT, "postgres", "grafana-grants.sql")
_DASHBOARDS = os.path.join(_ROOT, "grafana", "dashboards")
_SOURCE = "harness-trace"


def _panel_queries() -> list[tuple[str, str]]:
    queries = []
    for name in sorted(os.listdir(_DASHBOARDS)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(_DASHBOARDS, name), encoding="utf-8") as handle:
            board = json.load(handle)
        for panel in board["panels"]:
            for target in panel.get("targets", []):
                if target.get("datasource", {}).get("uid") == _SOURCE:
                    queries.append((f"{name}: {panel['title']}", target["rawSql"]))
    return queries


def _expand_macros(query: str) -> str:
    """Grafana's $__timeFilter, as the last day, and $__timeGroupAlias, as days."""
    query = re.sub(
        r"\$__timeFilter\(([^)]+)\)",
        r"\1 BETWEEN now() - interval '1 day' AND now() + interval '1 minute'",
        query,
    )
    return re.sub(r"\$__timeGroupAlias\((\w+), '1d'\)", "date_trunc('day', \\1) AS \"time\"", query)


class GrafanaReaderTests(PostgresTestCase):
    async def asyncSetUp(self) -> None:
        self._stack = AsyncExitStack()
        self.connect = await self._stack.enter_async_context(isolated_schema())
        await ensure_tables(self.connect)
        await ensure_usage_table(self.connect)
        self.role = f"grafana_reader_test_{uuid.uuid4().hex[:12]}"
        role = sql.Identifier(self.role)
        with open(_GRANTS, encoding="utf-8") as handle:
            grants = handle.read().replace("grafana_reader", self.role)
        async with self.connect() as conn:
            row = await (await conn.execute("SELECT current_schema()")).fetchone()
            assert row is not None
            self.schema = str(row[0])
            await conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(role))
            await conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(sql.Identifier(self.schema), role))
            await conn.execute(grants)
            await conn.execute("CREATE TABLE unrelated (secret TEXT)")
            await conn.execute(
                "INSERT INTO harness_runs (user_id, id, conversation_id, mode, status, harness_release,"
                " started, ended) VALUES ('alice', 'run_1', 'conv_1', %s, 'failed', 'test', now(), now())",
                (json.dumps({"kind": "validated", "workflow": {"name": "wf", "version": 1}, "child_workflows": []}),),
            )
            await conn.execute(
                "INSERT INTO harness_trace_entries (user_id, run_id, seq, kind, capability, params, status,"
                " failure_category, reason, started, seconds)"
                " VALUES ('alice', 'run_1', 1, 'use', 'render.map', '{\"area\": \"a1\"}', 'failed',"
                " 'source_down', 'the source is down', now(), 1.5)"
            )
            await conn.execute(
                "INSERT INTO llm_usage (at, feature, step, model, outcome, input_tokens, output_tokens,"
                " cache_read_tokens, cache_creation_tokens)"
                " VALUES (now(), 'chat', 'supervisor', 'claude', 'success', 1000, 100, 600, 300)"
            )
            await conn.commit()
        # Cleanups run after asyncTearDown has dropped the schema and its grants.
        self.addAsyncCleanup(self._drop_role)

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()

    async def _drop_role(self) -> None:
        async with await psycopg.AsyncConnection.connect(TEST_DATABASE_URL, autocommit=True) as admin:
            await admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(self.role)))

    async def _as_reader(self, query: str) -> list[tuple[Any, ...]]:
        async with self.connect() as conn:
            await conn.execute(sql.SQL("SET ROLE {}").format(sql.Identifier(self.role)))
            rows = await (await conn.execute(query)).fetchall()  # type: ignore[arg-type]
            await conn.rollback()
            return rows

    async def test_every_dashboard_query_runs_as_the_reader(self) -> None:
        queries = _panel_queries()
        self.assertTrue(queries, "no dashboard panel uses the harness trace data source")
        for title, query in queries:
            with self.subTest(panel=title):
                rows = await self._as_reader(_expand_macros(query))
                self.assertTrue(rows, "the panel's query found none of the sample rows")

    async def test_the_estimated_cost_is_the_benchmarks_for_the_same_calls(self) -> None:
        async with self.connect() as conn:
            for model, *tokens in (("@gw/anthropic.claude-sonnet-5", 1_000_000, 10_000, 600_000, None),
                                   ("@gw/anthropic.claude-sonnet-5-5", 1_000_000, 0, 1_000_000, None),
                                   ("@gw/anthropic.claude-haiku-4-5@20251001", 100_000, 1_000, 0, 50_000)):
                await conn.execute(
                    "INSERT INTO llm_usage (at, feature, step, model, outcome, input_tokens, output_tokens,"
                    " cache_read_tokens, cache_creation_tokens)"
                    " VALUES (now(), 'chat', 'supervisor', %s, 'success', %s, %s, %s, %s)", (model, *tokens),
                )
            await conn.commit()
        [query] = [query for title, query in _panel_queries() if title.endswith(": Estimated cost")]
        [(cost,)] = await self._as_reader(_expand_macros(query))
        self.assertAlmostEqual(float(cost), (0.8 + 0.12 + 0.1) + 0.1 + (0.05 + 0.0625 + 0.005))

    async def test_who_and_what_are_refused(self) -> None:
        for query in (
            "SELECT user_id FROM harness_runs",
            "SELECT conversation_id FROM harness_runs",
            "SELECT * FROM harness_runs",
            "SELECT params FROM harness_trace_entries",
            "SELECT result FROM harness_trace_entries",
            "SELECT user_id FROM harness_trace_entries",
            "SELECT secret FROM unrelated",
        ):
            with self.subTest(query=query):
                with self.assertRaises(errors.InsufficientPrivilege):
                    await self._as_reader(query)

    async def test_the_reader_cannot_write(self) -> None:
        for query in (
            "DELETE FROM harness_trace_entries RETURNING seq",
            "DELETE FROM llm_usage RETURNING at",
        ):
            with self.subTest(query=query):
                with self.assertRaises(errors.InsufficientPrivilege):
                    await self._as_reader(query)
