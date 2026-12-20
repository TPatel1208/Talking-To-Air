"""What a model call is charged to, and the ledger that keeps one row per call."""
from __future__ import annotations

import asyncio
import datetime
import unittest
from contextlib import AsyncExitStack
from typing import Any
from unittest import mock

from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tta_backend.infrastructure import llm_usage
from tta_backend.infrastructure.llm_usage import (
    UNKNOWN,
    UsageLedger,
    UsageRow,
    charged_to,
    current_charge,
    ensure_usage_table,
    llm_step,
)
from tta_backend.infrastructure.metrics import LLM_USAGE_ROWS_DROPPED_TOTAL

AT = datetime.datetime(2026, 12, 1, 12, 0, tzinfo=datetime.UTC)


def row(n: int = 0, **kw: Any) -> UsageRow:
    values: dict[str, Any] = {
        "at": AT + datetime.timedelta(seconds=n), "feature": "chat", "step": "supervisor", "model": "m",
        "outcome": "success", "input_tokens": 100 + n, "output_tokens": 10, "cache_read_tokens": 50,
        "cache_creation_tokens": None,
    }
    return UsageRow(**{**values, **kw})


def dropped() -> float:
    return LLM_USAGE_ROWS_DROPPED_TOTAL._value.get()


class ChargeTests(unittest.IsolatedAsyncioTestCase):
    def test_nothing_set_is_unknown(self):
        self.assertEqual(current_charge(), (UNKNOWN, UNKNOWN))

    def test_the_innermost_feature_wins_and_each_scope_restores_the_outer(self):
        with charged_to("chat"), llm_step("supervisor"):
            self.assertEqual(current_charge(), ("chat", "supervisor"))
            with charged_to("document"), llm_step("writer"):
                self.assertEqual(current_charge(), ("document", "writer"))
            self.assertEqual(current_charge(), ("chat", "supervisor"))
        self.assertEqual(current_charge(), (UNKNOWN, UNKNOWN))

    def test_an_unknown_name_is_refused(self):
        with self.assertRaises(ValueError):
            with charged_to("billing"):
                pass
        with self.assertRaises(ValueError):
            with llm_step("thinking"):
                pass

    async def test_tasks_started_inside_a_scope_keep_its_charge(self):
        async def charge() -> tuple[str, str]:
            await asyncio.sleep(0)
            return current_charge()

        with charged_to("review"), llm_step("reviewer"):
            task = asyncio.create_task(charge())
        self.assertEqual(await task, ("review", "reviewer"))

    async def test_concurrent_scopes_do_not_see_each_other(self):
        started = asyncio.Event()

        async def inside(step: str) -> tuple[str, str]:
            with llm_step(step):
                started.set()
                await asyncio.sleep(0.01)
                return current_charge()

        with charged_to("document"):
            first = asyncio.create_task(inside("outline"))
            await started.wait()
            second = asyncio.create_task(inside("writer"))
            self.assertEqual(await asyncio.gather(first, second), [("document", "outline"), ("document", "writer")])


class LedgerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.written: list[list[UsageRow]] = []
        self.failures = 0

        async def write(connect: Any, rows: list[UsageRow]) -> None:
            if self.failures:
                self.failures -= 1
                raise ConnectionError("down")
            self.written.append(list(rows))

        self.enterContext(mock.patch.object(llm_usage, "write_rows", write))

    async def started(self, **kw: Any) -> UsageLedger:
        ledger = UsageLedger(interval_seconds=3600, **kw)
        ledger.start(object())  # type: ignore[arg-type]
        self.addAsyncCleanup(ledger.stop)
        return ledger

    async def test_a_ledger_never_started_keeps_nothing(self):
        ledger = UsageLedger()
        ledger.record(row())
        await ledger.flush()
        await ledger.stop()
        self.assertEqual(self.written, [])

    async def test_a_flush_writes_the_rows_in_call_order(self):
        ledger = await self.started()
        ledger.record(row(1))
        ledger.record(row(2))
        await ledger.flush()
        await ledger.flush()
        self.assertEqual(self.written, [[row(1), row(2)]])

    async def test_a_failed_write_is_retried_ahead_of_later_rows(self):
        ledger = await self.started()
        ledger.record(row(1))
        self.failures = 1
        with self.assertLogs(llm_usage.logger, "WARNING"):
            await ledger.flush()
        ledger.record(row(2))
        await ledger.flush()
        self.assertEqual(self.written, [[row(1), row(2)]])

    async def test_past_the_bound_the_oldest_rows_are_dropped_and_counted(self):
        ledger = await self.started(max_pending=2)
        before = dropped()
        for n in range(3):
            ledger.record(row(n))
        await ledger.flush()
        self.assertEqual(self.written, [[row(1), row(2)]])
        self.assertEqual(dropped() - before, 1)

    async def test_rows_put_back_after_a_failure_keep_to_the_bound(self):
        ledger = await self.started(max_pending=2)
        ledger.record(row(1))
        ledger.record(row(2))
        before = dropped()
        self.failures = 1
        with self.assertLogs(llm_usage.logger, "WARNING"):
            await ledger.flush()
        ledger.record(row(3))
        await ledger.flush()
        self.assertEqual(self.written, [[row(2), row(3)]])
        self.assertEqual(dropped() - before, 1)

    async def test_stop_writes_what_is_left_and_later_rows_are_not_kept(self):
        ledger = UsageLedger(interval_seconds=3600)
        ledger.start(object())  # type: ignore[arg-type]
        ledger.record(row(1))
        await ledger.stop()
        ledger.record(row(2))
        await ledger.flush()
        self.assertEqual(self.written, [[row(1)]])

    async def test_the_loop_flushes_on_its_own(self):
        ledger = UsageLedger(interval_seconds=0.01)
        ledger.start(object())  # type: ignore[arg-type]
        self.addAsyncCleanup(ledger.stop)
        ledger.record(row(1))
        for _ in range(100):
            if self.written:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(self.written, [[row(1)]])


class LedgerPostgresTests(PostgresTestCase):
    async def asyncSetUp(self) -> None:
        self._stack = AsyncExitStack()
        self.connect = await self._stack.enter_async_context(isolated_schema())

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()

    async def test_rows_reach_the_table_with_unreported_counts_left_null(self):
        await ensure_usage_table(self.connect)
        await ensure_usage_table(self.connect)
        ledger = UsageLedger(interval_seconds=3600)
        ledger.start(self.connect)
        ledger.record(row(1))
        ledger.record(row(2, feature="review", step="reviewer", outcome="error", input_tokens=None, output_tokens=None,
                           cache_read_tokens=None))
        await ledger.stop()
        async with self.connect() as conn:
            rows = await (await conn.execute(
                "SELECT at, feature, step, model, outcome, input_tokens, output_tokens, cache_read_tokens,"
                " cache_creation_tokens FROM llm_usage ORDER BY id"
            )).fetchall()
        self.assertEqual([UsageRow(*r) for r in rows], [
            row(1),
            row(2, feature="review", step="reviewer", outcome="error", input_tokens=None, output_tokens=None,
                cache_read_tokens=None),
        ])
