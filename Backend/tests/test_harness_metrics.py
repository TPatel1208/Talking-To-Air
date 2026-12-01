"""The harness step, run and MCP call metrics.

Counters are process-wide, so every assertion reads a delta around the action.
"""
from __future__ import annotations

import asyncio
import datetime
import unittest

import httpx
from prometheus_client import REGISTRY

import tta_backend.earthdata_mcp.results as results
from tta_backend.earthdata_mcp.results import MCPToolError, call_tool
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.results import Mode
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.trace import (
    UNRECORDABLE_REASON,
    FailureCategory,
    InMemoryTraceStore,
    InvalidTrace,
    MeteredTraceStore,
    Run,
    RunClosed,
    StepFailure,
    StepRecorder,
    TraceStore,
    new_run_id,
)
from tta_backend.infrastructure.metrics import NO_LABEL, initialize_capability_labelsets

T0 = datetime.datetime(2026, 11, 30, 12, 0, 0, tzinfo=datetime.UTC)


def value(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def steps(kind: str, capability: str, status: str, category: str = NO_LABEL) -> float:
    return value(
        "harness_steps_total", kind=kind, capability=capability, status=status, failure_category=category
    )


def step_seconds(kind: str, capability: str, status: str) -> tuple[float, float]:
    labels = {"kind": kind, "capability": capability, "status": status}
    return (
        value("harness_step_duration_seconds_count", **labels),
        value("harness_step_duration_seconds_sum", **labels),
    )


class FakeTime:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> datetime.datetime:
        return T0 + datetime.timedelta(seconds=self.t)

    def monotonic(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class StepMetricsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = InMemoryTraceStore()
        self.clock = FakeTime()
        run = Run(id=new_run_id(), user_id="alice", conversation_id="c1", mode=Mode.exploratory(), started=T0)
        await self.store.start_run(run)
        self.recorder = StepRecorder(self.store, "alice", run.id, now=self.clock.now, monotonic=self.clock.monotonic)

    async def test_a_done_step_is_counted_and_timed(self) -> None:
        before, before_count = steps("use", "metrics.done", "done"), step_seconds("use", "metrics.done", "done")
        async with self.recorder.step(kind="use", capability="metrics.done"):
            self.clock.advance(2.5)
        self.assertEqual(steps("use", "metrics.done", "done") - before, 1)
        count, seconds = step_seconds("use", "metrics.done", "done")
        self.assertEqual((count - before_count[0], seconds - before_count[1]), (1, 2.5))

    async def test_a_step_failure_is_counted_with_its_category(self) -> None:
        before = steps("use", "metrics.failure", "failed", "no_data")
        with self.assertRaises(StepFailure):
            async with self.recorder.step(kind="use", capability="metrics.failure"):
                raise StepFailure(FailureCategory.NO_DATA, "nothing there")
        self.assertEqual(steps("use", "metrics.failure", "failed", "no_data") - before, 1)

    async def test_any_other_exception_is_an_internal_error(self) -> None:
        before = steps("use", "metrics.crash", "failed", "internal_error")
        with self.assertRaises(ValueError):
            async with self.recorder.step(kind="use", capability="metrics.crash"):
                raise ValueError("boom")
        self.assertEqual(steps("use", "metrics.crash", "failed", "internal_error") - before, 1)

    async def test_cancellation_is_counted_as_cancelled(self) -> None:
        before = steps("use", "metrics.cancel", "failed", "cancelled")
        with self.assertRaises(asyncio.CancelledError):
            async with self.recorder.step(kind="use", capability="metrics.cancel"):
                raise asyncio.CancelledError
        self.assertEqual(steps("use", "metrics.cancel", "failed", "cancelled") - before, 1)

    async def test_an_unrecordable_outcome_counts_as_the_entry_written_in_its_place(self) -> None:
        before_done = steps("use", "metrics.unrecordable", "done")
        before_failed = steps("use", "metrics.unrecordable", "failed", "internal_error")
        with self.assertRaises(InvalidTrace):
            async with self.recorder.step(kind="use", capability="metrics.unrecordable") as scope:
                scope.result = object()
        [entry] = await self.store.entries("alice", self.recorder._run_id)
        self.assertEqual(entry.reason, UNRECORDABLE_REASON)
        self.assertEqual(steps("use", "metrics.unrecordable", "done") - before_done, 0)
        self.assertEqual(steps("use", "metrics.unrecordable", "failed", "internal_error") - before_failed, 1)

    async def test_a_step_without_a_capability_is_labelled_none(self) -> None:
        before = steps("agent", NO_LABEL, "done")
        async with self.recorder.step(kind="agent"):
            pass
        self.assertEqual(steps("agent", NO_LABEL, "done") - before, 1)

    async def test_a_step_is_counted_even_when_its_entry_cannot_be_stored(self) -> None:
        class Down(InMemoryTraceStore):
            async def append(self, user_id, entry, *, seq=None):  # type: ignore[no-untyped-def]
                raise ConnectionError("database down")

        down = Down()
        run = Run(id=new_run_id(), user_id="alice", conversation_id="c1", mode=Mode.exploratory(), started=T0)
        await down.start_run(run)
        recorder = StepRecorder(down, "alice", run.id, now=self.clock.now, monotonic=self.clock.monotonic)
        before = steps("use", "metrics.store_down", "done")
        with self.assertRaises(ConnectionError):
            async with recorder.step(kind="use", capability="metrics.store_down"):
                pass
        self.assertEqual(steps("use", "metrics.store_down", "done") - before, 1)


class RunMetricsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = MeteredTraceStore(InMemoryTraceStore())

    def runs(self, mode_kind: str, nested: str, status: str) -> tuple[float, float]:
        labels = {"mode_kind": mode_kind, "nested": nested, "status": status}
        return (
            value("harness_runs_total", **labels),
            value("harness_run_duration_seconds_sum", **labels),
        )

    async def test_a_finished_run_is_counted_and_timed(self) -> None:
        run = Run(id=new_run_id(), user_id="u", conversation_id="c", mode=Mode.validated("wf", 1), started=T0)
        await self.store.start_run(run)
        before = self.runs("validated", "false", "done")
        finished = await self.store.finish_run("u", run.id, "done", T0 + datetime.timedelta(seconds=42))
        self.assertEqual(finished.status, "done")
        count, seconds = self.runs("validated", "false", "done")
        self.assertEqual((count - before[0], seconds - before[1]), (1, 42))

    async def test_a_child_run_is_labelled_nested(self) -> None:
        parent = Run(id=new_run_id(), user_id="u", conversation_id="c", mode=Mode.exploratory(), started=T0)
        child = Run(id=new_run_id(), user_id="u", conversation_id="c", mode=Mode.draft("wf", 2),
                    started=T0, parent_run_id=parent.id)
        await self.store.start_run(parent)
        await self.store.start_run(child)
        before = self.runs("draft", "true", "failed")
        await self.store.finish_run("u", child.id, "failed", T0)
        self.assertEqual(self.runs("draft", "true", "failed")[0] - before[0], 1)

    async def test_a_pause_is_counted_under_its_own_status(self) -> None:
        run = Run(id=new_run_id(), user_id="u", conversation_id="c", mode=Mode.exploratory(), started=T0)
        await self.store.start_run(run)
        before = self.runs("exploratory", "false", "needs_input")
        await self.store.finish_run("u", run.id, "needs_input", T0)
        await self.store.resume_run("u", run.id)
        self.assertEqual(self.runs("exploratory", "false", "needs_input")[0] - before[0], 1)
        self.assertEqual((await self.store.get_run("u", run.id)).status, "running")

    async def test_a_refused_finish_counts_nothing(self) -> None:
        run = Run(id=new_run_id(), user_id="u", conversation_id="c", mode=Mode.exploratory(), started=T0)
        await self.store.start_run(run)
        await self.store.finish_run("u", run.id, "done", T0)
        before = self.runs("exploratory", "false", "done")
        with self.assertRaises(RunClosed):
            await self.store.finish_run("u", run.id, "done", T0)
        self.assertEqual(self.runs("exploratory", "false", "done")[0], before[0])

    def test_the_harness_stores_are_metered(self) -> None:
        traces: TraceStore = memory_stores().traces
        self.assertIsInstance(traces, MeteredTraceStore)


class _Tool:
    def __init__(self, name: str, error: BaseException | None = None) -> None:
        self.name = name
        self.error = error

    async def ainvoke(self, kwargs):  # type: ignore[no-untyped-def]
        if self.error is not None:
            raise self.error
        return {"ok": True}


def mcp_calls(tool: str, outcome: str) -> float:
    return value("mcp_tool_call_duration_seconds_count", tool=tool, outcome=outcome)


class McpCallMetricsTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_outcome_is_timed_under_the_tool_name(self) -> None:
        cases = [
            ("metrics_ok", None, "ok", None),
            ("metrics_down", httpx.ConnectError("reset"), "unavailable", MCPToolError),
            ("metrics_bug", ValueError("bad"), "error", ValueError),
            ("metrics_cancel", asyncio.CancelledError(), "cancelled", asyncio.CancelledError),
        ]
        for name, error, outcome, raised in cases:
            with self.subTest(outcome=outcome):
                before = mcp_calls(name, outcome)
                if raised is None:
                    await call_tool(_Tool(name, error), {})
                else:
                    with self.assertRaises(raised):
                        await call_tool(_Tool(name, error), {})
                self.assertEqual(mcp_calls(name, outcome) - before, 1)

    async def test_the_timed_call_is_the_real_one(self) -> None:
        self.assertIsNot(results.call_tool, results._call_tool)
        self.assertEqual(await call_tool(_Tool("metrics_passthrough"), {}), {"ok": True})


class CapabilitySeriesTests(unittest.TestCase):
    def test_every_registered_capability_has_a_series_before_its_first_step(self) -> None:
        names = build_registry().names()
        self.assertEqual(list(names), sorted(names))
        initialize_capability_labelsets(names)
        for name in names:
            with self.subTest(capability=name):
                self.assertIsNotNone(REGISTRY.get_sample_value(
                    "harness_steps_total",
                    {"kind": "use", "capability": name, "status": "done", "failure_category": NO_LABEL},
                ))


if __name__ == "__main__":
    unittest.main()
