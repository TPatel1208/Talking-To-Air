"""The app's startup and shutdown around document jobs, with every other part of them replaced."""
import dataclasses
import unittest
from unittest import mock

from tta_backend import api

ASYNC = (
    "init_db_pool", "ensure_session_metadata_table", "ensure_user_connector_table", "ensure_artifact_table",
    "ensure_chart_table", "close_db_pool", "build_harness_chat", "ensure_document_job_tables",
)
PLAIN = (
    "validate_config", "cube_cache", "frame_store", "overlay_store", "sweep_extract_cache", "warmup",
    "PostgresDocumentJobStore",
)


class DocumentJobsLifespanTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.calls = mock.MagicMock()
        for name in ASYNC:
            self.enterContext(mock.patch.object(api, name, mock.AsyncMock()))
            self.calls.attach_mock(getattr(api, name), name)
        for name in PLAIN:
            self.enterContext(mock.patch.object(api, name, mock.MagicMock()))
        for name in ("consistency_review", "section_rewrite"):
            self.enterContext(mock.patch.object(getattr(api, name), "close_jobs", mock.AsyncMock()))
            self.calls.attach_mock(getattr(api, name).close_jobs, f"{name}_close")
        for name, stops in (("supabase_verifier", "stop_warm"), ("earthdata_mcp_manager", "stop"), ("LEDGER", "stop")):
            part = mock.MagicMock(**{stops: mock.AsyncMock()})
            self.enterContext(mock.patch.object(api, name, part))
            self.calls.attach_mock(part, name)
        closing = mock.MagicMock(aclose=mock.AsyncMock())
        self.enterContext(mock.patch.object(api.aioredis, "from_url", return_value=closing))
        self.enterContext(mock.patch.object(api, "TurnEventLog", return_value=closing))
        self.enterContext(mock.patch.object(api, "TurnRegistry", return_value=closing))
        self.jobs = mock.MagicMock(close=mock.AsyncMock())
        self.enterContext(mock.patch.object(api, "DocumentJobs", return_value=self.jobs))
        self.calls.attach_mock(self.jobs, "jobs")
        self.addCleanup(setattr, api.app.state, "document_jobs", None)

    def settings(self, *, worker: bool) -> None:
        changed = dataclasses.replace(api.settings, redis_url="redis://unused", document_jobs_worker=worker)
        self.enterContext(mock.patch.object(api, "settings", changed))

    def order(self) -> list[str]:
        return [call[0] for call in self.calls.mock_calls]

    async def test_the_worker_starts_on_its_tables_and_closes_before_what_it_uses(self) -> None:
        self.settings(worker=True)
        async with api.lifespan(api.app):
            self.assertIs(api.app.state.document_jobs, self.jobs)
            self.jobs.close.assert_not_called()
        order = self.order()
        started = [order.index(n) for n in ("build_harness_chat", "ensure_document_job_tables", "jobs.start")]
        self.assertEqual(started, sorted(started))
        closed = order.index("jobs.close")
        for later in ("earthdata_mcp_manager.stop", "LEDGER.stop", "close_db_pool"):
            self.assertLess(closed, order.index(later), later)
        self.assertIsNone(api.app.state.document_jobs)

    async def test_switched_off_jobs_are_kept_but_not_worked_on(self) -> None:
        self.settings(worker=False)
        async with api.lifespan(api.app):
            self.assertIs(api.app.state.document_jobs, self.jobs)
        self.jobs.start.assert_not_called()
        self.jobs.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
