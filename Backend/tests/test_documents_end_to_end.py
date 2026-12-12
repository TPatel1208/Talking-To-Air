"""A report document end to end in memory: recorded AirNow runs, a checked writer section, a Word export read back.

Set TTA_WRITE_FIXTURE_DOCX=1 to leave the file at tests/output/report-documents-fixture.docx to open in Word.
"""
from tests.documents_fixture import (
    GAP_KEY,
    INTRO_KEY,
    MONITORING_KEY,
    RecordedRuns,
    build_report,
    check_export,
    check_refusals,
    copy_into,
    references,
    run_recorded,
)
from tests.test_harness_workflow_packs_run import PackRun
from tta_backend.documents.service import DocumentService
from tta_backend.documents.store import InMemoryDocumentStore
from tta_backend.harness.storage import memory_stores


class ReportEndToEnd(PackRun):
    runs: RecordedRuns

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.runs = await run_recorded(self)
        self.store = InMemoryDocumentStore()
        self.service = DocumentService(self.store, references(self.runs.stores, self.runs))

    async def test_the_runs_are_draft_results_with_the_findings_the_section_refers_to(self):
        for result in (self.runs.ozone, self.runs.pm25):
            self.assertEqual(result.mode.kind, "draft")
            self.assertEqual(self.names(result), ["monitors_found", "reading_mean", "reading_max"])
            self.assertEqual(len(result.charts), 1)

    async def test_a_clean_section_commits_and_a_corrupted_copy_is_refused_with_nothing_stored(self):
        report = await build_report(self.service, self.runs)
        monitoring = await self.store.get_section(self.runs.user_id, report.monitoring.id)
        self.assertEqual((monitoring.version, monitoring.status, monitoring.key), (1, "draft", MONITORING_KEY))
        [committed] = await self.store.revisions(self.runs.user_id, report.monitoring.id)
        self.assertEqual(
            (committed.state, committed.author_kind, committed.run_ids),
            ("committed", "writer", (self.runs.ozone.trace_id, self.runs.pm25.trace_id)),
        )
        self.assertEqual((await self.store.get_section(self.runs.user_id, report.intro.id)).key, INTRO_KEY)
        gap = await self.store.get_section(self.runs.user_id, report.gap.id)
        self.assertEqual((gap.key, gap.status), (GAP_KEY, "gap"))

        await check_refusals(self, self.service, self.store, self.runs, report)

    async def test_the_export_reads_back_with_sections_values_figures_and_the_gap(self):
        report = await build_report(self.service, self.runs)
        await check_export(self, self.store, self.runs.stores, self.runs, report)

    async def test_results_and_handles_copied_into_other_stores_export_the_same_way(self):
        copy = memory_stores()
        await copy_into(self.runs, copy)
        service = DocumentService(self.store, references(copy, self.runs))
        report = await build_report(service, self.runs)
        await check_export(self, self.store, copy, self.runs, report)
