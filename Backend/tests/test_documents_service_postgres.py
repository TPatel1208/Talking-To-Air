"""The propose path on a real Postgres: document tables and harness results in one isolated schema.

Charts come from a fake, because the chart repository reads through the
app's global connection pool rather than a ``Connect``; tables come from the
real ArtifactStore over an in-memory artifact repository for the same reason.
"""
import dataclasses
from unittest.mock import patch

from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tests.test_artifact_store import FakeArtifactRepository
from tests.test_documents_checks import CHART, OTHER, USER, FakeCharts, finding, para, result, run_id, text
from tta_backend.documents import store as document_store
from tta_backend.documents.checks import StoreReferenceReader
from tta_backend.documents.nodes import FigureAttrs, FigureRef, SectionBody, TableAttrs, TableRef
from tta_backend.documents.service import LOCKED, NO_LEASE, DocumentService
from tta_backend.documents.store import PostgresDocumentStore
from tta_backend.harness.storage import ensure_tables, postgres_stores
from tta_backend.services.artifact_store import ArtifactStore


LEASE_RUN = "run-writer"


class PostgresServiceTests(PostgresTestCase):
    async def asyncSetUp(self) -> None:
        schema = isolated_schema()
        self.connect = await schema.__aenter__()
        self.addAsyncCleanup(schema.__aexit__, None, None, None)
        await ensure_tables(self.connect)
        await document_store.ensure_tables(self.connect)
        self.stores = postgres_stores(self.connect)
        self.store = PostgresDocumentStore(self.connect)

        repository = FakeArtifactRepository()
        patcher = patch("tta_backend.services.artifact_store.artifact_repository", repository)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.artifacts = ArtifactStore()
        self.table = self.artifacts.put_table("Hourly ozone", ["hour", "o3"], [{"hour": 0, "o3": 41}])
        await self.artifacts.claim(self.table.id, USER, "thread-1")

        reader = StoreReferenceReader.from_stores(self.stores, FakeCharts({CHART: USER}), self.artifacts)  # type: ignore[arg-type]
        self.service = DocumentService(self.store, reader)
        self.run = run_id()
        await self.stores.results.put(USER, result(self.run, charts=(CHART, self.table.id)))
        document = await self.service.create_document(USER, "Wildfire ozone demonstration")
        self.section = await self.service.add_section(
            USER, document.id, key="monitoring/hourly", title="Hourly ozone", min_mode="draft",
        )
        await self.service.claim_lease(USER, self.section.id, run_id=LEASE_RUN, seconds=60)

    def body(self, run: str) -> SectionBody:
        return SectionBody(content=(
            para(text("Ozone peaked at "), finding(run), text(" on June 1, 2024.")),
            FigureRef(attrs=FigureAttrs(charts=(CHART,))),
            TableRef(attrs=TableAttrs(table=self.table.id)),
        ))

    async def test_a_revision_referring_to_the_users_result_commits(self):
        proposal = await self.service.propose(
            USER, self.section.id, self.body(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual(proposal.failures, ())
        assert proposal.revision is not None
        stored = await self.store.get_revision(USER, proposal.revision.id)
        self.assertEqual((stored.state, stored.version, stored.run_ids), ("committed", 1, (self.run,)))
        self.assertEqual(stored.body, self.body(self.run))
        self.assertEqual((await self.store.get_section(USER, self.section.id)).status, "draft")

    async def test_a_revision_referring_to_another_users_result_is_refused(self):
        theirs = run_id()
        await self.stores.results.put(OTHER, result(theirs, charts=(CHART, self.table.id)))
        proposal = await self.service.propose(
            USER, self.section.id, self.body(theirs), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[theirs],
        )
        self.assertIsNone(proposal.revision)
        self.assertEqual(
            [(f.check, f.message) for f in proposal.failures],
            [
                ("ownership", f"Run {theirs} has no result you can read."),
                ("references", f"Chart {CHART} was not made by this revision's runs."),
                ("references", f"Table {self.table.id} was not made by this revision's runs."),
            ],
        )
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_low_mode_result_is_refused(self):
        low = run_id()
        await self.stores.results.put(USER, result(low, mode="exploratory", charts=()))
        body = SectionBody(content=(para(text("Ozone peaked at "), finding(low), text(".")),))
        proposal = await self.service.propose(
            USER, self.section.id, body, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[low],
        )
        self.assertEqual([f.check for f in proposal.failures], ["mode"])

    async def test_a_stale_writer_revision_is_kept_as_a_suggestion(self):
        person = SectionBody(content=(para(text("Staff wrote this.")),))
        first = await self.service.propose(USER, self.section.id, person, base_version=0, author_kind="user")
        late = await self.service.propose(
            USER, self.section.id, self.body(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        assert first.revision is not None and late.revision is not None
        self.assertEqual(late.revision.state, "suggested")
        self.assertEqual((await self.store.get_section(USER, self.section.id)).current_revision, first.revision.id)

    async def test_a_lock_refuses_a_writer_but_not_a_person(self):
        async with self.connect() as conn:
            await conn.execute("UPDATE document_sections SET locked_by_user = %s WHERE id = %s", (USER, self.section.id))
        writer = await self.service.propose(
            USER, self.section.id, self.body(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual([(f.check, f.message) for f in writer.failures], [("version", LOCKED)])
        person = await self.service.propose(
            USER, self.section.id, self.body(self.run), base_version=0, author_kind="user", run_ids=[self.run],
        )
        assert person.revision is not None
        self.assertEqual(person.revision.state, "committed")

    async def test_a_writer_revision_needs_the_proposing_runs_lease(self):
        for lease in (None, "run-other"):
            proposal = await self.service.propose(
                USER, self.section.id, self.body(self.run), base_version=0, author_kind="writer",
                lease_run_id=lease, run_ids=[self.run],
            )
            self.assertEqual([(f.check, f.message) for f in proposal.failures], [("version", NO_LEASE)])
        await self.service.release_lease(USER, self.section.id, run_id=LEASE_RUN)
        released = await self.service.propose(
            USER, self.section.id, self.body(self.run), base_version=0, author_kind="writer",
            lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual([f.message for f in released.failures], [NO_LEASE])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_lock_taken_after_the_read_is_honoured_by_the_store(self):
        unlocked = await self.store.get_section(USER, self.section.id)
        async with self.connect() as conn:
            await conn.execute("UPDATE document_sections SET locked_by_user = %s WHERE id = %s", (USER, self.section.id))
        service = DocumentService(StaleReads(self.store, unlocked), self.service._reader)
        proposal = await service.propose(
            USER, self.section.id, self.body(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual([(f.check, f.message) for f in proposal.failures], [("version", LOCKED)])
        gap = await service.section_gap(USER, self.section.id, missing="x", reason="y")
        self.assertEqual([(f.check, f.message) for f in gap.failures], [("version", LOCKED)])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_model_may_carry_a_persons_paragraph_through(self):
        theirs = para(text("Staff counted 4 monitors."), edited=True)
        person = await self.service.propose(
            USER, self.section.id, SectionBody(content=(theirs,)), base_version=0, author_kind="user",
        )
        self.assertTrue(person.accepted)
        carried = SectionBody(content=(theirs, *self.body(self.run).content))
        proposal = await self.service.propose(
            USER, self.section.id, carried, base_version=1, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual(proposal.failures, ())

    async def test_a_gap_commits(self):
        gap = await self.service.section_gap(
            USER, self.section.id, missing="Hourly ozone", reason="The run ended failed.", run_ids=[self.run],
        )
        assert gap.revision is not None
        self.assertEqual(gap.revision.state, "committed")
        self.assertEqual((await self.store.get_section(USER, self.section.id)).status, "gap")


class StaleReads:
    """The Postgres store, but get_section returns the section as read before a person locked it."""

    def __init__(self, inner: PostgresDocumentStore, section) -> None:
        self._inner = inner
        self._section = dataclasses.replace(section, locked_by_user=None)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    async def get_section(self, user_id: str, section_id: str):
        return self._section
