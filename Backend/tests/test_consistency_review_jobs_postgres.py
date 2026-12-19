"""Consistency reviews with the documents on a real Postgres: every review test of the in-memory store, again."""
from typing import Any

from tests import test_consistency_review_jobs as jobs_tests
from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tta_backend.documents import store as document_store
from tta_backend.documents.store import PostgresDocumentStore


class PostgresReviewJobsTests(jobs_tests.ReviewJobsTests, PostgresTestCase):
    async def make_store(self) -> Any:
        schema = isolated_schema()
        self.connect = await schema.__aenter__()
        self.addAsyncCleanup(schema.__aexit__, None, None, None)
        await document_store.ensure_tables(self.connect)
        return PostgresDocumentStore(self.connect)

    async def lock(self, section_id: str) -> None:
        async with self.connect() as conn:
            await conn.execute("UPDATE document_sections SET locked_by_user = %s WHERE id = %s", (jobs_tests.USER, section_id))
