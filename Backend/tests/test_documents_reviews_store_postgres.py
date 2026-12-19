"""The review storage on a real Postgres: the same behaviour as in memory, plus the schema's guarantees."""
import psycopg

from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tests.test_documents_reviews_store import ReviewStoreContract, conflict
from tta_backend.documents import store as document_store
from tta_backend.documents.store import PostgresDocumentStore


class PostgresReviewStoreTests(ReviewStoreContract, PostgresTestCase):
    async def asyncSetUp(self) -> None:
        schema = isolated_schema()
        self.connect = await schema.__aenter__()
        self.addAsyncCleanup(schema.__aexit__, None, None, None)
        await document_store.ensure_tables(self.connect)
        self.store = PostgresDocumentStore(self.connect)

    async def test_ensure_tables_may_run_again(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        await self.store.update_review("user-a", job.id, "done", conflicts=[conflict()])
        await document_store.ensure_tables(self.connect)
        await document_store.ensure_tables(self.connect)
        self.assertEqual((await self.store.get_review("user-a", job.id)).conflicts, (conflict(),))

    async def test_the_database_allows_one_review_under_way_per_document(self):
        document = await self.make_document()
        await self.store.start_review("user-a", document.id)
        with self.assertRaises(psycopg.errors.UniqueViolation):
            async with self.connect() as conn:
                await conn.execute(
                    """
                    INSERT INTO document_reviews (id, document_id, user_id, status, started_at, updated_at)
                    VALUES ('rev_x', %s, 'user-a', 'reviewing', now(), now())
                    """,
                    (document.id,),
                )

    async def test_the_database_refuses_an_unknown_status(self):
        document = await self.make_document()
        with self.assertRaises(psycopg.errors.CheckViolation):
            async with self.connect() as conn:
                await conn.execute(
                    """
                    INSERT INTO document_reviews (id, document_id, user_id, status, started_at, updated_at)
                    VALUES ('rev_x', %s, 'user-a', 'nonsense', now(), now())
                    """,
                    (document.id,),
                )

    async def test_deleting_a_document_removes_its_reviews(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        await self.store.update_review("user-a", job.id, "done")
        await self.store.start_review("user-a", document.id)
        async with self.connect() as conn:
            await conn.execute("DELETE FROM documents WHERE id = %s", (document.id,))
            cur = await conn.execute("SELECT count(*) FROM document_reviews")
            self.assertEqual(await cur.fetchone(), (0,))

    async def test_a_comments_table_made_with_the_older_categories_gains_inconsistent(self):
        document = await self.make_document()
        section = await self.store.add_section("user-a", document.id, key="intro", title="Intro")
        async with self.connect() as conn:
            await conn.execute("ALTER TABLE section_comments DROP CONSTRAINT section_comments_category_check")
            await conn.execute(
                """
                ALTER TABLE section_comments ADD CONSTRAINT section_comments_category_check CHECK (category IN
                    ('wrong-number', 'wrong-method', 'missing-evidence', 'wording', 'other'))
                """
            )
        with self.assertRaises(psycopg.errors.CheckViolation):
            await self.store.add_comment("user-a", section.id, body="x", category="inconsistent")
        await document_store.ensure_tables(self.connect)
        comment = await self.store.add_comment(
            "user-a", section.id, body="x", category="inconsistent", author_kind="reviewer",
        )
        self.assertEqual((await self.store.get_comment("user-a", comment.id)).category, "inconsistent")
        old = await self.store.add_comment("user-a", section.id, body="y", category="wording")
        self.assertEqual(old.category, "wording")
        with self.assertRaises(psycopg.errors.CheckViolation):
            async with self.connect() as conn:
                await conn.execute("UPDATE section_comments SET category = 'nonsense' WHERE id = %s", (comment.id,))
