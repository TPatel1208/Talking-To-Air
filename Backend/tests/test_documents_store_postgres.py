"""The document store on a real Postgres: the same behaviour as in memory, in an isolated schema."""
import asyncio

import psycopg

from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tests.test_documents_store import DocumentStoreContract, prose
from tta_backend.documents import store as document_store
from tta_backend.documents.model import SectionStatus
from tta_backend.documents.store import PostgresDocumentStore


class PostgresDocumentStoreTests(DocumentStoreContract, PostgresTestCase):
    async def asyncSetUp(self) -> None:
        schema = isolated_schema()
        self.connect = await schema.__aenter__()
        self.addAsyncCleanup(schema.__aexit__, None, None, None)
        await document_store.ensure_tables(self.connect)
        self.store = PostgresDocumentStore(self.connect)

    async def force_status(self, section_id: str, status: SectionStatus) -> None:
        async with self.connect() as conn:
            await conn.execute("UPDATE document_sections SET status = %s WHERE id = %s", (status, section_id))

    async def force_lock(self, section_id: str, user_id: str | None) -> None:
        async with self.connect() as conn:
            await conn.execute("UPDATE document_sections SET locked_by_user = %s WHERE id = %s", (user_id, section_id))

    async def test_inserting_sections_and_committing_revisions_together_never_deadlock(self):
        document, section = await self.make_section("first")
        for round_ in range(30):
            await asyncio.gather(
                self.store.add_section("user-a", document.id, key=f"k{round_}", title="K", position=0),
                self.store.add_revision(
                    "user-a", section.id, body=prose(f"r{round_}"), base_version=round_, author_kind="user",
                ),
                self.store.add_section("user-a", document.id, key=f"m{round_}", title="M", position=0),
            )
        got = await self.store.sections("user-a", document.id)
        self.assertEqual([s.position for s in got], list(range(len(got))))
        self.assertEqual((await self.store.get_section("user-a", section.id)).version, 30)

    async def test_ensure_tables_may_run_again(self):
        await document_store.ensure_tables(self.connect)
        document = await self.store.create_document("user-a", "Report")
        self.assertEqual((await self.store.get_document("user-a", document.id)).title, "Report")

    async def test_a_sections_table_made_before_guidance_gains_it(self):
        document, section = await self.make_section()
        async with self.connect() as conn:
            await conn.execute("ALTER TABLE document_sections DROP COLUMN guidance")
        await document_store.ensure_tables(self.connect)
        self.assertEqual((await self.store.get_section("user-a", section.id)).guidance, "")
        later = await self.store.add_section("user-a", document.id, key="later", title="L", guidance="Why it matters.")
        self.assertEqual((await self.store.get_section("user-a", later.id)).guidance, "Why it matters.")

    async def test_deleting_a_document_removes_its_sections_and_revisions(self):
        document, section = await self.make_section()
        await self.store.add_revision("user-a", section.id, body=prose(), base_version=0, author_kind="user")
        await self.store.add_comment("user-a", section.id, body="fix")
        async with self.connect() as conn:
            await conn.execute("DELETE FROM documents WHERE id = %s", (document.id,))
            for table in ("document_sections", "section_revisions", "section_comments"):
                cur = await conn.execute(f"SELECT count(*) FROM {table}")  # type: ignore[call-overload]
                self.assertEqual(await cur.fetchone(), (0,))

    async def test_the_database_refuses_unknown_status_and_state(self):
        document, section = await self.make_section()
        with self.assertRaises(psycopg.errors.CheckViolation):
            await self.force_status(section.id, "nonsense")  # type: ignore[arg-type]
        with self.assertRaises(psycopg.errors.CheckViolation):
            async with self.connect() as conn:
                await conn.execute(
                    "INSERT INTO section_revisions (id, section_id, base_version, body, state, author_kind, user_id, created_at)"
                    " VALUES ('rev_x', %s, 0, '{}', 'bogus', 'user', 'user-a', now())",
                    (section.id,),
                )

    async def test_the_database_refuses_a_duplicate_key(self):
        document, _ = await self.make_section("a")
        with self.assertRaises(psycopg.errors.UniqueViolation):
            async with self.connect() as conn:
                await conn.execute(
                    "INSERT INTO document_sections (id, document_id, key, position, title, status, min_mode)"
                    " VALUES ('sec_x', %s, 'a', 9, 'dup', 'empty', 'exploratory')",
                    (document.id,),
                )
