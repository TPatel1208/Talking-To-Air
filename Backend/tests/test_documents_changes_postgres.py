"""Pending structural changes on a real Postgres: the same behaviour as in memory, in an isolated schema."""
import asyncio

import psycopg

from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tests.test_documents_changes import USER, DocumentChangesContract
from tests.test_documents_store import prose
from tta_backend.documents import store as document_store
from tta_backend.documents.model import ChangeClosed, SectionStatus
from tta_backend.documents.store import PostgresDocumentStore


class PostgresDocumentChangesTests(DocumentChangesContract, PostgresTestCase):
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

    async def test_ensure_tables_may_run_again_with_changes_kept(self):
        document, (a,) = await self.make_document("a")
        change = await self.store.add_change(USER, document.id, kind="remove", section_id=a.id)
        await document_store.ensure_tables(self.connect)
        self.assertEqual(await self.store.changes(USER, document.id), [change])

    async def test_the_database_refuses_an_unknown_kind_or_state(self):
        document, (a,) = await self.make_document("a")
        for kind, state in (("delete", "pending"), ("remove", "maybe")):
            with self.subTest(kind=kind, state=state), self.assertRaises(psycopg.errors.CheckViolation):
                async with self.connect() as conn:
                    await conn.execute(
                        "INSERT INTO document_changes (id, document_id, user_id, kind, section_id, state, created_at)"
                        " VALUES ('chg_x', %s, %s, %s, %s, %s, now())",
                        (document.id, USER, kind, a.id, state),
                    )

    async def test_deleting_a_document_removes_its_changes(self):
        document, (a,) = await self.make_document("a")
        await self.store.add_change(USER, document.id, kind="remove", section_id=a.id)
        async with self.connect() as conn:
            await conn.execute("DELETE FROM documents WHERE id = %s", (document.id,))
            cur = await conn.execute("SELECT count(*) FROM document_changes")
            self.assertEqual(await cur.fetchone(), (0,))

    async def test_two_accepts_of_one_change_are_decided_in_turn(self):
        document, (a, b) = await self.make_document("a", "b")
        move = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=b.id)
        outcomes = await asyncio.gather(
            self.store.accept_change(USER, move.id), self.store.accept_change(USER, move.id), return_exceptions=True,
        )
        self.assertEqual(sorted(type(o).__name__ for o in outcomes), ["ChangeClosed", "DocumentChange"])
        self.assertTrue(any(isinstance(o, ChangeClosed) for o in outcomes))
        self.assertEqual(await self.order(document.id), ["b", "a"])

    async def test_accepting_moves_and_committing_together_never_deadlock(self):
        document, _ = await self.make_document("a", "b", "c")
        for round_ in range(10):
            *_, last = await self.store.sections(USER, document.id)
            move = await self.store.add_change(USER, document.id, kind="move", section_id=last.id)
            first = (await self.store.sections(USER, document.id))[0]
            await asyncio.gather(
                self.store.accept_change(USER, move.id),
                self.store.add_revision(
                    USER, first.id, body=prose(f"r{round_}"), base_version=first.version, author_kind="user",
                ),
            )
        await self.order(document.id)
