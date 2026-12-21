"""Pending structural changes in the document store, written once and run against each store."""
import dataclasses
import unittest

from tests.test_documents_store import gaps, prose
from tta_backend.documents.model import (
    CHANGE_ANCHOR_GONE,
    CHANGE_ANCHOR_PROPOSED,
    CHANGE_SECTION_BUSY,
    CHANGE_SECTION_GONE,
    MAX_CHANGE_REQUEST_CHARS,
    ChangeClosed,
    ChangeNotFound,
    ChangeOutOfDate,
    DocumentNotFound,
    SectionNotFound,
    SectionStatus,
)
from tta_backend.documents.store import InMemoryDocumentStore

USER = "user-a"
OTHER = "user-b"


class DocumentChangesContract:
    """Mixed into a test case that sets ``self.store``, ``force_status`` and ``force_lock``."""

    async def force_status(self, section_id: str, status: SectionStatus) -> None:
        raise NotImplementedError

    async def force_lock(self, section_id: str, user_id: str | None) -> None:
        raise NotImplementedError

    async def make_document(self, *keys: str, user: str = USER):
        document = await self.store.create_document(user, "Report")
        sections = [await self.store.add_section(user, document.id, key=k, title=k.title()) for k in keys]
        return document, sections

    async def order(self, document_id: str) -> list[str]:
        sections = await self.store.sections(USER, document_id)
        self.assertEqual([s.position for s in sections], list(range(len(sections))))
        return [s.key for s in sections]

    async def test_a_hidden_section_is_excluded_at_its_place(self):
        document, _ = await self.make_document("a", "b")
        hidden = await self.store.add_section(USER, document.id, key="c", title="C", position=1, hidden=True)
        self.assertEqual(hidden.status, "excluded")
        self.assertEqual((await self.store.get_section(USER, hidden.id)).status, "excluded")
        self.assertEqual(await self.order(document.id), ["a", "c", "b"])
        shown = await self.store.add_section(USER, document.id, key="d", title="D")
        self.assertEqual(shown.status, "empty")

    async def test_committing_to_a_hidden_section_keeps_it_hidden(self):
        document, _ = await self.make_document("a")
        hidden = await self.store.add_section(USER, document.id, key="b", title="B", hidden=True)
        await self.store.add_revision(USER, hidden.id, body=prose(), base_version=0, author_kind="writer")
        section = await self.store.get_section(USER, hidden.id)
        self.assertEqual((section.status, section.version), ("excluded", 1))

    async def test_a_change_is_kept_pending_and_listed_oldest_first(self):
        document, (a, b) = await self.make_document("a", "b")
        moved = await self.store.add_change(
            USER, document.id, kind="move", section_id=b.id, after_section_id=None, run_id="run-1",
            request="Put B first.",
        )
        renamed = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="  Alpha  ")
        self.assertEqual(
            (moved.kind, moved.state, moved.after_section_id, moved.run_id, moved.request, moved.decided_at),
            ("move", "pending", None, "run-1", "Put B first.", None),
        )
        self.assertEqual((renamed.title, renamed.request), ("Alpha", ""))
        self.assertEqual(await self.store.changes(USER, document.id), [moved, renamed])
        self.assertEqual(await self.store.get_change(USER, moved.id), moved)
        # Nothing moves until a person accepts.
        self.assertEqual(await self.order(document.id), ["a", "b"])
        self.assertEqual((await self.store.get_section(USER, a.id)).title, "A")

    async def test_a_change_keeps_only_the_parts_its_kind_uses_and_cuts_the_request(self):
        document, (a, b) = await self.make_document("a", "b")
        removed = await self.store.add_change(
            USER, document.id, kind="remove", section_id=a.id, after_section_id=b.id, title="Ignored",
            request="x" * (MAX_CHANGE_REQUEST_CHARS + 50),
        )
        self.assertEqual((removed.after_section_id, removed.title), (None, None))
        self.assertEqual(len(removed.request), MAX_CHANGE_REQUEST_CHARS)
        self.assertEqual((await self.store.get_change(USER, removed.id)).request, removed.request)

    async def test_a_change_that_does_not_fit_is_refused(self):
        document, (a, b) = await self.make_document("a", "b")
        for kwargs in (
            {"kind": "delete", "section_id": a.id},
            {"kind": "rename", "section_id": a.id},
            {"kind": "rename", "section_id": a.id, "title": "   "},
            {"kind": "move", "section_id": a.id, "after_section_id": a.id},
            {"kind": "rename", "section_id": a.id, "title": "bad\x00"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                await self.store.add_change(USER, document.id, **kwargs)
        self.assertEqual(await self.store.changes(USER, document.id), [])

    async def test_a_change_names_sections_of_the_callers_document_only(self):
        document, (a,) = await self.make_document("a")
        other, (elsewhere,) = await self.make_document("x")
        with self.assertRaises(DocumentNotFound):
            await self.store.add_change(OTHER, document.id, kind="remove", section_id=a.id)
        with self.assertRaises(SectionNotFound):
            await self.store.add_change(USER, document.id, kind="remove", section_id=elsewhere.id)
        with self.assertRaises(SectionNotFound):
            await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=elsewhere.id)
        with self.assertRaises(DocumentNotFound):
            await self.store.changes(OTHER, document.id)

    async def test_another_users_and_a_missing_change_are_alike_not_found(self):
        document, (a,) = await self.make_document("a")
        change = await self.store.add_change(USER, document.id, kind="remove", section_id=a.id)
        for act in (self.store.get_change, self.store.accept_change, self.store.reject_change):
            with self.subTest(act=act.__name__):
                with self.assertRaises(ChangeNotFound):
                    await act(OTHER, change.id)
                with self.assertRaises(ChangeNotFound):
                    await act(USER, "chg_" + "0" * 32)
        self.assertEqual((await self.store.get_change(USER, change.id)).state, "pending")

    async def test_a_new_move_rename_or_remove_supersedes_the_older_of_its_kind(self):
        document, (a, b, c) = await self.make_document("a", "b", "c")
        first = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=b.id)
        rename = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="One")
        other = await self.store.add_change(USER, document.id, kind="move", section_id=b.id, after_section_id=c.id)
        second = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=c.id)
        self.assertEqual([x.id for x in await self.store.changes(USER, document.id)], [rename.id, other.id, second.id])
        replaced = await self.store.get_change(USER, first.id)
        self.assertEqual(replaced.state, "superseded")
        self.assertIsNotNone(replaced.decided_at)
        renamed = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="Two")
        self.assertEqual((await self.store.get_change(USER, rename.id)).state, "superseded")
        self.assertEqual(
            [x.id for x in await self.store.changes(USER, document.id)], [other.id, second.id, renamed.id],
        )

    async def test_adds_never_supersede_each_other(self):
        document, (a,) = await self.make_document("a")
        one = await self.store.add_section(USER, document.id, key="s2", title="New one", hidden=True)
        two = await self.store.add_section(USER, document.id, key="s3", title="New two", hidden=True)
        first = await self.store.add_change(USER, document.id, kind="add", section_id=one.id, after_section_id=a.id)
        second = await self.store.add_change(USER, document.id, kind="add", section_id=two.id, after_section_id=a.id)
        self.assertEqual([x.id for x in await self.store.changes(USER, document.id)], [first.id, second.id])

    async def test_accepting_a_remove_excludes_the_section_and_supersedes_its_other_changes(self):
        document, (a, b) = await self.make_document("a", "b")
        before = (await self.store.get_document(USER, document.id)).updated_at
        rename = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="Alpha")
        keep = await self.store.add_change(USER, document.id, kind="rename", section_id=b.id, title="Beta")
        remove = await self.store.add_change(USER, document.id, kind="remove", section_id=a.id, request="Drop A.")
        accepted = await self.store.accept_change(USER, remove.id)
        self.assertEqual(accepted.state, "accepted")
        self.assertIsNotNone(accepted.decided_at)
        self.assertEqual(await self.store.get_change(USER, remove.id), accepted)
        self.assertEqual((await self.store.get_section(USER, a.id)).status, "excluded")
        self.assertEqual((await self.store.get_change(USER, rename.id)).state, "superseded")
        self.assertEqual([x.id for x in await self.store.changes(USER, document.id)], [keep.id])
        self.assertGreater((await self.store.get_document(USER, document.id)).updated_at, before)

    async def test_accepting_a_move_places_the_section_after_its_anchor_or_first(self):
        document, (a, b, c, d) = await self.make_document("a", "b", "c", "d")
        await self.force_status(b.id, "excluded")
        to_end = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=d.id)
        await self.store.accept_change(USER, to_end.id)
        self.assertEqual(await self.order(document.id), ["b", "c", "d", "a"])
        to_top = await self.store.add_change(USER, document.id, kind="move", section_id=d.id)
        await self.store.accept_change(USER, to_top.id)
        self.assertEqual(await self.order(document.id), ["d", "b", "c", "a"])
        between = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=d.id)
        await self.store.accept_change(USER, between.id)
        self.assertEqual(await self.order(document.id), ["d", "a", "b", "c"])

    async def test_a_move_after_a_section_no_longer_shown_is_out_of_date(self):
        document, (a, b, c) = await self.make_document("a", "b", "c")
        move = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=b.id)
        remove = await self.store.add_change(USER, document.id, kind="remove", section_id=b.id)
        await self.store.accept_change(USER, remove.id)
        with self.assertRaises(ChangeOutOfDate) as caught:
            await self.store.accept_change(USER, move.id)
        self.assertEqual(caught.exception.reason, CHANGE_ANCHOR_GONE)
        self.assertEqual((await self.store.get_change(USER, move.id)).state, "pending")
        self.assertEqual(await self.order(document.id), ["a", "b", "c"])

    async def test_a_move_after_a_proposed_new_section_asks_for_that_section_first(self):
        document, (a, b) = await self.make_document("a", "b")
        hidden = await self.store.add_section(USER, document.id, key="s3", title="New", hidden=True)
        add = await self.store.add_change(USER, document.id, kind="add", section_id=hidden.id, after_section_id=b.id)
        move = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=hidden.id)
        with self.assertRaises(ChangeOutOfDate) as caught:
            await self.store.accept_change(USER, move.id)
        self.assertEqual(caught.exception.reason, CHANGE_ANCHOR_PROPOSED)
        await self.store.accept_change(USER, add.id)
        await self.store.accept_change(USER, move.id)
        self.assertEqual(await self.order(document.id), ["b", "s3", "a"])

    async def test_a_move_or_rename_of_a_removed_section_is_out_of_date(self):
        document, (a, b) = await self.make_document("a", "b")
        move = await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=b.id)
        await self.force_status(a.id, "excluded")
        rename = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="Alpha")
        for change in (move, rename):
            with self.subTest(kind=change.kind):
                with self.assertRaises(ChangeOutOfDate) as caught:
                    await self.store.accept_change(USER, change.id)
                self.assertEqual(caught.exception.reason, CHANGE_SECTION_GONE)
        self.assertEqual((await self.store.get_section(USER, a.id)).title, "A")

    async def test_accepting_an_add_shows_its_section_with_the_status_a_commit_sets(self):
        document, (a,) = await self.make_document("a")
        cases = (("s2", prose(), "draft"), ("s3", gaps(), "gap"), ("s4", None, "empty"))
        for key, body, status in cases:
            with self.subTest(status=status):
                hidden = await self.store.add_section(USER, document.id, key=key, title=key, hidden=True)
                if body is not None:
                    await self.store.add_revision(USER, hidden.id, body=body, base_version=0, author_kind="writer")
                add = await self.store.add_change(
                    USER, document.id, kind="add", section_id=hidden.id, after_section_id=a.id,
                )
                await self.store.accept_change(USER, add.id)
                self.assertEqual((await self.store.get_section(USER, hidden.id)).status, status)

    async def test_accepting_a_rename_retitles_the_section(self):
        document, (a,) = await self.make_document("a")
        rename = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="Alpha")
        await self.store.accept_change(USER, rename.id)
        self.assertEqual((await self.store.get_section(USER, a.id)).title, "Alpha")
        self.assertEqual(await self.store.changes(USER, document.id), [])

    async def test_a_section_a_person_holds_is_left_until_they_are_done(self):
        document, (a, b) = await self.make_document("a", "b")
        changes = [
            await self.store.add_change(USER, document.id, kind="remove", section_id=a.id),
            await self.store.add_change(USER, document.id, kind="move", section_id=a.id, after_section_id=b.id),
            await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="Alpha"),
        ]
        await self.force_lock(a.id, USER)
        for change in changes:
            with self.subTest(kind=change.kind):
                with self.assertRaises(ChangeOutOfDate) as caught:
                    await self.store.accept_change(USER, change.id)
                self.assertEqual(caught.exception.reason, CHANGE_SECTION_BUSY)
        section = await self.store.get_section(USER, a.id)
        self.assertEqual((section.status, section.title, section.position), ("empty", "A", 0))
        await self.force_lock(a.id, None)
        await self.store.accept_change(USER, changes[2].id)
        self.assertEqual((await self.store.get_section(USER, a.id)).title, "Alpha")

    async def test_rejecting_closes_a_change_and_a_rejected_add_stays_hidden(self):
        document, (a,) = await self.make_document("a")
        hidden = await self.store.add_section(USER, document.id, key="s2", title="New", hidden=True)
        add = await self.store.add_change(USER, document.id, kind="add", section_id=hidden.id, after_section_id=a.id)
        rejected = await self.store.reject_change(USER, add.id)
        self.assertEqual(rejected.state, "rejected")
        self.assertIsNotNone(rejected.decided_at)
        self.assertEqual((await self.store.get_section(USER, hidden.id)).status, "excluded")
        self.assertEqual(await self.store.changes(USER, document.id), [])
        for act in (self.store.accept_change, self.store.reject_change):
            with self.subTest(act=act.__name__), self.assertRaises(ChangeClosed) as caught:
                await act(USER, add.id)
            self.assertEqual(caught.exception.state, "rejected")

    async def test_an_accepted_or_superseded_change_is_closed(self):
        document, (a, b) = await self.make_document("a", "b")
        first = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="One")
        second = await self.store.add_change(USER, document.id, kind="rename", section_id=a.id, title="Two")
        await self.store.accept_change(USER, second.id)
        for change, state in ((first, "superseded"), (second, "accepted")):
            with self.subTest(state=state), self.assertRaises(ChangeClosed) as caught:
                await self.store.accept_change(USER, change.id)
            self.assertEqual(caught.exception.state, state)


class InMemoryDocumentChangesTests(DocumentChangesContract, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = InMemoryDocumentStore()

    async def force_status(self, section_id: str, status: SectionStatus) -> None:
        section = self.store._sections[section_id]
        self.store._sections[section_id] = dataclasses.replace(section, status=status)

    async def force_lock(self, section_id: str, user_id: str | None) -> None:
        section = self.store._sections[section_id]
        self.store._sections[section_id] = dataclasses.replace(section, locked_by_user=user_id)


if __name__ == "__main__":
    unittest.main()
