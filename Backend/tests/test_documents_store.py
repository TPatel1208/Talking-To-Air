"""The document store's behaviour, written once and run against each store."""
import asyncio
import dataclasses
import unittest

from tta_backend.documents.model import (
    DocumentNotFound,
    DuplicateSectionKey,
    RevisionNotFound,
    SectionLocked,
    SectionNotFound,
    SectionStatus,
)
from tta_backend.documents.nodes import Paragraph, SectionBody, Text
from tta_backend.documents.store import InMemoryDocumentStore


def prose(text: str = "Ozone was high.") -> SectionBody:
    return SectionBody(content=(Paragraph(content=(Text(text=text),)),))


def gaps() -> SectionBody:
    return SectionBody.gap("no data", "nothing was retrieved")


class DocumentStoreContract:
    """Mixed into a test case that sets ``self.store``, ``force_status`` and ``force_lock``."""

    async def force_status(self, section_id: str, status: SectionStatus) -> None:
        raise NotImplementedError

    async def force_lock(self, section_id: str, user_id: str | None) -> None:
        raise NotImplementedError

    async def make_section(self, key: str = "intro", user: str = "user-a"):
        document = await self.store.create_document(user, "Report")
        section = await self.store.add_section(user, document.id, key=key, title=key.title())
        return document, section

    async def test_a_created_document_reads_back(self):
        created = await self.store.create_document(
            "user-a", "Report", facts={"area": {"name": "Denver"}}, template="incident", template_version=2,
        )
        got = await self.store.get_document("user-a", created.id)
        self.assertEqual(got.title, "Report")
        self.assertEqual(got.facts, {"area": {"name": "Denver"}})
        self.assertEqual((got.template, got.template_version), ("incident", 2))
        self.assertEqual(got.user_id, "user-a")
        self.assertEqual(got.created_at, got.updated_at)

    async def test_a_document_without_a_template_has_none(self):
        created = await self.store.create_document("user-a", "Report")
        got = await self.store.get_document("user-a", created.id)
        self.assertEqual((got.template, got.template_version, got.facts), (None, None, {}))

    async def test_a_document_needs_a_user(self):
        with self.assertRaises(ValueError):
            await self.store.create_document("", "Report")

    async def test_nul_is_refused(self):
        with self.assertRaises(ValueError):
            await self.store.create_document("user-a", "bad\x00title")
        with self.assertRaises(ValueError):
            await self.store.create_document("user-a", "Report", facts={"k": "a\x00b"})
        document, section = await self.make_section()
        with self.assertRaises(ValueError):
            await self.store.add_section("user-a", document.id, key="other", title="a\x00b")
        with self.assertRaises(ValueError):
            await self.store.add_revision("user-a", section.id, body=prose("a\x00b"), base_version=0, author_kind="user")

    async def test_a_lone_surrogate_is_refused(self):
        with self.assertRaises(ValueError):
            await self.store.create_document("user-a", "bad\ud800title")
        with self.assertRaises(ValueError):
            await self.store.create_document("user-a", "Report", facts={"k": ["a\udc00"]})
        document, section = await self.make_section()
        with self.assertRaises(ValueError):
            await self.store.add_revision("user-a", section.id, body=prose("a\ud800b"), base_version=0, author_kind="user")
        with self.assertRaises(ValueError):
            await self.store.add_revision(
                "user-a", section.id, body=prose(), base_version=0, author_kind="user", run_ids=["run\ud800"],
            )
        self.assertEqual(await self.store.revisions("user-a", section.id), [])

    async def test_the_text_backslash_u0000_is_not_nul(self):
        literal = "a\\u0000b"
        document = await self.store.create_document("user-a", literal, facts={"k": literal})
        got = await self.store.get_document("user-a", document.id)
        self.assertEqual((got.title, got.facts), (literal, {"k": literal}))
        section = await self.store.add_section("user-a", document.id, key="a", title=literal)
        revision = await self.store.add_revision("user-a", section.id, body=prose(literal), base_version=0, author_kind="user")
        self.assertEqual((await self.store.get_revision("user-a", revision.id)).body, prose(literal))

    async def test_a_bad_section_key_or_mode_is_refused(self):
        document = await self.store.create_document("user-a", "Report")
        for key in ("", "Intro", "a b", "a//b", "/a", "a/", "a\n"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                await self.store.add_section("user-a", document.id, key=key, title="T")
        with self.assertRaises(ValueError):
            await self.store.add_section("user-a", document.id, key="a", title="T", min_mode="bogus")  # type: ignore[arg-type]
        self.assertEqual(await self.store.sections("user-a", document.id), [])
        await self.store.add_section("user-a", document.id, key="monitoring/hourly-2", title="T")

    async def test_a_bad_author_kind_is_refused(self):
        _, section = await self.make_section()
        with self.assertRaises(ValueError):
            await self.store.add_revision("user-a", section.id, body=prose(), base_version=0, author_kind="robot")  # type: ignore[arg-type]
        self.assertEqual(await self.store.revisions("user-a", section.id), [])
        for kind in ("writer", "user", "reviewer", "system"):
            await self.store.add_revision("user-a", section.id, body=prose(kind), base_version=0, author_kind=kind)  # type: ignore[arg-type]

    async def test_a_section_a_person_holds_refuses_everyone_else(self):
        document, section = await self.make_section()
        first = await self.store.add_revision("user-a", section.id, body=prose("one"), base_version=0, author_kind="writer")
        await self.force_lock(section.id, "user-a")
        before = await self.store.get_document("user-a", document.id)
        for kind in ("writer", "reviewer", "system"):
            with self.subTest(kind=kind), self.assertRaises(SectionLocked):
                await self.store.add_revision("user-a", section.id, body=prose(kind), base_version=1, author_kind=kind)  # type: ignore[arg-type]
        self.assertEqual([r.id for r in await self.store.revisions("user-a", section.id)], [first.id])
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.version, got.current_revision, got.locked_by_user), (1, first.id, "user-a"))
        self.assertEqual((await self.store.get_document("user-a", document.id)).updated_at, before.updated_at)
        committed = await self.store.add_revision("user-a", section.id, body=prose("mine"), base_version=1, author_kind="user")
        self.assertEqual((committed.state, committed.version), ("committed", 2))

    async def test_a_lock_refuses_a_stale_proposal_from_another_author_too(self):
        _, section = await self.make_section()
        await self.store.add_revision("user-a", section.id, body=prose("one"), base_version=0, author_kind="writer")
        await self.force_lock(section.id, "user-a")
        with self.assertRaises(SectionLocked):
            await self.store.add_revision("user-a", section.id, body=prose("late"), base_version=0, author_kind="writer")
        self.assertEqual(len(await self.store.revisions("user-a", section.id)), 1)

    async def test_an_excluded_section_stays_excluded(self):
        _, section = await self.make_section()
        await self.force_status(section.id, "excluded")
        revision = await self.store.add_revision("user-a", section.id, body=prose(), base_version=0, author_kind="writer")
        self.assertEqual(revision.state, "committed")
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.status, got.version, got.current_revision), ("excluded", 1, revision.id))
        await self.store.add_revision("user-a", section.id, body=gaps(), base_version=1, author_kind="system")
        self.assertEqual((await self.store.get_section("user-a", section.id)).status, "excluded")

    async def test_another_users_document_is_missing(self):
        document, section = await self.make_section()
        revision = await self.store.add_revision("user-a", section.id, body=prose(), base_version=0, author_kind="user")
        with self.assertRaises(DocumentNotFound):
            await self.store.get_document("user-b", document.id)
        with self.assertRaises(DocumentNotFound):
            await self.store.sections("user-b", document.id)
        with self.assertRaises(DocumentNotFound):
            await self.store.current_revisions("user-b", document.id)
        with self.assertRaises(DocumentNotFound):
            await self.store.add_section("user-b", document.id, key="x", title="X")
        with self.assertRaises(SectionNotFound):
            await self.store.get_section("user-b", section.id)
        with self.assertRaises(SectionNotFound):
            await self.store.revisions("user-b", section.id)
        with self.assertRaises(SectionNotFound):
            await self.store.add_revision("user-b", section.id, body=prose(), base_version=0, author_kind="user")
        with self.assertRaises(RevisionNotFound):
            await self.store.get_revision("user-b", revision.id)
        self.assertEqual(await self.store.list_documents("user-b"), [])

    async def test_a_missing_id_is_not_found(self):
        with self.assertRaises(DocumentNotFound):
            await self.store.get_document("user-a", "doc_" + "0" * 32)
        with self.assertRaises(SectionNotFound):
            await self.store.get_section("user-a", "sec_" + "0" * 32)
        with self.assertRaises(RevisionNotFound):
            await self.store.get_revision("user-a", "rev_" + "0" * 32)
        with self.assertRaises(SectionNotFound):
            await self.store.add_revision("user-a", "sec_" + "0" * 32, body=prose(), base_version=0, author_kind="user")

    async def test_documents_list_most_recently_updated_first_and_only_the_users(self):
        first = await self.store.create_document("user-a", "First")
        second = await self.store.create_document("user-a", "Second")
        await self.store.create_document("user-b", "Other")
        self.assertEqual([d.id for d in await self.store.list_documents("user-a")], [second.id, first.id])
        section = await self.store.add_section("user-a", first.id, key="intro", title="Intro")
        await self.store.add_revision("user-a", section.id, body=prose(), base_version=0, author_kind="user")
        self.assertEqual([d.id for d in await self.store.list_documents("user-a")], [first.id, second.id])

    async def test_a_new_section_is_empty_and_unversioned(self):
        _, section = await self.make_section()
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual(got, section)
        self.assertEqual((got.status, got.version, got.current_revision, got.position), ("empty", 0, None, 0))
        self.assertEqual(got.min_mode, "exploratory")
        self.assertEqual((got.lease_run_id, got.lease_expires_at, got.locked_by_user, got.stale_reason),
                         (None, None, None, None))

    async def test_min_mode_is_kept(self):
        document = await self.store.create_document("user-a", "Report")
        section = await self.store.add_section("user-a", document.id, key="a", title="A", min_mode="validated")
        self.assertEqual((await self.store.get_section("user-a", section.id)).min_mode, "validated")

    async def test_sections_append_in_order(self):
        document = await self.store.create_document("user-a", "Report")
        for key in ("a", "b", "c"):
            await self.store.add_section("user-a", document.id, key=key, title=key)
        got = await self.store.sections("user-a", document.id)
        self.assertEqual([(s.key, s.position) for s in got], [("a", 0), ("b", 1), ("c", 2)])

    async def test_inserting_at_a_position_shifts_later_sections(self):
        document = await self.store.create_document("user-a", "Report")
        for key in ("a", "b", "c"):
            await self.store.add_section("user-a", document.id, key=key, title=key)
        inserted = await self.store.add_section("user-a", document.id, key="x", title="x", position=1)
        self.assertEqual(inserted.position, 1)
        got = await self.store.sections("user-a", document.id)
        self.assertEqual([(s.key, s.position) for s in got], [("a", 0), ("x", 1), ("b", 2), ("c", 3)])
        await self.store.add_section("user-a", document.id, key="y", title="y", position=0)
        got = await self.store.sections("user-a", document.id)
        self.assertEqual([s.key for s in got], ["y", "a", "x", "b", "c"])
        self.assertEqual([s.position for s in got], [0, 1, 2, 3, 4])

    async def test_a_position_past_the_end_appends(self):
        document = await self.store.create_document("user-a", "Report")
        await self.store.add_section("user-a", document.id, key="a", title="a")
        later = await self.store.add_section("user-a", document.id, key="b", title="b", position=99)
        self.assertEqual(later.position, 1)

    async def test_a_duplicate_key_is_refused_and_changes_nothing(self):
        document = await self.store.create_document("user-a", "Report")
        await self.store.add_section("user-a", document.id, key="a", title="a")
        with self.assertRaises(DuplicateSectionKey) as caught:
            await self.store.add_section("user-a", document.id, key="a", title="again", position=0)
        self.assertEqual(caught.exception.key, "a")
        got = await self.store.sections("user-a", document.id)
        self.assertEqual([(s.key, s.position, s.title) for s in got], [("a", 0, "a")])

    async def test_the_same_key_may_be_used_in_another_document(self):
        await self.make_section("a")
        await self.make_section("a")

    async def test_an_empty_document_has_no_sections_or_current_revisions(self):
        document = await self.store.create_document("user-a", "Report")
        self.assertEqual(await self.store.sections("user-a", document.id), [])
        self.assertEqual(await self.store.current_revisions("user-a", document.id), {})

    async def test_a_proposal_at_the_current_version_commits(self):
        document, section = await self.make_section()
        revision = await self.store.add_revision(
            "user-a", section.id, body=prose(), base_version=0, author_kind="writer", run_ids=["run_1", "run_2"],
        )
        self.assertEqual((revision.state, revision.version, revision.base_version), ("committed", 1, 0))
        self.assertEqual((revision.author_kind, revision.user_id, revision.section_id), ("writer", "user-a", section.id))
        self.assertEqual(revision.run_ids, ("run_1", "run_2"))
        self.assertEqual(revision.body, prose())
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.version, got.current_revision, got.status), (1, revision.id, "draft"))
        self.assertEqual(await self.store.get_revision("user-a", revision.id), revision)
        self.assertEqual(await self.store.current_revisions("user-a", document.id), {section.id: revision})

    async def test_a_commit_supersedes_the_revision_it_replaces(self):
        _, section = await self.make_section()
        first = await self.store.add_revision("user-a", section.id, body=prose("one"), base_version=0, author_kind="writer")
        second = await self.store.add_revision("user-a", section.id, body=prose("two"), base_version=1, author_kind="user")
        self.assertEqual(second.version, 2)
        history = await self.store.revisions("user-a", section.id)
        self.assertEqual([r.id for r in history], [first.id, second.id])
        self.assertEqual([r.state for r in history], ["superseded", "committed"])
        self.assertEqual((await self.store.get_section("user-a", section.id)).version, 2)

    async def test_a_stale_proposal_is_suggested_and_changes_nothing(self):
        document, section = await self.make_section()
        first = await self.store.add_revision("user-a", section.id, body=prose("one"), base_version=0, author_kind="writer")
        before = await self.store.get_document("user-a", document.id)
        late = await self.store.add_revision("user-a", section.id, body=prose("late"), base_version=0, author_kind="writer")
        self.assertEqual((late.state, late.version, late.base_version), ("suggested", None, 0))
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.version, got.current_revision, got.status), (1, first.id, "draft"))
        history = await self.store.revisions("user-a", section.id)
        self.assertEqual([(r.id, r.state) for r in history], [(first.id, "committed"), (late.id, "suggested")])
        self.assertEqual(await self.store.get_revision("user-a", late.id), late)
        self.assertEqual(await self.store.current_revisions("user-a", document.id), {section.id: first})
        self.assertEqual((await self.store.get_document("user-a", document.id)).updated_at, before.updated_at)

    async def test_a_proposal_ahead_of_the_section_is_suggested(self):
        _, section = await self.make_section()
        ahead = await self.store.add_revision("user-a", section.id, body=prose(), base_version=5, author_kind="user")
        self.assertEqual((ahead.state, ahead.version), ("suggested", None))
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.version, got.current_revision, got.status), (0, None, "empty"))

    async def test_a_body_of_only_gaps_makes_the_section_a_gap(self):
        _, section = await self.make_section()
        await self.store.add_revision("user-a", section.id, body=gaps(), base_version=0, author_kind="writer")
        self.assertEqual((await self.store.get_section("user-a", section.id)).status, "gap")
        await self.store.add_revision("user-a", section.id, body=prose(), base_version=1, author_kind="writer")
        self.assertEqual((await self.store.get_section("user-a", section.id)).status, "draft")

    async def test_a_body_of_gaps_and_prose_is_a_draft(self):
        _, section = await self.make_section()
        mixed = SectionBody(content=(*gaps().content, *prose().content))
        await self.store.add_revision("user-a", section.id, body=mixed, base_version=0, author_kind="writer")
        self.assertEqual((await self.store.get_section("user-a", section.id)).status, "draft")

    async def test_a_commit_returns_a_reviewed_section_to_draft(self):
        _, section = await self.make_section()
        await self.store.add_revision("user-a", section.id, body=prose("one"), base_version=0, author_kind="writer")
        await self.force_status(section.id, "reviewed")
        self.assertEqual((await self.store.get_section("user-a", section.id)).status, "reviewed")
        await self.store.add_revision("user-a", section.id, body=prose("two"), base_version=1, author_kind="user")
        self.assertEqual((await self.store.get_section("user-a", section.id)).status, "draft")

    async def test_a_suggestion_leaves_a_reviewed_section_reviewed(self):
        _, section = await self.make_section()
        await self.store.add_revision("user-a", section.id, body=prose("one"), base_version=0, author_kind="writer")
        await self.force_status(section.id, "reviewed")
        await self.store.add_revision("user-a", section.id, body=prose("two"), base_version=0, author_kind="reviewer")
        self.assertEqual((await self.store.get_section("user-a", section.id)).status, "reviewed")

    async def test_a_commit_moves_the_documents_updated_at(self):
        document, section = await self.make_section()
        before = (await self.store.get_document("user-a", document.id)).updated_at
        revision = await self.store.add_revision("user-a", section.id, body=prose(), base_version=0, author_kind="user")
        after = await self.store.get_document("user-a", document.id)
        self.assertGreater(after.updated_at, before)
        self.assertEqual(after.updated_at, revision.created_at)
        self.assertEqual(after.created_at, document.created_at)

    async def test_current_revisions_omit_sections_with_none(self):
        document = await self.store.create_document("user-a", "Report")
        written = await self.store.add_section("user-a", document.id, key="a", title="a")
        await self.store.add_section("user-a", document.id, key="b", title="b")
        revision = await self.store.add_revision("user-a", written.id, body=prose(), base_version=0, author_kind="user")
        self.assertEqual(await self.store.current_revisions("user-a", document.id), {written.id: revision})

    async def test_revisions_are_oldest_first_across_many(self):
        _, section = await self.make_section()
        ids = []
        for n in range(5):
            revision = await self.store.add_revision(
                "user-a", section.id, body=prose(f"v{n}"), base_version=n, author_kind="user",
            )
            ids.append(revision.id)
        self.assertEqual([r.id for r in await self.store.revisions("user-a", section.id)], ids)

    async def test_returned_values_are_not_aliased_to_the_store(self):
        document = await self.store.create_document("user-a", "Report", facts={"list": [1]})
        got = await self.store.get_document("user-a", document.id)
        got.facts["list"].append(2)
        self.assertEqual((await self.store.get_document("user-a", document.id)).facts, {"list": [1]})

    async def test_concurrent_proposals_on_one_version_commit_exactly_once(self):
        _, section = await self.make_section()
        results = await asyncio.gather(*(
            self.store.add_revision("user-a", section.id, body=prose(f"p{n}"), base_version=0, author_kind="writer")
            for n in range(4)
        ))
        self.assertEqual(sorted(r.state for r in results), ["committed", "suggested", "suggested", "suggested"])
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual(got.version, 1)
        committed = next(r for r in results if r.state == "committed")
        self.assertEqual(got.current_revision, committed.id)
        states = [r.state for r in await self.store.revisions("user-a", section.id)]
        self.assertEqual(sorted(states), ["committed", "suggested", "suggested", "suggested"])


class InMemoryDocumentStoreTests(DocumentStoreContract, unittest.IsolatedAsyncioTestCase):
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
