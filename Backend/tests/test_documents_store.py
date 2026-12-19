"""The document store's behaviour, written once and run against each store."""
import asyncio
import dataclasses
import datetime
import unittest

from tta_backend.documents.model import (
    CommentNotFound,
    DocumentNotFound,
    DuplicateSectionKey,
    NotASuggestion,
    RevisionNotFound,
    RewriteBusy,
    RewriteClosed,
    RewriteNotFound,
    SectionChanged,
    SuggestionStale,
    SectionLeased,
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

    async def test_guidance_is_kept_and_empty_by_default(self):
        document = await self.store.create_document("user-a", "Report")
        guided = await self.store.add_section("user-a", document.id, key="a", title="A", guidance="Lead with the peak.")
        plain = await self.store.add_section("user-a", document.id, key="b", title="B")
        self.assertEqual(guided.guidance, "Lead with the peak.")
        got = await self.store.sections("user-a", document.id)
        self.assertEqual([s.guidance for s in got], ["Lead with the peak.", ""])
        self.assertEqual((await self.store.get_section("user-a", plain.id)).guidance, "")
        with self.assertRaises(ValueError):
            await self.store.add_section("user-a", document.id, key="c", title="C", guidance="a\x00b")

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

    async def test_commit_only_stores_nothing_for_a_section_not_at_the_base_version(self):
        _, section = await self.make_section()
        with self.assertRaises(SectionChanged):
            await self.store.add_revision(
                "user-a", section.id, body=prose(), base_version=3, author_kind="user", commit_only=True,
            )
        self.assertEqual(await self.store.revisions("user-a", section.id), [])
        made = await self.store.add_revision(
            "user-a", section.id, body=prose(), base_version=0, author_kind="user", commit_only=True,
        )
        self.assertEqual((made.state, made.version), ("committed", 1))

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

    async def test_a_claim_leases_the_section_to_the_run(self):
        _, section = await self.make_section()
        before = datetime.datetime.now(datetime.UTC)
        claimed = await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=60)
        self.assertEqual(claimed.lease_run_id, "run-1")
        assert claimed.lease_expires_at is not None
        self.assertGreater(claimed.lease_expires_at, before + datetime.timedelta(seconds=59))
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.lease_run_id, got.lease_expires_at), (claimed.lease_run_id, claimed.lease_expires_at))

    async def test_a_live_lease_refuses_another_run_but_renews_for_its_own(self):
        _, section = await self.make_section()
        first = await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=60)
        with self.assertRaises(SectionLeased):
            await self.store.claim_lease("user-a", section.id, run_id="run-2", seconds=60)
        renewed = await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=120)
        assert first.lease_expires_at is not None and renewed.lease_expires_at is not None
        self.assertGreater(renewed.lease_expires_at, first.lease_expires_at)
        self.assertEqual((await self.store.get_section("user-a", section.id)).lease_run_id, "run-1")

    async def test_an_expired_lease_can_be_taken(self):
        _, section = await self.make_section()
        await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=0)
        taken = await self.store.claim_lease("user-a", section.id, run_id="run-2", seconds=60)
        self.assertEqual(taken.lease_run_id, "run-2")

    async def test_a_section_a_person_holds_cannot_be_leased(self):
        _, section = await self.make_section()
        await self.force_lock(section.id, "user-a")
        with self.assertRaises(SectionLocked):
            await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=60)
        self.assertIsNone((await self.store.get_section("user-a", section.id)).lease_run_id)

    async def test_only_the_holder_releases_a_lease(self):
        _, section = await self.make_section()
        await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=60)
        await self.store.release_lease("user-a", section.id, run_id="run-2")
        self.assertEqual((await self.store.get_section("user-a", section.id)).lease_run_id, "run-1")
        await self.store.release_lease("user-a", section.id, run_id="run-1")
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.lease_run_id, got.lease_expires_at), (None, None))
        claimed = await self.store.claim_lease("user-a", section.id, run_id="run-2", seconds=60)
        self.assertEqual(claimed.lease_run_id, "run-2")
        # Releasing again, or a section that is not there, changes nothing.
        await self.store.release_lease("user-a", section.id, run_id="run-1")
        await self.store.release_lease("user-a", "sec_" + "0" * 32, run_id="run-1")

    async def test_another_users_section_is_not_found_for_a_lease(self):
        _, section = await self.make_section()
        with self.assertRaises(SectionNotFound):
            await self.store.claim_lease("user-b", section.id, run_id="run-1", seconds=60)
        await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=60)
        await self.store.release_lease("user-b", section.id, run_id="run-1")
        self.assertEqual((await self.store.get_section("user-a", section.id)).lease_run_id, "run-1")

    async def test_a_lease_does_not_change_the_text_or_the_version(self):
        _, section = await self.make_section()
        await self.store.add_revision("user-a", section.id, body=prose(), base_version=0, author_kind="user")
        await self.store.claim_lease("user-a", section.id, run_id="run-1", seconds=60)
        got = await self.store.get_section("user-a", section.id)
        self.assertEqual((got.version, got.status), (1, "draft"))
        committed = await self.store.add_revision("user-a", section.id, body=prose("two"), base_version=1, author_kind="writer")
        self.assertEqual(committed.state, "committed")

    async def test_racing_claims_have_one_winner(self):
        _, section = await self.make_section()
        outcomes = await asyncio.gather(
            *(self.store.claim_lease("user-a", section.id, run_id=f"run-{i}", seconds=60) for i in range(8)),
            return_exceptions=True,
        )
        winners = [o for o in outcomes if not isinstance(o, BaseException)]
        self.assertEqual(len(winners), 1)
        self.assertTrue(all(isinstance(o, SectionLeased) for o in outcomes if isinstance(o, BaseException)))
        self.assertEqual((await self.store.get_section("user-a", section.id)).lease_run_id, winners[0].lease_run_id)

    # Comments and suggestions

    async def written_section(self, key: str = "intro", user: str = "user-a"):
        document, section = await self.make_section(key, user)
        first = await self.store.add_revision(user, section.id, body=prose("one"), base_version=0, author_kind="writer")
        return document, section, first

    async def test_a_comment_reads_back_on_the_current_revision(self):
        document, section, first = await self.written_section()
        made = await self.store.add_comment(
            "user-a", section.id, body="  Too thin.  ", quote="  Ozone was high. ", category="missing-evidence",
        )
        got = await self.store.get_comment("user-a", made.id)
        self.assertEqual(got, made)
        self.assertEqual(
            (got.section_id, got.revision_id, got.body, got.quote, got.category, got.status, got.author_kind),
            (section.id, first.id, "Too thin.", "Ozone was high.", "missing-evidence", "open", "user"),
        )
        self.assertIsNone(got.resolved_by_revision)
        self.assertEqual(await self.store.comments("user-a", document.id), [made])

    async def test_a_comment_needs_no_quote_category_or_text_yet(self):
        _, section = await self.make_section()
        made = await self.store.add_comment("user-a", section.id, body="Start here.", quote="   ")
        self.assertEqual((made.quote, made.category, made.revision_id), (None, None, None))

    async def test_a_comment_that_does_not_fit_is_refused(self):
        _, section = await self.make_section()
        for kwargs in (
            {"body": "   "},
            {"body": "x" * 2001},
            {"body": "ok", "quote": "q" * 1001},
            {"body": "ok", "category": "rude"},
            {"body": "ok", "author_kind": "writer"},
            {"body": "a\x00b"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                await self.store.add_comment("user-a", section.id, **kwargs)

    async def test_comments_are_the_documents_own_oldest_first(self):
        document, first = await self.make_section("first")
        second = await self.store.add_section("user-a", document.id, key="second", title="Second")
        _, elsewhere = await self.make_section("other")
        made = [
            await self.store.add_comment("user-a", second.id, body="b"),
            await self.store.add_comment("user-a", first.id, body="a"),
        ]
        await self.store.add_comment("user-a", elsewhere.id, body="not this document")
        self.assertEqual([c.id for c in await self.store.comments("user-a", document.id)], [c.id for c in made])

    async def test_another_users_comments_are_missing(self):
        document, section = await self.make_section()
        made = await self.store.add_comment("user-a", section.id, body="mine")
        with self.assertRaises(SectionNotFound):
            await self.store.add_comment("user-b", section.id, body="theirs")
        with self.assertRaises(CommentNotFound):
            await self.store.get_comment("user-b", made.id)
        with self.assertRaises(CommentNotFound):
            await self.store.resolve_comment("user-b", made.id)
        with self.assertRaises(DocumentNotFound):
            await self.store.comments("user-b", document.id)
        self.assertEqual((await self.store.get_comment("user-a", made.id)).status, "open")

    async def test_resolving_a_comment_twice_changes_nothing_more(self):
        _, section = await self.make_section()
        made = await self.store.add_comment("user-a", section.id, body="fix")
        once = await self.store.resolve_comment("user-a", made.id)
        twice = await self.store.resolve_comment("user-a", made.id)
        self.assertEqual((once.status, twice.status), ("resolved", "resolved"))
        self.assertEqual(await self.store.get_comment("user-a", made.id), twice)

    async def test_a_suggestion_at_the_current_version_stays_a_suggestion(self):
        document, section, first = await self.written_section()
        comment = await self.store.add_comment("user-a", section.id, body="fix")
        suggested = await self.store.add_revision(
            "user-a", section.id, body=prose("two"), base_version=1, author_kind="writer", suggest=True,
            comment_id=comment.id,
        )
        self.assertEqual((suggested.state, suggested.version, suggested.comment_id), ("suggested", None, comment.id))
        now = await self.store.get_section("user-a", section.id)
        self.assertEqual((now.version, now.current_revision), (1, first.id))
        self.assertEqual(await self.store.suggestions("user-a", document.id), [suggested])
        self.assertEqual((await self.store.get_revision("user-a", suggested.id)).comment_id, comment.id)

    async def test_a_suggestion_must_answer_a_comment_on_its_own_section(self):
        document, section, _ = await self.written_section()
        other = await self.store.add_section("user-a", document.id, key="other", title="Other")
        comment = await self.store.add_comment("user-a", other.id, body="elsewhere")
        with self.assertRaises(CommentNotFound):
            await self.store.add_revision(
                "user-a", section.id, body=prose("two"), base_version=1, author_kind="writer", suggest=True,
                comment_id=comment.id,
            )
        self.assertEqual(await self.store.suggestions("user-a", document.id), [])

    async def test_accepting_a_suggestion_commits_it_and_resolves_its_comment(self):
        document, section, first = await self.written_section()
        await self.force_status(section.id, "reviewed")
        comment = await self.store.add_comment("user-a", section.id, body="fix")
        suggested = await self.store.add_revision(
            "user-a", section.id, body=prose("two"), base_version=1, author_kind="writer", suggest=True,
            comment_id=comment.id,
        )
        before = (await self.store.get_document("user-a", document.id)).updated_at
        accepted = await self.store.accept_suggestion("user-a", suggested.id)
        self.assertEqual((accepted.state, accepted.version), ("committed", 2))
        now = await self.store.get_section("user-a", section.id)
        self.assertEqual((now.version, now.current_revision, now.status), (2, suggested.id, "draft"))
        self.assertEqual((await self.store.get_revision("user-a", first.id)).state, "superseded")
        self.assertEqual(await self.store.get_revision("user-a", suggested.id), accepted)
        resolved = await self.store.get_comment("user-a", comment.id)
        self.assertEqual((resolved.status, resolved.resolved_by_revision), ("resolved", suggested.id))
        self.assertEqual(await self.store.suggestions("user-a", document.id), [])
        self.assertGreater((await self.store.get_document("user-a", document.id)).updated_at, before)

    async def test_a_suggestion_on_an_unwritten_section_can_be_accepted(self):
        _, section = await self.make_section()
        suggested = await self.store.add_revision(
            "user-a", section.id, body=gaps(), base_version=0, author_kind="writer", suggest=True,
        )
        await self.store.accept_suggestion("user-a", suggested.id)
        now = await self.store.get_section("user-a", section.id)
        self.assertEqual((now.version, now.status), (1, "gap"))

    async def test_a_stale_suggestion_is_refused_and_can_still_be_rejected(self):
        document, section, _ = await self.written_section()
        suggested = await self.store.add_revision(
            "user-a", section.id, body=prose("two"), base_version=1, author_kind="writer", suggest=True,
        )
        await self.store.add_revision("user-a", section.id, body=prose("by hand"), base_version=1, author_kind="user")
        with self.assertRaises(SuggestionStale):
            await self.store.accept_suggestion("user-a", suggested.id)
        self.assertEqual((await self.store.get_section("user-a", section.id)).version, 2)
        rejected = await self.store.reject_suggestion("user-a", suggested.id)
        self.assertEqual(rejected.state, "rejected")
        self.assertEqual(await self.store.get_revision("user-a", suggested.id), rejected)
        self.assertEqual(await self.store.suggestions("user-a", document.id), [])

    async def test_rejecting_leaves_the_section_and_comment_alone(self):
        _, section, first = await self.written_section()
        comment = await self.store.add_comment("user-a", section.id, body="fix")
        suggested = await self.store.add_revision(
            "user-a", section.id, body=prose("two"), base_version=1, author_kind="writer", suggest=True,
            comment_id=comment.id,
        )
        await self.store.reject_suggestion("user-a", suggested.id)
        self.assertEqual((await self.store.get_section("user-a", section.id)).current_revision, first.id)
        self.assertEqual((await self.store.get_comment("user-a", comment.id)).status, "open")

    async def test_only_a_pending_suggestion_is_accepted_or_rejected(self):
        _, section, first = await self.written_section()
        suggested = await self.store.add_revision(
            "user-a", section.id, body=prose("two"), base_version=1, author_kind="writer", suggest=True,
        )
        await self.store.reject_suggestion("user-a", suggested.id)
        for revision_id in (first.id, suggested.id):
            for act in (self.store.accept_suggestion, self.store.reject_suggestion):
                with self.subTest(revision=revision_id, act=act.__name__), self.assertRaises(NotASuggestion):
                    await act("user-a", revision_id)

    async def test_another_users_suggestion_is_missing(self):
        document, section, _ = await self.written_section()
        suggested = await self.store.add_revision(
            "user-a", section.id, body=prose("two"), base_version=1, author_kind="writer", suggest=True,
        )
        for act in (self.store.accept_suggestion, self.store.reject_suggestion):
            with self.subTest(act=act.__name__), self.assertRaises(RevisionNotFound):
                await act("user-b", suggested.id)
        with self.assertRaises(DocumentNotFound):
            await self.store.suggestions("user-b", document.id)
        self.assertEqual((await self.store.get_revision("user-a", suggested.id)).state, "suggested")

    async def test_racing_accepts_from_one_version_commit_exactly_one(self):
        _, section, _ = await self.written_section()
        suggested = [
            await self.store.add_revision(
                "user-a", section.id, body=prose(f"s{i}"), base_version=1, author_kind="writer", suggest=True,
            )
            for i in range(4)
        ]
        outcomes = await asyncio.gather(
            *(self.store.accept_suggestion("user-a", s.id) for s in suggested), return_exceptions=True,
        )
        winners = [o for o in outcomes if not isinstance(o, BaseException)]
        self.assertEqual(len(winners), 1)
        self.assertTrue(all(isinstance(o, SuggestionStale) for o in outcomes if isinstance(o, BaseException)))
        now = await self.store.get_section("user-a", section.id)
        self.assertEqual((now.version, now.current_revision), (2, winners[0].id))


    # Rewrite jobs

    async def test_a_rewrite_starts_fetching_and_moves_through_its_statuses(self):
        document, section = await self.make_section()
        comment = await self.store.add_comment("user-a", section.id, body="Add a map.")
        job = await self.store.start_rewrite("user-a", comment.id)
        self.assertEqual((job.status, job.comment_id, job.section_id, job.run_ids), ("fetching", comment.id, section.id, ()))
        question = {"run_id": "run_1", "step": "pick", "options": ["a", "b"]}
        asking = await self.store.update_rewrite("user-a", job.id, "asking", run_ids=["run_1"], question=question)
        self.assertEqual((asking.status, asking.run_ids, asking.question), ("asking", ("run_1",), question))
        question["options"].append("c")
        self.assertEqual((await self.store.get_rewrite("user-a", job.id)).question["options"], ["a", "b"])
        writing = await self.store.update_rewrite("user-a", job.id, "writing")
        self.assertEqual((writing.run_ids, writing.question), (("run_1",), None))
        done = await self.store.update_rewrite("user-a", job.id, "done", suggestion_id="rev_1", reason="No NO2 data.")
        self.assertEqual((done.suggestion_id, done.reason), ("rev_1", "No NO2 data."))
        self.assertGreaterEqual(done.updated_at, job.updated_at)
        self.assertEqual(await self.store.rewrites("user-a", document.id), [done])
        with self.assertRaises(RewriteClosed):
            await self.store.update_rewrite("user-a", job.id, "failed", reason="late")
        self.assertEqual((await self.store.get_rewrite("user-a", job.id)).status, "done")

    async def test_a_section_has_one_rewrite_under_way_at_a_time(self):
        _, section = await self.make_section()
        first = await self.store.add_comment("user-a", section.id, body="one")
        second = await self.store.add_comment("user-a", section.id, body="two")
        job = await self.store.start_rewrite("user-a", first.id)
        for status in ("waiting", "asking", "writing"):
            await self.store.update_rewrite("user-a", job.id, status)
            with self.subTest(status=status), self.assertRaises(RewriteBusy):
                await self.store.start_rewrite("user-a", second.id)
        await self.store.update_rewrite("user-a", job.id, "cancelled")
        self.assertEqual((await self.store.start_rewrite("user-a", second.id)).status, "fetching")

    async def test_racing_starts_on_one_section_start_one(self):
        _, section = await self.make_section()
        comments = [await self.store.add_comment("user-a", section.id, body=f"c{i}") for i in range(4)]
        outcomes = await asyncio.gather(
            *(self.store.start_rewrite("user-a", c.id) for c in comments), return_exceptions=True,
        )
        self.assertEqual(len([o for o in outcomes if not isinstance(o, BaseException)]), 1)
        self.assertTrue(all(isinstance(o, RewriteBusy) for o in outcomes if isinstance(o, BaseException)))

    async def test_another_users_rewrites_are_missing(self):
        document, section = await self.make_section()
        comment = await self.store.add_comment("user-a", section.id, body="mine")
        with self.assertRaises(CommentNotFound):
            await self.store.start_rewrite("user-b", comment.id)
        job = await self.store.start_rewrite("user-a", comment.id)
        with self.assertRaises(RewriteNotFound):
            await self.store.get_rewrite("user-b", job.id)
        with self.assertRaises(RewriteNotFound):
            await self.store.update_rewrite("user-b", job.id, "cancelled")
        with self.assertRaises(DocumentNotFound):
            await self.store.rewrites("user-b", document.id)
        self.assertEqual((await self.store.get_rewrite("user-a", job.id)).status, "fetching")

    async def test_a_rewrite_that_does_not_fit_is_refused(self):
        _, section = await self.make_section()
        job = await self.store.start_rewrite("user-a", (await self.store.add_comment("user-a", section.id, body="x")).id)
        for kwargs in ({"status": "lost"}, {"status": "failed", "reason": "r" * 4001}, {"status": "failed", "reason": "a\x00b"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                await self.store.update_rewrite("user-a", job.id, **kwargs)

    async def test_only_rewrites_gone_quiet_are_stopped_and_never_one_asking(self):
        document, section = await self.make_section()
        other = await self.store.add_section("user-a", document.id, key="other", title="Other")
        third = await self.store.add_section("user-a", document.id, key="third", title="Third")
        jobs = []
        for target, status in ((section, "waiting"), (other, "asking"), (third, "done")):
            comment = await self.store.add_comment("user-a", target.id, body="x")
            job = await self.store.start_rewrite("user-a", comment.id)
            jobs.append(await self.store.update_rewrite("user-a", job.id, status, question={"q": 1} if status == "asking" else None))
        before = max(j.updated_at for j in jobs)
        self.assertEqual(await self.store.stop_stale_rewrites("gone", before=jobs[0].updated_at), 0)
        await asyncio.sleep(0.01)
        moment = datetime.datetime.now(datetime.UTC)
        self.assertEqual(await self.store.stop_stale_rewrites("The app restarted.", before=moment), 1)
        got = [await self.store.get_rewrite("user-a", j.id) for j in jobs]
        self.assertEqual([j.status for j in got], ["failed", "asking", "done"])
        self.assertEqual(got[0].reason, "The app restarted.")
        self.assertGreaterEqual(moment, before)

    async def test_a_touched_rewrite_is_not_stale(self):
        _, section = await self.make_section()
        job = await self.store.start_rewrite("user-a", (await self.store.add_comment("user-a", section.id, body="x")).id)
        await asyncio.sleep(0.01)
        moment = datetime.datetime.now(datetime.UTC)
        await asyncio.sleep(0.01)
        await self.store.touch_rewrite("user-a", job.id)
        self.assertEqual(await self.store.stop_stale_rewrites("gone", before=moment), 0)
        self.assertGreater((await self.store.get_rewrite("user-a", job.id)).updated_at, moment)
        with self.assertRaises(RewriteNotFound):
            await self.store.touch_rewrite("user-b", job.id)
        ended = await self.store.update_rewrite("user-a", job.id, "cancelled")
        await self.store.touch_rewrite("user-a", job.id)
        self.assertEqual((await self.store.get_rewrite("user-a", job.id)).updated_at, ended.updated_at)

    async def test_an_expected_status_that_has_moved_on_is_refused(self):
        _, section = await self.make_section()
        job = await self.store.start_rewrite("user-a", (await self.store.add_comment("user-a", section.id, body="x")).id)
        await self.store.update_rewrite("user-a", job.id, "asking", question={"q": 1})
        await self.store.update_rewrite("user-a", job.id, "waiting", expect="asking")
        with self.assertRaises(RewriteClosed):
            await self.store.update_rewrite("user-a", job.id, "waiting", expect="asking")
        self.assertEqual((await self.store.get_rewrite("user-a", job.id)).status, "waiting")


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
