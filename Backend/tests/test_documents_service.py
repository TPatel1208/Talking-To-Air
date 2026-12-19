"""The propose path: checks, then commit or suggestion, against the in-memory document store."""
import dataclasses
import unittest
from unittest.mock import patch

from tests.test_documents_checks import CHART, USER, FakeReader, finding, para, result, run_id, text
from tta_backend.documents.model import SectionChanged, SectionLocked, SectionNotFound
from tta_backend.documents.nodes import FigureAttrs, FigureRef, GapNode, Paragraph, SectionBody
from tta_backend.documents.service import LOCKED, NO_LEASE, DocumentService
from tta_backend.documents.store import InMemoryDocumentStore


LEASE_RUN = "run-writer"


def prose(run: str) -> SectionBody:
    return SectionBody(content=(para(text("Ozone peaked at "), finding(run), text(" on June 1, 2024.")),))


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = InMemoryDocumentStore()
        self.reader = FakeReader()
        self.service = DocumentService(self.store, self.reader)
        self.run = self.reader.add(USER, result(run_id())).trace_id
        self.document = await self.service.create_document(USER, "Wildfire ozone demonstration")
        self.section = await self.service.add_section(
            USER, self.document.id, key="monitoring/hourly", title="Hourly ozone", min_mode="draft",
        )
        await self.service.claim_lease(USER, self.section.id, run_id=LEASE_RUN, seconds=60)

    async def lock(self, person: str | None = USER) -> None:
        # The store offers no call that takes a lock, so the field is set directly.
        current = self.store._sections[self.section.id]
        self.store._sections[self.section.id] = dataclasses.replace(current, locked_by_user=person)

    async def test_a_clean_writer_revision_commits(self):
        proposal = await self.service.propose(
            USER, self.section.id, prose(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertTrue(proposal.accepted)
        self.assertEqual(proposal.failures, ())
        assert proposal.revision is not None
        self.assertEqual((proposal.revision.state, proposal.revision.version), ("committed", 1))
        self.assertEqual(proposal.revision.run_ids, (self.run,))
        section = await self.store.get_section(USER, self.section.id)
        self.assertEqual((section.current_revision, section.version, section.status), (proposal.revision.id, 1, "draft"))

    async def test_a_system_author_cannot_propose(self):
        with self.assertRaises(ValueError):
            await self.service.propose(
                USER, self.section.id, prose(self.run), base_version=0, author_kind="system", run_ids=[self.run],
            )
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_failing_revision_stores_nothing_and_returns_every_failure(self):
        bad = SectionBody(content=(
            para(text("Ozone reached 85 ppb, "), finding(self.run, "absent"), text(".")),
            FigureRef(attrs=FigureAttrs(charts=("chart-nowhere",))),
        ))
        proposal = await self.service.propose(
            USER, self.section.id, bad, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertFalse(proposal.accepted)
        self.assertIsNone(proposal.revision)
        self.assertEqual([f.check for f in proposal.failures], ["references", "references", "numbers"])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])
        self.assertEqual((await self.store.get_section(USER, self.section.id)).version, 0)

    async def test_section_refs_are_checked_against_the_documents_keys(self):
        await self.service.add_section(USER, self.document.id, key="overview/introduction", title="Introduction")
        ok = SectionBody.model_validate({"content": [{"type": "paragraph", "content": [
            {"type": "text", "text": "See "}, {"type": "sectionRef", "attrs": {"key": "overview/introduction"}},
            {"type": "text", "text": "."},
        ]}]})
        proposal = await self.service.propose(USER, self.section.id, ok, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN)
        self.assertTrue(proposal.accepted)

    async def test_a_stale_base_version_is_kept_as_a_suggestion(self):
        person = SectionBody(content=(para(text("Staff wrote this, 85 ppb.")),))
        first = await self.service.propose(USER, self.section.id, person, base_version=0, author_kind="user")
        assert first.revision is not None
        late = await self.service.propose(
            USER, self.section.id, prose(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        assert late.revision is not None
        self.assertEqual((late.revision.state, late.revision.version), ("suggested", None))
        section = await self.store.get_section(USER, self.section.id)
        self.assertEqual((section.current_revision, section.version), (first.revision.id, 1))

    async def test_a_lock_refuses_a_model_but_not_a_person(self):
        await self.lock()
        for author in ("writer", "reviewer"):
            with self.subTest(author=author):
                proposal = await self.service.propose(
                    USER, self.section.id, prose(self.run), base_version=0, author_kind=author, run_ids=[self.run], lease_run_id=LEASE_RUN,
                )
                self.assertEqual([(f.check, f.message) for f in proposal.failures], [("version", LOCKED)])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])
        person = await self.service.propose(
            USER, self.section.id, prose(self.run), base_version=0, author_kind="user", run_ids=[self.run],
        )
        assert person.revision is not None
        self.assertEqual(person.revision.state, "committed")

    async def test_the_lock_failure_comes_with_the_checks_failures(self):
        await self.lock()
        bad = SectionBody(content=(para(text("Ozone reached 85 ppb.")),))
        proposal = await self.service.propose(USER, self.section.id, bad, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN)
        self.assertEqual([f.check for f in proposal.failures], ["version", "numbers"])

    async def test_another_users_section_reads_as_missing(self):
        with self.assertRaises(SectionNotFound):
            await self.service.propose("user-b", self.section.id, prose(self.run), base_version=0, author_kind="user")
        with self.assertRaises(SectionNotFound):
            await self.service.propose(USER, "sec_" + "f" * 32, prose(self.run), base_version=0, author_kind="user")

    async def test_a_low_mode_result_is_refused_for_the_section(self):
        low = self.reader.add(USER, result(run_id(), mode="exploratory")).trace_id
        proposal = await self.service.propose(
            USER, self.section.id, prose(low), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[low],
        )
        self.assertEqual([f.check for f in proposal.failures], ["mode"])

    async def test_a_gap_commits_at_the_current_version(self):
        await self.service.propose(
            USER, self.section.id, prose(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        gap = await self.service.section_gap(
            USER, self.section.id, missing="Hourly ozone", reason="The run ended insufficient_evidence.",
            run_ids=[self.run],
        )
        assert gap.revision is not None
        self.assertEqual((gap.revision.state, gap.revision.version, gap.revision.author_kind), ("committed", 2, "system"))
        self.assertIsInstance(gap.revision.body.content[0], GapNode)
        section = await self.store.get_section(USER, self.section.id)
        self.assertEqual(section.status, "gap")

    async def test_a_gap_at_a_stale_version_is_a_suggestion(self):
        person = await self.service.propose(
            USER, self.section.id, prose(self.run), base_version=0, author_kind="user", run_ids=[self.run],
        )
        self.assertTrue(person.accepted)
        gap = await self.service.section_gap(USER, self.section.id, missing="x", reason="y", base_version=0)
        assert gap.revision is not None
        self.assertEqual(gap.revision.state, "suggested")

    async def test_a_gap_respects_the_lock(self):
        await self.lock()
        gap = await self.service.section_gap(USER, self.section.id, missing="x", reason="y")
        self.assertEqual([f.check for f in gap.failures], ["version"])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_figure_from_the_runs_commits(self):
        figure = SectionBody(content=(FigureRef(attrs=FigureAttrs(charts=(CHART,))),))
        proposal = await self.service.propose(
            USER, self.section.id, figure, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertTrue(proposal.accepted)


    async def test_a_model_may_carry_a_persons_paragraph_through_but_not_mark_its_own(self):
        theirs = para(text("Staff counted 4 monitors."), edited=True)
        person = await self.service.propose(
            USER, self.section.id, SectionBody(content=(theirs,)), base_version=0, author_kind="user",
        )
        self.assertTrue(person.accepted)
        carried = SectionBody(content=(theirs, *prose(self.run).content))
        proposal = await self.service.propose(
            USER, self.section.id, carried, base_version=1, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertTrue(proposal.accepted)
        own = SectionBody(content=(para(text("The writer wrote this."), edited=True),))
        refused = await self.service.propose(USER, self.section.id, own, base_version=2, author_kind="writer", lease_run_id=LEASE_RUN)
        self.assertEqual([f.check for f in refused.failures], ["shape"])

    async def test_a_lock_taken_after_the_read_is_honoured(self):
        service = DocumentService(LockingStore(self.store), self.reader)
        proposal = await service.propose(
            USER, self.section.id, prose(self.run), base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual([(f.check, f.message) for f in proposal.failures], [("version", LOCKED)])
        gap = await service.section_gap(USER, self.section.id, missing="x", reason="y")
        self.assertEqual([(f.check, f.message) for f in gap.failures], [("version", LOCKED)])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_writer_s_typed_numbers_are_stored_marked_when_flagging(self):
        typed = SectionBody(content=(para(text("Ozone reached 85 ppb.")),))
        refused = await self.service.propose(
            USER, self.section.id, typed, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual([f.check for f in refused.failures], ["numbers"])
        flagged = await self.service.propose(
            USER, self.section.id, typed, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
            flag_numbers=True,
        )
        self.assertEqual((flagged.accepted, flagged.flagged), (True, 1))
        stored = (await self.store.revisions(USER, self.section.id))[-1].body
        self.assertEqual([m.type for n in stored.content[0].content for m in n.marks], ["unverified"])

    async def test_a_body_grown_past_its_limit_by_flagging_is_refused(self):
        typed = SectionBody(content=(para(text("Ozone reached 85 ppb.")),))
        with patch("tta_backend.documents.nodes.MAX_BODY_BYTES", 60):
            with self.assertRaises(ValueError):
                await self.service.propose(
                    USER, self.section.id, typed, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN,
                    run_ids=[self.run], flag_numbers=True,
                )

    async def propose_as_writer(self, lease: str | None):
        return await self.service.propose(
            USER, self.section.id, prose(self.run), base_version=0, author_kind="writer", run_ids=[self.run],
            lease_run_id=lease,
        )

    async def test_a_writer_revision_needs_the_proposing_runs_lease(self):
        for lease in (None, "run-other"):
            with self.subTest(lease=lease):
                proposal = await self.propose_as_writer(lease)
                self.assertEqual([(f.check, f.message) for f in proposal.failures], [("version", NO_LEASE)])
        self.assertEqual(await self.store.revisions(USER, self.section.id), [])

    async def test_a_writer_revision_is_refused_once_the_lease_is_released_or_has_expired(self):
        await self.service.release_lease(USER, self.section.id, run_id=LEASE_RUN)
        released = await self.propose_as_writer(LEASE_RUN)
        self.assertEqual([f.message for f in released.failures], [NO_LEASE])
        await self.service.claim_lease(USER, self.section.id, run_id=LEASE_RUN, seconds=0)
        expired = await self.propose_as_writer(LEASE_RUN)
        self.assertEqual([f.message for f in expired.failures], [NO_LEASE])
        await self.service.claim_lease(USER, self.section.id, run_id=LEASE_RUN, seconds=60)
        self.assertTrue((await self.propose_as_writer(LEASE_RUN)).accepted)

    async def test_a_lease_is_not_needed_by_a_person_or_a_gap(self):
        await self.service.release_lease(USER, self.section.id, run_id=LEASE_RUN)
        person = await self.service.propose(
            USER, self.section.id, SectionBody(content=(para(text("Staff text.")),)), base_version=0, author_kind="user",
        )
        self.assertTrue(person.accepted)
        gap = await self.service.section_gap(USER, self.section.id, missing="x", reason="y")
        self.assertTrue(gap.accepted)


class LockingStore:
    """The in-memory store, but a person takes the section just before every commit."""

    def __init__(self, inner: InMemoryDocumentStore) -> None:
        self._inner = inner

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    async def add_revision(self, user_id: str, section_id: str, **kwargs):
        raise SectionLocked(section_id)


if __name__ == "__main__":
    unittest.main()


class EditTests(unittest.IsolatedAsyncioTestCase):
    """A person's edit: committed straight in from the version it was made from, or refused."""

    async def asyncSetUp(self) -> None:
        self.store = InMemoryDocumentStore()
        self.reader = FakeReader()
        self.service = DocumentService(self.store, self.reader)
        self.run = self.reader.add(USER, result(run_id())).trace_id
        document = await self.service.create_document(USER, "Wildfire ozone")
        self.section = await self.service.add_section(USER, document.id, key="ozone", title="Ozone")
        await self.service.claim_lease(USER, self.section.id, run_id=LEASE_RUN, seconds=60)
        written = SectionBody(content=(
            *prose(self.run).content,
            para(text("The episode ended by June 9, 2024.")),
            FigureRef(attrs=FigureAttrs(charts=(CHART,))),
        ))
        proposal = await self.service.propose(
            USER, self.section.id, written, base_version=0, author_kind="writer", lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        assert proposal.revision is not None
        await self.service.release_lease(USER, self.section.id, run_id=LEASE_RUN)

    async def stored(self) -> SectionBody:
        section = await self.store.get_section(USER, self.section.id)
        assert section.current_revision is not None
        return (await self.store.get_revision(USER, section.current_revision)).body

    async def test_an_edit_commits_keeping_the_runs_and_marking_only_changed_paragraphs(self):
        first, _, chart = (await self.stored()).content
        edited = SectionBody(content=(first, para(text("Smoke cleared "), text("late", "bold"), text(" on June 9.")), chart))
        proposal = await self.service.edit(USER, self.section.id, edited, base_version=1)
        assert proposal.revision is not None
        self.assertEqual((proposal.revision.state, proposal.revision.version, proposal.revision.author_kind), ("committed", 2, "user"))
        self.assertEqual(proposal.revision.run_ids, (self.run,))
        body = await self.stored()
        self.assertEqual([b.attrs.edited for b in body.content[:2]], [False, True])
        self.assertEqual([[m.type for m in n.marks] for n in body.content[1].content], [[], ["bold"], []])

    async def test_typed_numbers_are_saved_marked_unverified_even_in_the_persons_paragraphs(self):
        first, _, chart = (await self.stored()).content
        edited = SectionBody(content=(first, para(text("Staff counted 12 monitors.", "unverified")), chart))
        proposal = await self.service.edit(USER, self.section.id, edited, base_version=1)
        self.assertEqual((proposal.accepted, proposal.flagged), (True, 1))
        typed = (await self.stored()).content[1]
        self.assertEqual(
            [(n.text, [m.type for m in n.marks]) for n in typed.content],
            [("Staff counted ", []), ("12", ["unverified"]), (" monitors.", [])],
        )
        # Saved again unchanged, the paragraph stays the person's and its number stays marked.
        again = await self.service.edit(USER, self.section.id, await self.stored(), base_version=2)
        self.assertEqual((again.accepted, again.flagged), (True, 1))
        self.assertTrue((await self.stored()).content[1].attrs.edited)

    async def test_a_paragraph_given_back_with_its_marks_in_another_order_is_unchanged(self):
        first, _, chart = (await self.stored()).content
        styled = para(text("Smoke cleared "), text("late", "bold", "italic"), text("."))
        await self.service.edit(USER, self.section.id, SectionBody(content=(first, styled, chart)), base_version=1)
        await self.store.add_revision(
            USER, self.section.id, body=SectionBody(content=(first, para(text("Smoke cleared "), text("late", "bold", "italic"), text(".")), chart)),
            base_version=2, author_kind="writer", run_ids=[self.run],
        )
        reordered = para(text("Smoke cleared "), text("late", "italic", "bold"), text("."))
        await self.service.edit(USER, self.section.id, SectionBody(content=(first, reordered, chart)), base_version=3)
        self.assertFalse((await self.stored()).content[1].attrs.edited)

    async def test_an_edit_from_an_older_version_is_refused_and_stores_nothing(self):
        before = await self.store.revisions(USER, self.section.id)
        with self.assertRaises(SectionChanged):
            await self.service.edit(USER, self.section.id, SectionBody(content=(para(text("Late.")),)), base_version=0)
        self.assertEqual(await self.store.revisions(USER, self.section.id), before)

    async def test_a_reference_the_sections_runs_did_not_make_is_refused(self):
        other = self.reader.add(USER, result(run_id())).trace_id
        edited = SectionBody(content=(para(text("Ozone peaked at "), finding(other), text(".")),))
        proposal = await self.service.edit(USER, self.section.id, edited, base_version=1)
        self.assertFalse(proposal.accepted)
        self.assertEqual([f.check for f in proposal.failures], ["references"])
        self.assertEqual((await self.store.get_section(USER, self.section.id)).version, 1)

    async def test_a_section_never_written_takes_a_persons_text(self):
        blank = await self.service.add_section(USER, self.section.document_id, key="notes", title="Notes")
        proposal = await self.service.edit(USER, blank.id, SectionBody(content=(para(text("Written by hand.")),)), base_version=0)
        assert proposal.revision is not None
        self.assertEqual((proposal.revision.version, proposal.revision.run_ids), (1, ()))

    async def test_a_writer_may_carry_the_persons_paragraph_through_afterwards(self):
        first, _, chart = (await self.stored()).content
        await self.service.edit(USER, self.section.id, SectionBody(content=(para(text("Staff counted 12 monitors.")), first, chart)), base_version=1)
        theirs, *rest = (await self.stored()).content
        await self.service.claim_lease(USER, self.section.id, run_id=LEASE_RUN, seconds=60)
        proposal = await self.service.propose(
            USER, self.section.id, SectionBody(content=(theirs, *rest)), base_version=2, author_kind="writer",
            lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertTrue(proposal.accepted, proposal.failures)

    # A writer reads the text without marks; a paragraph of a person's it keeps word for word stays theirs.

    async def edited_by_hand(self) -> Paragraph:
        first, _, chart = (await self.stored()).content
        theirs = para(text("Staff counted 12 monitors, "), text("mostly", "italic"), text(" near the coast."))
        await self.service.edit(USER, self.section.id, SectionBody(content=(first, theirs, chart)), base_version=1)
        await self.service.claim_lease(USER, self.section.id, run_id=LEASE_RUN, seconds=60)
        return (await self.stored()).content[1]

    async def test_a_paragraph_kept_word_for_word_comes_back_as_the_persons(self):
        stored = await self.edited_by_hand()
        first, _, chart = (await self.stored()).content
        read_back = para(text("Staff counted 12 monitors, mostly near the coast."))
        proposal = await self.service.propose(
            USER, self.section.id, SectionBody(content=(first, read_back, chart)), base_version=2, author_kind="writer",
            lease_run_id=LEASE_RUN, run_ids=[self.run], suggest=True,
        )
        self.assertTrue(proposal.accepted, proposal.failures)
        assert proposal.revision is not None
        self.assertEqual(proposal.revision.body.content[1], stored)
        self.assertTrue(stored.attrs.edited)

    async def test_a_paragraph_the_writer_changed_is_its_own_and_checked(self):
        await self.edited_by_hand()
        first, _, chart = (await self.stored()).content
        reworded = para(text("Staff counted 12 monitors along the coast."))
        proposal = await self.service.propose(
            USER, self.section.id, SectionBody(content=(first, reworded, chart)), base_version=2, author_kind="writer",
            lease_run_id=LEASE_RUN, run_ids=[self.run],
        )
        self.assertEqual([f.check for f in proposal.failures], ["numbers"])
