"""Consistency reviews in the background: a scripted reviewer, the real store, comments raised and fixes started."""
from __future__ import annotations

import asyncio
import dataclasses
import datetime
import os
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

from langchain_core.messages import BaseMessage

TESTS_DIR = os.path.dirname(__file__)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from harness_chat_helpers import PlaybackSupervisor, make_chat  # noqa: E402
from tests.test_documents_checks import FakeReader  # noqa: E402
from tests.test_harness_writing_run import Responder, human  # noqa: E402
from tta_backend.documents.model import MAX_COMMENT_CHARS, ReviewBusy, RewriteJob  # noqa: E402
from tta_backend.documents.nodes import Paragraph, ParagraphAttrs, SectionBody, Text  # noqa: E402
from tta_backend.documents.service import DocumentService  # noqa: E402
from tta_backend.documents.store import InMemoryDocumentStore  # noqa: E402
from tta_backend.harness.models import NO_BACKOFF, ModelChoice, NamedModel  # noqa: E402
from tta_backend.harness.results import Mode  # noqa: E402
from tta_backend.harness.testing import FakeEarthdata, ScriptedModels, env_factory, tool_call  # noqa: E402
from tta_backend.harness.trace import Run  # noqa: E402
from tta_backend.harness.writing.consistency import (  # noqa: E402
    CHANGED_NOTE,
    HELD_NOTE,
    PERSONS_NOTE,
    UNSURE_NOTE,
    Found,
)
from tta_backend.harness.writing.evidence import REVIEW_STEP, is_document_entries  # noqa: E402
from tta_backend.services import consistency_review, section_rewrite  # noqa: E402
from tta_backend.services.consistency_review import ReviewGone, ReviewJobs, ReviewRefusedNow  # noqa: E402
from tta_backend.services.harness_chat import TurnPorts  # noqa: E402

USER = "user-a"
CONVERSATION = "thread-7"
START = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
REASON = "The two sections give different arrival dates."


def body(text: str, *, edited: bool = False) -> SectionBody:
    return SectionBody(content=(Paragraph(attrs=ParagraphAttrs(edited=edited), content=(Text(text=text),)),))


def conflict(**overrides: Any) -> dict[str, Any]:
    values = {
        "section": "intro", "quote": "on June 7", "other_section": "results", "other_quote": "on June 6",
        "reason": REASON, "fix": "section", "same_subject": True, "certain": True,
    }
    return {**values, **overrides}


def answer(*conflicts: dict[str, Any]) -> Any:
    return tool_call("Conflicts", {"conflicts": list(conflicts)})


class FakeRewrites:
    """Starts rewrites in the store as RewriteJobs would, without running them; ``refusal`` is raised instead,
    and ``gate`` holds each start until it is set."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.started: list[tuple[str, str, str, bool]] = []
        self.refusal: Exception | None = None
        self.gate: asyncio.Event | None = None
        self.reached = asyncio.Event()

    async def start(self, user_id: str, document_id: str, comment_id: str, *, fetch: bool = True) -> RewriteJob:
        self.reached.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.refusal is not None:
            raise self.refusal
        self.started.append((user_id, document_id, comment_id, fetch))
        return await self.store.start_rewrite(user_id, comment_id)


class ReviewJobsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = await self.make_store()
        self.service = DocumentService(self.store, FakeReader())
        self.answers: list[Any] = []
        self.prompts: list[str] = []
        self.model = model = Responder(respond=self.respond)
        build = env_factory(tmp.name, models=ScriptedModels({"agent_step": ModelChoice(NamedModel(model, "fake:reviewer"))}))
        earthdata = FakeEarthdata()
        self.chat = make_chat(
            PlaybackSupervisor(), tmp.name, documents=(self.service, self.store),
            ports=lambda user_id, report_job: TurnPorts(build_env=build, earthdata=earthdata),
        )
        self.rewrites = FakeRewrites(self.store)
        self.jobs = self.make_jobs()
        self.source_run = "run_" + "2" * 32
        await self.chat.stores.traces.start_run(Run(
            id=self.source_run, user_id=USER, conversation_id=CONVERSATION, mode=Mode.exploratory(), started=START,
        ))
        self.document = await self.service.create_document(USER, "Smoke report")
        self.intro = await self.service.add_section(USER, self.document.id, key="intro", title="Introduction")
        self.results = await self.service.add_section(USER, self.document.id, key="results", title="Results")
        await self.write(self.intro.id, body("Smoke reached New Jersey on June 7."))
        await self.write(self.results.id, body("Smoke reached New Jersey on June 6."))

    async def make_store(self) -> Any:
        return InMemoryDocumentStore()

    async def lock(self, section_id: str) -> None:
        section = await self.store.get_section(USER, section_id)
        self.store._sections[section_id] = dataclasses.replace(section, locked_by_user=USER)

    def make_jobs(self, **kwargs: Any) -> ReviewJobs:
        jobs = ReviewJobs(self.chat, heartbeat_seconds=0.01, rewrites=self.rewrites, backoff=NO_BACKOFF, **kwargs)  # type: ignore[arg-type]
        self.addAsyncCleanup(jobs.close)
        return jobs

    async def write(self, section_id: str, text: SectionBody, run_ids: tuple[str, ...] | None = None) -> None:
        section = await self.store.get_section(USER, section_id)
        await self.store.add_revision(
            USER, section_id, body=text, base_version=section.version, author_kind="writer",
            run_ids=(self.source_run,) if run_ids is None else run_ids,
        )

    def respond(self, messages: list[BaseMessage]) -> Any:
        self.prompts.append(human(messages))
        return self.answers.pop(0) if self.answers else answer()

    async def settled(self, review_id: str) -> Any:
        for _ in range(500):
            job = await self.store.get_review(USER, review_id)
            if job.status != "reviewing":
                return job
            await asyncio.sleep(0.01)
        self.fail("the review stayed reviewing")

    async def review(self, *answers: Any) -> Any:
        self.answers.extend(answers)
        job = await self.jobs.start(USER, self.document.id)
        self.assertEqual(job.status, "reviewing")
        return await self.settled(job.id)

    async def comments(self) -> list[Any]:
        return await self.store.comments(USER, self.document.id)

    # A fix drafted

    async def test_a_conflict_becomes_a_reviewer_comment_and_a_text_only_rewrite(self):
        done = await self.review(answer(conflict()))

        self.assertEqual((done.status, done.reason), ("done", None))
        self.assertEqual(self.model.charges, [("review", "reviewer")])
        self.assertEqual(done.versions, {self.intro.id: 1, self.results.id: 1})
        [comment] = await self.comments()
        self.assertEqual(
            (comment.section_id, comment.author_kind, comment.category, comment.quote, comment.status),
            (self.intro.id, "reviewer", "inconsistent", "on June 7", "open"),
        )
        self.assertEqual(comment.body, (
            f'This section says "on June 7", but the "Results" section says "on June 6". {REASON} '
            'Make this section agree with the "Results" section.'
        ))
        [(user, document_id, comment_id, fetch)] = self.rewrites.started
        self.assertEqual((user, document_id, comment_id, fetch), (USER, self.document.id, comment.id, False))
        [rewrite] = await self.store.rewrites(USER, self.document.id)
        [raised] = done.conflicts
        self.assertEqual(
            (raised.section_id, raised.quote, raised.other_section_id, raised.other_quote, raised.reason),
            (self.intro.id, "on June 7", self.results.id, "on June 6", REASON),
        )
        self.assertEqual((raised.comment_id, raised.rewrite_id, raised.note), (comment.id, rewrite.id, None))
        self.assertEqual(len(raised.fingerprint), 64)

    async def test_the_reviewer_reads_every_written_section_and_its_call_is_a_document_run(self):
        await self.service.add_section(USER, self.document.id, key="unwritten", title="Unwritten")
        done = await self.review(answer())
        [prompt] = self.prompts
        self.assertIn("Document: Smoke report", prompt)
        self.assertIn(
            'Section key: "intro"\nTitle: Introduction\nChanged since the last review: yes\n'
            "[1] Smoke reached New Jersey on June 7.", prompt,
        )
        self.assertIn('Section key: "results"', prompt)
        self.assertNotIn("Unwritten", prompt)
        run = await self.chat.stores.traces.get_run(USER, done.run_id)
        self.assertEqual((run.conversation_id, run.status), (CONVERSATION, "done"))
        entries = await self.chat.stores.traces.entries(USER, done.run_id)
        self.assertEqual(entries[0].step, REVIEW_STEP)
        self.assertTrue(is_document_entries(entries))
        saved = await self.chat.stores.results.get(USER, done.run_id)
        self.assertEqual(saved.documents, (self.document.id,))
        self.assertEqual((done.status, done.conflicts, await self.comments()), ("done", (), []))

    # No fix drafted

    async def test_unsure_comments_on_both_sections_each_with_its_own_quote_and_no_fix(self):
        done = await self.review(answer(conflict(fix="unsure")))
        intro, results = await self.comments()
        self.assertEqual((intro.section_id, intro.quote), (self.intro.id, "on June 7"))
        self.assertEqual((results.section_id, results.quote), (self.results.id, "on June 6"))
        self.assertTrue(intro.body.endswith(UNSURE_NOTE))
        self.assertIn('but the "Introduction" section says "on June 7"', results.body)
        self.assertNotIn("Make this section agree", intro.body)
        self.assertEqual(self.rewrites.started, [])
        self.assertEqual(
            [(c.section_id, c.comment_id, c.rewrite_id, c.note) for c in done.conflicts],
            [(self.intro.id, intro.id, None, UNSURE_NOTE), (self.results.id, results.id, None, UNSURE_NOTE)],
        )
        self.assertEqual(done.conflicts[0].fingerprint, done.conflicts[1].fingerprint)

    async def test_a_side_changed_since_the_last_finished_review_is_not_fixed_when_the_other_was_not(self):
        await self.review(answer())
        await self.write(self.intro.id, body("Smoke reached New Jersey on June 7."))
        done = await self.review(answer(conflict()))
        self.assertIn("Introduction\nChanged since the last review: yes", self.prompts[-1])
        self.assertIn("Results\nChanged since the last review: no", self.prompts[-1])
        [comment] = await self.comments()
        self.assertTrue(comment.body.endswith(CHANGED_NOTE))
        self.assertEqual(self.rewrites.started, [])
        self.assertEqual([(c.comment_id, c.rewrite_id, c.note) for c in done.conflicts], [(comment.id, None, CHANGED_NOTE)])

    async def test_changed_counts_from_the_latest_done_review_not_a_later_failed_one(self):
        first = await self.review(answer())
        await self.write(self.intro.id, body("Smoke reached New Jersey on June 7."))
        failed = await self.store.start_review(USER, self.document.id)
        current = {self.intro.id: 2, self.results.id: 1}
        await self.store.update_review(USER, failed.id, "failed", versions=current, reason="Stopped.")
        await self.review(answer())
        self.assertEqual(first.versions, {self.intro.id: 1, self.results.id: 1})
        self.assertIn("Introduction\nChanged since the last review: yes", self.prompts[-1])
        self.assertIn("Results\nChanged since the last review: no", self.prompts[-1])

    async def test_the_other_side_changed_and_the_target_not_still_drafts_a_fix(self):
        await self.review(answer())
        await self.write(self.results.id, body("Smoke reached New Jersey on June 6."))
        done = await self.review(answer(conflict()))
        self.assertEqual(len(self.rewrites.started), 1)
        self.assertIsNotNone(done.conflicts[0].rewrite_id)

    async def test_a_quote_in_a_paragraph_a_person_wrote_is_not_fixed(self):
        await self.write(self.results.id, body("Smoke reached New Jersey on June 6.", edited=True))
        done = await self.review(answer(conflict(fix="other_section")))
        [comment] = await self.comments()
        self.assertEqual((comment.section_id, comment.quote), (self.results.id, "on June 6"))
        self.assertTrue(comment.body.endswith(PERSONS_NOTE))
        self.assertEqual((self.rewrites.started, done.conflicts[0].note), ([], PERSONS_NOTE))

    async def test_a_section_leased_or_locked_is_not_fixed(self):
        await self.store.claim_lease(USER, self.intro.id, run_id="run_" + "9" * 32, seconds=600)
        done = await self.review(answer(conflict()))
        self.assertEqual((self.rewrites.started, done.conflicts[0].note), ([], HELD_NOTE))
        await self.store.release_lease(USER, self.intro.id, run_id="run_" + "9" * 32)
        await self.lock(self.results.id)
        done = await self.review(answer(conflict(quote="Smoke reached", other_quote="June 6", fix="other_section")))
        self.assertEqual((self.rewrites.started, done.conflicts[0].note), ([], HELD_NOTE))

    async def test_a_section_with_no_results_is_not_fixed(self):
        await self.write(self.intro.id, body("Smoke reached New Jersey on June 7."), run_ids=())
        done = await self.review(answer(conflict()))
        [comment] = await self.comments()
        self.assertTrue(comment.body.endswith(consistency_review.NO_RESULTS_NOTE))
        self.assertEqual((self.rewrites.started, done.conflicts[0].note), ([], consistency_review.NO_RESULTS_NOTE))

    async def test_a_fix_that_cannot_start_leaves_the_comment_with_a_note(self):
        for refusal, quote, note in (
            # Quotes apart from each other, so no review takes one for a pair raised before.
            (section_rewrite.RewriteRefusedNow("Not now."), "New Jersey on June 7", "No fix was drafted: Not now."),
            (section_rewrite.RewriteUnavailable(), "Smoke", consistency_review.FIX_FAILED_NOTE),
            (section_rewrite.CommentGone(), "reached", consistency_review.FIX_FAILED_NOTE),
        ):
            with self.subTest(refusal=refusal):
                self.rewrites.refusal = refusal
                done = await self.review(answer(conflict(quote=quote)))
                self.assertEqual((done.conflicts[0].rewrite_id, done.conflicts[0].note), (None, note))
                self.assertIsNotNone(done.conflicts[0].comment_id)

    async def test_a_section_with_a_rewrite_under_way_is_noted_busy(self):
        other = await self.store.add_comment(USER, self.intro.id, body="Shorter.")
        await self.store.start_rewrite(USER, other.id)
        done = await self.review(answer(conflict()))
        self.assertEqual((done.conflicts[0].rewrite_id, done.conflicts[0].note), (None, consistency_review.FIX_BUSY_NOTE))

    # What is kept

    async def test_conflicts_raised_by_an_earlier_review_are_not_raised_again(self):
        await self.review(answer(conflict(fix="unsure")))
        swapped = conflict(section="results", quote="on June 6", other_section="intro", other_quote="on  June 7")
        done = await self.review(answer(swapped, conflict(fix="unsure")))
        self.assertEqual((done.status, done.conflicts), ("done", ()))
        self.assertEqual(len(await self.comments()), 2)

    async def test_the_reviewer_is_told_of_conflicts_whose_comments_are_still_open(self):
        await self.review(answer(conflict(fix="unsure")))
        await self.review(answer())
        listed = '- "intro" says "on June 7"; "results" says "on June 6"'
        self.assertEqual(self.prompts[1].split("Already raised, with comments still open:\n")[1], listed)

        for comment in await self.comments():
            await self.store.resolve_comment(USER, comment.id)
        await self.review(answer())
        self.assertNotIn("Already raised", self.prompts[2])

    async def test_two_statements_in_one_section_become_one_comment_there_with_a_fix(self):
        await self.write(self.intro.id, body("Smoke reached New Jersey on June 7. Smoke first arrived on July 17."))
        done = await self.review(answer(conflict(
            quote="on June 7", other_section="intro", other_quote="on July 17", fix="other_section",
            reason="The section gives two arrival dates.",
        )))
        [comment] = await self.comments()
        self.assertEqual((comment.section_id, comment.quote), (self.intro.id, "on July 17"))
        self.assertEqual(comment.body, (
            'This section says "on July 17", but it also says "on June 7". The section gives two arrival dates. '
            'Make "on July 17" agree with the rest of the section.'
        ))
        [raised] = done.conflicts
        self.assertEqual(
            (raised.section_id, raised.quote, raised.other_section_id, raised.other_quote),
            (self.intro.id, "on July 17", self.intro.id, "on June 7"),
        )
        self.assertEqual(len(self.rewrites.started), 1)

    async def test_the_review_says_why_disagreements_it_was_given_were_left_out(self):
        await self.review(answer(conflict(fix="unsure")))
        done = await self.review(answer(
            conflict(fix="unsure"), conflict(quote="on June 8"), conflict(section="methods"),
        ))
        self.assertEqual((done.status, done.conflicts), ("done", ()))
        self.assertEqual(done.reason, (
            "2 disagreements were left out because the reviewer's quotes could not be matched to the text. "
            "1 disagreement was already raised by an earlier review."
        ))

    async def test_a_review_given_more_than_five_says_the_rest_wait(self):
        quotes = ["Smoke", "reached", "New Jersey", "June 7", "on June 7", "Smoke reached", "Jersey on"]
        done = await self.review(answer(*(conflict(quote=q) for q in quotes)))
        self.assertEqual(
            done.reason, "2 disagreements were left for the next review, which raises at most 5 at a time.",
        )

    async def test_a_pair_raised_before_and_quoted_differently_is_not_raised_again(self):
        await self.review(answer(conflict(fix="unsure")))
        done = await self.review(answer(conflict(quote="Jersey on June 7", other_quote="June 6", fix="unsure")))
        self.assertEqual((done.status, done.conflicts), ("done", ()))
        self.assertEqual(done.reason, "1 disagreement was already raised by an earlier review.")
        self.assertEqual(len(await self.comments()), 2)

    async def test_a_pair_the_reviewer_does_not_call_a_conflict_raises_nothing(self):
        done = await self.review(answer(conflict(same_subject=False), conflict(certain=False)))
        self.assertEqual((done.status, done.conflicts, done.reason, await self.comments()), ("done", (), None, []))
        entries = await self.chat.stores.traces.entries(USER, done.run_id)
        self.assertEqual([c["outcome"] for c in entries[0].result["answer"]], ["not_a_conflict", "not_a_conflict"])

    async def test_bad_conflicts_are_dropped(self):
        done = await self.review(answer(
            conflict(section="methods"), conflict(other_section="intro", other_quote="June 7"),
            conflict(quote="on June 8"), conflict(quote="June 7. Smoke"),
        ))
        self.assertEqual((done.status, done.conflicts, await self.comments()), ("done", (), []))

    async def test_at_most_five_are_kept_and_a_sections_fixes_share_one_comment(self):
        quotes = ["Smoke", "reached", "New Jersey", "June 7", "on June 7", "Smoke reached", "Jersey on"]
        done = await self.review(answer(*(conflict(quote=q) for q in quotes)))
        [comment] = await self.comments()
        self.assertIsNone(comment.quote)
        self.assertTrue(comment.body.startswith(
            "Statements in this section disagree with others. Make them agree:\n- This section says \"Smoke\""
        ))
        self.assertEqual(comment.body.count("\n- "), 5)
        [rewrite] = await self.store.rewrites(USER, self.document.id)
        self.assertEqual([c.quote for c in done.conflicts], quotes[:5])
        self.assertEqual({(c.comment_id, c.rewrite_id) for c in done.conflicts}, {(comment.id, rewrite.id)})

    def test_a_shared_comment_keeps_every_conflict_however_long_their_quotes_and_reasons(self):
        found = [
            Found(
                section="intro", quote=f"{i} " + "q" * 400, block=0, other_section="results", other_quote="o" * 400,
                other_block=0, reason=f"Reason {i} " + "r" * 490, fix="section", fingerprint=str(i),
            )
            for i in range(5)
        ]
        text = consistency_review.comment_body(found, "intro", {"intro": "Introduction", "results": "Results"}, None)
        self.assertLessEqual(len(text), MAX_COMMENT_CHARS)
        self.assertTrue(text.startswith("Statements in this section disagree with others. Make them agree:\n"))
        self.assertEqual(text.count("\n- "), 5)
        for i in range(5):
            self.assertIn(f'This section says "{i} q', text)

    async def test_a_reason_the_store_cannot_hold_is_cleaned(self):
        done = await self.review(answer(conflict(reason="Different\x00 dates.")))
        self.assertEqual(done.status, "done")
        self.assertEqual(done.conflicts[0].reason, "Different dates.")

    async def test_the_run_is_saved_on_the_review_before_it_is_opened(self):
        traces = self.chat.stores.traces
        original = traces.start_run
        saved_first: list[bool] = []

        async def start_run(run: Run) -> None:
            [job] = await self.store.reviews(USER, self.document.id)
            saved_first.append(job.run_id == run.id)
            await original(run)

        with mock.patch.object(traces, "start_run", start_run):
            await self.review(answer())
        self.assertEqual(saved_first, [True])

    async def test_comments_are_grouped_per_section_in_the_reviewers_order(self):
        done = await self.review(answer(
            conflict(quote="Smoke"), conflict(quote="reached", fix="unsure"), conflict(quote="New Jersey"),
            conflict(quote="June 7", other_quote="Smoke reached", fix="other_section"),
        ))
        grouped, intro_unsure, results_unsure, results_fix = await self.comments()
        self.assertEqual((grouped.section_id, grouped.quote), (self.intro.id, None))
        self.assertEqual((intro_unsure.section_id, intro_unsure.quote), (self.intro.id, "reached"))
        self.assertEqual((results_unsure.section_id, results_unsure.quote), (self.results.id, "on June 6"))
        self.assertEqual((results_fix.section_id, results_fix.quote), (self.results.id, "Smoke reached"))
        self.assertEqual([c[2] for c in self.rewrites.started], [grouped.id, results_fix.id])
        self.assertEqual(
            [(c.section_id, c.quote, c.comment_id) for c in done.conflicts],
            [(self.intro.id, "Smoke", grouped.id), (self.intro.id, "reached", intro_unsure.id),
             (self.results.id, "on June 6", results_unsure.id), (self.intro.id, "New Jersey", grouped.id),
             (self.results.id, "Smoke reached", results_fix.id)],
        )

    async def test_conflicts_on_a_section_that_changed_during_the_review_are_left_out(self):
        real = consistency_review.find_conflicts

        async def changing(env: Any, title: str, sections: Any, **kwargs: Any) -> Any:
            found = await real(env, title, sections, **kwargs)
            await self.write(self.results.id, body("Smoke reached New Jersey on June 6, said again."))
            return found

        methods = await self.service.add_section(USER, self.document.id, key="methods", title="Methods")
        await self.write(methods.id, body("We used AirNow on June 6."))
        with mock.patch.object(consistency_review, "find_conflicts", changing):
            done = await self.review(answer(
                conflict(), conflict(other_section="methods", other_quote="on June 6"),
                conflict(quote="Smoke reached", other_section="results", other_quote="New Jersey"),
            ))
        self.assertEqual(done.reason, "2 disagreements were left out because a section changed during the review; review again to check.")
        [raised] = done.conflicts
        self.assertEqual(raised.other_section_id, methods.id)
        self.assertEqual(done.versions[self.results.id], 1)
        self.assertEqual(
            consistency_review.MOVED.format(count=1, s=" was"),
            "1 disagreement was left out because a section changed during the review; review again to check.",
        )

    async def test_a_document_with_nothing_written_is_not_reviewed(self):
        document = await self.service.create_document(USER, "Short")
        await self.service.add_section(USER, document.id, key="only", title="Only")
        job = await self.jobs.start(USER, document.id)
        done = await self.settled(job.id)
        self.assertEqual((done.status, done.reason, done.run_id), ("done", consistency_review.TOO_FEW, None))
        self.assertEqual(self.prompts, [])

    async def test_one_written_section_is_reviewed_for_statements_that_disagree_within_it(self):
        document = await self.service.create_document(USER, "Short")
        only = await self.service.add_section(USER, document.id, key="only", title="Only")
        await self.write(only.id, body("Smoke arrived on June 7. It was July 17 when smoke arrived."))
        self.answers.append(answer(conflict(section="only", quote="June 7", other_section="only", other_quote="July 17")))
        job = await self.jobs.start(USER, document.id)
        done = await self.settled(job.id)
        self.assertEqual(done.status, "done")
        [comment] = await self.store.comments(USER, document.id)
        self.assertEqual(comment.section_id, only.id)

    # Failures and stops

    async def test_a_document_no_chat_holds_fails_the_review_at_once(self):
        await self.chat.stores.traces.delete_conversation(USER, CONVERSATION)
        job = await self.jobs.start(USER, self.document.id)
        self.assertEqual((job.status, job.reason), ("failed", consistency_review.NO_CONVERSATION))
        self.assertEqual(self.prompts, [])

    async def test_a_reviewer_that_does_not_answer_fails_the_review_and_its_run(self):
        self.answers.extend([RuntimeError("provider down")] * 6)
        job = await self.jobs.start(USER, self.document.id)
        done = await self.settled(job.id)
        self.assertEqual((done.status, done.reason), ("failed", consistency_review.REVIEWER_FAILED))
        run = await self.chat.stores.traces.get_run(USER, done.run_id)
        self.assertEqual(run.status, "failed")
        self.assertEqual(await self.comments(), [])

    async def gated_reviewer(self) -> asyncio.Event:
        gate, reached = asyncio.Event(), asyncio.Event()
        real = consistency_review.find_conflicts

        async def waiting(*args: Any, **kwargs: Any) -> Any:
            reached.set()
            await gate.wait()
            return await real(*args, **kwargs)

        self.enterContext(mock.patch.object(consistency_review, "find_conflicts", waiting))
        self.reached = reached
        return gate

    async def test_one_review_at_a_time_and_cancel_stops_it_during_the_reviewer_call(self):
        await self.gated_reviewer()
        job = await self.jobs.start(USER, self.document.id)
        await asyncio.wait_for(self.reached.wait(), 5)
        with self.assertRaises(ReviewBusy):
            await self.jobs.start(USER, self.document.id)
        cancelled = await self.jobs.cancel(USER, self.document.id, job.id)
        self.assertEqual(cancelled.status, "cancelled")
        await asyncio.sleep(0.05)
        stopped = await self.store.get_review(USER, job.id)
        self.assertEqual(stopped.status, "cancelled")
        self.assertEqual((await self.chat.stores.traces.get_run(USER, stopped.run_id)).status, "cancelled")
        with self.assertRaises(ReviewRefusedNow) as caught:
            await self.jobs.cancel(USER, self.document.id, job.id)
        self.assertEqual(caught.exception.reason, consistency_review.ENDED)
        self.assertEqual(await self.comments(), [])

    async def test_comments_left_before_a_cancel_stay_and_are_kept_on_the_review(self):
        self.rewrites.gate = asyncio.Event()
        self.answers.append(answer(conflict(), conflict(quote="Smoke", other_quote="Smoke", fix="unsure")))
        job = await self.jobs.start(USER, self.document.id)
        await asyncio.wait_for(self.rewrites.reached.wait(), 5)
        await self.jobs.cancel(USER, self.document.id, job.id)
        await asyncio.sleep(0.05)
        stopped = await self.store.get_review(USER, job.id)
        [comment] = await self.comments()
        self.assertEqual(stopped.status, "cancelled")
        self.assertEqual([(c.comment_id, c.rewrite_id) for c in stopped.conflicts], [(comment.id, None)])
        self.assertEqual(self.rewrites.started, [])

    async def test_a_review_whose_process_went_quiet_is_failed_when_listed(self):
        job = await self.store.start_review(USER, self.document.id)
        self.assertEqual([r.status for r in await self.jobs.reviews(USER, self.document.id)], ["reviewing"])
        later = datetime.datetime.now(datetime.UTC) + consistency_review.STALE_AFTER + datetime.timedelta(seconds=1)
        with mock.patch.object(consistency_review, "_utcnow", return_value=later):
            [listed] = await self.jobs.reviews(USER, self.document.id)
        self.assertEqual((listed.id, listed.status, listed.reason), (job.id, "failed", consistency_review.GONE))

    async def test_a_stale_review_does_not_block_a_new_one(self):
        await self.store.start_review(USER, self.document.id)
        later = datetime.datetime.now(datetime.UTC) + consistency_review.STALE_AFTER + datetime.timedelta(seconds=1)
        with mock.patch.object(consistency_review, "_utcnow", return_value=later):
            job = await self.jobs.start(USER, self.document.id)
        self.assertEqual((await self.settled(job.id)).status, "done")

    async def test_another_users_document_or_review_is_gone(self):
        done = await self.review(answer())
        with self.assertRaises(ReviewGone):
            await self.jobs.start("user-b", self.document.id)
        with self.assertRaises(ReviewGone):
            await self.jobs.cancel("user-b", self.document.id, done.id)
        with self.assertRaises(ReviewGone):
            await self.jobs.cancel(USER, "doc_" + "0" * 32, done.id)
        with self.assertRaises(ReviewGone):
            await self.jobs.reviews("user-b", self.document.id)

    async def test_a_host_without_documents_is_unavailable(self):
        self.chat.document_store = None
        with self.assertRaises(consistency_review.ReviewUnavailable):
            await self.jobs.start(USER, self.document.id)

    async def test_a_shutdown_leaves_a_review_under_way_failed(self):
        await self.gated_reviewer()
        job = await self.jobs.start(USER, self.document.id)
        await asyncio.wait_for(self.reached.wait(), 5)
        await self.jobs.close()
        stopped = await self.store.get_review(USER, job.id)
        self.assertEqual((stopped.status, stopped.reason), ("failed", consistency_review.GONE))


class JobsForTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_set_of_reviews_per_chat_closed_with_it(self):
        with tempfile.TemporaryDirectory() as root:
            chat = make_chat(PlaybackSupervisor(), root)
            jobs = consistency_review.jobs_for(chat)
            self.assertIs(consistency_review.jobs_for(chat), jobs)
            await consistency_review.close_jobs(chat)
            self.assertIsNot(consistency_review.jobs_for(chat), jobs)
            await consistency_review.close_jobs(chat)
            await consistency_review.close_jobs(None)


if __name__ == "__main__":
    unittest.main()
