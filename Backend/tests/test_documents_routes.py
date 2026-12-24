"""The document routes: the user's list, the view, its figures and the Word download, scoped to the caller."""
import dataclasses
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

from docx import Document as open_docx

TESTS_DIR = os.path.dirname(__file__)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import auth_helpers  # noqa: E402 -- needs the TESTS_DIR insert above
from harness_chat_helpers import PlaybackSupervisor, make_chat  # noqa: E402
from tests.test_documents_checks import FakeReader, para, text  # noqa: E402
from tta_backend.documents.nodes import FigureAttrs, FigureRef, SectionBody  # noqa: E402
from tta_backend.documents.service import DocumentService  # noqa: E402
from tta_backend.documents.store import InMemoryDocumentStore  # noqa: E402
from tta_backend.documents.model import CHANGE_SECTION_BUSY, ReviewBusy, RewriteBusy  # noqa: E402
from tta_backend.documents.view import review_view, rewrite_view  # noqa: E402
from tta_backend.harness.supervisor.supervisor import AppAnswer  # noqa: E402
from tta_backend.services import consistency_review, section_rewrite  # noqa: E402

DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class DocumentRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import httpx

        import tta_backend.api as api

        self.httpx, self.api = httpx, api
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = InMemoryDocumentStore()
        self.service = DocumentService(self.store, FakeReader())
        api.app.state.agent = make_chat(PlaybackSupervisor(), tmp.name, documents=(self.service, self.store))
        self.addCleanup(setattr, api.app.state, "agent", None)
        self.enterContext(auth_helpers.patch_verifier())
        self.mine = {"Authorization": f"Bearer {auth_helpers.make_token('user-a', email='a@example.com')}"}
        self.theirs = {"Authorization": f"Bearer {auth_helpers.make_token('user-b', email='b@example.com')}"}

    async def written(self, user: str, title: str, body: str = "Ozone stayed in the good range."):
        document = await self.service.create_document(user, title)
        section = await self.service.add_section(user, document.id, key="s1", title="Overview")
        proposal = await self.service.propose(
            user, section.id, SectionBody(content=(para(text(body)),)), base_version=0, author_kind="user",
        )
        assert proposal.accepted, proposal.failures
        return document

    async def get(self, path: str, headers: dict[str, str] | None = None):
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get(path, headers=headers)

    async def test_the_list_holds_only_the_callers_documents_newest_first(self):
        older = await self.written("user-a", "Older report")
        newer = await self.written("user-a", "Newer report")
        await self.written("user-b", "Not yours")
        response = await self.get("/documents", self.mine)
        self.assertEqual(response.status_code, 200)
        listed = response.json()
        self.assertEqual([d["id"] for d in listed], [newer.id, older.id])
        self.assertEqual(set(listed[0]), {"id", "title", "created_at", "updated_at"})
        self.assertEqual(listed[0]["title"], "Newer report")
        self.assertEqual((await self.get("/documents", self.theirs)).json()[0]["title"], "Not yours")

    async def test_the_list_of_a_user_with_no_documents_is_empty(self):
        response = await self.get("/documents", self.mine)
        self.assertEqual((response.status_code, response.json()), (200, []))

    async def test_the_download_is_the_word_file_with_a_safe_name(self):
        document = await self.written("user-a", "Ozone: June 1/2, 2024")
        response = await self.get(f"/documents/{document.id}/docx", self.mine)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], DOCX)
        self.assertEqual(
            response.headers["content-disposition"], 'attachment; filename="ozone-june-1-2-2024.docx"',
        )
        words = [p.text for p in open_docx(io.BytesIO(response.content)).paragraphs]
        self.assertIn("Ozone: June 1/2, 2024", words)
        self.assertIn("Ozone stayed in the good range.", words)

    async def test_the_pdf_is_made_from_the_word_file(self):
        document = await self.written("user-a", "Ozone: June 1/2, 2024")
        with mock.patch.object(self.api, "pdf_file", mock.AsyncMock(return_value=b"%PDF")) as made:
            response = await self.get(f"/documents/{document.id}/pdf", self.mine)
            other = await self.get(f"/documents/{document.id}/pdf", self.theirs)
        self.assertEqual((response.status_code, response.content), (200, b"%PDF"))
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertEqual(
            response.headers["content-disposition"], 'attachment; filename="ozone-june-1-2-2024.pdf"',
        )
        self.assertEqual(other.status_code, 404)
        [call] = made.await_args_list
        words = [p.text for p in open_docx(io.BytesIO(call.args[0])).paragraphs]
        self.assertIn("Ozone stayed in the good range.", words)

    async def test_a_pdf_that_cannot_be_made_is_a_503(self):
        document = await self.written("user-a", "Ozone report")
        with mock.patch.object(self.api, "pdf_file", mock.AsyncMock(side_effect=self.api.LayoutFailed)):
            response = await self.get(f"/documents/{document.id}/pdf", self.mine)
        self.assertEqual(response.status_code, 503)
        self.assertIn("download the Word file", response.json()["detail"])

    async def test_another_users_and_a_missing_document_are_alike_404(self):
        document = await self.written("user-a", "Mine")
        other = await self.get(f"/documents/{document.id}/docx", self.theirs)
        missing = await self.get("/documents/doc_" + "0" * 32 + "/docx", self.theirs)
        malformed = await self.get("/documents/not-an-id/docx", self.mine)
        for response in (other, missing, malformed):
            self.assertEqual(response.status_code, 404)
        self.assertEqual(other.json(), missing.json())

    async def test_the_view_shows_the_callers_document_and_hides_anothers(self):
        document = await self.written("user-a", "Ozone report")
        response = await self.get(f"/documents/{document.id}/view", self.mine)
        self.assertEqual(response.status_code, 200)
        shown = response.json()
        self.assertEqual((shown["id"], shown["title"]), (document.id, "Ozone report"))
        [overview] = shown["sections"]
        self.assertEqual((overview["number"], overview["title"], overview["written"]), (1, "Overview", True))
        self.assertEqual(overview["blocks"][0]["content"][0]["text"], "Ozone stayed in the good range.")
        other = await self.get(f"/documents/{document.id}/view", self.theirs)
        malformed = await self.get("/documents/not-an-id/view", self.mine)
        self.assertEqual((other.status_code, malformed.status_code), (404, 404))

    async def test_the_methods_are_the_callers_documents_and_hide_anothers(self):
        document = await self.written("user-a", "Ozone report")
        response = await self.get(f"/documents/{document.id}/methods", self.mine)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {"references", "methods"})
        other = await self.get(f"/documents/{document.id}/methods", self.theirs)
        malformed = await self.get("/documents/not-an-id/methods", self.mine)
        self.assertEqual((other.status_code, malformed.status_code), (404, 404))

    async def test_the_contents_are_the_callers_documents_and_hide_anothers(self):
        document = await self.written("user-a", "Ozone report")
        response = await self.get(f"/documents/{document.id}/contents", self.mine)
        self.assertEqual(response.status_code, 200)
        self.assertEqual([e["text"] for e in response.json()["contents"]], ["1 Overview"])
        other = await self.get(f"/documents/{document.id}/contents", self.theirs)
        self.assertEqual(other.status_code, 404)

    async def test_a_figure_that_is_not_there_is_404(self):
        document = await self.written("user-a", "Mine")
        [section] = await self.store.sections("user-a", document.id)
        for path in (
            f"/documents/{document.id}/sections/{section.id}/figures/0",
            f"/documents/{document.id}/sections/not-a-section/figures/0",
            f"/documents/{document.id}/sections/{section.id}/figures/-1",
        ):
            response = await self.get(path, self.mine)
            self.assertEqual(response.status_code, 404, path)
        stale = await self.get(f"/documents/{document.id}/sections/{section.id}/figures/0?version=7", self.mine)
        self.assertEqual(stale.status_code, 409)
        self.assertIn("refresh", stale.json()["detail"])
        theirs = await self.get(f"/documents/{document.id}/sections/{section.id}/figures/0", self.theirs)
        self.assertEqual(theirs.json(), {"detail": "Document not found"})

    async def post(self, path: str, headers: dict[str, str] | None = None, json_body: dict | None = None):
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(path, headers=headers, json=json_body)

    async def section_of(self, document) -> str:
        [section] = await self.store.sections("user-a", document.id)
        return section.id

    async def suggested(self, document, body: str = "A better overview.", **kwargs):
        section_id = await self.section_of(document)
        current = await self.store.get_section("user-a", section_id)
        return await self.store.add_revision(
            "user-a", section_id, body=SectionBody(content=(para(text(body)),)), base_version=current.version,
            author_kind="writer", suggest=True, **kwargs,
        )

    async def test_a_comment_is_stored_and_shown_on_its_section(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        made = await self.post(
            f"/documents/{document.id}/sections/{section_id}/comments", self.mine,
            {"body": "Too thin.", "quote": "good range", "category": "missing-evidence"},
        )
        self.assertEqual(made.status_code, 201)
        self.assertEqual(made.json()["status"], "open")
        [overview] = (await self.get(f"/documents/{document.id}/view", self.mine)).json()["sections"]
        [comment] = overview["comments"]
        self.assertEqual(
            (comment["id"], comment["body"], comment["quote"], comment["category"]),
            (made.json()["id"], "Too thin.", "good range", "missing-evidence"),
        )
        self.assertEqual(overview["suggestions"], [])

    async def test_a_comment_that_does_not_fit_is_422(self):
        document = await self.written("user-a", "Mine")
        path = f"/documents/{document.id}/sections/{await self.section_of(document)}/comments"
        for body in ({"body": ""}, {"body": "   "}, {"body": "ok", "category": "rude"}, {"body": "x" * 2001}):
            with self.subTest(body=body):
                self.assertEqual((await self.post(path, self.mine, body)).status_code, 422)

    async def test_comments_only_go_on_the_callers_section_in_that_document(self):
        mine = await self.written("user-a", "Mine")
        other = await self.written("user-a", "Other")
        section_id = await self.section_of(mine)
        for path, headers in (
            (f"/documents/{mine.id}/sections/{section_id}/comments", self.theirs),
            (f"/documents/{other.id}/sections/{section_id}/comments", self.mine),
            (f"/documents/{mine.id}/sections/not-a-section/comments", self.mine),
        ):
            with self.subTest(path=path):
                self.assertEqual((await self.post(path, headers, {"body": "hi"})).status_code, 404)

    async def test_a_comment_is_resolved_by_its_owner_only(self):
        document = await self.written("user-a", "Mine")
        comment = await self.service.add_comment("user-a", await self.section_of(document), body="fix")
        theirs = await self.post(f"/documents/{document.id}/comments/{comment.id}/resolve", self.theirs)
        self.assertEqual(theirs.status_code, 404)
        mine = await self.post(f"/documents/{document.id}/comments/{comment.id}/resolve", self.mine)
        self.assertEqual((mine.status_code, mine.json()["status"]), (200, "resolved"))

    async def test_a_suggestion_is_shown_then_accepted_into_the_section(self):
        document = await self.written("user-a", "Mine")
        comment = await self.service.add_comment("user-a", await self.section_of(document), body="fix")
        suggestion = await self.suggested(document, comment_id=comment.id)
        [overview] = (await self.get(f"/documents/{document.id}/view", self.mine)).json()["sections"]
        [shown] = overview["suggestions"]
        self.assertEqual((shown["id"], shown["stale"], shown["comment_id"]), (suggestion.id, False, comment.id))
        self.assertEqual(shown["blocks"][0]["content"][0]["text"], "A better overview.")

        accepted = await self.post(f"/documents/{document.id}/suggestions/{suggestion.id}/accept", self.mine)
        self.assertEqual(accepted.json(), {"id": suggestion.id, "state": "committed", "version": 2})
        [overview] = (await self.get(f"/documents/{document.id}/view", self.mine)).json()["sections"]
        self.assertEqual(overview["blocks"][0]["content"][0]["text"], "A better overview.")
        self.assertEqual(overview["suggestions"], [])
        self.assertEqual(overview["comments"][0]["status"], "resolved")
        again = await self.post(f"/documents/{document.id}/suggestions/{suggestion.id}/accept", self.mine)
        self.assertEqual(again.status_code, 404)

    async def test_a_stale_suggestion_cannot_be_accepted_but_can_be_rejected(self):
        document = await self.written("user-a", "Mine")
        first = await self.suggested(document, "First.")
        second = await self.suggested(document, "Second.")
        await self.post(f"/documents/{document.id}/suggestions/{first.id}/accept", self.mine)
        stale = await self.post(f"/documents/{document.id}/suggestions/{second.id}/accept", self.mine)
        self.assertEqual(stale.status_code, 409)
        self.assertIn("reject it", stale.json()["detail"])
        rejected = await self.post(f"/documents/{document.id}/suggestions/{second.id}/reject", self.mine)
        self.assertEqual(rejected.json(), {"id": second.id, "state": "rejected"})

    async def test_another_users_suggestion_is_404(self):
        document = await self.written("user-a", "Mine")
        suggestion = await self.suggested(document)
        for act in ("accept", "reject"):
            response = await self.post(f"/documents/{document.id}/suggestions/{suggestion.id}/{act}", self.theirs)
            self.assertEqual(response.status_code, 404)
        figure = await self.get(
            f"/documents/{document.id}/sections/{suggestion.section_id}/figures/0?suggestion={'rev_' + '0' * 32}",
            self.mine,
        )
        self.assertEqual(figure.status_code, 404)
        self.assertEqual((await self.store.get_revision("user-a", suggestion.id)).state, "suggested")

    async def test_a_rewrite_starts_in_the_background_and_the_view_shows_it(self):
        document = await self.written("user-a", "Mine")
        comment = await self.service.add_comment("user-a", await self.section_of(document), body="fix")
        job = await self.store.start_rewrite("user-a", comment.id)
        jobs = mock.Mock(start=mock.AsyncMock(return_value=job))
        with mock.patch.object(section_rewrite, "jobs_for", return_value=jobs):
            response = await self.post(f"/documents/{document.id}/comments/{comment.id}/rewrite", self.mine)
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json(), rewrite_view(job))
        self.assertEqual(jobs.start.await_args.args, ("user-a", document.id, comment.id))
        [section] = (await self.get(f"/documents/{document.id}/view", self.mine)).json()["sections"]
        self.assertEqual(section["rewrite"], {**rewrite_view(job), "active": True})
        self.assertEqual(section["rewrite"]["status"], "fetching")

    async def test_a_rewrite_that_is_not_taken_says_why(self):
        document = await self.written("user-a", "Mine")
        comment = await self.service.add_comment("user-a", await self.section_of(document), body="fix")
        path = f"/documents/{document.id}/comments/{comment.id}/rewrite"
        for raised, expected in (
            (section_rewrite.RewriteRefusedNow(section_rewrite.RESOLVED), (409, section_rewrite.RESOLVED)),
            (RewriteBusy(comment.section_id), (409, self.api.REWRITE_BUSY)),
            (section_rewrite.CommentGone(), (404, "Not found")),
            (section_rewrite.RewriteUnavailable(), (503, "Documents are not available")),
        ):
            jobs = mock.Mock(start=mock.AsyncMock(side_effect=raised))
            with self.subTest(raised=raised), mock.patch.object(section_rewrite, "jobs_for", return_value=jobs):
                response = await self.post(path, self.mine)
                self.assertEqual((response.status_code, response.json()["detail"]), expected)
        for bad in (f"/documents/{document.id}/comments/not-a-comment/rewrite", f"/documents/nope/comments/{comment.id}/rewrite"):
            self.assertEqual((await self.post(bad, self.mine)).status_code, 404)

    async def test_an_answer_and_a_cancel_reach_the_rewrite(self):
        document = await self.written("user-a", "Mine")
        comment = await self.service.add_comment("user-a", await self.section_of(document), body="fix")
        job = await self.store.start_rewrite("user-a", comment.id)
        jobs = mock.Mock(answer=mock.AsyncMock(return_value=job), cancel=mock.AsyncMock(return_value=job))
        with mock.patch.object(section_rewrite, "jobs_for", return_value=jobs):
            answered = await self.post(
                f"/documents/{document.id}/rewrites/{job.id}/answer", self.mine,
                json_body={"run_id": "run_1", "step": "pick", "value": ["All"]},
            )
            cancelled = await self.post(f"/documents/{document.id}/rewrites/{job.id}/cancel", self.mine)
            bad = await self.post(f"/documents/{document.id}/rewrites/rwr_nope/cancel", self.mine)
        self.assertEqual((answered.status_code, cancelled.status_code, bad.status_code), (202, 200, 404))
        self.assertEqual(
            jobs.answer.await_args.args,
            ("user-a", document.id, job.id, AppAnswer(run_id="run_1", step="pick", value=["All"])),
        )
        self.assertEqual(jobs.cancel.await_args.args, ("user-a", document.id, job.id))

    async def test_a_review_starts_in_the_background_and_the_view_shows_the_latest(self):
        document = await self.written("user-a", "Mine")
        view = (await self.get(f"/documents/{document.id}/view", self.mine)).json()
        self.assertIsNone(view["review"])
        job = await self.store.start_review("user-a", document.id)
        jobs = mock.Mock(start=mock.AsyncMock(return_value=job))
        with mock.patch.object(consistency_review, "jobs_for", return_value=jobs):
            response = await self.post(f"/documents/{document.id}/review", self.mine)
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json(), review_view(job))
        self.assertEqual(jobs.start.await_args.args, ("user-a", document.id))
        shown = (await self.get(f"/documents/{document.id}/view", self.mine)).json()["review"]
        self.assertEqual((shown["id"], shown["status"], shown["active"], shown["conflicts"]), (job.id, "reviewing", True, []))
        self.assertEqual(set(shown), {"id", "status", "active", "reason", "started_at", "updated_at", "conflicts"})

    async def test_a_review_that_is_not_taken_says_why(self):
        document = await self.written("user-a", "Mine")
        path = f"/documents/{document.id}/review"
        for raised, expected in (
            (ReviewBusy(document.id), (409, self.api.REVIEW_BUSY)),
            (consistency_review.ReviewGone(), (404, "Not found")),
            (consistency_review.ReviewUnavailable(), (503, "Documents are not available")),
        ):
            jobs = mock.Mock(start=mock.AsyncMock(side_effect=raised))
            with self.subTest(raised=raised), mock.patch.object(consistency_review, "jobs_for", return_value=jobs):
                response = await self.post(path, self.mine)
                self.assertEqual((response.status_code, response.json()["detail"]), expected)
        self.assertEqual((await self.post("/documents/nope/review", self.mine)).status_code, 404)

    async def test_a_cancel_reaches_the_review_and_an_ended_one_is_refused(self):
        document = await self.written("user-a", "Mine")
        job = await self.store.start_review("user-a", document.id)
        jobs = mock.Mock(cancel=mock.AsyncMock(return_value=job))
        with mock.patch.object(consistency_review, "jobs_for", return_value=jobs):
            cancelled = await self.post(f"/documents/{document.id}/reviews/{job.id}/cancel", self.mine)
            bad = await self.post(f"/documents/{document.id}/reviews/rvw_nope/cancel", self.mine)
        self.assertEqual((cancelled.status_code, bad.status_code), (200, 404))
        self.assertEqual(cancelled.json(), review_view(job))
        self.assertEqual(jobs.cancel.await_args.args, ("user-a", document.id, job.id))
        ended = mock.Mock(cancel=mock.AsyncMock(side_effect=consistency_review.ReviewRefusedNow(consistency_review.ENDED)))
        with mock.patch.object(consistency_review, "jobs_for", return_value=ended):
            response = await self.post(f"/documents/{document.id}/reviews/{job.id}/cancel", self.mine)
        self.assertEqual((response.status_code, response.json()["detail"]), (409, consistency_review.ENDED))

    async def test_another_users_review_is_not_found(self):
        document = await self.written("user-a", "Mine")
        job = await self.store.start_review("user-a", document.id)
        start = await self.post(f"/documents/{document.id}/review", self.theirs)
        cancel = await self.post(f"/documents/{document.id}/reviews/{job.id}/cancel", self.theirs)
        self.assertEqual((start.status_code, cancel.status_code), (404, 404))
        self.assertEqual((await self.store.get_review("user-a", job.id)).status, "reviewing")

    async def put(self, path: str, headers: dict[str, str] | None = None, json_body: dict | None = None):
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.put(path, headers=headers, json=json_body)

    def edited(self, value: str) -> dict:
        return SectionBody(content=(para(text(value)),)).to_json()

    async def test_the_editor_gets_the_sections_stored_text_and_version(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        response = await self.get(f"/documents/{document.id}/sections/{section_id}/edit", self.mine)
        self.assertEqual(response.status_code, 200)
        shown = response.json()
        self.assertEqual((shown["section_id"], shown["title"], shown["version"]), (section_id, "Overview", 1))
        self.assertEqual(shown["body"]["content"][0]["content"][0]["text"], "Ozone stayed in the good range.")
        self.assertEqual((shown["findings"], shown["sections"], shown["blocks"]), ([], {}, [None]))
        theirs = await self.get(f"/documents/{document.id}/sections/{section_id}/edit", self.theirs)
        self.assertEqual(theirs.status_code, 404)

    async def test_an_edit_is_saved_straight_into_the_section(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        path = f"/documents/{document.id}/sections/{section_id}/body"
        saved = await self.put(path, self.mine, {"base_version": 1, "body": self.edited("Staff counted 12 monitors.")})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual((saved.json()["version"], saved.json()["flagged"]), (2, 1))
        [overview] = (await self.get(f"/documents/{document.id}/view", self.mine)).json()["sections"]
        self.assertEqual([n["unverified"] for n in overview["blocks"][0]["content"]], [False, True, False])
        self.assertEqual(overview["suggestions"], [])

    async def test_an_edit_from_an_older_version_is_409_and_saves_nothing(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        path = f"/documents/{document.id}/sections/{section_id}/body"
        stale = await self.put(path, self.mine, {"base_version": 0, "body": self.edited("Late.")})
        self.assertEqual(stale.status_code, 409)
        self.assertIn("changed while you were editing", stale.json()["detail"])
        self.assertEqual((await self.store.get_section("user-a", section_id)).version, 1)

    async def test_an_edit_that_is_not_a_body_or_fails_the_checks_is_422(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        path = f"/documents/{document.id}/sections/{section_id}/body"
        shapeless = await self.put(path, self.mine, {"base_version": 1, "body": {"type": "doc", "content": [{"type": "blockquote"}]}})
        self.assertEqual(shapeless.status_code, 422)
        empty = await self.put(path, self.mine, {"base_version": 1, "body": {"type": "doc", "content": []}})
        self.assertEqual(empty.status_code, 422)
        self.assertIn("The section body is empty.", empty.json()["detail"])
        self.assertEqual((await self.store.get_section("user-a", section_id)).version, 1)

    async def test_another_users_section_cannot_be_edited(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        response = await self.put(
            f"/documents/{document.id}/sections/{section_id}/body", self.theirs, {"base_version": 1, "body": self.edited("Mine now.")},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual((await self.store.get_section("user-a", section_id)).version, 1)

    async def test_every_route_needs_a_signed_in_user(self):
        document = await self.written("user-a", "Mine")
        [section] = await self.store.sections("user-a", document.id)
        for path in (
            "/documents", f"/documents/{document.id}/docx", f"/documents/{document.id}/pdf", f"/documents/{document.id}/view",
            f"/documents/{document.id}/sections/{section.id}/figures/0",
            f"/documents/{document.id}/sections/{section.id}/edit",
        ):
            self.assertEqual((await self.get(path)).status_code, 401)
        edit = await self.put(f"/documents/{document.id}/sections/{section.id}/body", json_body={"base_version": 1, "body": {}})
        self.assertEqual(edit.status_code, 401)
        for path in (
            f"/documents/{document.id}/sections/{section.id}/comments",
            f"/documents/{document.id}/comments/{'cmt_' + '0' * 32}/resolve",
            f"/documents/{document.id}/comments/{'cmt_' + '0' * 32}/rewrite",
            f"/documents/{document.id}/rewrites/{'rwr_' + '0' * 32}/answer",
            f"/documents/{document.id}/rewrites/{'rwr_' + '0' * 32}/cancel",
            f"/documents/{document.id}/review",
            f"/documents/{document.id}/reviews/{'rvw_' + '0' * 32}/cancel",
            f"/documents/{document.id}/suggestions/{'rev_' + '0' * 32}/accept",
            f"/documents/{document.id}/suggestions/{'rev_' + '0' * 32}/reject",
            f"/documents/{document.id}/changes/{'chg_' + '0' * 32}/accept",
            f"/documents/{document.id}/changes/{'chg_' + '0' * 32}/reject",
        ):
            self.assertEqual((await self.post(path, json_body={"body": "hi"})).status_code, 401, path)

    async def proposed_section(self, document, body: str = "Smoke drifted north."):
        """A hidden section after the document's first, written, with its add pending. Its figure's chart is not
        stored, so the figure shows that problem."""
        charts = self.api.app.state.agent.chart_service
        self.enterContext(mock.patch.object(charts, "get_owned_charts", mock.AsyncMock(return_value={})))
        [first] = await self.store.sections("user-a", document.id)
        hidden = await self.store.add_section(
            "user-a", document.id, key="s2", title="Wind", position=1, hidden=True,
        )
        await self.store.add_revision(
            "user-a", hidden.id, body=SectionBody(content=(para(text(body)), FigureRef(attrs=FigureAttrs(charts=("chart_gone",))))),
            base_version=0, author_kind="writer",
        )
        add = await self.store.add_change(
            "user-a", document.id, kind="add", section_id=hidden.id, after_section_id=first.id, run_id="run-r",
            request="Add a wind section.",
        )
        return hidden, add

    async def test_the_view_lists_pending_changes_and_previews_a_proposed_section(self):
        document = await self.written("user-a", "Mine")
        hidden, add = await self.proposed_section(document)
        shown = (await self.get(f"/documents/{document.id}/view", self.mine)).json()
        self.assertEqual([s["key"] for s in shown["sections"]], ["s1"])
        [change] = shown["changes"]
        self.assertEqual(
            (change["id"], change["kind"], change["section_key"], change["after_key"], change["after_title"],
             change["request"]),
            (add.id, "add", "s2", "s1", "Overview", "Add a wind section."),
        )
        self.assertEqual(change["section"]["blocks"][0]["content"][0]["text"], "Smoke drifted north.")
        self.assertEqual(change["section"]["number"], None)

    async def test_a_proposed_sections_figure_is_served_while_its_add_is_pending(self):
        document = await self.written("user-a", "Mine")
        hidden, add = await self.proposed_section(document)
        path = f"/documents/{document.id}/sections/{hidden.id}/figures/0?version=1"
        served = await self.get(path, self.mine)
        self.assertEqual(served.status_code, 200)
        self.assertEqual(served.json()["panels"][0]["problem"], "Figure not available: chart_gone was not found.")
        self.assertEqual((await self.get(path, self.theirs)).status_code, 404)
        await self.post(f"/documents/{document.id}/changes/{add.id}/reject", self.mine)
        self.assertEqual((await self.get(path, self.mine)).status_code, 409)
        unversioned = f"/documents/{document.id}/sections/{hidden.id}/figures/0"
        self.assertEqual((await self.get(unversioned, self.mine)).status_code, 404)

    async def test_accepting_an_add_shows_the_section_and_a_decided_change_is_409(self):
        document = await self.written("user-a", "Mine")
        hidden, add = await self.proposed_section(document)
        accepted = await self.post(f"/documents/{document.id}/changes/{add.id}/accept", self.mine)
        self.assertEqual(accepted.status_code, 200)
        body = accepted.json()
        self.assertEqual(
            {k: body[k] for k in ("id", "kind", "state", "section_key", "section_title", "after_key", "title")},
            {"id": add.id, "kind": "add", "state": "accepted", "section_key": "s2", "section_title": "Wind",
             "after_key": "s1", "title": None},
        )
        self.assertIsNotNone(body["decided_at"])
        shown = (await self.get(f"/documents/{document.id}/view", self.mine)).json()
        self.assertEqual([(s["key"], s["number"]) for s in shown["sections"]], [("s1", 1), ("s2", 2)])
        self.assertEqual(shown["changes"], [])
        for act in ("accept", "reject"):
            again = await self.post(f"/documents/{document.id}/changes/{add.id}/{act}", self.mine)
            self.assertEqual(again.status_code, 409)
            self.assertEqual(again.json()["detail"], self.api.CHANGE_CLOSED)

    async def test_a_rejected_rename_changes_nothing(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        rename = await self.store.add_change("user-a", document.id, kind="rename", section_id=section_id, title="Gist")
        rejected = await self.post(f"/documents/{document.id}/changes/{rename.id}/reject", self.mine)
        self.assertEqual((rejected.status_code, rejected.json()["state"], rejected.json()["title"]), (200, "rejected", "Gist"))
        [overview] = (await self.get(f"/documents/{document.id}/view", self.mine)).json()["sections"]
        self.assertEqual(overview["title"], "Overview")

    async def test_a_change_that_can_no_longer_be_made_is_409_with_why(self):
        document = await self.written("user-a", "Mine")
        section_id = await self.section_of(document)
        rename = await self.store.add_change("user-a", document.id, kind="rename", section_id=section_id, title="Gist")
        section = self.store._sections[section_id]
        self.store._sections[section_id] = dataclasses.replace(section, locked_by_user="user-a")
        refused = await self.post(f"/documents/{document.id}/changes/{rename.id}/accept", self.mine)
        self.assertEqual((refused.status_code, refused.json()["detail"]), (409, CHANGE_SECTION_BUSY))
        self.assertEqual((await self.store.get_change("user-a", rename.id)).state, "pending")

    async def test_another_users_or_another_documents_change_is_404(self):
        document = await self.written("user-a", "Mine")
        other = await self.written("user-a", "Other")
        rename = await self.store.add_change(
            "user-a", document.id, kind="rename", section_id=await self.section_of(document), title="Gist",
        )
        for path, headers in (
            (f"/documents/{document.id}/changes/{rename.id}/accept", self.theirs),
            (f"/documents/{document.id}/changes/{rename.id}/reject", self.theirs),
            (f"/documents/{other.id}/changes/{rename.id}/accept", self.mine),
            (f"/documents/{document.id}/changes/not-a-change/accept", self.mine),
            (f"/documents/{document.id}/changes/{'chg_' + '0' * 32}/reject", self.mine),
        ):
            with self.subTest(path=path):
                self.assertEqual((await self.post(path, headers)).status_code, 404)
        self.assertEqual((await self.store.get_change("user-a", rename.id)).state, "pending")

    async def test_a_host_without_documents_answers_503(self):
        self.api.app.state.agent.document_store = None
        self.assertEqual((await self.get("/documents", self.mine)).status_code, 503)


if __name__ == "__main__":
    unittest.main()
