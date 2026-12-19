"""The document routes: the user's list, the view, its figures and the Word download, scoped to the caller."""
import io
import os
import sys
import tempfile
import unittest

from docx import Document as open_docx

TESTS_DIR = os.path.dirname(__file__)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import auth_helpers  # noqa: E402 -- needs the TESTS_DIR insert above
from harness_chat_helpers import PlaybackSupervisor, make_chat  # noqa: E402
from tests.test_documents_checks import FakeReader, para, text  # noqa: E402
from tta_backend.documents.nodes import SectionBody  # noqa: E402
from tta_backend.documents.service import DocumentService  # noqa: E402
from tta_backend.documents.store import InMemoryDocumentStore  # noqa: E402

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

    async def test_every_route_needs_a_signed_in_user(self):
        document = await self.written("user-a", "Mine")
        [section] = await self.store.sections("user-a", document.id)
        for path in (
            "/documents", f"/documents/{document.id}/docx", f"/documents/{document.id}/view",
            f"/documents/{document.id}/sections/{section.id}/figures/0",
        ):
            self.assertEqual((await self.get(path)).status_code, 401)

    async def test_a_host_without_documents_answers_503(self):
        self.api.app.state.agent.document_store = None
        self.assertEqual((await self.get("/documents", self.mine)).status_code, 503)


if __name__ == "__main__":
    unittest.main()
