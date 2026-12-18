"""Documents in the chat host: the desk a turn is handed, the done frame, the transcript and the history."""
import os
import sys
import tempfile
import unittest

TESTS_DIR = os.path.dirname(__file__)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from harness_chat_helpers import (  # noqa: E402
    MemoryCharts,
    MemoryTranscripts,
    PlaybackSupervisor,
    make_chat,
    make_turn,
    memory_repositories,
)
from tests.test_documents_checks import FakeReader  # noqa: E402
from tests.test_harness_chat import Collecting, last  # noqa: E402
from tta_backend.documents.desk import ServiceDesk  # noqa: E402
from tta_backend.documents.service import DocumentService  # noqa: E402
from tta_backend.documents.store import InMemoryDocumentStore  # noqa: E402
from tta_backend.harness.results import Mode, Result  # noqa: E402
from tta_backend.models.transcript import TranscriptDocument, TranscriptTurn  # noqa: E402
from tta_backend.services.chart_service import ChartService  # noqa: E402
from tta_backend.services.harness_chat import transcript_history  # noqa: E402

RUN = "run_" + "a" * 32


def written(*document_ids: str) -> Result:
    return Result(status="done", mode=Mode.exploratory(), trace_id=RUN, documents=document_ids)


class ChatDocumentsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.transcripts, self.charts = MemoryTranscripts(), MemoryCharts()
        self.enterContext(memory_repositories(self.transcripts, self.charts))
        self.collect = Collecting(self.transcripts)
        self.store = InMemoryDocumentStore()
        self.service = DocumentService(self.store, FakeReader())
        self.first = (await self.service.create_document("user-a", "Ozone report")).id
        self.second = (await self.service.create_document("user-a", "Smoke report")).id
        self.others = (await self.service.create_document("user-b", "Not yours")).id

    def chat(self, supervisor: PlaybackSupervisor):
        return make_chat(supervisor, self.root, documents=(self.service, self.store))

    async def test_a_turn_is_handed_a_desk_for_its_user(self):
        supervisor = PlaybackSupervisor(("text", "Hello."))
        await self.collect.run(self.chat(supervisor), user_id="user-a")
        [context] = supervisor.contexts
        self.assertIsInstance(context.documents, ServiceDesk)
        self.assertEqual(await context.documents.title(self.first), "Ozone report")
        # The desk is the turn's user's: another user's document is not there.
        self.assertIsNone(await context.documents.title(self.others))

    async def test_a_host_with_no_documents_hands_no_desk(self):
        supervisor = PlaybackSupervisor(("text", "Hello."))
        await self.collect.run(make_chat(supervisor, self.root))
        self.assertIsNone(supervisor.contexts[0].documents)

    async def test_done_lists_the_documents_the_results_wrote_in_order(self):
        results = (written(self.second), written(self.first, self.second))
        supervisor = PlaybackSupervisor(turn=make_turn("Written up.", results=results))
        frames = await self.collect.run(self.chat(supervisor))
        expected = [{"id": self.second, "title": "Smoke report"}, {"id": self.first, "title": "Ozone report"}]
        self.assertEqual(last(frames, "done")["documents"], expected)
        [turn] = self.transcripts.turns
        self.assertEqual([d.view() for d in turn.documents], expected)

    async def test_done_omits_documents_when_none_were_written(self):
        supervisor = PlaybackSupervisor(turn=make_turn("Nothing written.", results=(written(),)))
        frames = await self.collect.run(self.chat(supervisor))
        self.assertNotIn("documents", last(frames, "done"))
        self.assertEqual(self.transcripts.turns[0].documents, [])

    async def test_a_document_that_cannot_be_found_or_is_not_the_users_is_left_out(self):
        results = (written("doc_" + "0" * 32, self.others, self.first),)
        supervisor = PlaybackSupervisor(turn=make_turn("Written up.", results=results))
        frames = await self.collect.run(self.chat(supervisor))
        self.assertEqual(last(frames, "done")["documents"], [{"id": self.first, "title": "Ozone report"}])

    async def test_a_title_lookup_that_fails_does_not_fail_the_turn(self):
        supervisor = PlaybackSupervisor(turn=make_turn("Written up.", results=(written(self.first),)))
        chat = self.chat(supervisor)

        async def broken(user_id: str, document_id: str):
            raise RuntimeError("database down")

        self.store.get_document = broken  # type: ignore[method-assign]
        frames = await self.collect.run(chat)
        done = last(frames, "done")
        self.assertNotIn("documents", done)
        self.assertEqual(self.transcripts.turns[0].status, "done")

    async def test_the_history_returns_the_turns_documents(self):
        supervisor = PlaybackSupervisor(turn=make_turn("Written up.", results=(written(self.first),)))
        await self.collect.run(self.chat(supervisor))
        await self.collect.run(self.chat(PlaybackSupervisor(("text", "Thanks."))))
        messages = await transcript_history("thread-1", "user-a", ChartService())
        assistants = [m for m in messages if m["role"] == "assistant"]
        self.assertEqual(assistants[0]["documents"], [{"id": self.first, "title": "Ozone report"}])
        self.assertNotIn("documents", assistants[1])

    async def test_a_turn_stored_without_documents_loads_with_none(self):
        turn = TranscriptTurn.model_validate(
            {"thread_id": "t", "user_id": "u", "user_text": "hi", "answer_text": "hello", "results": []},
        )
        self.assertEqual(turn.documents, [])
        self.assertEqual(
            TranscriptTurn(
                thread_id="t", user_id="u", user_text="q", answer_text="a",
                documents=[TranscriptDocument(id="doc_1", title="T")],
            ).documents[0].view(),
            {"id": "doc_1", "title": "T"},
        )


if __name__ == "__main__":
    unittest.main()
