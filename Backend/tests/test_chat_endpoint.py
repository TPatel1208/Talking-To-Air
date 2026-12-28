import os
import importlib.util
import sys
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace



TESTS_DIR = os.path.dirname(__file__)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import auth_helpers  # noqa: E402 -- needs the TESTS_DIR insert above
from harness_chat_helpers import (  # noqa: E402
    MemoryCharts,
    MemoryTranscripts,
    PlaybackSupervisor,
    make_chat,
    memory_repositories,
)


_REQUIRED = ["fastapi", "httpx", "jwt", "langchain", "langgraph"]


async def _aiter(items):
    for item in items:
        yield item


@unittest.skipIf(
    any(importlib.util.find_spec(m) is None for m in _REQUIRED),
    "chat endpoint dependencies are not installed",
)
class ChatEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import httpx
        import tta_backend.api as api

        self.httpx = httpx
        self.api = api
        self.api.app.state.agent = object()
        self.api.app.state.earthdata_mcp_tools = {}
        self.user = auth_helpers.user("user-1", email="tester@example.com")
        token = auth_helpers.make_token(self.user.id, email=self.user.email)
        self.auth_headers = {"Authorization": f"Bearer {token}"}

    def _auth_patch(self):
        return auth_helpers.patch_verifier()

    async def test_chat_streams_done_event(self):
        """The streaming POST, which is now the rollback path.

        Pinned with the kill switch explicitly off. Detached turns are the
        default — ``POST /chat`` answers 202 and the stream comes from the
        GET — but this contract is what
        ``CHAT_DETACHED_TURNS_ENABLED=0`` restores, and a rollback that
        restores something untested is not a rollback.
        """
        from tta_backend.infrastructure.settings import get_settings

        self.enterContext(patch.dict(os.environ, {"CHAT_DETACHED_TURNS_ENABLED": "0"}))
        get_settings.cache_clear()
        self.addCleanup(get_settings.cache_clear)

        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.api.app.state.agent = make_chat(PlaybackSupervisor(
            ("status", {"message": "Downloading satellite granules...", "stage": "progress", "detail": 40}),
            ("text", "hello"),
        ), tmp.name)

        async def fake_save_session_metadata_once(thread_id, first_message, user_id):
            fake_save_session_metadata_once.called_with = (thread_id, first_message, user_id)

        transport = self.httpx.ASGITransport(app=self.api.app)
        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api, "save_session_metadata_once", fake_save_session_metadata_once), \
             patch.object(self.api, "mark_session_activity", AsyncMock()), \
             memory_repositories(MemoryTranscripts(), MemoryCharts()):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.post("/chat", json={"message": "hi"}, headers=self.auth_headers)

        self.assertEqual(response.status_code, 200)
        self.assertIn("event: status", response.text)
        self.assertIn('"message": "Downloading satellite granules..."', response.text)
        # The supervisor path's own status forwarding must not rebuild
        # a message-only payload — stage/detail have to survive to the wire.
        self.assertIn('"stage": "progress"', response.text)
        self.assertIn('"detail": 40', response.text)
        self.assertIn("event: done", response.text)
        self.assertIn('"response": "hello"', response.text)
        self.assertEqual(fake_save_session_metadata_once.called_with[2], self.user.id)

    async def test_session_flow_lists_history_and_deletes(self):
        from tta_backend.models.transcript import TranscriptTurn

        transcripts = MemoryTranscripts()
        transcripts.turns = [TranscriptTurn(
            thread_id="thread-1", user_id=self.user.id, turn_index=0, user_text="hi", answer_text="hello",
        )]
        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_list_sessions(user_id, *, limit, cursor):
            fake_list_sessions.called_with = user_id
            return {
                "sessions": [{"id": "thread-1", "title": "hi", "created_at": "2026-06-09T00:00:00+00:00"}],
                "next_cursor": None,
            }

        async def fake_delete_session(thread_id, user_id):
            fake_delete_session.called_with = (thread_id, user_id)
            return True

        async def fake_session_belongs_to_user(thread_id, user_id):
            return thread_id == "thread-1" and user_id == self.user.id

        fake_delete_session.called_with = None

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.session_repository, "list_sessions", fake_list_sessions), \
             patch.object(self.api.session_repository, "delete_session", fake_delete_session), \
             patch.object(self.api, "session_belongs_to_user", fake_session_belongs_to_user), \
             memory_repositories(transcripts, MemoryCharts()):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                sessions = await client.get("/sessions", headers=self.auth_headers)
                history = await client.get("/session/thread-1/history", headers=self.auth_headers)
                deleted = await client.delete("/session/thread-1", headers=self.auth_headers)

        self.assertEqual(
            sessions.json(),
            {
                "sessions": [{"id": "thread-1", "title": "hi", "created_at": "2026-06-09T00:00:00+00:00"}],
                "next_cursor": None,
            },
        )
        self.assertEqual(fake_list_sessions.called_with, self.user.id)
        self.assertEqual(history.status_code, 200)
        self.assertEqual(
            history.json()["messages"],
            [
                {"role": "user", "content": "hi", "toolCalls": []},
                {
                    "role": "assistant", "content": "hello", "toolCalls": [], "charts": [], "artifacts": [],
                    "label": None, "results": [], "suggested_followups": [],
                },
            ],
        )
        self.assertEqual(deleted.json(), {"deleted": "thread-1"})
        self.assertEqual(fake_delete_session.called_with, ("thread-1", self.user.id))

    async def _get_sessions(self, url, list_sessions):
        transport = self.httpx.ASGITransport(app=self.api.app)
        with self._auth_patch(), \
             patch.object(self.api.session_repository, "list_sessions", list_sessions):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.get(url, headers=self.auth_headers)

    async def test_sessions_are_served_a_page_at_a_time(self):
        """The sidebar asks for a bounded page and hands back the cursor it
        was given to get the next one."""
        async def fake_list_sessions(user_id, *, limit, cursor):
            fake_list_sessions.called_with = (user_id, limit, cursor)
            return {"sessions": [{"id": "thread-1"}], "next_cursor": "next"}

        response = await self._get_sessions("/sessions?limit=10&cursor=abc", fake_list_sessions)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"sessions": [{"id": "thread-1"}], "next_cursor": "next"})
        self.assertEqual(fake_list_sessions.called_with, (self.user.id, 10, "abc"))

    async def test_sessions_default_to_the_first_page(self):
        from tta_backend.repositories.session_metadata_repository import SESSION_PAGE_SIZE

        async def fake_list_sessions(user_id, *, limit, cursor):
            fake_list_sessions.called_with = (limit, cursor)
            return {"sessions": [], "next_cursor": None}

        response = await self._get_sessions("/sessions", fake_list_sessions)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_list_sessions.called_with, (SESSION_PAGE_SIZE, None))

    async def test_a_page_size_outside_the_cap_is_refused(self):
        """The cap is the point: without it ``?limit=1000000`` is the
        unbounded listing again."""
        async def fake_list_sessions(user_id, *, limit, cursor):
            raise AssertionError("must be refused before the repository")

        for limit in (0, 101):
            with self.subTest(limit=limit):
                response = await self._get_sessions(f"/sessions?limit={limit}", fake_list_sessions)
                self.assertEqual(response.status_code, 422)

    async def test_a_forged_cursor_is_a_400_not_a_500(self):
        from tta_backend.repositories.session_metadata_repository import InvalidSessionCursor

        async def fake_list_sessions(user_id, *, limit, cursor):
            raise InvalidSessionCursor(cursor)

        response = await self._get_sessions("/sessions?cursor=forged", fake_list_sessions)

        self.assertEqual(response.status_code, 400)
        self.assertNotIn("forged", response.text)

    async def test_session_endpoint_500s_never_leak_the_exception_text(self):
        # Internal error text (driver messages, paths) must go to the
        # logs, not the client — every 500 body carries the generic detail.
        async def raising_list_turns(thread_id, user_id):
            raise RuntimeError("secret driver path C:\\db\\creds")

        async def raising_list_sessions(user_id, *, limit, cursor):
            raise RuntimeError("secret driver path C:\\db\\creds")

        async def raising_delete_session(thread_id, user_id):
            raise RuntimeError("secret driver path C:\\db\\creds")

        async def fake_session_belongs_to_user(thread_id, user_id):
            return True

        transport = self.httpx.ASGITransport(app=self.api.app)
        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.session_repository, "list_sessions", raising_list_sessions), \
             patch.object(self.api.session_repository, "delete_session", raising_delete_session), \
             patch("tta_backend.repositories.transcript_repository.list_turns", raising_list_turns), \
             patch.object(self.api, "session_belongs_to_user", fake_session_belongs_to_user):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                sessions = await client.get("/sessions", headers=self.auth_headers)
                history = await client.get("/session/thread-1/history", headers=self.auth_headers)
                deleted = await client.delete("/session/thread-1", headers=self.auth_headers)

        for response in (sessions, history, deleted):
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.json()["detail"], "Internal server error")
            self.assertNotIn("secret driver path", response.text)

    async def test_chart_export_endpoints_return_downloads(self):
        payload = {
            "chart_id": "chart-1",
            "title": "TEMPO over Texas",
            "export": {"type": "heatmap"},
            "user_id": self.user.id,
        }

        # Export endpoints read tools through the readiness gate.
        self.api.app.state.earthdata_mcp_manager = SimpleNamespace(state="ready", tools={})
        self.addCleanup(setattr, self.api.app.state, "earthdata_mcp_manager", None)

        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart), \
             patch.object(self.api.export_service, "iter_chart_csv_chunks", return_value=_aiter([b"variable,latitude,longitude,value,units\n"])), \
             patch.object(self.api.export_service, "build_chart_png", return_value=b"\x89PNG\r\n\x1a\n"):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                csv_response = await client.get("/chart/chart-1/export.csv", headers=self.auth_headers)
                png_response = await client.get("/chart/chart-1/export.png", headers=self.auth_headers)

        self.assertEqual(csv_response.status_code, 200)
        self.assertEqual(csv_response.headers["content-type"], "text/csv; charset=utf-8")
        self.assertIn("tempo-over-texas.csv", csv_response.headers["content-disposition"])
        # Deliberately ABSENT, where it used to be "no".
        #
        # This export holds an admission permit for the whole of its stream
        # (export_service.hold_admission), because the full-resolution grid it
        # yields rows from stays resident across every yield. Unbuffered, TCP
        # backpressure reaches that generator directly and a client on a slow
        # connection pins one of very few memory permits for its entire
        # download -- proxy_read_timeout does not help, since it measures the
        # gap between reads and a steadily-slow reader never trips it.
        #
        # So nginx buffers this route (Frontend/nginx.conf) and drains the
        # backend at network speed. This header would override that directive
        # and silently turn the whole arrangement into a no-op, which is why
        # its absence is asserted rather than merely no longer checked. The
        # SSE and NetCDF routes still send it -- neither holds a permit.
        self.assertNotIn(
            "x-accel-buffering", csv_response.headers,
            "the CSV export re-sent X-Accel-Buffering: no, which overrides the "
            "nginx buffering that keeps its admission permit held for "
            "generation time rather than for the client's download time.",
        )
        self.assertEqual(csv_response.content, b"variable,latitude,longitude,value,units\n")
        self.assertEqual(png_response.status_code, 200)
        self.assertEqual(png_response.headers["content-type"], "image/png")
        self.assertEqual(png_response.content, b"\x89PNG\r\n\x1a\n")

    async def test_chart_csv_export_keeps_the_user_bound_for_every_streamed_chunk(self):
        """Not just the first one.

        The handler returns as soon as materialize_first_chunk has the opening
        chunk; StreamingResponse pulls the rest afterwards, outside anything
        the handler wrapped. This export opens a source handle per panel, so a
        heatmap_multi comparison reaches panel B on a later pull -- and a
        workspace-bound MCP tool called with no user refuses outright
        (earthdata_mcp/workspace.py: "refusing to mint a shared 'user-None'
        workspace"), which _replay_then_stream turns into a silently truncated
        download carrying an "EXPORT INCOMPLETE" trailer.
        """
        payload = {
            "chart_id": "chart-1",
            "title": "TEMPO over Texas",
            "export": {"type": "heatmap_multi"},
            "user_id": self.user.id,
        }
        self.api.app.state.earthdata_mcp_manager = SimpleNamespace(state="ready", tools={})
        self.addCleanup(setattr, self.api.app.state, "earthdata_mcp_manager", None)

        # Read where the real generator would open the next panel's handle:
        # inside the body, as each chunk is produced.
        bound_at_each_chunk = []

        async def recording_chunks(payload_, tools, chunk_size=64 * 1024):
            for index in range(3):
                bound_at_each_chunk.append(self.api.current_user_id())
                yield f"panel-{index}\n".encode("utf-8")

        transport = self.httpx.ASGITransport(app=self.api.app)

        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart), \
             patch.object(self.api.export_service, "iter_chart_csv_chunks", recording_chunks):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/export.csv", headers=self.auth_headers)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"panel-0\npanel-1\npanel-2\n")
        # The later entries were None when only the first chunk was bound.
        self.assertEqual(bound_at_each_chunk, [self.user.id] * 3)

    async def test_chart_csv_export_503s_with_the_taxonomy_body_when_the_mcp_is_not_ready(self):
        # export.csv must go through the same readiness gate as
        # every other MCP-backed endpoint — never fail inside the
        # StreamingResponse generator after a 200 has been committed.
        # No earthdata_mcp_manager on app.state (lifespan never ran here),
        # which reads as "connecting" — not ready. The chart is the user's and
        # no harness run drew it, so its export needs the data service.
        payload = {"chart_id": "chart-1", "title": "TEMPO over Texas", "export": {"type": "heatmap"},
                   "user_id": self.user.id}

        async def fake_get_chart(chart_id):
            return payload

        transport = self.httpx.ASGITransport(app=self.api.app)
        auth_patches = self._auth_patch()
        with auth_patches, patch.object(self.api.chart_service, "get_chart", fake_get_chart):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/export.csv", headers=self.auth_headers)

        self.assertEqual(response.status_code, 503)
        body = response.json()["error"]
        self.assertEqual(body["category"], "provider_unavailable")
        self.assertIn("temporarily unavailable", body["message"])

    async def test_chart_csv_export_fails_clean_when_the_stream_dies_before_the_first_chunk(self):
        # The common failures (missing handle, evicted export) surface
        # inside the CSV generator. The endpoint must materialize the first
        # chunk before committing to a 200, so these become a clean 422 —
        # never a 0-byte file that looks like a successful download.
        payload = {
            "chart_id": "chart-1",
            "title": "TEMPO over Texas",
            "export": {"type": "heatmap"},
            "user_id": self.user.id,
        }
        self.api.app.state.earthdata_mcp_manager = SimpleNamespace(state="ready", tools={})
        self.addCleanup(setattr, self.api.app.state, "earthdata_mcp_manager", None)

        async def broken_chunks(payload_, tools, chunk_size=64 * 1024):
            raise ValueError("This chart does not include a source handle for full-resolution export.")
            yield  # pragma: no cover — makes this an async generator

        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart), \
             patch.object(self.api.export_service, "iter_chart_csv_chunks", broken_chunks):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/export.csv", headers=self.auth_headers)

        self.assertEqual(response.status_code, 422)
        self.assertIn("source handle", response.json()["detail"])

    async def test_chart_csv_export_marks_a_mid_stream_failure_with_an_incomplete_trailer(self):
        # Once streaming has begun the 200 is committed — a failure
        # after the first chunk must append a clearly marked trailer so a
        # truncated file is never mistaken for the full dataset.
        payload = {
            "chart_id": "chart-1",
            "title": "TEMPO over Texas",
            "export": {"type": "heatmap"},
            "user_id": self.user.id,
        }
        self.api.app.state.earthdata_mcp_manager = SimpleNamespace(state="ready", tools={})
        self.addCleanup(setattr, self.api.app.state, "earthdata_mcp_manager", None)

        async def dying_chunks(payload_, tools, chunk_size=64 * 1024):
            yield b"variable,latitude,longitude,value,units\n"
            raise RuntimeError("secret internal path leak")

        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart), \
             patch.object(self.api.export_service, "iter_chart_csv_chunks", dying_chunks):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/export.csv", headers=self.auth_headers)

        self.assertEqual(response.status_code, 200)
        text = response.content.decode("utf-8")
        self.assertTrue(text.startswith("variable,latitude,longitude,value,units\n"))
        self.assertIn("# EXPORT INCOMPLETE — contract", text)
        self.assertNotIn("secret internal path leak", text)

    async def test_chart_csv_export_trailer_names_the_taxonomy_category_of_a_classified_failure(self):
        payload = {
            "chart_id": "chart-1",
            "title": "TEMPO over Texas",
            "export": {"type": "heatmap"},
            "user_id": self.user.id,
        }
        self.api.app.state.earthdata_mcp_manager = SimpleNamespace(state="ready", tools={})
        self.addCleanup(setattr, self.api.app.state, "earthdata_mcp_manager", None)

        async def dying_chunks(payload_, tools, chunk_size=64 * 1024):
            from tta_backend.earthdata_mcp.results import CATEGORY_PROVIDER_UNAVAILABLE, MCPToolError

            yield b"variable,latitude,longitude,value,units\n"
            raise MCPToolError(CATEGORY_PROVIDER_UNAVAILABLE, "The satellite data layer is temporarily unavailable.")

        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart), \
             patch.object(self.api.export_service, "iter_chart_csv_chunks", dying_chunks):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/export.csv", headers=self.auth_headers)

        self.assertEqual(response.status_code, 200)
        self.assertIn("# EXPORT INCOMPLETE — provider_unavailable", response.content.decode("utf-8"))

    async def test_chart_netcdf_export_503s_with_the_taxonomy_body_when_the_mcp_is_not_ready(self):
        # export.nc must speak the shared error taxonomy like every other
        # MCP-backed endpoint, not a bespoke 503. The chart is the user's and
        # no harness run drew it, so its conversion needs the data service.
        payload = {"chart_id": "chart-1", "title": "TEMPO over Texas",
                   "metadata": {"source_handles": ["obs_1"]}, "user_id": self.user.id}

        async def fake_get_chart(chart_id):
            return payload

        transport = self.httpx.ASGITransport(app=self.api.app)
        auth_patches = self._auth_patch()
        with auth_patches, patch.object(self.api.chart_service, "get_chart", fake_get_chart):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/export.nc", headers=self.auth_headers)

        self.assertEqual(response.status_code, 503)
        body = response.json()["error"]
        self.assertEqual(body["category"], "provider_unavailable")
        self.assertIn("temporarily unavailable", body["message"])

    async def test_chart_netcdf_export_fails_clean_when_the_converted_file_is_gone(self):
        # An evicted/vanished converted file must fail before the 200
        # commits — never stream a 0-byte "successful" NetCDF download.
        payload = {
            "chart_id": "chart-1",
            "title": "TEMPO over Texas",
            "metadata": {"source_handles": ["obs_1"]},
            "user_id": self.user.id,
        }
        self.api.app.state.earthdata_mcp_manager = SimpleNamespace(state="ready", tools={})
        self.addCleanup(setattr, self.api.app.state, "earthdata_mcp_manager", None)

        async def fake_export_converted(handle, target_format, tools):
            return {"status": "ready", "storage_uri": "file:///does/not/exist.nc"}

        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart), \
             patch.object(self.api, "export_converted", fake_export_converted):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/export.nc", headers=self.auth_headers)

        self.assertEqual(response.status_code, 422)
        self.assertIn("no longer available", response.json()["detail"])

    async def test_chart_overlay_endpoint_streams_the_stored_png(self):
        from tta_backend.services import overlay_store

        payload = {
            "chart_id": "chart-1",
            "title": "TEMPO over Texas",
            "overlay": {
                "bounds": [0, 0, 1, 1],
                "_path": overlay_store.write_overlay(b"\x89PNG\r\n\x1a\nOVERLAYBYTES"),
            },
            "user_id": self.user.id,
        }

        response = await self._get_overlay(payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/png")
        self.assertEqual(response.content, b"\x89PNG\r\n\x1a\nOVERLAYBYTES")

    async def test_chart_overlay_endpoint_serves_the_requested_panel(self):
        from tta_backend.services import overlay_store

        payload = {
            "chart_id": "chart-1",
            "type": "heatmap_multi",
            "panels": [
                {"overlay": {"bounds": [0, 0, 1, 1],
                             "_path": overlay_store.write_overlay(b"\x89PNG\r\n\x1a\nPANEL_A")}},
                {"overlay": {"bounds": [0, 0, 1, 1],
                             "_path": overlay_store.write_overlay(b"\x89PNG\r\n\x1a\nPANEL_B")}},
            ],
            "user_id": self.user.id,
        }

        resp_a = await self._get_overlay(payload, "?panel=0")
        resp_b = await self._get_overlay(payload, "?panel=1")
        resp_missing = await self._get_overlay(payload, "?panel=5")

        self.assertEqual(resp_a.content, b"\x89PNG\r\n\x1a\nPANEL_A")
        self.assertEqual(resp_b.content, b"\x89PNG\r\n\x1a\nPANEL_B")
        self.assertEqual(resp_missing.status_code, 404)

    async def test_chart_overlay_endpoint_serves_the_difference_panel(self):
        from tta_backend.services import overlay_store

        payload = {
            "chart_id": "chart-1",
            "type": "heatmap_multi",
            "mode": "difference",
            "difference": {"overlay": {
                "bounds": [0, 0, 1, 1],
                "_path": overlay_store.write_overlay(b"\x89PNG\r\n\x1a\nDIFF"),
            }},
            "user_id": self.user.id,
        }

        response = await self._get_overlay(payload)

        self.assertEqual(response.content, b"\x89PNG\r\n\x1a\nDIFF")

    async def _get_overlay(self, payload, query: str = ""):
        transport = self.httpx.ASGITransport(app=self.api.app)

        async def fake_get_chart(chart_id):
            return payload

        with self._auth_patch(), \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.get(f"/chart/chart-1/overlay.png{query}", headers=self.auth_headers)

    async def test_chart_overlay_endpoint_resolves_the_recorded_path_inside_the_store(self):
        """Chart rows record the overlay's absolute path at render time. The
        route looks the file up by name in the store as configured now, so a
        row written under the deployment mount still serves."""
        import os

        from tta_backend.services import overlay_store

        stored = overlay_store.write_overlay(b"\x89PNG\r\n\x1a\nRECORDED")
        payload = {
            "chart_id": "chart-1",
            "overlay": {
                "bounds": [0, 0, 1, 1],
                "_path": "/app/overlay_store/overlays/" + os.path.basename(stored),
            },
            "user_id": self.user.id,
        }

        response = await self._get_overlay(payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"\x89PNG\r\n\x1a\nRECORDED")

    async def test_chart_overlay_endpoint_serves_a_small_thumbnail_on_request(self):
        """A chat card draws the map at 48px; the full overlay is ~600px."""
        import io
        import os

        from PIL import Image

        from tta_backend.services import overlay_store

        buffer = io.BytesIO()
        Image.new("RGBA", (600, 500), (10, 20, 30, 255)).save(buffer, format="PNG")
        stored = overlay_store.write_overlay(buffer.getvalue())
        payload = {
            "chart_id": "chart-1",
            "overlay": {"bounds": [0, 0, 1, 1], "_path": "/app/overlay_store/overlays/" + os.path.basename(stored)},
            "user_id": self.user.id,
        }

        response = await self._get_overlay(payload, "?thumb=96")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/png")
        self.assertEqual(Image.open(io.BytesIO(response.content)).size, (96, 80))

        too_big = await self._get_overlay(payload, "?thumb=5000")
        self.assertEqual(too_big.status_code, 422)

    def _rescalable_chart(self, *, panels: bool = False):
        """A chart rendered through the real plot path, so its overlay and
        value raster are what a live chart stores."""
        import numpy as np

        from tta_backend.services import overlay_store
        from tta_backend.utils.colormaps import resolve

        lats = np.linspace(30.0, 33.0, 12)
        lons = np.linspace(-100.0, -96.0, 16)
        values = np.linspace(2.0, 9.0, lats.size * lons.size, dtype=np.float32).reshape(lats.size, lons.size)
        overlay = {"bounds": [-100, 30, -96, 33]}
        overlay.update(overlay_store.render_and_store(lats, lons, values, resolve("NO2").lut, 3.0, 8.0))
        node = {"overlay": overlay, "colormap": {"name": "no2_omi"}}
        if panels:
            return {"chart_id": "chart-1", "type": "heatmap_multi", "panels": [node], "user_id": self.user.id}
        return {"chart_id": "chart-1", "type": "heatmap", **node, "user_id": self.user.id}

    async def test_chart_overlay_endpoint_recolors_at_a_requested_scale(self):
        """Compare mode's shared scale: the stored value raster recolored at
        full resolution, the same size as the overlay it stands in for."""
        import io

        from PIL import Image

        payload = self._rescalable_chart()

        native = await self._get_overlay(payload)
        shared = await self._get_overlay(payload, "?vmin=0&vmax=12&cmap=no2_omi")
        own_colormap = await self._get_overlay(payload, "?vmin=0&vmax=12")

        self.assertEqual(shared.status_code, 200)
        self.assertEqual(shared.headers["content-type"], "image/png")
        self.assertEqual(Image.open(io.BytesIO(shared.content)).size, Image.open(io.BytesIO(native.content)).size)
        self.assertNotEqual(shared.content, native.content)
        self.assertEqual(own_colormap.content, shared.content)

    async def test_chart_overlay_endpoint_recolors_a_comparison_panel(self):
        payload = self._rescalable_chart(panels=True)

        response = await self._get_overlay(payload, "?panel=0&vmin=0&vmax=12")
        missing = await self._get_overlay(payload, "?panel=3&vmin=0&vmax=12")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(missing.status_code, 404)

    async def test_chart_overlay_endpoint_refuses_a_malformed_scale(self):
        payload = self._rescalable_chart()

        for query in ("?vmin=1", "?vmax=1", "?vmin=5&vmax=5", "?vmin=6&vmax=5", "?vmin=nan&vmax=1",
                      "?vmin=0&vmax=1&cmap=jet", "?cmap=no2_omi"):
            with self.subTest(query=query):
                response = await self._get_overlay(payload, query)
                self.assertEqual(response.status_code, 422)

    async def test_chart_overlay_endpoint_404s_a_rescale_without_a_stored_raster(self):
        """A chart drawn before rasters were stored, or whose raster the store
        evicted: the frontend recolors the payload's grid instead."""
        from tta_backend.services import overlay_store

        old_chart = {
            "chart_id": "chart-1",
            "overlay": {"bounds": [0, 0, 1, 1], "_path": overlay_store.write_overlay(b"\x89PNG\r\n\x1a\nOLD")},
            "colormap": {"name": "viridis"},
            "user_id": self.user.id,
        }
        evicted = self._rescalable_chart()
        overlay_store.delete_overlays([evicted["overlay"]["_values"]["_path"]])

        for payload in (old_chart, evicted):
            with self.subTest(chart="old" if payload is old_chart else "evicted"):
                response = await self._get_overlay(payload, "?vmin=0&vmax=1")
                self.assertEqual(response.status_code, 404)
        self.assertEqual((await self._get_overlay(evicted)).status_code, 200)

    async def test_chart_overlay_endpoint_404s_once_the_overlay_is_evicted(self):
        """An evicted overlay is a normal state: the frontend falls back to
        drawing the grid in the chart payload."""
        from tta_backend.services import overlay_store

        stored = overlay_store.write_overlay(b"\x89PNG\r\n\x1a\nEVICTED")
        overlay_store.evict_to_fit(10 ** 15)  # more than any cap: evicts everything
        payload = {
            "chart_id": "chart-1",
            "overlay": {"bounds": [0, 0, 1, 1], "_path": stored},
            "user_id": self.user.id,
        }

        response = await self._get_overlay(payload)

        self.assertEqual(response.status_code, 404)

    async def test_chart_overlay_endpoint_404s_when_no_overlay_was_rendered(self):
        payload = {"chart_id": "chart-1", "title": "TEMPO over Texas", "user_id": self.user.id}

        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/overlay.png", headers=self.auth_headers)

        self.assertEqual(response.status_code, 404)

    async def test_chart_overlay_endpoint_404s_for_another_users_chart(self):
        payload = {
            "chart_id": "chart-1",
            "overlay": {"bounds": [0, 0, 1, 1], "_path": "/does/not/matter.png"},
            "user_id": "someone-else",
        }

        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_get_chart(chart_id):
            return payload

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/chart/chart-1/overlay.png", headers=self.auth_headers)

        self.assertEqual(response.status_code, 404)

    def _frame_chart(self, planes: bool = False):
        """A chart whose frame stack has been stored.

        Returns ``(payload, stack)``. The store is redirected at a tempdir for
        the test, so this writes a real entry through the real write path
        rather than faking one — the endpoint's whole job is to serve what the
        store actually holds.

        ``planes`` attaches the max and min planes, each of which stores an
        entry of its own with a URL of its own.
        """
        import tempfile

        from tta_backend.infrastructure.settings import get_settings
        from tta_backend.services.frame_store import store_frame_stack
        from tta_backend.services.open_handle import OPEN_PIPELINE_VERSION

        from test_frame_store import make_frame_stack, with_planes

        store = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(store.cleanup)
        patcher = patch.dict(os.environ, {"FRAME_STORE_DIR": os.path.join(store.name, "frames")})
        patcher.start()
        self.addCleanup(patcher.stop)
        get_settings.cache_clear()
        self.addCleanup(get_settings.cache_clear)

        stack = make_frame_stack(n_frames=4, ny=20, nx=20)
        if planes:
            stack = with_planes(stack)
        block = store_frame_stack(stack, pipeline_version=OPEN_PIPELINE_VERSION)
        payload = {
            "chart_id": "chart-1",
            "type": "heatmap",
            "title": "TEMPO over Texas",
            "frames": block,
            "user_id": self.user.id,
        }
        return payload, stack

    async def _get_frames(self, payload, **kwargs):
        async def fake_get_chart(chart_id):
            return payload

        transport = self.httpx.ASGITransport(app=self.api.app)
        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart):
            async with self.httpx.AsyncClient(
                transport=transport, base_url="http://testserver",
            ) as client:
                return await client.get(
                    "/chart/chart-1/frames.f32.gz",
                    headers={**self.auth_headers, **kwargs.pop("headers", {})},
                    **kwargs,
                )

    async def test_chart_frames_endpoint_serves_the_stored_float32_stack(self):
        """One authenticated GET, gzipped on the wire, cached immutably.

        ``private, immutable, max-age`` is a deliberate divergence from
        ``/chart/{id}/overlay.png``'s ``no-store``, and it is only safe because
        a blob is never regenerated in place: this URL's bytes cannot
        change, so a cache that keeps them forever can never serve a stale
        field. ``private`` because charts are ownership-scoped — there is no
        shared cache to warm and no cross-user entry to leak into.
        """
        import numpy as np

        payload, stack = self._frame_chart()

        response = await self._get_frames(payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-encoding"], "gzip")
        cache_control = response.headers["cache-control"]
        self.assertIn("private", cache_control)
        self.assertIn("immutable", cache_control)
        self.assertIn("max-age=", cache_control)
        self.assertTrue(response.headers["etag"])

        # Decoded by the transport, natively — the client never gunzips.
        planes = np.frombuffer(response.content, dtype="float32").reshape(
            *payload["frames"]["shape"]
        )
        self.assertTrue(np.array_equal(planes[0], stack.period_values, equal_nan=True))
        self.assertTrue(np.array_equal(planes[1:], stack.values, equal_nan=True))

    async def test_chart_frames_endpoint_304s_when_the_client_already_has_it(self):
        payload, _stack = self._frame_chart()

        first = await self._get_frames(payload)
        again = await self._get_frames(
            payload, headers={"If-None-Match": first.headers["etag"]}
        )

        self.assertEqual(again.status_code, 304)
        self.assertEqual(again.content, b"")

    async def test_chart_frames_endpoint_404s_when_the_values_have_been_evicted(self):
        """Eviction's degradation, at the seam it actually happens.

        The axis is in Postgres and survives; only the values are gone. A 404
        here is the frontend's signal to draw the labeled axis with the
        scrubber disabled — never an error state, and never a rebuild, whose
        cost is bimodal to minutes when the export is gone.
        """
        payload, _stack = self._frame_chart()
        import shutil

        from tta_backend.infrastructure.settings import get_settings

        shutil.rmtree(get_settings().frame_store_dir)

        response = await self._get_frames(payload)

        self.assertEqual(response.status_code, 404)
        # The chart itself is untouched: every stop is still labeled.
        self.assertEqual(len(payload["frames"]["frames"]), 4)

    async def test_chart_frames_endpoint_404s_for_another_users_chart(self):
        payload, _stack = self._frame_chart()
        payload["user_id"] = "someone-else"

        response = await self._get_frames(payload)

        self.assertEqual(response.status_code, 404)

    async def test_chart_frames_endpoint_refuses_an_unauthenticated_request(self):
        """The blob is served ``private, immutable, max-age`` — a divergence
        from ``overlay.png``'s ``no-store`` that is only defensible while every
        reader is authenticated and ownership-scoped. Authentication here is a
        blanket middleware with an explicit ``PUBLIC_ENDPOINTS`` allowlist, so
        this guards against the one edit that would quietly undo it."""
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(
            transport=transport, base_url="http://testserver",
        ) as client:
            response = await client.get("/chart/chart-1/frames.f32.gz")

        self.assertEqual(response.status_code, 401)

    async def test_chart_frames_endpoint_404s_when_the_chart_has_no_frames(self):
        payload = {"chart_id": "chart-1", "type": "heatmap", "user_id": self.user.id}

        response = await self._get_frames(payload)

        self.assertEqual(response.status_code, 404)

    async def _get_plane(self, payload, statistic, **kwargs):
        async def fake_get_chart(chart_id):
            return payload

        transport = self.httpx.ASGITransport(app=self.api.app)
        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart):
            async with self.httpx.AsyncClient(
                transport=transport, base_url="http://testserver",
            ) as client:
                return await client.get(
                    f"/chart/chart-1/frames.{statistic}.f32.gz",
                    headers={**self.auth_headers, **kwargs.pop("headers", {})},
                    **kwargs,
                )

    async def test_chart_plane_endpoint_serves_each_statistic_at_its_own_url(self):
        """*One store entry per statistic, fetched lazily*, at the transport.

        A path per statistic rather than a query parameter, deliberately. A
        parameter would make one URL serve several bodies, which every cache
        between the browser and the app then has to be told about with `Vary` —
        and it would make ``_FRAME_CACHE_CONTROL``'s ``immutable`` a claim about
        a URL whose content is no longer fixed. A distinct path is a distinct
        cache entry with no coordination at all, and it leaves the mean's URL
        untouched outright rather than untouched-if-the-parameter-is-absent.
        """
        import numpy as np

        payload, stack = self._frame_chart(planes=True)

        for statistic in ("max", "min"):
            response = await self._get_plane(payload, statistic)

            self.assertEqual(response.status_code, 200, statistic)
            self.assertEqual(response.headers["content-encoding"], "gzip")
            self.assertIn("immutable", response.headers["cache-control"])
            self.assertTrue(response.headers["etag"])

            planes = np.frombuffer(response.content, dtype="float32").reshape(
                *payload["frames"]["shape"]
            )
            plane = stack.planes[statistic]
            self.assertTrue(np.array_equal(planes[0], plane.period_values, equal_nan=True))
            self.assertTrue(np.array_equal(planes[1:], plane.values, equal_nan=True))
            # And emphatically not the mean's field, which is the failure a
            # shape check could never catch: every plane of a chart has the
            # same shape, dtype, grid and pipeline version.
            self.assertFalse(np.array_equal(planes[1:], stack.values, equal_nan=True))

    async def test_a_plane_url_and_the_mean_url_do_not_serve_each_other(self):
        """The mean keeps its exact URL, and it keeps it *exclusively*.

        Decision 5 says the mean entry keeps "its exact shape, URL and cost",
        which is only worth anything if the two paths cannot be confused for
        one another by the router — ``frames.f32.gz`` and ``frames.max.f32.gz``
        differ by one path segment's contents, and a greedy match would make
        one of them shadow the other.
        """
        import numpy as np

        payload, stack = self._frame_chart(planes=True)

        mean = await self._get_frames(payload)
        maximum = await self._get_plane(payload, "max")

        self.assertEqual(mean.status_code, 200)
        self.assertEqual(maximum.status_code, 200)
        self.assertNotEqual(mean.headers["etag"], maximum.headers["etag"])
        planes = np.frombuffer(mean.content, dtype="float32").reshape(
            *payload["frames"]["shape"]
        )
        self.assertTrue(np.array_equal(planes[1:], stack.values, equal_nan=True))

    async def test_chart_plane_endpoint_304s_when_the_client_already_has_it(self):
        payload, _stack = self._frame_chart(planes=True)

        first = await self._get_plane(payload, "max")
        again = await self._get_plane(
            payload, "max", headers={"If-None-Match": first.headers["etag"]}
        )

        self.assertEqual(again.status_code, 304)
        self.assertEqual(again.content, b"")

    async def test_chart_plane_endpoint_404s_for_a_statistic_that_is_not_one(self):
        """404, never 500 — and never a lookup of whatever the URL said.

        The segment is constrained to the statistics the reduction actually
        produces, so the path cannot become an arbitrary key lookup into the
        chart's own block.
        """
        payload, _stack = self._frame_chart(planes=True)

        for statistic in ("median", "_key", "MAX"):
            response = await self._get_plane(payload, statistic)
            self.assertEqual(response.status_code, 404, statistic)

    async def test_chart_plane_endpoint_404s_for_a_statistic_this_chart_lacks(self):
        """The common case for the whole of this phase: nothing upstream asks
        for a plane yet, so every real chart has exactly the mean. Asking for
        its max is a miss, not an error — and the mean keeps working."""
        payload, _stack = self._frame_chart()

        response = await self._get_plane(payload, "max")
        mean = await self._get_frames(payload)

        self.assertEqual(response.status_code, 404)
        self.assertEqual(mean.status_code, 200)
        # "mean" is never a plane: its URL is `frames.f32.gz` and always was.
        self.assertEqual((await self._get_plane(payload, "mean")).status_code, 404)

    async def test_chart_plane_endpoint_404s_when_only_that_plane_was_evicted(self):
        """A partially-resident chart is a defined state, per statistic.

        The chart keeps scrubbing in every statistic still resident; the
        evicted one degrades through exactly the path an evicted mean already
        takes, with the axis still drawn from Postgres.
        """
        import shutil

        from tta_backend.infrastructure.settings import get_settings

        payload, _stack = self._frame_chart(planes=True)
        evicted = payload["frames"]["planes"]["max"]["_key"]
        shutil.rmtree(os.path.join(get_settings().frame_store_dir, evicted))

        self.assertEqual((await self._get_plane(payload, "max")).status_code, 404)
        self.assertEqual((await self._get_plane(payload, "min")).status_code, 200)
        self.assertEqual((await self._get_frames(payload)).status_code, 200)

    async def test_chart_plane_endpoint_404s_for_another_users_chart(self):
        """Ownership through ``_get_owned_chart``, the same as every other
        chart route. A new URL is a new place to forget it."""
        payload, _stack = self._frame_chart(planes=True)
        payload["user_id"] = "someone-else"

        response = await self._get_plane(payload, "max")

        self.assertEqual(response.status_code, 404)

    async def test_chart_plane_endpoint_refuses_an_unauthenticated_request(self):
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(
            transport=transport, base_url="http://testserver",
        ) as client:
            response = await client.get("/chart/chart-1/frames.max.f32.gz")

        self.assertEqual(response.status_code, 401)

    async def test_chart_plane_endpoint_does_not_block_the_event_loop(self):
        """The same offload the mean's route takes, for the same reason: the
        read hashes every byte it returns, so on a slow volume it would stall
        every other in-flight stream for the duration."""
        import asyncio
        import time

        payload, _stack = self._frame_chart(planes=True)
        real_read = self.api.frame_store.read_frames

        def slow_read(*args, **kwargs):
            time.sleep(0.5)
            return real_read(*args, **kwargs)

        tick_count = 0

        async def ticker():
            nonlocal tick_count
            for _ in range(15):
                await asyncio.sleep(0.03)
                tick_count += 1

        with patch.object(self.api.frame_store, "read_frames", slow_read):
            response, _ = await asyncio.gather(
                self._get_plane(payload, "max"), ticker(),
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(tick_count, 15)

    async def test_chart_overlay_endpoint_does_not_block_the_event_loop(self):
        """chart_overlay_png must not read the overlay PNG synchronously on
        the event loop — a slow disk (or a large overlay) would stall every
        other concurrent stream for the read's duration. Hermetic per the OpenHandleEventLoopOffloadTests
        pattern: only that a concurrent coroutine keeps making progress while
        a (patched-slow) read is in flight."""
        import asyncio
        import time

        payload = {
            "chart_id": "chart-1",
            "overlay": {"bounds": [0, 0, 1, 1], "_path": "/overlay/does-not-need-to-exist.png"},
            "user_id": self.user.id,
        }

        transport = self.httpx.ASGITransport(app=self.api.app)

        async def fake_get_chart(chart_id):
            return payload

        def slow_read_overlay(path):
            time.sleep(0.5)
            return b"\x89PNG\r\n\x1a\nSLOW"

        tick_count = 0

        async def ticker():
            nonlocal tick_count
            for _ in range(15):
                await asyncio.sleep(0.03)
                tick_count += 1

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api.chart_service, "get_chart", fake_get_chart), \
             patch.object(self.api.overlay_store, "read_overlay", slow_read_overlay):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response, _ = await asyncio.gather(
                    client.get("/chart/chart-1/overlay.png", headers=self.auth_headers),
                    ticker(),
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"\x89PNG\r\n\x1a\nSLOW")
        # ticker() needs ~0.45s (15 * 0.03s) of its own. If the 0.5s read ran
        # on the event loop it would starve the ticker down to a couple of
        # ticks in that window instead of the full 15.
        self.assertEqual(tick_count, 15)

    async def test_artifact_endpoints_return_paginated_rows_and_csv(self):
        from tta_backend.services.artifact_store import artifact_store

        ref = artifact_store.put_table(
            "EPA Summary",
            ["date", "value"],
            [{"date": "2024-01-01", "value": 10}, {"date": "2024-01-02", "value": 20}],
        )

        transport = self.httpx.ASGITransport(app=self.api.app)
        auth_patches = self._auth_patch()
        with auth_patches, \
             patch("tta_backend.services.artifact_store.artifact_repository.save_artifact", AsyncMock()), \
             patch("tta_backend.services.artifact_store.artifact_repository.delete_expired_unclaimed", AsyncMock()):
            await artifact_store.claim(ref.id, self.user.id, "thread-1")
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                page_response = await client.get(
                    f"/artifacts/{ref.id}?offset=1&limit=1",
                    headers=self.auth_headers,
                )
                csv_response = await client.get(f"/artifacts/{ref.id}/csv", headers=self.auth_headers)

        self.assertEqual(page_response.status_code, 200)
        self.assertEqual(page_response.json()["total_rows"], 2)
        self.assertEqual(page_response.json()["rows"], [{"date": "2024-01-02", "value": 20}])
        self.assertEqual(csv_response.status_code, 200)
        self.assertEqual(csv_response.headers["content-type"], "text/csv; charset=utf-8")
        self.assertIn("epa-summary.csv", csv_response.headers["content-disposition"])
        self.assertIn(b"2024-01-01,10", csv_response.content)

    async def test_protected_endpoints_require_authentication(self):
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            health = await client.get("/health")
            metrics = await client.get("/metrics")
            response = await client.get("/sessions")

        self.assertNotEqual(health.status_code, 401)
        self.assertEqual(metrics.status_code, 200)
        self.assertIn("http_requests_total", metrics.text)
        self.assertEqual(response.status_code, 401)

    async def test_auth_config_is_public_and_reflects_settings(self):
        """The one endpoint whose being public is load-bearing, not incidental.

        It is the only thing the app can call before anyone holds a token: the
        login screen needs it to construct a Supabase client at all. If a future
        edit drops it from PUBLIC_ENDPOINTS the middleware's fail-closed default
        answers 401, the login screen cannot render a login, and there is no way
        to authenticate out of it. That deadlock is what this pins.
        """
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/config/auth")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["supabase_url"], self.api.settings.supabase_url)
        self.assertEqual(body["supabase_publishable_key"], self.api.settings.supabase_publishable_key)
        # The frontend reads these exact names; a rename here is a silent
        # login failure there, so the key set is pinned rather than just probed.
        self.assertEqual(set(body), {"supabase_url", "supabase_publishable_key"})

    async def test_map_tiles_config_is_public_and_reflects_settings(self):
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/config/map-tiles")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        # The *resolved* URLs: comparing against the raw settings would pass
        # while serving a literal "{key}" to the browser, since the defaults
        # now carry the MAP_TILE_API_KEY placeholder.
        self.assertEqual(body["basemap_light_url"], self.api.settings.resolved_map_basemap_light_url)
        self.assertEqual(body["basemap_dark_url"], self.api.settings.resolved_map_basemap_dark_url)
        self.assertEqual(body["terrain_dem_url"], self.api.settings.resolved_map_terrain_dem_url)
        for url in (body["basemap_light_url"], body["basemap_dark_url"], body["terrain_dem_url"]):
            self.assertNotIn("{key}", url)
        self.assertEqual(body["basemap_attribution"], self.api.settings.map_basemap_attribution)
        self.assertEqual(body["terrain_attribution"], self.api.settings.map_terrain_attribution)

    async def test_health_reports_ok_when_dependencies_are_ready(self):
        transport = self.httpx.ASGITransport(app=self.api.app)

        async def healthy_db(timeout_seconds=2.0):
            return True, None

        with patch.object(self.api, "check_db_pool", healthy_db):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/health")

        self.assertEqual(response.status_code, 200)
        # earthdata_mcp_manager is never started in this test (lifespan
        # never runs), so it reports its initial "connecting" state.
        self.assertEqual(
            response.json(),
            {"status": "ok", "db": True, "agent": True, "earthdata_mcp": "connecting", "document_jobs": "off"},
        )

    async def test_health_reports_the_earthdata_mcp_connection_state(self):
        from types import SimpleNamespace

        transport = self.httpx.ASGITransport(app=self.api.app)

        async def healthy_db(timeout_seconds=2.0):
            return True, None

        self.api.app.state.earthdata_mcp_manager = SimpleNamespace(state="unavailable")
        self.addCleanup(setattr, self.api.app.state, "earthdata_mcp_manager", None)

        with patch.object(self.api, "check_db_pool", healthy_db):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/health")

        self.assertEqual(response.json()["earthdata_mcp"], "unavailable")

    async def test_health_reports_degraded_when_database_fails(self):
        transport = self.httpx.ASGITransport(app=self.api.app)

        async def unhealthy_db(timeout_seconds=2.0):
            return False, "connection refused"

        with patch.object(self.api, "check_db_pool", unhealthy_db):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                response = await client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertFalse(response.json()["db"])
        self.assertTrue(response.json()["agent"])
        self.assertEqual(response.json()["db_error"], "connection refused")

    async def test_metrics_endpoint_returns_prometheus_text(self):
        transport = self.httpx.ASGITransport(app=self.api.app)
        async with self.httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/plain", response.headers["content-type"])
        for name in [
            "http_requests_total",
            "http_request_duration_seconds",
            "harmony_fetch_duration_seconds",
            "harmony_timeouts_total",
            "cache_hits_total",
            "cache_misses_total",
            "db_pool_connections_active",
        ]:
            self.assertIn(name, response.text)

    async def test_a_chat_request_without_a_signed_in_user_is_refused_before_any_run(self):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        supervisor = PlaybackSupervisor(("text", "should not run"))
        self.api.app.state.agent = make_chat(supervisor, tmp.name)
        saved = AsyncMock()
        transport = self.httpx.ASGITransport(app=self.api.app)

        with self._auth_patch(), patch.object(self.api, "save_session_metadata_once", saved):
            async with self.httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                anonymous = await client.post("/chat", json={"message": "hi"})
                forged = await client.post("/chat", json={"message": "hi"}, headers={"Authorization": "Bearer not-a-token"})

        self.assertEqual((anonymous.status_code, forged.status_code), (401, 401))
        self.assertEqual(supervisor.messages, [])
        self.assertEqual(supervisor.contexts, [])
        saved.assert_not_awaited()

    async def test_chat_validation_happens_before_streaming(self):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        supervisor = PlaybackSupervisor(("text", "should not run"))
        self.api.app.state.agent = make_chat(supervisor, tmp.name)
        transport = self.httpx.ASGITransport(app=self.api.app)
        async def fake_save_session_metadata_once(thread_id, first_message, user_id):
            pass

        auth_patches = self._auth_patch()
        with auth_patches, \
             patch.object(self.api, "save_session_metadata_once", fake_save_session_metadata_once):
            async with self.httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                empty = await client.post("/chat", json={"message": ""}, headers=self.auth_headers)
                long_message = await client.post(
                    "/chat",
                    json={"message": "x" * 10001},
                    headers=self.auth_headers,
                )
                bad_thread = await client.post(
                    "/chat",
                    json={"message": "hi", "thread_id": "../bad"},
                    headers=self.auth_headers,
                )

        self.assertEqual(empty.status_code, 422)
        self.assertEqual(long_message.status_code, 422)
        self.assertEqual(bad_thread.status_code, 422)
        self.assertEqual(supervisor.messages, [])


if __name__ == "__main__":
    unittest.main()
