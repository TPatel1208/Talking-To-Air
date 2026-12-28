"""A place lookup that failed is told apart from a place nobody knows, wherever lookups are used."""
from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from collections.abc import Iterator
from typing import Any
from unittest import mock

import httpx
import requests
from langchain_core.tools import StructuredTool

from tests.document_jobs_helpers import INPUTS, USER, Engine
from tta_backend.domain.errors import CATEGORY_CONTRACT, CATEGORY_PROVIDER_UNAVAILABLE, MCPToolError
from tta_backend.earthdata_mcp import workspace
from tta_backend.harness.capabilities.failures import SOURCE_CATEGORIES
from tta_backend.harness.capabilities.sources import areas
from tta_backend.harness.trace import FailureCategory
from tta_backend.harness.workflows.inputs import AREA_CAPABILITY, input_step_id
from tta_backend.services.admission import AdmissionOverloaded
from tta_backend.services.export_service import ExportService, _resolve_export_region, materialize_first_chunk
from tta_backend.services.harness_host import ResolverPlaces
from tta_backend.utils.plotting import GeocodingService, RegionResolver

FOUND = [{"lat": "41.35", "lon": "-72.08", "display_name": "Groton, Connecticut", "boundingbox": ["41", "42", "-73", "-72"]}]
REQUEST = httpx.Request("GET", "https://geocoder.test/search?q=secret-place")
OUTAGES: dict[str, Any] = {
    "no connection": httpx.ConnectTimeout("t/o"),
    "unavailable": httpx.Response(503, text="busy", request=REQUEST),
    "too many requests": httpx.Response(429, json=[], request=REQUEST),
    "not JSON": httpx.Response(200, text="<html>", request=REQUEST),
}
REFUSED = httpx.Response(403, text="blocked", request=REQUEST)


@contextlib.contextmanager
def answering(answer: Any) -> Iterator[list[str]]:
    """The geocoder's reply to every async lookup: a response, an error, or the places it found."""
    asked: list[str] = []

    async def get(self: Any, url: str, *, params: Any, headers: Any) -> httpx.Response:
        asked.append(params["q"])
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer, request=REQUEST)

    with mock.patch.object(httpx.AsyncClient, "get", get), \
            mock.patch.object(GeocodingService, "_reserve_throttle_slot", return_value=0.0):
        yield asked


def resolver() -> RegionResolver:
    return RegionResolver(GeocodingService())


class LookupTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_outage_is_raised_and_never_remembered(self) -> None:
        for name, outage in OUTAGES.items():
            with self.subTest(name):
                service = GeocodingService()
                with answering(outage), self.assertLogs("tta_backend.utils.plotting", "WARNING") as logs, \
                        self.assertRaises(MCPToolError) as caught:
                    await service.ageocode("Groton")
                self.assertEqual(caught.exception.category, CATEGORY_PROVIDER_UNAVAILABLE)
                self.assertNotIn("secret-place", "".join(logs.output) + str(caught.exception))
                with answering(FOUND):
                    found = await service.ageocode("Groton")
                assert found is not None
                self.assertEqual(found["display_name"], "Groton, Connecticut")

    async def test_a_refusal_of_the_application_is_an_error_for_the_operator(self) -> None:
        for status in (401, 403):
            with self.subTest(status), answering(httpx.Response(status, text="blocked", request=REQUEST)), \
                    self.assertLogs("tta_backend.utils.plotting", "ERROR") as logs, \
                    self.assertRaises(MCPToolError) as caught:
                await GeocodingService().ageocode("secret-place")
            self.assertEqual(caught.exception.category, CATEGORY_CONTRACT)
            said = "".join(logs.output)
            self.assertIn(str(status), said)
            for private in ("secret-place", "geocoder.test"):
                self.assertNotIn(private, said + str(caught.exception))

    async def test_a_place_nobody_knows_is_none(self) -> None:
        for answer in ([], httpx.Response(400, text="bad query", request=REQUEST)):
            with answering(answer):
                self.assertIsNone(await GeocodingService().ageocode("Nowhere"))

    def test_the_blocking_twin_agrees(self) -> None:
        def response(status: int, body: bytes) -> requests.Response:
            made = requests.Response()
            made.status_code, made._content = status, body
            return made

        service = GeocodingService()
        for answer in (requests.ConnectionError("down"), response(503, b"[]"), response(200, b"<html>")):
            with mock.patch("tta_backend.utils.plotting.requests.get", side_effect=[answer]), \
                    mock.patch.object(service, "_reserve_throttle_slot", return_value=0.0), \
                    self.assertRaises(MCPToolError) as caught:
                service.geocode("Groton")
            self.assertEqual(caught.exception.category, CATEGORY_PROVIDER_UNAVAILABLE)
        with mock.patch("tta_backend.utils.plotting.requests.get", side_effect=[response(403, b"")]), \
                mock.patch.object(service, "_reserve_throttle_slot", return_value=0.0), \
                self.assertRaises(MCPToolError) as caught:
            service.geocode("Groton")
        self.assertEqual(caught.exception.category, CATEGORY_CONTRACT)
        for answer in (response(200, b"[]"), response(400, b"")):
            with mock.patch("tta_backend.utils.plotting.requests.get", side_effect=[answer]), \
                    mock.patch.object(service, "_reserve_throttle_slot", return_value=0.0):
                self.assertIsNone(service.geocode("Nowhere"))


class CallerTests(unittest.IsolatedAsyncioTestCase):
    async def test_places_and_distances_around_them_pass_the_outage_on(self) -> None:
        places = ResolverPlaces(resolver())
        for wording in ("Groton", "within 50 km of Groton"):
            for answer, category in ((OUTAGES["no connection"], CATEGORY_PROVIDER_UNAVAILABLE), (REFUSED, CATEGORY_CONTRACT)):
                with self.subTest(wording, category=category), answering(answer) as asked:
                    with self.assertRaises(MCPToolError) as caught:
                        await places.resolve(wording)
                    self.assertEqual(caught.exception.category, category)
                    self.assertEqual(asked, ["Groton"] if wording == "Groton" else ["groton"])
        with answering(OUTAGES["no connection"]) as asked:
            # Neither needs the geocoder.
            self.assertIsNotNone(await places.resolve("NY + NJ"))
            self.assertIsNotNone(await places.resolve("New Jersey"))
        self.assertEqual(asked, [])

    async def test_an_export_goes_on_without_a_plain_region_but_not_without_a_distance(self) -> None:
        for answer, category in ((OUTAGES["no connection"], CATEGORY_PROVIDER_UNAVAILABLE), (REFUSED, CATEGORY_CONTRACT)):
            with self.subTest(category), answering(answer), \
                    mock.patch("tta_backend.utils.plotting.get_geocoding_service", return_value=GeocodingService()):
                self.assertIsNone(await _resolve_export_region("Groton"))
                with self.assertRaises(MCPToolError) as caught:
                    await _resolve_export_region("Within 50 km of Groton")
                self.assertEqual(caught.exception.category, category)

    async def test_an_export_around_an_unchecked_place_is_refused_before_anything_is_sent(self) -> None:
        distance = {"type": "heatmap", "region_name": "within 50 km of Groton", "source_handles": ["h"]}
        plain = {**distance, "region_name": "New Jersey"}
        service = ExportService()
        sent: list[Any] = []

        async def rows(panel: Any, *_: Any) -> Any:
            sent.append(panel)
            for _n in range(20_000):
                yield ["a row"]

        for export in (distance, {"type": "heatmap_multi", "panels": [plain, distance]}):
            with self.subTest(export["type"]), answering(OUTAGES["no connection"]), \
                    mock.patch("tta_backend.utils.plotting.get_geocoding_service", return_value=GeocodingService()), \
                    mock.patch("tta_backend.services.open_handle.open_handle", mock.AsyncMock()), \
                    mock.patch.object(service, "_narrow_data_array") as narrowed:
                if export["type"] == "heatmap_multi":
                    with mock.patch.object(service, "_iter_heatmap_csv_rows", rows), \
                            self.assertRaises(MCPToolError) as caught:
                        await materialize_first_chunk(service.iter_chart_csv_chunks({"export": export}, {}))
                else:
                    with self.assertRaises(MCPToolError) as caught:
                        await materialize_first_chunk(service.iter_chart_csv_chunks({"export": export}, {}))
                    with self.assertRaises(MCPToolError):
                        await service.build_chart_png({"export": export}, {})
                self.assertEqual(caught.exception.category, CATEGORY_PROVIDER_UNAVAILABLE)
                self.assertEqual((sent, narrowed.call_count), ([], 0))

    async def test_the_retrieval_area_tool_answers_with_the_outage(self) -> None:
        sent: list[str] = []

        async def define(location: str) -> str:
            sent.append(location)
            return "{}"

        tool = StructuredTool.from_function(coroutine=define, name="define_area_of_interest", description="Define.")
        with answering(OUTAGES["no connection"]), \
                mock.patch.object(workspace, "_region_resolver", return_value=resolver()):
            answer = await workspace.region_aware_area_of_interest(tool).ainvoke({"location": "within 50 km of Groton"})
        self.assertEqual((json.loads(answer)["error"]["category"], sent), (CATEGORY_PROVIDER_UNAVAILABLE, []))


class RunTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = Engine(tmp.name)

    async def ended(self, places: Any, area: str = "Groton") -> tuple[str, str | None, Any]:
        """How a run whose area ``places`` looks up ends: its status, its reason and its last entry."""
        engine = self.engine
        context, ports = engine.chat.quiet_context("conv", USER)

        async def build_env(context: Any, run_id: str) -> Any:
            env = await ports.build_env(context, run_id)
            object.__setattr__(env, "places", places)
            return env

        assert engine.chat.runner is not None
        result = await engine.chat.runner.start(context, build_env, "fetch", 1, {**INPUTS, "area": area})
        return result.status, result.reason, (await engine.stores.traces.entries(USER, result.trace_id))[-1]

    async def test_a_run_ended_by_an_outage_is_told_apart_by_its_last_entry(self) -> None:
        with answering(OUTAGES["no connection"]):
            status, reason, entry = await self.ended(ResolverPlaces(resolver()))
        self.assertEqual(status, "failed")
        self.assertEqual(reason, SOURCE_CATEGORIES[CATEGORY_PROVIDER_UNAVAILABLE][1].format(name=areas.resolve.name))
        self.assertEqual(
            (entry.kind, entry.capability, entry.step, entry.status, entry.failure_category),
            ("use", AREA_CAPABILITY, input_step_id("area"), "failed", FailureCategory.SOURCE_UNAVAILABLE),
        )

    async def test_a_refusal_of_the_application_is_no_source_to_wait_for(self) -> None:
        for wording in ("Groton", "within 50 km of Groton"):
            with self.subTest(wording), answering(REFUSED):
                status, _reason, entry = await self.ended(ResolverPlaces(resolver()), wording)
            self.assertEqual((status, entry.failure_category), ("failed", FailureCategory.INTERNAL_ERROR))

    async def test_a_place_nobody_knows_is_asked_about(self) -> None:
        with answering([]):
            status, reason, entry = await self.ended(ResolverPlaces(resolver()))
        self.assertEqual((status, entry.status, entry.failure_category), ("needs_input", "waiting", None))
        self.assertIn("could not be found", reason or "")

    async def test_a_busy_server_is_a_source_to_wait_for(self) -> None:
        busy = mock.AsyncMock(side_effect=AdmissionOverloaded("2 heavy requests are running"))
        status, reason, entry = await self.ended(mock.Mock(resolve=busy))
        self.assertEqual((status, entry.failure_category), ("failed", FailureCategory.SOURCE_UNAVAILABLE))
        self.assertIn("busy with other work", reason or "")
        self.assertNotIn("heavy requests", reason or "")


if __name__ == "__main__":
    unittest.main()
