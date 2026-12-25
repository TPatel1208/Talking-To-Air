"""sources.imagery.true_color on the framework fakes and a fake HTTP transport; no network."""
import datetime
import io
import tempfile
import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
from PIL import Image as Pillow

from tta_backend.documents.artifacts import describe
from tta_backend.domain.imagery import gibs
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.sources import imagery
from tta_backend.harness.handles import Descriptor
from tta_backend.harness.testing import MemoryArtifacts, make_run_context, make_run_env
from tta_backend.harness.trace import FailureCategory, StepFailure
from tta_backend.services import overlay_store
from tta_backend.services.payload_figures import figure_png

NOW = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
BOUNDS = [-80.0, 38.0, -72.0, 44.0]


def png(width: int, height: int, *, black: float = 0.0) -> bytes:
    pixels = np.full((height, width, 3), 120, dtype=np.uint8)
    pixels[: round(height * black)] = 0
    out = io.BytesIO()
    Pillow.fromarray(pixels).save(out, format="PNG")
    return out.getvalue()


async def gibs_image(satellite: Any, day: Any, bounds: Any, **_: Any) -> gibs.Image:
    return gibs.Image(png=png(64, 64), bounds=bounds, width=64, height=64, missing=0.0, source_url="https://gibs.test/image")


class FrameTests(unittest.TestCase):
    def test_a_city_is_shown_with_its_surroundings(self) -> None:
        west, south, east, north = gibs.frame((-74.05, 40.68, -73.90, 40.88))
        self.assertAlmostEqual(east - west, 1.0)
        self.assertAlmostEqual(north - south, 1.0)

    def test_the_frame_stays_on_the_map(self) -> None:
        self.assertEqual(gibs.frame((-180, -90, 180, 90)), (-180.0, -85.0, 180.0, 85.0))

    def test_the_request_is_bounded_and_no_finer_than_the_imagery(self) -> None:
        satellite, day = gibs.SATELLITES["viirs_noaa20"], datetime.date(2023, 6, 7)
        _, width, height = gibs.image_request(satellite, day, (-180, -85, 180, 85))
        self.assertLessEqual(max(width, height), gibs.MAX_SIDE_PX)
        _, width, _ = gibs.image_request(satellite, day, (-75, 40, -74, 41))
        self.assertEqual(width, round(111_319.49 / 250))

    def test_the_default_satellite_follows_the_date(self) -> None:
        chosen = [gibs.default_satellite(datetime.date(y, 1, 10)) for y in (1999, 2010, 2017, 2023)]
        self.assertEqual(chosen, [None, "modis_terra", "viirs_snpp", "viirs_noaa20"])


class TrueColorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = await make_run_env(tmp.name, context=make_run_context())
        self.artifacts: Any = self.env.context.artifacts
        self.requests: list[httpx.Request] = []
        sleep = patch.object(gibs.asyncio, "sleep", AsyncMock())
        sleep.start()
        self.addCleanup(sleep.stop)
        footprint = {"type": "Polygon", "coordinates": [[[-80, 38], [-80, 44], [-72, 44], [-72, 38], [-80, 38]]]}
        area = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind="polygons",
            data={"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": footprint, "properties": {}}]},
            descriptor=Descriptor(summary="An area", region={"name": "Testland", "bounds": BOUNDS}),
            operation="test.seed", created_at=NOW,
        )
        self.area = area.id

    async def ask(self, date: str = "2023-06-07", *, black: float = 0.0, reply: Any = None, **params: Any) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if reply is not None:
                return reply(request)
            query = request.url.params
            content = png(int(query["WIDTH"]), int(query["HEIGHT"]), black=black)
            return httpx.Response(200, content=content, headers={"content-type": "image/png"})

        capability = imagery.make_true_color(httpx.MockTransport(handler))
        return await invoke(self.env, capability, {"area": self.area, "date": date, **params})

    async def failure(self, **kwargs: Any) -> StepFailure:
        with self.assertRaises(StepFailure) as caught:
            await self.ask(**kwargs)
        return caught.exception

    async def test_the_image_is_stored_as_a_chart(self) -> None:
        result = await self.ask()
        self.assertEqual((result.status, result.handle), ("done", None))
        [chart_id] = result.charts
        chart = self.artifacts.stored[chart_id]
        self.assertEqual(chart["type"], "satellite_image")
        self.assertEqual(chart["title"], "NOAA-20 VIIRS true-color image, Testland, June 7, 2023")
        self.assertEqual(chart["overlay"]["url"], f"/chart/{chart_id}/overlay.png")
        self.assertIn("png", self.artifacts.overlays[chart["overlay"]["_path"]])
        self.assertEqual(chart["provenance"]["source_url"], str(self.requests[0].url))
        query = self.requests[0].url.params
        self.assertEqual((query["TIME"], query["SRS"]), ("2023-06-07", "EPSG:3857"))
        self.assertIn(imagery.NOT_ANALYSED, result.disclosures)

    async def test_a_named_satellite_is_used(self) -> None:
        await self.ask(satellite="modis_aqua")
        self.assertEqual(self.requests[0].url.params["LAYERS"], "MODIS_Aqua_CorrectedReflectance_TrueColor")

    async def test_an_all_black_reply_is_no_image(self) -> None:
        result = await self.ask(black=1.0)
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIn("NOAA-20 VIIRS", result.reason)
        self.assertEqual(self.artifacts.stored, {})

    async def test_a_partly_black_image_says_so(self) -> None:
        result = await self.ask(black=0.25)
        self.assertEqual(result.status, "done")
        self.assertIn(imagery.GAPS.format(percent=25), result.disclosures)

    async def test_a_date_before_the_imagery_asks_nothing_of_gibs(self) -> None:
        for params in ({"date": "1999-06-07"}, {"date": "2015-06-07", "satellite": "viirs_noaa20"}):
            self.assertEqual((await self.ask(**params)).status, "insufficient_evidence")
        self.assertEqual(self.requests, [])

    async def test_a_bad_or_future_date_is_refused(self) -> None:
        for date in ("June 7", "20230607", "2999-01-01"):
            self.assertEqual((await self.failure(date=date)).category, FailureCategory.BAD_INPUT)
        self.assertEqual(self.requests, [])

    async def test_an_error_sent_as_200_is_not_an_image(self) -> None:
        error = await self.failure(reply=lambda _: httpx.Response(200, text="<ServiceException/>", headers={"content-type": "application/xml"}))
        self.assertEqual(error.category, FailureCategory.INTERNAL_ERROR)

    async def test_an_outage_is_retried_then_reported(self) -> None:
        error = await self.failure(reply=lambda _: httpx.Response(503))
        self.assertEqual(error.category, FailureCategory.SOURCE_UNAVAILABLE)
        self.assertEqual(len(self.requests), 3)

    async def test_an_image_that_was_not_stored_fails(self) -> None:
        with patch.object(MemoryArtifacts, "store_image", return_value={}):
            self.assertEqual((await self.failure()).category, FailureCategory.INTERNAL_ERROR)
        self.assertEqual(self.artifacts.stored, {})

    async def test_a_result_download_holds_the_stored_image(self) -> None:
        with tempfile.TemporaryDirectory() as root, patch.object(overlay_store, "_store_root", return_value=root):
            path = overlay_store.write_overlay(png(8, 8))
            self.assertEqual(await figure_png({"type": "satellite_image", "overlay": {"_path": path}}), png(8, 8))
            self.assertIsNone(await figure_png({"type": "satellite_image", "overlay": {}}))

    def test_a_document_is_not_offered_the_image(self) -> None:
        self.assertEqual(describe(["c1"], {"c1": {"type": "satellite_image", "title": "An image"}}, {}), {})


if __name__ == "__main__":
    unittest.main()
