"""sources.spc.upper_air_chart and its workflow, on a fake HTTP transport; no network."""
import datetime
import io
import tempfile
import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
from PIL import Image

from tests.test_harness_workflow_packs_run import PackRun
from tta_backend.documents.artifacts import describe
from tta_backend.documents.captions import lineage
from tta_backend.documents.print_figures import figure_kind, print_png
from tta_backend.domain.weather import spc as archive
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.sources import spc
from tta_backend.harness.supervisor.answer import data_sources
from tta_backend.harness.testing import FixedClock, make_run_context, make_run_env
from tta_backend.harness.trace import FailureCategory, StepFailure
from tta_backend.services.payload_figures import figure_png

NOW = datetime.datetime(2026, 1, 1, 6, tzinfo=datetime.UTC)
WHEN = "June 25, 2023, 12:00 UTC"
PIXELS = np.zeros((60, 80, 3), dtype=np.uint8) + 230
PIXELS[10:20, 10:40] = (255, 0, 0)


def gif(**options: Any) -> bytes:
    out = io.BytesIO()
    Image.fromarray(PIXELS).quantize(2).save(out, format="GIF", **options)
    return out.getvalue()


class UpperAirChartTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = await make_run_env(tmp.name, context=make_run_context(clock=FixedClock(NOW)))
        self.stored: Any = self.env.context.artifacts.stored  # type: ignore[attr-defined]
        self.urls: list[str] = []
        sleep = patch.object(archive.asyncio, "sleep", AsyncMock())
        sleep.start()
        self.addCleanup(sleep.stop)

    async def ask(self, reply: httpx.Response | None = None, **params: Any) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            self.urls.append(str(request.url))
            return reply or httpx.Response(200, content=gif(), headers={"content-type": "image/gif"})

        return await invoke(self.env, spc.make_upper_air_chart(httpx.MockTransport(handler)), {"date": "2023-06-25", **params})

    async def failure(self, reply: httpx.Response | None = None, **params: Any) -> FailureCategory:
        with self.assertRaises(StepFailure) as caught:
            await self.ask(reply, **params)
        self.assertEqual(self.stored, {})
        return caught.exception.category

    async def test_the_chart_is_stored_with_its_time_and_unchanged_pixels(self) -> None:
        result = await self.ask()
        self.assertEqual(self.urls, ["https://www.spc.noaa.gov/obswx/maps/850_230625_12.gif"])
        self.assertEqual((result.status, result.kind, result.values["valid_time"]), ("done", "table", WHEN))
        payload = self.stored[result.charts[0]]
        self.assertEqual((payload["type"], payload["valid_time"]), ("weather_chart", "2023-06-25T12:00Z"))
        self.assertEqual(payload["provenance"]["source_handles"], [result.handle])
        for drawn in (await figure_png(payload), await print_png(payload), await print_png(payload, width_in=3.15)):
            assert drawn is not None
            np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(drawn)).convert("RGB")), PIXELS)

    async def test_the_00_utc_chart_is_its_own_file(self) -> None:
        result = await self.ask(hour="00")
        self.assertTrue(self.urls[0].endswith("850_230625_00.gif"))
        self.assertIn("00:00 UTC", self.stored[result.charts[0]]["title"])

    async def test_a_report_can_print_it_with_a_caption(self) -> None:
        payload = self.stored[(await self.ask()).charts[0]]
        self.assertEqual(figure_kind(payload), "weather_chart")
        self.assertIn("c1", describe(["c1"], {"c1": payload}, {}))
        self.assertEqual(
            lineage([payload], area=None),
            "850 mb heights, temperature, dew point and wind from weather balloons at 12:00 UTC, June 25, 2023. "
            "Source: NOAA SPC upper-air charts.",
        )
        self.assertIsNone(await print_png({**payload, "image": None}))

    async def test_an_older_chart_that_names_a_transparent_colour_is_read(self) -> None:
        content = gif(transparency=0)
        self.assertIn("transparency", Image.open(io.BytesIO(content)).info)
        picture = Image.open(io.BytesIO(archive.as_png(content)))
        self.assertNotIn("transparency", picture.info)
        np.testing.assert_array_equal(np.asarray(picture.convert("RGB")), PIXELS)

    async def test_a_time_with_no_chart_is_no_evidence(self) -> None:
        result = await self.ask(httpx.Response(404))
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIn(WHEN, result.reason)
        self.assertEqual((len(self.urls), self.stored), (1, {}))

    async def test_a_bad_or_future_time_is_refused(self) -> None:
        for params in ({"date": "June 25"}, {"date": "20230625"}, {"date": "2026-01-01"}, {"date": "2026-01-02", "hour": "00"}, {"hour": "18"}):
            with self.subTest(params):
                self.assertEqual(await self.failure(**params), FailureCategory.BAD_INPUT)
        self.assertEqual(self.urls, [])
        self.assertEqual((await self.ask(date="2026-01-01", hour="00")).status, "done")

    async def test_a_reply_that_is_not_a_chart_fails(self) -> None:
        for content in (b"<html>moved</html>", gif()[:40], b"0" * (archive.MAX_BYTES + 1)):
            self.assertEqual(await self.failure(httpx.Response(200, content=content)), FailureCategory.INTERNAL_ERROR)

    async def test_an_outage_is_retried_then_reported(self) -> None:
        self.assertEqual(await self.failure(httpx.Response(503)), FailureCategory.SOURCE_UNAVAILABLE)
        self.assertEqual(len(self.urls), 3)


class SpcWorkflowRuns(PackRun):
    async def test_the_chart_is_the_figure_and_its_time_a_finding(self) -> None:
        chart = archive.Chart(png=archive.as_png(gif()), source_url="https://spc.test/chart.gif")
        with patch.object(spc, "fetch_chart", AsyncMock(return_value=chart)) as fetched:
            result, _ = await self.run_workflow("spc-upper-air-chart", {"date": "2023-06-25"})
        self.assertEqual(fetched.await_args.args, (datetime.datetime(2023, 6, 25, 12, tzinfo=datetime.UTC),))
        self.assert_charts_stored(result)
        self.assertEqual([(f.name, f.value) for f in result.findings], [("chart_valid_time", WHEN)])
        self.assertEqual(await data_sources(self.f.stores.handles, "user-a", [result]), [spc.PRODUCT])


if __name__ == "__main__":
    unittest.main()
