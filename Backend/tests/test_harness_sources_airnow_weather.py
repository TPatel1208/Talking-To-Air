"""The AirNow weather capabilities on the framework fakes: cut-down real hourly
files and site list in a temporary store directory."""
import datetime
import tempfile
import unittest
from pathlib import Path
from typing import Any

import httpx

from tta_backend.datasets.registry import load_registry
from tta_backend.domain.monitors import airnow_files
from tta_backend.domain.monitors.airnow_files import AirNowFileStore
from tta_backend.domain.weather import airnow as weather
from tta_backend.domain.weather.variables import VARIABLES
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.sources import airnow_weather
from tta_backend.harness.knowledge import load_notes
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.testing import FixedClock, make_run_context, make_run_env
from tta_backend.harness.trace import FailureCategory, StepFailure

FIXTURES = Path(__file__).parent / "fixtures" / "airnow"
PACKS = Path(__file__).resolve().parent.parent / "packs"
SITES = (FIXTURES / "Monitoring_Site_Locations_V2_weather.dat").read_bytes()
NOW = datetime.datetime(2026, 12, 24, 5, 30, tzinfo=datetime.UTC)
DAY = "2026-12-23"
BAYONNE, ELIZABETH, FORT_LEE = "34-017-0006", "34-039-0004", "34-003-0010"
GREENWICH, NEW_HAVEN = "09-001-0017", "09-009-0027"
NEWARK = {"lat": 40.7357, "lon": -74.1724}


def hour(n: int, day: int = 23) -> datetime.datetime:
    return datetime.datetime(2026, 12, day, n, tzinfo=datetime.UTC)


class FakeFiles:
    def __init__(self) -> None:
        self.files = {airnow_files.SITE_LIST_URL: SITES}
        for n in (12, 13):
            self.files[airnow_files.hourly_url(hour(n))] = (FIXTURES / f"HourlyData_20261223{n}_nj.dat").read_bytes()
        self.failures: dict[str, int] = {}
        self.requests: list[str] = []
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if url in self.failures:
            return httpx.Response(self.failures[url])
        if url not in self.files:
            return httpx.Response(404)
        return httpx.Response(200, content=self.files[url], headers={"Last-Modified": "Wed, 23 Dec 2026 20:00:00 GMT"})

    def hourly_requests(self) -> list[str]:
        return [url for url in self.requests if "HourlyData" in url]


class AirNowWeatherTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.files = FakeFiles()
        self.store = AirNowFileStore(
            Path(self._tmp.name) / "store", max_bytes=10**9, transport=self.files.transport, clock=lambda: NOW,
            retry_delays=(0.0, 0.0),
        )
        self.find, self.hourly = airnow_weather.make_capabilities(self.store)
        context = make_run_context(stores=memory_stores(), clock=FixedClock(NOW))
        self.env = await make_run_env(self._tmp.name, context=context)

    async def call(self, capability: Any, params: dict[str, Any]) -> Any:
        return await invoke(self.env, capability, params)

    async def read(self, variable: str, monitors: list[str], **extra: Any) -> Any:
        return await self.call(
            self.hourly, {"variable": variable, "monitors": monitors, "start": DAY, "end": DAY, **extra},
        )

    async def frame(self, result: Any, kind: str) -> Any:
        return await self.env.resolver.open(self.env.context.identity.user_id, result.handle, kind)

    async def descriptor(self, result: Any) -> Any:
        record = await self.env.context.storage.handles.get(self.env.context.identity.user_id, result.handle)
        return record.descriptor

    async def test_find_lists_the_monitors_reporting_the_variable_nearest_first(self) -> None:
        result = await self.call(self.find, {"variable": "wind_speed", **NEWARK})
        self.assertEqual(result.values["monitor_ids"], [BAYONNE, ELIZABETH, FORT_LEE, GREENWICH, NEW_HAVEN])
        frame = await self.frame(result, "points")
        self.assertEqual(list(frame["parameters"]), ["WS", "WS", "WS", "RWS", "RWS"])
        descriptor = await self.descriptor(result)
        self.assertEqual((descriptor.quantity, descriptor.product), ("wind_speed", "AirNow weather"))
        self.assertIn(airnow_weather.PRELIMINARY, result.disclosures)
        self.assertIn(airnow_weather.SITING, result.disclosures)
        self.assertEqual(self.files.hourly_requests(), [])

    async def test_find_reports_no_monitors(self) -> None:
        result = await self.call(self.find, {"variable": "solar_radiation", "lat": 0.0, "lon": 0.0})
        self.assertEqual(result.status, "insufficient_evidence")

    async def test_the_points_handle_reads_one_series_line_per_monitor_in_utc(self) -> None:
        found = await self.call(self.find, {"variable": "air_temperature", "limit": 3, **NEWARK})
        result = await self.call(
            self.hourly, {"variable": "air_temperature", "points": found.handle, "start": DAY, "end": DAY},
        )
        frame = await self.frame(result, "series")
        self.assertEqual(sorted(set(frame["series"])), sorted([BAYONNE, ELIZABETH, FORT_LEE]))
        self.assertEqual(len(frame), 6)
        first = frame[frame["series"] == BAYONNE].iloc[0]
        self.assertEqual((first["time"].isoformat(), first["value"]), ("2026-12-23T12:00:00+00:00", 6.1))
        descriptor = await self.descriptor(result)
        self.assertEqual((descriptor.quantity, descriptor.unit, descriptor.product), ("air_temperature", "degC", "AirNow weather"))
        self.assertIn(airnow_weather.PRELIMINARY, result.disclosures)
        self.assertEqual(result.values["files"][-1]["hourly_files"], 2)
        self.assertIn("AirNow has no hourly file yet, or none at all, for 22 of the 24 hours asked for.",
                      result.disclosures)

    async def test_each_hour_is_fetched_and_parsed_once_for_every_monitor_and_variable(self) -> None:
        await self.read("air_temperature", [BAYONNE, ELIZABETH, FORT_LEE])
        parsed = dict(self.store._parsed_hourly)
        await self.read("wind_speed", [BAYONNE])
        fetched = [url for url in self.files.hourly_requests() if url.endswith(("12.dat", "13.dat"))]
        self.assertEqual(len(fetched), 2)
        for relpath, rows in parsed.items():
            self.assertIs(self.store._parsed_hourly[relpath], rows)

    async def test_resultant_wind_in_knots_is_converted_and_disclosed(self) -> None:
        result = await self.read("wind_speed", [BAYONNE, GREENWICH])
        frame = await self.frame(result, "series")
        self.assertEqual(frame[frame["series"] == GREENWICH]["value"].iloc[0], round(0.8 * 1852 / 3600, 4))
        self.assertEqual(frame[frame["series"] == BAYONNE]["value"].iloc[0], 2.2)
        [note] = [d for d in result.disclosures if "RWS" in d]
        self.assertIn(GREENWICH, note)
        self.assertNotIn(BAYONNE, note)

    async def test_wind_direction_has_no_ordinary_mean(self) -> None:
        result = await self.read("wind_direction", [BAYONNE, NEW_HAVEN])
        self.assertNotIn("mean", result.summary)
        self.assertEqual(result.summary["monitors"], 2)

    async def test_a_monitor_without_the_variable_is_named(self) -> None:
        result = await self.read("dew_point", [NEW_HAVEN, BAYONNE])
        self.assertEqual(result.values["monitor_ids"], [NEW_HAVEN])
        self.assertIn(f"No dew point readings for monitors: {BAYONNE}.", result.disclosures)
        empty = await self.read("dew_point", [BAYONNE])
        self.assertEqual(empty.status, "insufficient_evidence")

    async def test_fill_values_and_unknown_units_are_left_out(self) -> None:
        url = airnow_files.hourly_url(hour(13))
        self.files.files[url] = (
            self.files.files[url]
            .replace(b"Bayonne|-5|TEMP|C|", b"Bayonne|-5|TEMP|F|")
            .replace(b"Elizabeth Trailer|-5|TEMP|C|", b"Elizabeth Trailer|-5|TEMP|C|-7999|x\n#|x|")
        )
        result = await self.read("air_temperature", [BAYONNE, ELIZABETH])
        frame = await self.frame(result, "series")
        self.assertEqual([t.hour for t in frame["time"]], [12, 12])
        self.assertIn(airnow_weather.UNITS_LEFT_OUT.format(n=1, unit="degC"), result.disclosures)
        self.assertIn(airnow_weather.IMPLAUSIBLE.format(n=1), result.disclosures)

    async def test_hours_not_over_yet_are_not_asked_for(self) -> None:
        result = await self.call(
            self.hourly,
            {"variable": "air_temperature", "monitors": [BAYONNE], "start": DAY, "end": "2026-12-24"},
        )
        self.assertEqual(len(self.files.hourly_requests()), 29)
        self.assertIn(airnow_weather.NOT_YET.format(hour="2026-12-24 05:00"), result.disclosures)

    async def test_limits_and_bad_requests(self) -> None:
        for params, category in (
            ({"start": "2026-12-20", "end": DAY}, FailureCategory.REQUEST_TOO_LARGE),
            ({"start": "2026-12-25", "end": "2026-12-25"}, FailureCategory.BAD_INPUT),
            ({"monitors": ["99-999-9999"]}, FailureCategory.BAD_INPUT),
        ):
            with self.subTest(params=params), self.assertRaises(StepFailure) as caught:
                await self.call(
                    self.hourly,
                    {"variable": "wind_speed", "monitors": [BAYONNE], "start": DAY, "end": DAY, **params},
                )
            self.assertEqual(caught.exception.category, category)
        self.assertEqual(self.files.hourly_requests(), [])

    async def test_an_unreachable_file_fails_the_call(self) -> None:
        self.files.failures.update({airnow_files.hourly_url(hour(n)): 500 for n in range(24)})
        with self.assertRaises(StepFailure) as caught:
            await self.read("wind_speed", [BAYONNE])
        self.assertEqual(caught.exception.category, FailureCategory.SOURCE_UNAVAILABLE)
        # Only the files already being asked for are tried, each with its retries.
        self.assertLessEqual(len(self.files.hourly_requests()), 12)


class AirNowWeatherFactsTest(unittest.TestCase):
    def test_every_variable_is_shared_and_has_a_range(self) -> None:
        self.assertEqual(airnow_weather.WEATHER_SOURCE.variables, tuple(weather.PARAMETERS))
        self.assertTrue(set(weather.PARAMETERS) <= set(VARIABLES))
        self.assertEqual(set(weather.PARAMETERS), set(weather.VALID_RANGES))

    def test_the_note_applies_to_weather_results_only(self) -> None:
        notes = load_notes(PACKS, load_registry())
        self.assertIn("airnow-weather", [n.id for n in notes.notes_for(datasets=["AirNow weather"])])
        for others in ({"datasets": ["AirNow"]}, {"datasets": ["NOAA HRRR"], "quantities": ["wind_speed"]}):
            self.assertNotIn("airnow-weather", [n.id for n in notes.notes_for(**others)])


if __name__ == "__main__":
    unittest.main()
