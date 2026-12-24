"""The NOAA station capabilities on the framework fakes, with a fake NCEI answering with captured replies."""
import asyncio
import datetime
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pandas as pd

from tta_backend.domain.weather import noaa_stations as noaa
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.capabilities.sources import noaa_stations
from tta_backend.harness.handles import Descriptor, HandleRecord
from tta_backend.harness.run_context import RunEnv
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.testing import FixedClock, make_run_context, make_run_env
from tta_backend.harness.trace import MAX_JSON_BYTES, FailureCategory, StepFailure, serialize_json

FIXTURES = Path(__file__).parent / "fixtures" / "noaa_stations"
NOW = datetime.datetime(2026, 12, 24, 12, 0, tzinfo=datetime.UTC)
NEWARK = "USW00014734"
HEATHROW = "UKI0000EGLL"
NEAR_NEWARK = {"lat": 40.73, "lon": -74.17}
FILES = {
    noaa.year_url(NEWARK, 2024): "USW00014734_2024-08-15.parquet",
    noaa.year_url(NEWARK, 2026): "USW00014734_2026-12-15.parquet",
    noaa.year_url(HEATHROW, 2024): "UKI0000EGLL_2024-01-01.parquet",
}


class FakeNcei:
    def __init__(self) -> None:
        self.status = 200
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, text="unavailable")
        url = str(request.url)
        if url == noaa.STATION_LIST_URL:
            return httpx.Response(200, content=(FIXTURES / "station-list.txt").read_bytes())
        if url.startswith(noaa.SEARCH_URL):
            asked = set(request.url.params["stations"].split(","))
            reply = json.loads((FIXTURES / "search.json").read_bytes())
            results = [e for e in reply["results"] if e["stations"][0]["id"] in asked]
            return httpx.Response(200, json={"count": len(results), "results": results})
        if url in FILES:
            return httpx.Response(200, content=(FIXTURES / FILES[url]).read_bytes())
        return httpx.Response(404, text="NoSuchKey")


class _Case(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.api = FakeNcei()
        self.find, self.hourly = noaa_stations.make_capabilities(self.api.transport, retry_delays=(0.0, 0.0))
        self.stores = memory_stores()
        context = make_run_context(stores=self.stores, clock=FixedClock(NOW))
        self.env: RunEnv = await make_run_env(tmp.name, context=context)

    async def mint(self, kind: str, data: Any, descriptor: Descriptor) -> HandleRecord:
        return await self.env.resolver.mint(
            user_id=self.env.context.identity.user_id, conversation_id="conv-1", kind=kind, data=data,
            descriptor=descriptor, operation="sources.areas.resolve", created_at=NOW,
        )

    async def area(self, bounds: tuple[float, float, float, float]) -> HandleRecord:
        west, south, east, north = bounds
        ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
        return await self.mint(
            "polygons",
            {"type": "FeatureCollection", "features": [
                {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {}},
            ]},
            Descriptor(summary="Newark", region={"name": "Newark", "bounds": list(bounds)}),
        )

    async def call(self, capability: Any, params: dict[str, Any]) -> Any:
        result = await invoke(self.env, capability, params)
        serialize_json(result.recorded(), "result")
        return result

    async def failure(self, capability: Any, params: dict[str, Any]) -> StepFailure:
        with self.assertRaises(StepFailure) as caught:
            await invoke(self.env, capability, params)
        return caught.exception

    async def frame(self, result: Any) -> pd.DataFrame:
        return await self.env.resolver.open("user-a", result.handle, result.kind)


class FindTests(_Case):
    async def test_stations_near_a_point_are_points_nearest_first_with_their_records(self):
        result = await self.call(self.find, NEAR_NEWARK)

        frame = await self.frame(result)
        self.assertEqual(result.kind, "points")
        self.assertEqual(result.product, noaa_stations.PRODUCT)
        self.assertEqual(frame["id"][0], NEWARK)
        self.assertEqual(list(frame["distance_km"]), sorted(frame["distance_km"]))
        self.assertEqual((frame["record_start"][0], frame["record_end"][0]), ("1938-01-01", "2026-12-16"))
        self.assertIn("wind_speed", frame["variables"][0])
        self.assertEqual(result.values["station_ids"], list(frame["id"]))
        # The London station is far outside the search, and Heathrow is never asked about.
        self.assertNotIn(HEATHROW, set(frame["id"]))
        self.assertEqual(result.values["files"][0]["source_url"], noaa.STATION_LIST_URL)
        self.assertTrue(result.values["files"][1]["search_url"].startswith(noaa.SEARCH_URL))

    async def test_only_stations_with_records_in_the_dates_are_listed(self):
        result = await self.call(self.find, {**NEAR_NEWARK, "start": "2024-08-15", "end": "2024-08-15"})

        ids = set((await self.frame(result))["id"])
        self.assertIn(NEWARK, ids)
        self.assertNotIn("USW00094706", ids)  # closed in 1940

    async def test_a_record_running_to_the_index_end_counts_for_the_latest_days(self):
        result = await self.call(self.find, {**NEAR_NEWARK, "start": "2026-12-22", "end": "2026-12-23"})

        self.assertIn(NEWARK, set((await self.frame(result))["id"]))

    async def test_stations_in_an_area_come_first(self):
        area = await self.area((-74.2, 40.66, -74.15, 40.7))

        result = await self.call(self.find, {"area": area.id, "limit": 3})

        frame = await self.frame(result)
        self.assertEqual((frame["id"][0], bool(frame["inside_area"][0])), (NEWARK, True))
        self.assertFalse(frame["inside_area"].all())
        self.assertTrue(any("outside the area's boundary" in d for d in result.disclosures))

    async def test_no_station_nearby_is_insufficient_evidence(self):
        result = await self.call(self.find, {"lat": -40.0, "lon": 100.0})

        self.assertEqual(result.status, "insufficient_evidence")

    async def test_an_unreachable_ncei_is_a_source_failure(self):
        self.api.status = 503

        failure = await self.failure(self.find, NEAR_NEWARK)

        self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)


class HourlyTests(_Case):
    async def hours(self, **params: Any) -> Any:
        return await self.call(self.hourly, {
            "stations": [NEWARK], "variable": "air_temperature", "start": "2024-08-15", "end": "2024-08-15", **params,
        })

    async def test_readings_are_a_series_in_the_shared_unit(self):
        result = await self.hours()

        frame = await self.frame(result)
        self.assertEqual((result.kind, result.unit, len(frame)), ("series", "degC", 24))
        self.assertEqual(set(frame["series"]), {NEWARK})
        # Observation times, all within the asked UTC day.
        self.assertEqual(
            (str(frame["time"].iloc[0]), str(frame["time"].iloc[-1])),
            ("2024-08-15 00:51:00+00:00", "2024-08-15 23:51:00+00:00"),
        )
        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual((record.descriptor.quantity, record.descriptor.product),
                         ("air_temperature", noaa_stations.PRODUCT))
        data = result.values["files"][1]
        self.assertEqual((data["data_files"], data["first_url"]), (1, noaa.year_url(NEWARK, 2024)))

    async def test_relative_humidity_is_disclosed_as_computed(self):
        result = await self.hours(variable="relative_humidity")

        self.assertIn(noaa_stations.RH_NOTE, result.disclosures)

    async def test_wind_direction_has_no_ordinary_mean(self):
        result = await self.hours(variable="wind_direction")

        self.assertNotIn("mean", result.summary)

    async def test_the_delay_is_disclosed_for_the_latest_days(self):
        result = await self.hours(start="2026-12-15", end="2026-12-24")

        self.assertTrue(any("2 to 3 days behind" in d and f"{NEWARK} 12-15 23:51" in d for d in result.disclosures))

    async def test_coverage_and_the_period_come_from_the_data(self):
        result = await self.hours(start="2024-08-10", end="2024-08-20")

        self.assertEqual(result.summary["hours_expected"], 264)
        self.assertEqual(result.summary["by_station"], {NEWARK: [24, "2024-08-15T00:51Z", "2024-08-15T23:51Z"]})
        self.assertTrue(any("Under 90% of the 264 hours" in d and NEWARK in d for d in result.disclosures))
        record = await self.stores.handles.get("user-a", result.handle)
        period = record.descriptor.period
        self.assertEqual((period.start, period.end), ("2024-08-15", "2024-08-15"))

    async def test_precipitation_with_hours_missing_reports_a_total_and_no_mean(self):
        result = await self.hours(variable="precipitation", end="2024-08-16")

        self.assertEqual(
            (result.summary["total_mm"], result.summary["hours_with_amount"], result.summary["hours_expected"]),
            (0.0, 24, 48),
        )
        self.assertNotIn("mean", result.summary)
        self.assertNotIn("min", result.summary)
        self.assertIn(noaa_stations.PARTIAL_NOTE, result.disclosures)

    async def test_complete_precipitation_keeps_its_mean(self):
        result = await self.hours(variable="precipitation")

        self.assertIn("mean", result.summary)
        self.assertNotIn(noaa_stations.PARTIAL_NOTE, result.disclosures)

    async def test_a_slow_ncei_ends_the_call(self):
        async def hang(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(30)
            return httpx.Response(200)

        find, hourly = noaa_stations.make_capabilities(httpx.MockTransport(hang))
        limits = {"BASE_DEADLINE_SECONDS": 0.05, "FILE_DEADLINE_SECONDS": 0.0, "FIND_DEADLINE_SECONDS": 0.05}
        with patch.multiple(noaa_stations, **limits):
            for capability, params in (
                (find, NEAR_NEWARK),
                (hourly, {"stations": [NEWARK], "variable": "wind_speed", "start": "2024-08-15", "end": "2024-08-15"}),
            ):
                failure = await self.failure(capability, params)
                self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)

    async def test_a_points_handle_names_the_stations_and_the_place(self):
        points = await self.mint(
            "points", pd.DataFrame([{"id": NEWARK, "name": "Newark", "lat": 40.68, "lon": -74.17}]),
            Descriptor(summary="Stations", region={"name": "Newark"}),
        )
        result = await self.hours(stations=None, points=points.id)

        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual(record.descriptor.region, {"monitors": [NEWARK], "name": "Newark"})

    async def test_stations_and_years_without_data_are_named(self):
        result = await self.hours(stations=[NEWARK, HEATHROW, "USW00000000"], start="2023-12-31", end="2024-08-15")

        self.assertEqual(set((await self.frame(result))["series"]), {NEWARK, HEATHROW})
        text = " ".join(result.disclosures)
        self.assertIn(f"{NEWARK} 2023", text)
        self.assertIn("left out: USW00000000", text)

    async def test_no_values_is_insufficient_evidence(self):
        result = await self.hours(start="2020-01-01", end="2020-01-02")

        self.assertEqual(result.status, "insufficient_evidence")

    async def test_ten_years_of_one_station_is_allowed_and_more_station_days_are_not(self):
        result = await self.hours(start="2016-08-20", end="2026-08-20")
        self.assertEqual(result.status, "done")

        failure = await self.failure(self.hourly, {
            "stations": [NEWARK, HEATHROW], "variable": "wind_speed", "start": "2016-01-01", "end": "2025-12-31",
        })
        self.assertEqual(failure.category, FailureCategory.REQUEST_TOO_LARGE)

    async def test_bad_requests_are_refused(self):
        for params in (
            {"stations": [f"USW000000{n:02d}" for n in range(11)]},
            {"stations": ["USW00000000"]},
            {"start": "2027-01-01", "end": "2027-01-02"},
        ):
            with self.subTest(params=params):
                failure = await self.failure(self.hourly, {
                    "stations": [NEWARK], "variable": "wind_speed", "start": "2024-08-15", "end": "2024-08-15", **params,
                })
                self.assertIn(failure.category, (FailureCategory.BAD_INPUT, FailureCategory.REQUEST_TOO_LARGE))

    async def test_a_result_with_every_disclosure_still_fits_its_record(self):
        ids = [NEWARK, HEATHROW, "USL000MHRN6", "USL000ROBN4", "USW00094706", "USI0000KJRB", "USW00000178",
               "USW00094741", "USC00363018", "USW00000000"]
        result = await self.hours(stations=ids, start="2023-12-31", end="2024-12-29", variable="wind_direction")

        self.assertLess(len(json.dumps(result.recorded())), MAX_JSON_BYTES)

    async def test_ten_stations_of_coverage_fit_the_record(self):
        ids = ["USW00014734", "USL000MHRN6", "USL000ROBN4", "USW00094706", "USI0000KJRB", "USW00000178",
               "USW00094741", "USC00363018", "UKI0000EGLL", "ACU55-00189"]
        with patch.dict(FILES, {noaa.year_url(i, 2024): "USW00014734_2024-08-15.parquet" for i in ids}):
            result = await self.hours(stations=ids, variable="precipitation", start="2024-08-01", end="2024-08-31")

        self.assertEqual(len(result.summary["by_station"]), 10)
        self.assertLess(len(json.dumps(result.recorded())), MAX_JSON_BYTES)


class RegistryTests(unittest.TestCase):
    def test_the_capabilities_are_registered_without_a_connector(self):
        registry = build_registry()
        for name in ("sources.noaa_stations.find", "sources.noaa_stations.hourly"):
            self.assertIsNone(registry.get(name).connector)

    def test_the_weather_facts_match_what_hourly_takes(self):
        self.assertEqual(noaa_stations.WEATHER_SOURCE.variables, noaa.VARIABLE_KEYS)


if __name__ == "__main__":
    unittest.main()
