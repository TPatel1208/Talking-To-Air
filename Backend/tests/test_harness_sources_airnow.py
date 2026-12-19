"""The AirNow capabilities on the framework fakes: the captured files in a temporary
store directory, and a fake /aq/data/ service answering with captured replies."""
import dataclasses
import datetime
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx

from tta_backend.datasets.registry import load_registry
from tta_backend.domain.monitors import airnow as airnow_client
from tta_backend.domain.monitors import airnow_files
from tta_backend.domain.monitors.airnow import AirNowBusy, AirNowRateLimited
from tta_backend.domain.monitors.airnow_files import AirNowFileStore
from tta_backend.harness.capabilities import CapabilityRegistry, invoke
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.capabilities.render import timeseries
from tta_backend.harness.capabilities.operations import events
from tta_backend.harness.capabilities.sources import airnow, monitor_choice
from tta_backend.harness.handles import Descriptor, HandleRecord
from tta_backend.harness.knowledge import load_notes
from tta_backend.harness.knowledge.notes import SOURCE_PRODUCTS
from tta_backend.harness.run_context import RunEnv
from tta_backend.harness.specialists.bundles import BUNDLES
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.testing import FixedClock, StaticCredentials, make_run_context, make_run_env
from tta_backend.harness.trace import MAX_JSON_BYTES, FailureCategory, StepFailure, serialize_json

FIXTURES = Path(__file__).parent / "fixtures" / "airnow"
PACKS = Path(__file__).resolve().parent.parent / "packs"
SITES = (FIXTURES / "Monitoring_Site_Locations_V2_nyc.dat").read_bytes()
DAILY = (FIXTURES / "daily_data_v2_20261125_nyc.dat").read_bytes()
REPORTING = (FIXTURES / "reportingarea_nyc.dat").read_bytes()
HOURLY = json.loads((FIXTURES / "data_hourly_nyc_2026112515-17.json").read_text(encoding="utf-8"))
LAST_MODIFIED = "Thu, 26 Nov 2026 09:15:00 GMT"
KEY = "s3cr3t-AirNow+key/1"
NOW = datetime.datetime(2026, 11, 27, 12, 0, tzinfo=datetime.UTC)
NEWARK = "34-013-0017"
BAYONNE = "34-017-0006"
TEMPORARY_SITE = "MMAIR1004"
NYC_POINT = {"lat": 40.75, "lon": -73.98}

# A daily PM2.5 value for a temporary monitor, in the file's own layout.
TEMPORARY_DAILY = (
    b"\n11/25/26|MMAIR1004|Idaho1000|PM2.5-24hr|UG/M3|12.5|24|AIRSIS|52|0|42.494066|-114.402909|840MMAIR1004\n"
)


def polygon(corners: list[tuple[float, float]]) -> dict[str, Any]:
    return {"type": "Polygon", "coordinates": [[list(c) for c in [*corners, corners[0]]]]}


def site_line(aqsid: str, lat: float, lon: float, *, parameter: str = "PM2.5") -> str:
    """One active permanent monitor in the site list's layout."""
    return (f"{aqsid}|{aqsid}|840{aqsid}|{parameter}|Permanent|{aqsid[5:]}|Site {aqsid}|Active|AG1|Agency|R2|"
            f"{lat}|{lon}||-5.00|US|||{aqsid[:2]}|ST|{aqsid[2:5]}|COUNTY")


def site_ids(*aqsids: str) -> list[str]:
    return [f"{a[:2]}-{a[2:5]}-{a[5:]}" for a in aqsids]


# A New Jersey-like area whose bounding box centre, near Trenton, is closer to the Philadelphia
# monitors west of its boundary than to the North Jersey monitors inside it.
JERSEY = polygon([(-75.5, 38.9), (-74.0, 38.9), (-73.9, 41.4), (-74.8, 41.4), (-74.8, 40.2)])
JERSEY_BOUNDS = (-75.5, 38.9, -73.9, 41.4)
TRENTON, RUTGERS, PINELANDS, CAPE = "340210005", "340230011", "340291001", "340090003"
NEWARK_NJ, JERSEY_CITY, ELIZABETH, HIGHLANDS = "340130003", "340171002", "340390004", "340273001"
NORTHEAST_PHILADELPHIA, PHILADELPHIA, BRISTOL = "421010024", "421010004", "420170012"
BUCKS, NORRISTOWN, CHESTER = "420170013", "420910013", "420450002"
JERSEY_SITES = {
    TRENTON: (40.22, -74.76), RUTGERS: (40.46, -74.43), PINELANDS: (39.90, -74.60), CAPE: (39.10, -74.90),
    NEWARK_NJ: (40.72, -74.17), JERSEY_CITY: (40.73, -74.07), ELIZABETH: (40.66, -74.20), HIGHLANDS: (41.10, -74.50),
}
PENNSYLVANIA_SITES = {
    NORTHEAST_PHILADELPHIA: (40.08, -75.01), PHILADELPHIA: (39.96, -75.15), BRISTOL: (40.11, -74.88),
    BUCKS: (40.25, -74.95), NORRISTOWN: (40.12, -75.35), CHESTER: (39.84, -75.40),
}


def hourly_row(code: str, hour: int, raw: float, *, parameter: str = "PM2.5", unit: str = "UG/M3",
               lat: float = 42.494066, lon: float = -114.402909, intl: str | None = None) -> dict[str, Any]:
    return {"Latitude": lat, "Longitude": lon, "UTC": f"2026-11-25T{hour:02d}:00", "Parameter": parameter,
            "Unit": unit, "Value": raw, "RawConcentration": raw, "AQI": 10, "Category": 1, "SiteName": "Site",
            "AgencyName": "Agency", "FullAQSCode": code, "IntlAQSCode": intl if intl is not None else f"840{code}"}


class FakeClock:
    def __init__(self, now: datetime.datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime.datetime:
        return self.now


class FakeFiles:
    """Serves the AirNow files by URL, honouring If-Modified-Since."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.failures: dict[str, int] = {}
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url in self.failures:
            return httpx.Response(self.failures[url], text="unavailable")
        if url not in self.files:
            return httpx.Response(404, text="Not Found")
        if request.headers.get("If-Modified-Since") == LAST_MODIFIED:
            return httpx.Response(304)
        return httpx.Response(200, content=self.files[url], headers={"Last-Modified": LAST_MODIFIED})


class FakeAirNow:
    """Answers /aq/data/ with the rows for the pollutant asked for, or an error."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = HOURLY if rows is None else rows
        self.status = 200
        self.body: Any = None
        self.error: type[Exception] | None = None
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error(f"failed on {request.url}", request=request)
        if self.status != 200:
            return httpx.Response(self.status, content=json.dumps(self.body or {"WebServiceError": [{"Message": "x"}]}))
        asked = request.url.params["parameters"]
        labels = {"PM25": {"PM2.5", "PM25"}}.get(asked, {asked})
        return httpx.Response(200, json=[r for r in self.rows if r["Parameter"] in labels])


class _AirNowCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        airnow_client.reset_request_state()
        self.addCleanup(airnow_client.reset_request_state)
        for p in (patch.object(airnow_client.asyncio, "sleep", AsyncMock()),
                  patch.object(airnow_client, "_utcnow", lambda: NOW)):
            p.start()
            self.addCleanup(p.stop)
        self.files = FakeFiles()
        self.files.files = {
            airnow_files.SITE_LIST_URL: SITES,
            airnow_files.daily_url(datetime.date(2026, 11, 25)): DAILY + TEMPORARY_DAILY,
            airnow_files.REPORTING_AREA_URL: REPORTING,
        }
        self.api = FakeAirNow()
        self.clock = FakeClock()
        self.store = AirNowFileStore(
            Path(self._tmp.name) / "store", max_bytes=10**9, transport=self.files.transport, clock=self.clock,
            retry_delays=(0.0, 0.0),
        )
        self.find, self.hourly, self.daily, self.forecast = airnow.make_capabilities(
            self.store, self.api.transport, retry_delays=(0.0, 0.0),
        )
        self.stores = memory_stores()
        self.env = await self.make_env(StaticCredentials({"airnow": KEY}))

    async def make_env(self, credentials: Any, *, now: datetime.datetime = NOW) -> RunEnv:
        context = make_run_context(stores=self.stores, credentials=credentials, clock=FixedClock(now))
        return await make_run_env(self._tmp.name, context=context)

    async def area(self, bounds: tuple[float, float, float, float] = (-74.3, 40.5, -73.7, 40.95),
                   geometry: dict[str, Any] | None = None) -> HandleRecord:
        west, south, east, north = bounds
        geometry = geometry or polygon([(west, south), (east, south), (east, north), (west, north)])
        return await self.env.resolver.mint(
            user_id=self.env.context.identity.user_id, conversation_id="conv-1", kind="polygons",
            data={"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geometry, "properties": {}}]},
            descriptor=Descriptor(summary="New York", region={"name": "New York", "bounds": list(bounds)}),
            operation="sources.areas.resolve", created_at=NOW,
        )

    async def points(self, rows: list[dict[str, Any]]) -> HandleRecord:
        import pandas as pd
        return await self.env.resolver.mint(
            user_id=self.env.context.identity.user_id, conversation_id="conv-1", kind="points",
            data=pd.DataFrame(rows), descriptor=Descriptor(summary="Monitors"),
            operation="sources.monitors.find", created_at=NOW,
        )

    async def call(self, capability: Any, params: dict[str, Any], env: RunEnv | None = None) -> Any:
        return await invoke(env or self.env, capability, params)

    async def failure(self, capability: Any, params: dict[str, Any], env: RunEnv | None = None) -> StepFailure:
        with self.assertRaises(StepFailure) as caught:
            await invoke(env or self.env, capability, params)
        return caught.exception

    async def frame(self, result: Any) -> Any:
        return await self.env.resolver.open("user-a", result.handle, result.kind)

    def lineage_of(self, result: Any, url: str) -> dict[str, Any]:
        return next(f for f in result.values["files"] if f["source_url"] == url)


class FindTests(_AirNowCase):
    async def test_active_monitors_near_a_point_are_points_nearest_first(self):
        result = await self.call(self.find, {"pollutant": "o3", "lat": 40.7274, "lon": -74.1745})

        frame = await self.frame(result)
        self.assertEqual(result.kind, "points")
        self.assertEqual(frame["id"][0], NEWARK)
        self.assertEqual(list(frame.columns[:4]), ["id", "name", "lat", "lon"])
        for column in ("monitor_type", "agency", "gmt_offset", "inside_area", "distance_km"):
            self.assertIn(column, frame.columns)
        self.assertEqual((frame["monitor_type"][0], frame["gmt_offset"][0]), ("Permanent", -5.0))
        self.assertEqual(list(frame["distance_km"]), sorted(frame["distance_km"]))
        self.assertEqual(result.values["monitor_ids"], list(frame["id"]))
        self.assertEqual(result.product, "AirNow")
        self.assertEqual(result.disclosures[0], airnow.PRELIMINARY)
        self.assertIn("were found", result.method)
        # The Canadian site is far outside the search; every US ozone site in the box is listed.
        self.assertEqual(len(frame), 8)
        lineage = self.lineage_of(result, airnow_files.SITE_LIST_URL)
        self.assertEqual(lineage["last_modified"], LAST_MODIFIED)
        self.assertEqual(len(lineage["sha256"]), 64)

    async def test_inactive_sites_and_other_pollutants_are_left_out(self):
        result = await self.call(self.find, {"pollutant": "pm25", "lat": 40.85, "lon": -73.97, "limit": 50})

        ids = set((await self.frame(result))["id"])
        self.assertNotIn("34-003-0004", ids)  # Fort Lee is inactive
        self.assertIn("34-003-0010", ids)

    async def test_near_an_area_some_monitors_may_lie_outside_it(self):
        area = await self.area((-74.0, 40.8, -73.85, 40.9))

        result = await self.call(self.find, {"pollutant": "o3", "area": area.id})

        frame = await self.frame(result)
        self.assertTrue(frame["inside_area"].any() and not frame["inside_area"].all())
        self.assertTrue(any("outside the area's boundary" in d for d in result.disclosures))
        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual(record.parents, (area.id,))
        self.assertEqual(record.descriptor.region["name"], "New York")

    async def jersey(self) -> HandleRecord:
        header = SITES.split(b"\n", 1)[0].decode().strip()
        lines = [site_line(aqsid, lat, lon) for aqsid, (lat, lon) in {**PENNSYLVANIA_SITES, **JERSEY_SITES}.items()]
        self.files.files[airnow_files.SITE_LIST_URL] = "\n".join([header, *lines, ""]).encode()
        return await self.area(JERSEY_BOUNDS, geometry=JERSEY)

    async def test_readings_from_monitors_found_in_an_area_name_the_area(self):
        area = await self.area()
        found = await self.call(self.find, {"pollutant": "o3", "area": area.id, "limit": 2})

        result = await self.call(self.hourly, {"pollutant": "o3", "points": found.handle,
                                              "start": "2026-11-25", "end": "2026-11-25"})

        record = await self.stores.handles.get("user-a", result.handle)
        region = record.descriptor.region
        self.assertEqual((region["name"], region["area"]), ("New York", area.id))
        self.assertNotIn("bounds", region)

    async def test_readings_from_listed_monitor_ids_name_no_area(self):
        result = await self.call(self.hourly, {"pollutant": "o3", "monitors": [NEWARK],
                                              "start": "2026-11-25", "end": "2026-11-25"})

        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual(record.descriptor.region, {"monitors": [NEWARK]})
        self.assertIn(" at 1 monitor, ", record.descriptor.summary)

    async def test_monitors_inside_a_large_area_come_before_closer_ones_across_its_border(self):
        area = await self.jersey()

        result = await self.call(self.find, {"pollutant": "pm25", "area": area.id})

        frame = await self.frame(result)
        self.assertEqual(list(frame["inside_area"]), [True] * 8 + [False] * 2)
        self.assertEqual(sorted(frame["id"][:8]), sorted(site_ids(*JERSEY_SITES)))
        self.assertEqual(list(frame["distance_km"][:8]), sorted(frame["distance_km"][:8]))
        # The two filling the list are the ones nearest the boundary.
        self.assertEqual(list(frame["id"][8:]), site_ids(BRISTOL, NORTHEAST_PHILADELPHIA))
        self.assertEqual((result.summary["inside"], result.summary["inside_found"]), (8, 8))
        self.assertIn("2 of the 10 monitors lie outside the area's boundary; they are listed as nearby monitors "
                      "with inside_area false.", result.disclosures)
        self.assertFalse(any("chosen to spread" in d for d in result.disclosures))
        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual(record.descriptor.summary, "10 AirNow PM2.5 monitors for New York, those inside it first")

    async def test_more_monitors_inside_an_area_than_the_limit_are_spread_across_it(self):
        area = await self.jersey()

        result = await self.call(self.find, {"pollutant": "pm25", "area": area.id, "limit": 5})

        frame = await self.frame(result)
        self.assertTrue(frame["inside_area"].all())
        # Picked from the monitor nearest the centre, then the farthest each time; listed nearest the centre first.
        self.assertEqual(list(frame["id"]), site_ids(PINELANDS, RUTGERS, JERSEY_CITY, CAPE, HIGHLANDS))
        self.assertEqual(list(frame["distance_km"]), sorted(frame["distance_km"]))
        self.assertEqual((result.summary["inside"], result.summary["inside_found"]), (5, 8))
        self.assertIn("8 monitors lie inside the area; the 5 listed were chosen to spread across it, starting from "
                      "the one nearest its centre.", result.disclosures)
        self.assertFalse(any("outside the area's boundary" in d for d in result.disclosures))

    async def test_a_point_search_still_takes_the_nearest_monitors(self):
        await self.jersey()

        result = await self.call(self.find, {"pollutant": "pm25", "lat": 40.15, "lon": -74.7, "limit": 3})

        frame = await self.frame(result)
        self.assertEqual(list(frame["id"]), site_ids(TRENTON, BRISTOL, BUCKS))
        self.assertFalse(any("chosen to spread" in d for d in result.disclosures))

    def test_co_located_monitors_are_each_picked_once(self):
        same = [("a", 40.0, -74.0), ("b", 40.0, -74.0), ("c", 40.0, -74.0)]

        self.assertEqual(monitor_choice.spread(same, 2, lambda m: (m[1], m[2])), same[:2])

    async def test_temporary_monitors_are_flagged_and_can_be_left_out(self):
        idaho = {"pollutant": "pm25", "lat": 44.0, "lon": -115.5}
        result = await self.call(self.find, idaho)

        frame = await self.frame(result)
        self.assertEqual(set(frame["monitor_type"]), {"Temporary"})
        self.assertIn(TEMPORARY_SITE, set(frame["id"]))
        self.assertIn(airnow.TEMPORARY.format(n=4), result.disclosures)
        self.assertEqual(result.summary["temporary"], 4)

        without = await self.call(self.find, {**idaho, "include_temporary": False})
        self.assertEqual(without.status, "insufficient_evidence")

    async def test_no_monitor_nearby_is_insufficient_evidence(self):
        result = await self.call(self.find, {"pollutant": "o3", "lat": 0.0, "lon": 0.0})

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.reason, "AirNow's site list shows no active Ozone monitors in the point or within 5 degrees of it.")

    async def test_a_stale_site_list_is_used_with_its_date(self):
        await self.call(self.find, {"pollutant": "o3", **NYC_POINT})
        self.clock.now = NOW + timedelta(days=1)
        self.files.failures[airnow_files.SITE_LIST_URL] = 503

        result = await self.call(self.find, {"pollutant": "o3", **NYC_POINT})

        self.assertIn(airnow.STALE_SITES.format(date="2026-11-27"), result.disclosures)

    def test_skipped_rows_are_disclosed_with_the_file(self):
        result = airnow_files.FileResult(rows=(), provenance=None, skipped_rows=2)  # type: ignore[arg-type]

        self.assertEqual(airnow._skipped(result, "site list"), ["2 unreadable rows in AirNow's site list were skipped."])
        self.assertEqual(airnow._skipped(airnow_files.FileResult(rows=(), provenance=None), "site list"), [])  # type: ignore[arg-type]

    async def test_an_unreachable_site_list_with_no_copy_is_a_temporary_source_failure(self):
        self.files.failures[airnow_files.SITE_LIST_URL] = 503

        failure = await self.failure(self.find, {"pollutant": "o3", **NYC_POINT})

        self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)
        self.assertEqual(failure.reason, "sources.airnow.find could not fetch AirNow's site list, which is temporarily unavailable; try again later.")

    async def test_find_needs_no_connector(self):
        env = await self.make_env(StaticCredentials())

        result = await self.call(self.find, {"pollutant": "o3", **NYC_POINT}, env)

        self.assertEqual(result.status, "done")


class HourlyTests(_AirNowCase):
    def params(self, **extra: Any) -> dict[str, Any]:
        return {"pollutant": "o3", "monitors": [NEWARK], "start": "2026-11-25", "end": "2026-11-25", **extra}

    async def test_measured_values_in_the_aqs_unit_one_line_per_monitor_in_utc(self):
        result = await self.call(self.hourly, self.params(monitors=[NEWARK, BAYONNE]))

        frame = await self.frame(result)
        self.assertEqual(result.kind, "series")
        self.assertEqual(result.unit, "ppm")
        newark = frame[frame["series"] == NEWARK]
        # RawConcentration in ppb, not the NowCast (-999 here), converted to ppm.
        self.assertEqual(list(newark["value"]), [0.021, 0.025, 0.024])
        self.assertEqual(str(newark["time"].iloc[0]), "2026-11-25 15:00:00+00:00")
        self.assertEqual(set(frame["series"]), {NEWARK, BAYONNE})
        self.assertEqual(result.values["monitor_ids"], [NEWARK, BAYONNE])
        self.assertEqual(result.disclosures[:3], (airnow.PRELIMINARY, airnow.NOWCAST, "Hourly values are in ppm, stamped in UTC."))
        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual((record.descriptor.quantity, record.descriptor.product), ("Ozone concentration", "AirNow"))

        sent = self.api.requests[0].url.params
        self.assertEqual((sent["parameters"], sent["startDate"], sent["endDate"]), ("OZONE", "2026-11-25T00", "2026-11-25T23"))
        self.assertEqual(sent["API_KEY"], KEY)
        west, south, east, north = (float(v) for v in sent["BBOX"].split(","))
        self.assertTrue(west < -74.17447 < east and south < 40.67025 < north and (east - west) < 0.2)

    async def test_pm25_stays_in_micrograms_and_negative_values_are_kept(self):
        result = await self.call(self.hourly, self.params(pollutant="pm25"))

        frame = await self.frame(result)
        self.assertEqual(result.unit, "ug/m3")
        self.assertEqual(list(frame["value"]), [4.3, -2.0, 8.0])

    async def test_a_points_handle_gives_the_monitors_and_only_the_first_ten_are_used(self):
        found = await self.call(self.find, {"pollutant": "pm25", **NYC_POINT, "limit": 12})

        result = await self.call(self.hourly, {"pollutant": "pm25", "points": found.handle,
                                              "start": "2026-11-25", "end": "2026-11-25"})

        self.assertEqual(result.status, "done")
        self.assertIn("The points handle lists 12 monitors; the first 10 were used.", result.disclosures)
        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual(record.parents, (found.handle,))

    async def test_an_aqs_points_handle_is_read_by_its_ids(self):
        points = await self.points([{"id": NEWARK, "name": "Newark", "lat": 40.72736, "lon": -74.17447}])

        result = await self.call(self.hourly, {"pollutant": "o3", "points": points.id,
                                              "start": "2026-11-25", "end": "2026-11-25"})

        self.assertEqual(result.values["monitor_ids"], [NEWARK])

    async def test_temporary_monitors_are_disclosed(self):
        self.api.rows = [hourly_row(TEMPORARY_SITE, 15, 12.0)]

        result = await self.call(self.hourly, self.params(pollutant="pm25", monitors=[TEMPORARY_SITE]))

        self.assertIn(airnow.TEMPORARY.format(n=1), result.disclosures)

    async def test_values_in_an_unknown_unit_are_left_out(self):
        self.api.rows = [hourly_row(TEMPORARY_SITE, 15, 12.0), hourly_row(TEMPORARY_SITE, 16, 3.0, unit="FURLONGS")]

        result = await self.call(self.hourly, self.params(pollutant="pm25", monitors=[TEMPORARY_SITE]))

        self.assertEqual(result.summary["values"], 1)
        self.assertIn("1 values in a unit other than ug/m3 were left out.", result.disclosures)

    async def test_a_long_range_is_requested_seven_days_at_a_time(self):
        await self.call(self.hourly, self.params(start="2026-11-01", end="2026-11-20"))

        self.assertEqual([r.url.params["startDate"] for r in self.api.requests],
                         ["2026-11-01T00", "2026-11-08T00", "2026-11-15T00"])

    async def test_hours_after_now_are_not_requested(self):
        await self.call(self.hourly, self.params(start="2026-11-26", end="2026-11-27"))

        self.assertEqual(self.api.requests[-1].url.params["endDate"], "2026-11-27T12")

    async def test_the_limits_are_requests_too_large(self):
        far = await self.points([{"id": NEWARK, "name": "a", "lat": 40.72, "lon": -74.17},
                                 {"id": TEMPORARY_SITE, "name": "b", "lat": 42.49, "lon": -114.40}])
        eleven = [f"36-005-{n:04d}" for n in range(11)]
        for params, reason in (
            (self.params(start="2026-10-01", end="2026-11-01"), "sources.airnow.hourly covers at most 31 days; narrow the dates."),
            (self.params(monitors=eleven), "sources.airnow.hourly takes at most 10 monitors; name fewer monitors."),
            ({"pollutant": "o3", "points": far.id, "start": "2026-11-25", "end": "2026-11-25"},
             "sources.airnow.hourly: the monitors span more than 25 square degrees, too large an area for AirNow; "
             "name monitors closer together."),
        ):
            with self.subTest(reason=reason):
                failure = await self.failure(self.hourly, params)
                self.assertEqual((failure.category, failure.reason), (FailureCategory.REQUEST_TOO_LARGE, reason))
        self.assertEqual(self.api.requests, [])

    async def test_future_dates_and_unknown_monitors_are_bad_input(self):
        for params, reason in (
            (self.params(start="2026-11-28", end="2026-11-29"), "sources.airnow.hourly needs dates that are not in the future."),
            (self.params(monitors=["99-999-9999"]),
             "sources.airnow.hourly: none of the monitors is in AirNow's site list; find them with sources.airnow.find."),
        ):
            with self.subTest(reason=reason):
                failure = await self.failure(self.hourly, params)
                self.assertEqual((failure.category, failure.reason), (FailureCategory.BAD_INPUT, reason))

    async def test_an_empty_reply_where_active_monitors_are_listed_names_the_hourly_limit(self):
        self.api.rows = []

        result = await self.call(self.hourly, self.params())

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.reason, (
            "AirNow returned no hourly Ozone readings for the requested monitors for 2026-11-25. AirNow's site list "
            "shows 1 active Ozone monitors there, so one possible cause is that the hourly request limit for this "
            "AirNow key was reached, since AirNow then returns no data."
        ))

    async def test_a_reply_without_the_monitors_does_not_blame_the_limit(self):
        self.api.rows = [r for r in HOURLY if r["FullAQSCode"] != "840340130017"]

        result = await self.call(self.hourly, self.params())

        self.assertEqual(result.reason, "AirNow returned no hourly Ozone readings for the requested monitors for 2026-11-25.")

    async def test_a_rejected_key_asks_to_reconnect_airnow(self):
        self.api.status = 401
        self.api.body = json.loads((FIXTURES / "error_invalid_key.json").read_text(encoding="utf-8"))

        failure = await self.failure(self.hourly, self.params())

        self.assertEqual(failure.category, FailureCategory.CREDENTIAL_INVALID)
        self.assertEqual(failure.reason, "AirNow rejected the API key. Reconnect AirNow in Settings -> Connectors.")

    async def test_a_retired_service_fails_naming_the_retirement(self):
        self.api.status = 410
        self.api.body = json.loads((FIXTURES / "error_retired_service.json").read_text(encoding="utf-8"))

        failure = await self.failure(self.hourly, self.params())

        self.assertEqual(failure.category, FailureCategory.INTERNAL_ERROR)
        self.assertEqual(failure.reason, "sources.airnow.hourly failed: AirNow retired this service.")

    async def test_other_refusals_are_internal_errors(self):
        self.api.status = 400

        failure = await self.failure(self.hourly, self.params())

        self.assertEqual(failure.category, FailureCategory.INTERNAL_ERROR)
        self.assertEqual(failure.reason, "sources.airnow.hourly hit an internal error: AirNow refused the request.")

    async def test_an_unreachable_service_is_retried_twice_then_temporarily_unavailable(self):
        for setup in ({"status": 503}, {"error": httpx.ConnectTimeout}, {"error": httpx.ConnectError}):
            with self.subTest(setup=setup):
                self.api.requests.clear()
                self.api.status = setup.get("status", 200)
                self.api.error = setup.get("error")

                failure = await self.failure(self.hourly, self.params())

                self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)
                self.assertEqual(failure.reason, "sources.airnow.hourly could not reach AirNow, which is temporarily unavailable; try again later.")
                self.assertEqual(len(self.api.requests), 3)

    async def test_our_request_limit_waits_without_sending(self):
        async def limited(*args: Any, **kwargs: Any) -> Any:
            raise AirNowRateLimited("limit", retry_after_seconds=1750)

        with patch.object(airnow_client, "fetch_hourly", limited):
            failure = await self.failure(self.hourly, self.params())

        self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)
        self.assertEqual(failure.reason, "sources.airnow.hourly sent no request: the AirNow request limit for this key "
                                         "is reached. Try again in about 30 minutes.")
        self.assertEqual(self.api.requests, [])

    async def test_a_limit_a_minute_away_says_one_minute(self):
        async def limited(*args: Any, **kwargs: Any) -> Any:
            raise AirNowRateLimited("limit", retry_after_seconds=40)

        with patch.object(airnow_client, "fetch_hourly", limited):
            failure = await self.failure(self.hourly, self.params())

        self.assertTrue(failure.reason.endswith("Try again in about 1 minute."), failure.reason)

    async def test_too_many_requests_at_once_is_not_called_the_hourly_limit(self):
        async def busy(*args: Any, **kwargs: Any) -> Any:
            raise AirNowBusy(retry_after_seconds=5.5)

        with patch.object(airnow_client, "fetch_hourly", busy):
            failure = await self.failure(self.hourly, self.params())

        self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)
        self.assertEqual(failure.reason, "sources.airnow.hourly sent no request: too many AirNow requests are waiting "
                                         "on this key at once; try again in a few seconds.")
        self.assertEqual(self.api.requests, [])

    async def test_hourly_needs_the_airnow_connector(self):
        env = await self.make_env(StaticCredentials({"epa_aqs": "x"}))

        failure = await self.failure(self.hourly, self.params(), env)

        self.assertEqual(failure.category, FailureCategory.CREDENTIAL_INVALID)
        self.assertEqual(failure.reason, "sources.airnow.hourly needs the airnow connector, which is not connected.")
        self.assertEqual(self.api.requests, [])

    async def test_the_series_draws_and_computes_like_an_aqs_series(self):
        result = await self.call(self.hourly, self.params(monitors=[NEWARK, BAYONNE]))

        drawn = await self.call(timeseries.render_timeseries, {"series": [result.handle]})
        peak = await self.call(events.daily_peak, {"data": result.handle, "line": NEWARK})

        self.assertEqual((drawn.status, peak.status), ("done", "done"))


class DailyTests(_AirNowCase):
    def params(self, **extra: Any) -> dict[str, Any]:
        return {"pollutant": "o3", "monitors": [NEWARK, BAYONNE, "36-005-0110"], "start": "2026-11-25",
                "end": "2026-11-25", **extra}

    async def test_the_standard_statistic_in_the_aqs_unit_per_local_day(self):
        result = await self.call(self.daily, self.params())

        frame = await self.frame(result)
        self.assertEqual(result.unit, "ppm")
        by_site = dict(zip(frame["series"], frame["value"], strict=True))
        # OZONE-8HR, not OZONE-1HR.
        self.assertEqual(by_site, {NEWARK: 0.027, BAYONNE: 0.027, "36-005-0110": 0.026})
        self.assertEqual({str(t) for t in frame["time"]}, {"2026-11-25 00:00:00+00:00"})
        self.assertEqual(result.values["statistic"], "OZONE-8HR")
        self.assertEqual(result.disclosures[0], airnow.PRELIMINARY)
        self.assertIn("one per site's local standard day, stamped at midnight UTC", result.disclosures[1])
        self.assertIn("OZONE-8HR", result.method)
        daily = result.values["files"][1]
        self.assertEqual((daily["daily_files"], daily["newest_last_modified"]), (1, LAST_MODIFIED))
        self.assertEqual(daily["first_url"], airnow_files.daily_url(datetime.date(2026, 11, 25)))
        self.assertEqual(len(daily["sha256"]), 64)
        self.assertEqual(self.api.requests, [])

    async def test_a_31_day_read_stays_within_the_trace_limit(self):
        start = datetime.date(2026, 10, 27)
        days = [start + timedelta(days=n) for n in range(31)]
        unreadable = b"\nnot-a-date|340130017|Newark|OZONE-8HR|PPM|0.02|8|NJ DEP|20|0|40.72|-74.19|840340130017\n"
        for day in days:
            body = DAILY.replace(b"11/25/26", day.strftime("%m/%d/%y").encode()) + unreadable
            self.files.files[airnow_files.daily_url(day)] = body
        monitors = [NEWARK, BAYONNE, "36-005-0110", *(f"36-005-{n:04d}" for n in range(900, 907))]

        result = await self.call(
            self.daily, self.params(monitors=monitors, start=days[0].isoformat(), end=days[-1].isoformat()),
        )

        self.assertEqual(result.status, "done")
        self.assertLessEqual(len(serialize_json(result.recorded(), "result").encode()), MAX_JSON_BYTES)
        frame = await self.frame(result)
        self.assertEqual(frame["time"].nunique(), 31)
        site_list, daily = result.values["files"]
        self.assertEqual(site_list["source_url"], airnow_files.SITE_LIST_URL)
        self.assertEqual(daily["daily_files"], 31)
        self.assertEqual((daily["first_url"], daily["last_url"]),
                         (airnow_files.daily_url(days[0]), airnow_files.daily_url(days[-1])))
        self.assertIn("31 unreadable rows in AirNow's daily files were skipped.", result.disclosures)

    async def test_pm25_and_co_take_their_statistics(self):
        pm = await self.call(self.daily, self.params(pollutant="pm25", monitors=[NEWARK]))
        co = await self.call(self.daily, self.params(pollutant="co", monitors=["34-003-0010"]))

        self.assertEqual(list((await self.frame(pm))["value"]), [5.8])
        self.assertEqual(list((await self.frame(co))["value"]), [0.3])
        self.assertEqual((pm.values["statistic"], co.values["statistic"]), ("PM2.5-24HR", "CO-8HR"))

    async def test_daily_needs_no_connector(self):
        env = await self.make_env(StaticCredentials())

        result = await self.call(self.daily, self.params(), env)

        self.assertEqual(result.status, "done")

    async def test_no2_and_so2_are_refused_pointing_to_hourly(self):
        for pollutant, reason in (
            ("no2", "sources.airnow.daily has no daily NO2 value, because AirNow's daily file holds none; "
                    "use sources.airnow.hourly for NO2."),
            ("so2", "sources.airnow.daily has no daily SO2 value for the standard: AirNow's daily SO2 value is a "
                    "24-hour mean, while the SO2 standard uses the daily maximum 1-hour value; use "
                    "sources.airnow.hourly for SO2."),
        ):
            with self.subTest(pollutant=pollutant):
                failure = await self.failure(self.daily, self.params(pollutant=pollutant))
                self.assertEqual((failure.category, failure.reason), (FailureCategory.BAD_INPUT, reason))
        self.assertEqual(self.files.requests, [])

    async def test_the_limits_are_requests_too_large(self):
        for params, reason in (
            (self.params(start="2026-10-01", end="2026-11-01"), "sources.airnow.daily covers at most 31 days; narrow the dates."),
            (self.params(monitors=[f"36-005-{n:04d}" for n in range(11)]),
             "sources.airnow.daily takes at most 10 monitors; name fewer monitors."),
        ):
            with self.subTest(reason=reason):
                failure = await self.failure(self.daily, params)
                self.assertEqual((failure.category, failure.reason), (FailureCategory.REQUEST_TOO_LARGE, reason))

    async def test_a_day_not_yet_published_is_insufficient_evidence(self):
        result = await self.call(self.daily, self.params(start="2026-11-26", end="2026-11-26"))

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.reason, "AirNow has not published daily values for 2026-11-26 yet.")

    async def test_published_days_are_used_and_the_others_disclosed(self):
        result = await self.call(self.daily, self.params(start="2026-11-25", end="2026-11-26"))

        self.assertEqual(result.status, "done")
        self.assertIn("AirNow has not published daily values for 2026-11-26 yet.", result.disclosures)

    async def test_an_unreachable_recent_daily_file_is_a_temporary_source_failure(self):
        self.files.failures[airnow_files.daily_url(datetime.date(2026, 11, 25))] = 503

        failure = await self.failure(self.daily, self.params())

        self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)
        self.assertEqual(failure.reason, "sources.airnow.daily could not fetch AirNow's daily values for 2026-11-25, "
                                         "which is temporarily unavailable; try again later.")

    async def test_temporary_monitors_are_disclosed(self):
        result = await self.call(self.daily, self.params(pollutant="pm25", monitors=[TEMPORARY_SITE, NEWARK]))

        self.assertIn(airnow.TEMPORARY.format(n=1), result.disclosures)
        self.assertEqual(sorted(result.values["monitor_ids"]), sorted([TEMPORARY_SITE, NEWARK]))

    async def test_a_day_not_over_at_the_site_is_partial_by_the_run_clock(self):
        # 22:00 on 2026-11-25 in New York, already 2026-11-26 in UTC.
        env = await self.make_env(StaticCredentials(), now=datetime.datetime(2026, 11, 26, 3, tzinfo=datetime.UTC))

        result = await self.call(self.daily, self.params(), env)

        self.assertIn("AirNow's daily values for 2026-11-25 cover only the hours reported so far and will change.",
                      result.disclosures)
        self.assertFalse(any("may still change" in d for d in result.disclosures))

    async def test_yesterday_may_still_change_until_the_file_is_final(self):
        env = await self.make_env(StaticCredentials(), now=datetime.datetime(2026, 11, 26, 15, tzinfo=datetime.UTC))

        result = await self.call(self.daily, self.params(), env)

        self.assertIn("AirNow's daily values for 2026-11-25 may still change; AirNow updates them through the "
                      "following day.", result.disclosures)
        self.assertFalse(any("hours reported so far" in d for d in result.disclosures))

    async def test_a_settled_day_carries_neither_disclosure(self):
        result = await self.call(self.daily, self.params())

        self.assertFalse(any("hours reported so far" in d or "may still change" in d for d in result.disclosures))


class ForecastTests(_AirNowCase):
    def zone(self, name: str) -> None:
        """Serve the reporting-area file with New York City's rows in time zone ``name``."""
        lines = [
            line.replace("|EST|", f"|{name}|") if "New York City Region" in line else line
            for line in REPORTING.decode().splitlines()
        ]
        self.files.files[airnow_files.REPORTING_AREA_URL] = "\n".join(lines).encode()

    async def test_today_is_the_reporting_area_local_date_in_a_us_evening(self):
        # 21:00 on 2026-11-27 in New York, already 2026-11-28 in UTC.
        env = await self.make_env(StaticCredentials(), now=datetime.datetime(2026, 11, 28, 2, tzinfo=datetime.UTC))

        result = await self.call(self.forecast, {**NYC_POINT, "days": 1}, env)

        frame = await self.env.resolver.open("user-a", result.handle, "table")
        self.assertEqual(list(frame["date"]), ["2026-11-27"])
        self.assertIn("The forecast days start from 2026-11-27, today in the reporting area's local time.",
                      result.disclosures)
        record = await self.stores.handles.get("user-a", result.handle)
        self.assertEqual((record.descriptor.period.start, record.descriptor.period.end), ("2026-11-27", "2026-11-27"))

    async def test_daylight_abbreviations_are_read(self):
        self.zone("EDT")
        # 23:30 on 2026-11-27 in EDT.
        env = await self.make_env(StaticCredentials(), now=datetime.datetime(2026, 11, 28, 3, 30, tzinfo=datetime.UTC))

        result = await self.call(self.forecast, {**NYC_POINT, "days": 1}, env)

        self.assertEqual(result.summary["dates"], ["2026-11-27"])

    async def test_an_unknown_time_zone_counts_from_the_utc_date_and_says_so(self):
        self.zone("XYZ")
        env = await self.make_env(StaticCredentials(), now=datetime.datetime(2026, 11, 28, 2, tzinfo=datetime.UTC))

        result = await self.call(self.forecast, {**NYC_POINT, "days": 1}, env)

        self.assertEqual(result.summary["dates"], ["2026-11-28"])
        self.assertIn("1 reporting areas give a time zone that is not known, so their days were counted from the "
                      "UTC date.", result.disclosures)

    async def test_forecasts_for_nearby_reporting_areas_from_today(self):
        result = await self.call(self.forecast, NYC_POINT)

        frame = await self.frame(result)
        self.assertEqual(result.kind, "table")
        self.assertEqual(set(frame["area"]), {"New York City Region"})
        self.assertEqual(list(frame["date"]), ["2026-11-27", "2026-11-28"])
        for column in ("area", "date", "pollutant", "aqi", "category", "action_day", "primary", "issue_date", "agency"):
            self.assertIn(column, frame.columns)
        self.assertEqual(list(frame["aqi"]), [40, 42])
        self.assertEqual((frame["pollutant"][0], frame["issue_date"][0], frame["category"][0]), ("pm25", "2026-11-25", "Good"))
        self.assertEqual(result.disclosures[:2], (airnow.PRELIMINARY, airnow.FORECAST_NOTE))
        self.assertIn("This forecast was issued on 2026-11-25.", result.disclosures)
        self.assertIn(airnow.FORECAST_FROM.format(date="2026-11-27"), result.disclosures)
        self.assertEqual(result.summary["dates"], ["2026-11-27", "2026-11-28"])
        self.assertEqual(
            {key: result.summary[key] for key in ("highest_aqi", "highest_aqi_category", "highest_aqi_date", "worst_category")},
            {"highest_aqi": 42, "highest_aqi_category": "Good", "highest_aqi_date": "2026-11-28", "worst_category": "Good"},
        )
        lineage = self.lineage_of(result, airnow_files.REPORTING_AREA_URL)
        self.assertEqual(lineage["last_modified"], LAST_MODIFIED)

    async def test_the_run_clock_decides_today_and_how_old_a_forecast_is(self):
        env = await self.make_env(StaticCredentials(), now=datetime.datetime(2026, 11, 26, 9, tzinfo=datetime.UTC))

        result = await self.call(self.forecast, {**NYC_POINT, "days": 2}, env)

        frame = await self.env.resolver.open("user-a", result.handle, "table")
        self.assertEqual(list(frame["date"]), ["2026-11-27"])
        self.assertFalse(any(d.startswith("This forecast was issued") for d in result.disclosures))

        later = await self.make_env(StaticCredentials(), now=datetime.datetime(2026, 11, 28, 9, tzinfo=datetime.UTC))
        result = await self.call(self.forecast, {**NYC_POINT, "days": 1}, later)
        frame = await self.env.resolver.open("user-a", result.handle, "table")
        self.assertEqual(list(frame["date"]), ["2026-11-28"])

    async def test_an_area_handle_finds_the_areas_within_50_km(self):
        area = await self.area((-74.3, 40.5, -74.1, 40.6))

        result = await self.call(self.forecast, {"area": area.id, "days": 3})

        self.assertEqual(result.summary["areas"], 1)
        self.assertEqual(result.summary["dates"], ["2026-11-27", "2026-11-28", "2026-11-29"])

    async def test_no_reporting_area_nearby_is_insufficient_evidence(self):
        result = await self.call(self.forecast, {"lat": 34.0, "lon": -118.2})

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.reason, "AirNow has no reporting area within 50 km of the point.")

    async def test_a_stale_forecast_copy_is_used_with_its_time_then_refused(self):
        await self.call(self.forecast, NYC_POINT)
        self.files.failures[airnow_files.REPORTING_AREA_URL] = 503
        self.clock.now = NOW + timedelta(hours=1)

        result = await self.call(self.forecast, NYC_POINT)

        self.assertIn(airnow.STALE_FORECASTS.format(time="2026-11-27 12:00"), result.disclosures)
        self.clock.now = NOW + timedelta(hours=7)
        failure = await self.failure(self.forecast, NYC_POINT)
        self.assertEqual(failure.category, FailureCategory.SOURCE_UNAVAILABLE)
        self.assertEqual(failure.reason, "sources.airnow.forecast could not fetch AirNow's forecast file, which is "
                                         "temporarily unavailable; try again later.")


class PollutantTests(_AirNowCase):
    async def test_a_pollutant_airnow_does_not_report_is_bad_input_naming_those_it_does(self):
        by_monitor = {"monitors": [NEWARK], "start": "2026-11-25", "end": "2026-11-25"}
        for capability, params in ((self.find, NYC_POINT), (self.hourly, by_monitor), (self.daily, by_monitor)):
            for pollutant in ("lead", "ozone", ""):
                with self.subTest(capability=capability.name, pollutant=pollutant):
                    failure = await self.failure(capability, {"pollutant": pollutant, **params})
                    self.assertEqual(failure.category, FailureCategory.BAD_INPUT)
                    self.assertEqual(failure.reason, f"{capability.name}: AirNow reports only o3, pm25, pm10, no2, "
                                                     "so2 and co; call it again with one of them.")
        self.assertEqual((self.api.requests, self.files.requests), ([], []))

    def test_the_schema_names_the_six_pollutants(self):
        for capability in airnow.CAPABILITIES[:3]:
            with self.subTest(capability=capability.name):
                self.assertEqual(capability.schema()["properties"]["pollutant"]["enum"],
                                 ["o3", "pm25", "pm10", "no2", "so2", "co"])


class SecretTests(_AirNowCase):
    async def test_the_key_never_reaches_handles_results_lineage_traces_or_errors(self):
        found = await self.call(self.find, {"pollutant": "o3", **NYC_POINT})
        results = [
            found,
            await self.call(self.hourly, {"pollutant": "o3", "points": found.handle, "start": "2026-11-25", "end": "2026-11-25"}),
            await self.call(self.daily, {"pollutant": "o3", "points": found.handle, "start": "2026-11-25", "end": "2026-11-25"}),
            await self.call(self.forecast, NYC_POINT),
        ]
        failures = []
        for status in (401, 410, 503):
            self.api.status = status
            airnow_client.reset_request_state()
            failures.append(await self.failure(self.hourly, {"pollutant": "o3", "monitors": [NEWARK],
                                                             "start": "2026-11-24", "end": "2026-11-24"}))

        records = [await self.stores.handles.get("user-a", r.handle) for r in results]
        entries = await self.stores.traces.entries(self.env.context.identity.user_id, self.env.run_id)
        text = json.dumps(default=str, obj=[
            [r.recorded() for r in results],
            [r.model_dump(mode="json") for r in records],
            [dataclasses.asdict(e) for e in entries],
            [(f.reason, str(f.result)) for f in failures],
        ])
        self.assertTrue(all(r.status == "done" for r in results))
        self.assertTrue(any(r.url.params.get("API_KEY") == KEY for r in self.api.requests))
        for form in (KEY, "s3cr3t", httpx.QueryParams({"k": KEY}).__str__()[2:]):
            self.assertNotIn(form, text)


class DeclarationTests(unittest.TestCase):
    def test_the_group_and_its_capabilities_register(self):
        registry = CapabilityRegistry()
        registry.add_group(airnow.GROUP)
        for capability in airnow.CAPABILITIES:
            registry.register(capability)

        self.assertEqual(airnow.GROUP.description,
                         "AirNow preliminary monitor data for recent days, temporary smoke monitors, and AQI forecasts.")
        self.assertEqual([c.name for c in registry.in_group("sources.airnow")], [
            "sources.airnow.daily", "sources.airnow.find", "sources.airnow.forecast", "sources.airnow.hourly",
        ])
        self.assertEqual({c.name: c.connector for c in airnow.CAPABILITIES}, {
            "sources.airnow.find": None, "sources.airnow.hourly": "airnow",
            "sources.airnow.daily": None, "sources.airnow.forecast": None,
        })
        self.assertEqual([c.output_kind for c in airnow.CAPABILITIES], ["points", "series", "series", "table"])
        self.assertEqual([c.retrieves for c in airnow.CAPABILITIES], [False, True, True, True])
        self.assertTrue(all(c.retry_safe for c in airnow.CAPABILITIES))
        self.assertEqual(airnow.find.schema()["properties"]["area"]["x-handle-kinds"], ["polygons"])
        self.assertEqual(airnow.hourly.schema()["properties"]["points"]["x-handle-kinds"], ["points"])

    def test_the_catalogue_registers_the_group_and_find_data_lists_monitors(self):
        registry = build_registry()
        self.assertIs(registry.group("sources.airnow"), airnow.GROUP)
        find_data = [c.name for c in BUNDLES["find-data"].capabilities(registry)]
        self.assertIn("sources.airnow.find", find_data)
        self.assertNotIn("sources.airnow.hourly", find_data)
        analyse = {c.name for c in BUNDLES["analyse"].capabilities(registry)}
        self.assertTrue({c.name for c in airnow.CAPABILITIES} <= analyse)

    def test_the_notes_arrive_with_airnow_results_only(self):
        catalogue = load_notes(PACKS, load_registry())
        self.assertIn(airnow.PRODUCT, SOURCE_PRODUCTS)
        self.assertEqual([n.id for n in catalogue.notes_for(datasets=[airnow.PRODUCT])],
                         ["airnow-preliminary-data", "airnow-temporary-monitors"])
        for pollutant in ("o3", "pm25", "no2"):
            ids = [n.id for n in catalogue.notes_for(pollutants=[pollutant])]
            self.assertFalse(any(i.startswith("airnow") for i in ids))

    def test_airnow_is_linked_and_reachable_in_chat(self):
        from tta_backend.services.harness_chat import CONNECT_LINKED, connector_reachable

        self.assertIn("airnow", CONNECT_LINKED)
        self.assertTrue(connector_reachable(None)("airnow"))


if __name__ == "__main__":
    unittest.main()
