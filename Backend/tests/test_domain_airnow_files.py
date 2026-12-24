"""The AirNow file parsers and file store, on cut-down copies of the real files
in a temporary store directory, with a fake HTTP transport and a fake clock."""
import asyncio
import collections
import hashlib
import json
import math
import os
import tempfile
import time
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from tta_backend.domain.monitors import airnow, airnow_files
from tta_backend.domain.monitors.airnow_files import (
    AirNowDailyNotPublished,
    AirNowFileInvalid,
    AirNowFileStore,
    AirNowFileUnavailable,
)

FIXTURES = Path(__file__).parent / "fixtures" / "airnow"
SITES = (FIXTURES / "Monitoring_Site_Locations_V2_nyc.dat").read_bytes()
DAILY = (FIXTURES / "daily_data_v2_20261125_nyc.dat").read_bytes()
REPORTING = (FIXTURES / "reportingarea_nyc.dat").read_bytes()
LAST_MODIFIED = "Thu, 26 Nov 2026 09:15:00 GMT"
NEWER = "Fri, 27 Nov 2026 09:15:00 GMT"
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, **delta):
        self.now += timedelta(**delta)


class FakeFiles:
    """Serves files by URL like files.airnowtech.org, honouring If-Modified-Since."""

    def __init__(self):
        self.files: dict[str, tuple[bytes, str]] = {}
        self.failures: dict[str, object] = {}
        self.requests: list[httpx.Request] = []
        self.delay = 0.0
        self.transport = httpx.MockTransport(self._answer)

    def serve(self, url, content, last_modified=LAST_MODIFIED):
        self.files[url] = (content, last_modified)

    def requests_for(self, url):
        return [r for r in self.requests if str(r.url) == url]

    async def _answer(self, request):
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        url = str(request.url)
        failure = self.failures.get(url)
        if isinstance(failure, int):
            return httpx.Response(failure, text="unavailable")
        if failure is not None:
            raise failure("network down", request=request)
        if url not in self.files:
            return httpx.Response(404, text="Not Found")
        content, last_modified = self.files[url]
        if request.headers.get("If-Modified-Since") == last_modified:
            return httpx.Response(304)
        return httpx.Response(200, content=content, headers={"Last-Modified": last_modified})


class _StoreTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.clock = FakeClock()
        self.fake = FakeFiles()
        self.store = self.make_store()

    def make_store(self, max_bytes=512 * 1024 ** 2, root=None):
        return AirNowFileStore(
            root or self.root, max_bytes=max_bytes, transport=self.fake.transport, clock=self.clock, retry_delays=(0, 0),
        )

    def record(self, relpath):
        return json.loads((self.root / (relpath + ".json")).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


class SiteListParserTests(unittest.TestCase):
    def setUp(self):
        parsed = airnow_files.parse_site_list(SITES.decode())
        self.rows = parsed.rows
        self.assertEqual(parsed.skipped, 0)

    def test_every_station_and_parameter_is_read(self):
        self.assertEqual(len(self.rows), 97)
        self.assertEqual(collections.Counter(r.pollutant for r in self.rows)["o3"], 10)
        self.assertEqual(collections.Counter(r.pollutant for r in self.rows)[None], 35)

    def test_columns_carry_their_meaning(self):
        leonia = next(r for r in self.rows if r.name == "Leonia" and r.parameter == "O3")
        self.assertEqual(leonia.site_id, "34-003-0006")
        self.assertEqual((leonia.aqsid, leonia.full_aqsid, leonia.station_id), ("340030006", "840340030006", "340030006"))
        self.assertEqual((leonia.pollutant, leonia.monitor_type, leonia.status), ("o3", "Permanent", "Active"))
        self.assertEqual((leonia.lat, leonia.lon, leonia.elevation, leonia.gmt_offset), (40.870438, -73.991997, 0.9, -5.0))
        self.assertEqual((leonia.agency_id, leonia.epa_region, leonia.country), ("NJ1", "R2", "US"))
        self.assertEqual(leonia.cbsa_name, "New York-Northern New Jersey-Long Island, NY-NJ-PA")
        self.assertEqual((leonia.state_code, leonia.state, leonia.county_code, leonia.county), ("34", "NJ", "003", "BERGEN"))
        self.assertTrue(leonia.active)
        self.assertFalse(leonia.temporary)
        fort_lee = next(r for r in self.rows if r.name == "Fort Lee")
        self.assertIsNone(fort_lee.elevation)
        self.assertFalse(fort_lee.active)

    def test_temporary_monitors_are_flagged_and_keep_their_airnow_id(self):
        temporary = [r for r in self.rows if r.temporary]
        self.assertEqual([r.site_id for r in temporary], [f"MMAIR100{n}" for n in range(3, 8)])
        self.assertTrue(all(r.active and r.pollutant == "pm25" for r in temporary))

    def test_canadian_stations_keep_their_airnow_id(self):
        canadian = [r for r in self.rows if r.country == "CA"]
        self.assertEqual({r.site_id for r in canadian}, {"000010102"})

    def test_a_wrong_header_is_refused(self):
        with self.assertRaises(AirNowFileInvalid):
            airnow_files.parse_site_list(SITES.decode().replace("StationID", "Station", 1))
        with self.assertRaises(AirNowFileInvalid):
            airnow_files.parse_site_list("")

    def test_a_row_with_a_pipe_in_its_name_is_skipped_and_counted(self):
        parsed = airnow_files.parse_site_list(SITES.decode().replace("|Leonia|", "|Leonia|Park|"))
        self.assertEqual((len(parsed.rows), parsed.skipped), (96, 1))
        self.assertNotIn("Leonia", {r.name for r in parsed.rows})

    def test_more_than_a_small_share_of_bad_rows_is_refused(self):
        with self.assertRaises(AirNowFileInvalid):
            airnow_files.parse_site_list(SITES.decode().replace("|Fort Lee|", "|Fort|Lee|"))

    def test_lines_split_on_newlines_only(self):
        text = SITES.decode().replace("|Leonia|", "|Leo\u0085ni\u2028a|")
        rows = airnow_files.parse_site_list(text).rows
        self.assertEqual(len(rows), 97)
        self.assertIn("Leo\u0085ni\u2028a", {r.name for r in rows})

    def test_a_line_that_is_not_utf8_is_read_as_latin1_alone(self):
        content = SITES.replace(b"|Leonia|", b"|L\xe9o\x85nia|").replace(b"|Bayonne|", "|Bayonn\u00e9|".encode())
        rows = airnow_files.parse_site_list(airnow_files.decode(content)).rows
        names = {r.name for r in rows}
        self.assertEqual(len(rows), 97)
        self.assertIn("L\u00e9o\u0085nia", names)
        self.assertIn("Bayonn\u00e9", names)


class DailyParserTests(unittest.TestCase):
    def setUp(self):
        self.rows = airnow_files.parse_daily(DAILY.decode()).rows

    def test_every_row_is_read_for_its_day(self):
        self.assertEqual(len(self.rows), 33)
        self.assertEqual({r.day for r in self.rows}, {date(2026, 11, 25)})

    def test_mixed_case_labels_map_to_pollutants_and_statistics(self):
        labels = collections.Counter(r.parameter for r in self.rows)
        self.assertEqual(labels, {"PM2.5-24hr": 17, "OZONE-1HR": 5, "OZONE-8HR": 5, "CO-8hr": 3, "SO2-24HR": 3})
        statistic = {(r.pollutant, r.statistic) for r in self.rows}
        for pollutant, wanted in airnow_files.DAILY_STATISTICS.items():
            if pollutant != "pm10":
                self.assertIn((pollutant, wanted), statistic)

    def test_ozone_8hr_values_match_the_file(self):
        values = {r.site_id: (r.value, r.aqi, r.averaging_hours, r.unit) for r in self.rows if r.statistic == "OZONE-8HR"}
        self.assertEqual(values, {
            "34-017-0006": (27.0, 25, 8, "PPB"),
            "36-005-0110": (26.0, 24, 8, "PPB"),
            "36-005-0133": (29.0, 27, 8, "PPB"),
            "36-061-0135": (24.0, 22, 8, "PPB"),
            "34-013-0017": (27.0, 25, 8, "PPB"),
        })

    def test_ozone_8hr_is_the_local_day_maximum_of_the_hourly_values(self):
        hourly = airnow.parse_rows(json.loads((FIXTURES / "data_ozone_nyc_2026112420-2026112705.json").read_text()))
        by_site = collections.defaultdict(dict)
        for reading in hourly:
            by_site[reading.site_id][reading.time - timedelta(hours=5)] = reading.raw
        recomputed = {}
        for site, hours in by_site.items():
            means = []
            for start in range(7, 24):
                first = datetime(2026, 11, 25, start, tzinfo=timezone.utc)
                window = [hours.get(first + timedelta(hours=i)) for i in range(8)]
                window = [v for v in window if v is not None]
                if len(window) >= 6:
                    means.append(sum(window) / len(window))
            recomputed[site] = float(math.floor(max(means)))
        daily = {r.site_id: r.value for r in self.rows if r.statistic == "OZONE-8HR"}
        self.assertEqual(recomputed, daily)

    def test_missing_aqi_is_none_and_ids_take_the_aqs_form(self):
        one_hour = [r for r in self.rows if r.statistic == "OZONE-1HR"]
        self.assertTrue(all(r.aqi is None for r in one_hour))
        newark = next(r for r in self.rows if r.name == "Newark Chestnut" and r.statistic == "OZONE-8HR")
        self.assertEqual((newark.aqsid, newark.site_id), ("840340130017", "34-013-0017"))
        self.assertEqual((newark.lat, newark.lon), (40.72736, -74.17447))
        self.assertEqual(newark.agency, "New Jersey Dept. of Environmental Protection")

    def test_one_short_row_is_skipped_and_two_refuse_the_file(self):
        parsed = airnow_files.parse_daily(DAILY.decode() + "\r\n11/25/26|1|2\r\n")
        self.assertEqual((len(parsed.rows), parsed.skipped), (33, 1))
        with self.assertRaises(AirNowFileInvalid):
            airnow_files.parse_daily(DAILY.decode() + "\r\n11/25/26|1|2\r\n11/25/26|3\r\n")


class ReportingAreaParserTests(unittest.TestCase):
    def setUp(self):
        self.rows = airnow_files.parse_reporting_areas(REPORTING.decode()).rows

    def test_every_row_is_read_with_its_record_type(self):
        self.assertEqual(len(self.rows), 18)
        self.assertEqual(collections.Counter(r.record_type for r in self.rows), {"Y": 3, "O": 6, "F": 9})

    def test_a_forecast_row_carries_its_issue_date_and_day(self):
        nyc = [r for r in self.rows if r.area == "New York City Region" and r.record_type == "F"]
        self.assertEqual([r.valid_date for r in nyc], [date(2026, 11, 27), date(2026, 11, 28), date(2026, 11, 29)])
        first = nyc[0]
        self.assertEqual((first.issue_date, first.day_offset, first.time_zone), (date(2026, 11, 25), 2, "EST"))
        self.assertEqual((first.parameter, first.pollutant, first.aqi, first.category), ("PM2.5", "pm25", 40, "Good"))
        self.assertEqual((first.primary, first.action_day, first.valid_time, first.discussion), (True, False, None, ""))
        self.assertEqual((first.state, first.lat, first.lon), ("NY", 40.8419, -73.8359))
        self.assertEqual(first.agency, "New York Dept. of Environmental Conservation")

    def test_observations_carry_their_time_and_an_empty_aqi_is_none(self):
        observed = next(r for r in self.rows if r.record_type == "O" and not r.primary)
        self.assertEqual(observed.valid_time, "0:00")
        line = REPORTING.decode().splitlines()[0].split("|")
        line[12] = ""
        self.assertIsNone(airnow_files.parse_reporting_areas("|".join(line)).rows[0].aqi)

    def test_a_wrong_column_count_is_refused(self):
        with self.assertRaises(AirNowFileInvalid):
            airnow_files.parse_reporting_areas(SITES.decode())


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class DownloadTests(_StoreTest):
    async def test_a_first_fetch_keeps_the_file_as_served_with_its_record(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)

        result = await self.store.site_list()

        relpath = "sites/Monitoring_Site_Locations_V2.dat"
        self.assertEqual((self.root / relpath).read_bytes(), SITES)
        record = self.record(relpath)
        sha = hashlib.sha256(SITES).hexdigest()
        self.assertEqual(record["source_url"], airnow_files.SITE_LIST_URL)
        self.assertEqual((record["last_modified"], record["size"], record["sha256"]), (LAST_MODIFIED, len(SITES), sha))
        self.assertEqual(record["fetched_at"], NOW.isoformat())
        self.assertEqual(len(result.rows), 97)
        self.assertFalse(result.stale)
        self.assertEqual(result.provenance.lineage(), {
            "source_url": airnow_files.SITE_LIST_URL, "last_modified": LAST_MODIFIED, "sha256": sha, "fetched_at": NOW.isoformat(),
        })
        self.assertEqual(list((self.root / "staging").iterdir()), [])

    async def test_an_unchanged_file_comes_back_as_304_and_the_copy_is_kept(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        first = await self.store.site_list()
        self.clock.advance(days=1)

        again = await self.store.site_list()

        requests = self.fake.requests_for(airnow_files.SITE_LIST_URL)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[1].headers["If-Modified-Since"], LAST_MODIFIED)
        self.assertEqual(again.rows, first.rows)
        self.assertFalse(again.stale)
        self.assertEqual(again.provenance.fetched_at, NOW)
        self.assertEqual(again.provenance.checked_at, NOW + timedelta(days=1))
        self.assertEqual(self.record("sites/Monitoring_Site_Locations_V2.dat")["checked_at"], (NOW + timedelta(days=1)).isoformat())

    async def test_a_changed_file_replaces_the_copy_and_its_parsed_rows(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        shorter = b"\r\n".join(SITES.splitlines()[:5])
        self.fake.serve(airnow_files.SITE_LIST_URL, shorter, NEWER)
        self.clock.advance(days=1)

        result = await self.store.site_list()

        self.assertEqual(len(result.rows), 4)
        self.assertEqual(result.provenance.last_modified, NEWER)
        self.assertEqual((self.root / "sites/Monitoring_Site_Locations_V2.dat").read_bytes(), shorter)

    async def test_a_bad_download_leaves_the_old_copy_in_place(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        record_before = self.record("sites/Monitoring_Site_Locations_V2.dat")
        bad_bodies = [
            b"<html>maintenance</html>",
            SITES.replace(b"StationID", b"Station", 1),
            SITES.replace(b"|Active|", b"|Active||"),
            b"",
        ]
        for body in bad_bodies:
            with self.subTest(body=body[:20]):
                self.fake.serve(airnow_files.SITE_LIST_URL, body, NEWER)
                self.clock.advance(days=1)

                result = await self.store.site_list()

                self.assertTrue(result.stale)
                self.assertEqual(len(result.rows), 97)
                self.assertEqual((self.root / "sites/Monitoring_Site_Locations_V2.dat").read_bytes(), SITES)
                self.assertEqual(self.record("sites/Monitoring_Site_Locations_V2.dat"), record_before)
                self.assertEqual(list((self.root / "staging").iterdir()), [])

    async def test_a_file_over_the_size_limit_is_refused(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        with patch.object(airnow_files, "MAX_FILE_BYTES", len(SITES) - 1), self.assertRaises(AirNowFileUnavailable):
            await self.store.site_list()
        self.assertFalse((self.root / "sites/Monitoring_Site_Locations_V2.dat").exists())

    async def test_concurrent_requests_share_one_download(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        self.fake.serve(airnow_files.daily_url(date(2026, 11, 25)), DAILY)
        self.fake.delay = 0.05

        results = await asyncio.gather(*(self.store.site_list() for _ in range(5)), *(self.store.daily(date(2026, 11, 25)) for _ in range(5)))

        self.assertEqual(len(self.fake.requests_for(airnow_files.SITE_LIST_URL)), 1)
        self.assertEqual(len(self.fake.requests_for(airnow_files.daily_url(date(2026, 11, 25)))), 1)
        self.assertEqual({len(r.rows) for r in results[:5]}, {97})
        self.assertEqual({len(r.rows) for r in results[5:]}, {33})

    async def test_a_kept_copy_is_read_after_a_restart_without_a_download(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        first = await self.store.site_list()

        restarted = await self.make_store().site_list()

        self.assertEqual(len(self.fake.requests), 1)
        self.assertEqual(restarted.rows, first.rows)

    async def test_a_corrupt_copy_is_dropped_and_fetched_again(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        path = self.root / "sites/Monitoring_Site_Locations_V2.dat"
        path.write_bytes(SITES.replace(b"Leonia", b"Lenoia"))

        result = await self.make_store().site_list()

        self.assertEqual(len(self.fake.requests), 2)
        self.assertEqual(path.read_bytes(), SITES)
        self.assertEqual(len(result.rows), 97)

    async def test_old_staging_files_left_by_an_unfinished_download_are_cleared(self):
        staging = self.root / "staging"
        staging.mkdir(parents=True)
        (staging / "leftover-daily.dat").write_bytes(b"partial")
        hour_ago = time.time() - 3600
        os.utime(staging / "leftover-daily.dat", (hour_ago, hour_ago))
        (staging / "in-progress-elsewhere.dat").write_bytes(b"partial")
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)

        await self.store.site_list()

        self.assertEqual([p.name for p in staging.iterdir()], ["in-progress-elsewhere.dat"])

    async def test_a_skipped_row_is_reported_with_the_result(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES.replace(b"|Leonia|", b"|Leonia|Park|"))

        fetched = await self.store.site_list()
        restarted = await self.make_store().site_list()

        self.assertEqual((len(fetched.rows), fetched.skipped_rows), (96, 1))
        self.assertEqual((len(restarted.rows), restarted.skipped_rows), (96, 1))

    async def test_a_failed_replace_leaves_the_old_copy_and_its_record(self):
        relpath = "sites/Monitoring_Site_Locations_V2.dat"
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        record_before = self.record(relpath)
        self.fake.serve(airnow_files.SITE_LIST_URL, b"\r\n".join(SITES.splitlines()[:5]), NEWER)
        self.clock.advance(days=1)
        real_replace = os.replace

        def failing_replace(src, dst):
            if str(dst).endswith(".dat"):
                raise PermissionError("file in use")
            real_replace(src, dst)

        with patch.object(airnow_files.os, "replace", failing_replace):
            result = await self.store.site_list()

        self.assertEqual((len(result.rows), result.kept, result.stale), (4, False, False))
        self.assertEqual(result.provenance.last_modified, NEWER)
        self.assertEqual(self.record(relpath), record_before)
        self.assertEqual((self.root / relpath).read_bytes(), SITES)
        self.assertEqual(list((self.root / "staging").iterdir()), [])


class UnwritableStoreTests(_StoreTest):
    LOGGER = "tta_backend.domain.monitors.airnow_files"

    def write_failures(self, logs):
        return [line for line in logs.output if "airnow_file_write_failed" in line]

    async def test_a_store_that_cannot_write_staging_serves_the_download_unkept(self):
        # A file where the staging directory belongs, as an unwritable directory would be.
        (self.root / "staging").write_bytes(b"")
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)

        with self.assertLogs(self.LOGGER, "WARNING") as logs:
            first = await self.store.site_list()
            self.clock.advance(hours=11)
            again = await self.store.site_list()

        self.assertEqual((len(first.rows), first.kept, first.stale), (97, False, False))
        self.assertEqual(first.provenance.sha256, hashlib.sha256(SITES).hexdigest())
        self.assertEqual((again.rows, again.kept), (first.rows, False))
        self.assertEqual(len(self.fake.requests), 1)
        self.assertEqual(len(self.write_failures(logs)), 1)
        self.assertFalse((self.root / "sites/Monitoring_Site_Locations_V2.dat").exists())

    async def test_the_held_rows_lapse_with_the_file_s_freshness(self):
        (self.root / "staging").write_bytes(b"")
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        self.clock.advance(days=1)

        with self.assertLogs(self.LOGGER, "WARNING") as logs:
            result = await self.store.site_list()

        self.assertEqual(len(self.fake.requests), 2)
        self.assertNotIn("If-Modified-Since", self.fake.requests[1].headers)
        self.assertFalse(result.kept)
        self.assertEqual(len(self.write_failures(logs)), 1)

    async def test_a_store_root_that_cannot_be_created_serves_all_three_files(self):
        blocked = self.root / "not-a-directory"
        blocked.write_bytes(b"")
        store = self.make_store(root=blocked / "airnow_store")
        day = NOW.date() - timedelta(days=1)
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        self.fake.serve(airnow_files.REPORTING_AREA_URL, REPORTING)
        self.fake.serve(airnow_files.daily_url(day), DAILY)

        with self.assertLogs(self.LOGGER, "WARNING") as logs:
            results = [await store.site_list(), await store.reporting_areas(), await store.daily(day)]
            self.clock.advance(minutes=20)
            again = [await store.site_list(), await store.reporting_areas(), await store.daily(day)]

        self.assertEqual([(len(r.rows), r.kept) for r in results], [(97, False), (18, False), (33, False)])
        self.assertEqual([r.kept for r in again], [False, False, False])
        self.assertEqual(len(self.fake.requests), 3)
        self.assertEqual(len(self.write_failures(logs)), 3)

        self.clock.advance(minutes=15)
        await store.reporting_areas()
        await store.daily(day)
        self.assertEqual(len(self.fake.requests), 4)
        self.clock.advance(minutes=30)
        await store.daily(day)
        self.assertEqual(len(self.fake.requests), 5)

    async def test_a_later_write_that_succeeds_keeps_the_file_again(self):
        (self.root / "staging").write_bytes(b"")
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        (self.root / "staging").unlink()
        self.clock.advance(days=1)

        result = await self.store.site_list()

        self.assertTrue(result.kept)
        self.assertEqual((self.root / "sites/Monitoring_Site_Locations_V2.dat").read_bytes(), SITES)
        self.assertEqual(self.store._held, {})


class SiteListFreshnessTests(_StoreTest):
    async def test_the_site_list_is_checked_once_a_day(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        self.clock.advance(hours=11)
        await self.store.site_list()
        self.assertEqual(len(self.fake.requests), 1)
        self.clock.advance(hours=1)
        await self.store.site_list()
        self.assertEqual(len(self.fake.requests), 2)

    async def test_a_failed_check_uses_the_copy_of_any_age_after_retrying(self):
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        self.fake.failures[airnow_files.SITE_LIST_URL] = 503
        self.clock.advance(days=40)

        result = await self.store.site_list()

        self.assertEqual(len(self.fake.requests), 4)
        self.assertTrue(result.stale)
        self.assertEqual(result.stale_age, timedelta(days=40))
        self.assertEqual(result.provenance.fetched_at, NOW)
        self.assertEqual(len(result.rows), 97)

    async def test_no_copy_and_a_failed_fetch_is_unavailable(self):
        self.fake.failures[airnow_files.SITE_LIST_URL] = httpx.ConnectError
        with self.assertRaises(AirNowFileUnavailable) as caught:
            await self.store.site_list()
        self.assertEqual(caught.exception.category, "provider_unavailable")
        self.assertIsInstance(caught.exception, airnow.AirNowUnavailable)


class DailyFreshnessTests(_StoreTest):
    async def test_a_daily_file_is_kept_under_its_year_and_day(self):
        day = date(2026, 11, 25)
        self.fake.serve(airnow_files.daily_url(day), DAILY)

        result = await self.store.daily(day)

        self.assertEqual(airnow_files.daily_url(day), "https://files.airnowtech.org/airnow/2026/20261125/daily_data_v2.dat")
        self.assertEqual((self.root / "daily/2026/20261125.dat").read_bytes(), DAILY)
        self.assertEqual(self.record("daily/2026/20261125.dat")["source_url"], airnow_files.daily_url(day))
        self.assertEqual(len(result.rows), 33)

    async def test_a_day_at_least_two_days_old_is_final(self):
        day = NOW.date() - timedelta(days=2)
        self.fake.serve(airnow_files.daily_url(day), DAILY)
        await self.store.daily(day)
        self.clock.advance(days=30)

        await self.store.daily(day)

        self.assertEqual(len(self.fake.requests), 1)

    async def test_a_newer_day_is_checked_again_after_an_hour_until_it_is_final(self):
        day = NOW.date() - timedelta(days=1)
        url = airnow_files.daily_url(day)
        self.fake.serve(url, DAILY)
        await self.store.daily(day)
        self.clock.advance(minutes=59)
        await self.store.daily(day)
        self.assertEqual(len(self.fake.requests), 1)

        self.clock.advance(minutes=2)
        result = await self.store.daily(day)
        self.assertEqual(len(self.fake.requests), 2)
        self.assertEqual(self.fake.requests[1].headers["If-Modified-Since"], LAST_MODIFIED)
        self.assertFalse(result.stale)

        self.clock.now = datetime.combine(day + timedelta(days=2), datetime.min.time(), timezone.utc) + timedelta(minutes=5)
        await self.store.daily(day)
        self.assertEqual(len(self.fake.requests), 3)
        self.clock.advance(days=10)
        await self.store.daily(day)
        self.assertEqual(len(self.fake.requests), 3)

    async def test_a_failed_refresh_of_a_newer_day_is_unavailable_after_retrying(self):
        day = NOW.date() - timedelta(days=1)
        url = airnow_files.daily_url(day)
        self.fake.serve(url, DAILY)
        await self.store.daily(day)
        self.fake.failures[url] = httpx.ReadTimeout
        self.clock.advance(hours=2)

        with self.assertRaises(AirNowFileUnavailable):
            await self.store.daily(day)

        self.assertEqual(len(self.fake.requests_for(url)), 4)

    async def test_an_unpublished_day_is_remembered_for_fifteen_minutes(self):
        day = NOW.date()
        url = airnow_files.daily_url(day)

        with self.assertRaises(AirNowDailyNotPublished) as caught:
            await self.store.daily(day)
        self.assertEqual(caught.exception.category, "no_data")
        self.assertEqual(caught.exception.day, day)
        self.assertIn(day.isoformat(), str(caught.exception))
        self.assertNotIsInstance(caught.exception, airnow.AirNowUnavailable)

        self.fake.serve(url, DAILY)
        self.clock.advance(minutes=14)
        with self.assertRaises(AirNowDailyNotPublished):
            await self.store.daily(day)
        self.assertEqual(len(self.fake.requests), 1)

        self.clock.advance(minutes=2)
        result = await self.store.daily(day)
        self.assertEqual(len(self.fake.requests), 2)
        self.assertEqual(len(result.rows), 33)

    async def test_a_future_day_is_not_published_without_a_request(self):
        with self.assertRaises(AirNowDailyNotPublished):
            await self.store.daily(NOW.date() + timedelta(days=1))
        self.assertEqual(self.fake.requests, [])

    async def test_only_the_last_eight_parsed_days_stay_in_memory(self):
        days = [date(2026, 11, 1) + timedelta(days=n) for n in range(10)]
        for day in days:
            self.fake.serve(airnow_files.daily_url(day), DAILY)
            await self.store.daily(day)
        self.assertEqual(len(self.store._parsed_daily), 8)
        self.assertNotIn("daily/2026/20261101.dat", self.store._parsed_daily)

        result = await self.store.daily(days[0])

        self.assertEqual(len(result.rows), 33)
        self.assertEqual(len(self.fake.requests), 10)


class EvictionTests(_StoreTest):
    async def _entry_bytes(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        probe = self.make_store(root=directory.name)
        self.fake.serve(airnow_files.daily_url(date(2026, 1, 1)), DAILY)
        await probe.daily(date(2026, 1, 1))
        self.fake.requests.clear()
        return probe.store_size_bytes()

    async def test_the_least_recently_read_daily_files_go_first_at_the_cap(self):
        entry = await self._entry_bytes()
        store = self.make_store(max_bytes=3 * entry + entry // 2)
        days = [date(2026, 11, n) for n in (1, 2, 3, 4)]
        for day in days:
            self.fake.serve(airnow_files.daily_url(day), DAILY)
        for day in days[:3]:
            await store.daily(day)
        await store.daily(days[0])

        await store.daily(days[3])

        kept = sorted(p.name for p in (self.root / "daily/2026").glob("*.dat"))
        self.assertEqual(kept, ["20261101.dat", "20261103.dat", "20261104.dat"])
        self.assertFalse((self.root / "daily/2026/20261102.dat.json").exists())
        self.assertLessEqual(store.store_size_bytes(), 3 * entry + entry // 2)
        await store.daily(days[1])
        self.assertEqual(len(self.fake.requests_for(airnow_files.daily_url(days[1]))), 2)

    async def test_the_site_list_and_forecasts_are_never_evicted(self):
        entry = await self._entry_bytes()
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        self.fake.serve(airnow_files.REPORTING_AREA_URL, REPORTING)
        store = self.make_store(max_bytes=len(SITES) + len(REPORTING) + 2000 + entry + entry // 2)
        await store.site_list()
        await store.reporting_areas()
        for n in (1, 2):
            self.fake.serve(airnow_files.daily_url(date(2026, 11, n)), DAILY)
            await store.daily(date(2026, 11, n))

        self.assertTrue((self.root / "sites/Monitoring_Site_Locations_V2.dat").exists())
        self.assertTrue((self.root / "reporting/reportingarea.dat").exists())
        self.assertEqual([p.name for p in (self.root / "daily/2026").glob("*.dat")], ["20261102.dat"])

    async def test_a_file_that_cannot_fit_is_served_without_being_kept(self):
        store = self.make_store(max_bytes=100)
        self.fake.serve(airnow_files.daily_url(date(2026, 11, 1)), DAILY)

        result = await store.daily(date(2026, 11, 1))

        self.assertEqual(len(result.rows), 33)
        self.assertFalse((self.root / "daily/2026/20261101.dat").exists())

    async def test_a_file_that_cannot_fit_evicts_nothing_and_keeps_its_old_copy(self):
        entry = await self._entry_bytes()
        self.fake.serve(airnow_files.SITE_LIST_URL, SITES)
        await self.store.site_list()
        site_bytes = self.store.store_size_bytes()
        store = self.make_store(max_bytes=site_bytes + 2 * entry + 100)
        for n in (1, 2):
            self.fake.serve(airnow_files.daily_url(date(2026, 11, n)), DAILY)
            await store.daily(date(2026, 11, n))
        doubled = SITES + b"\r\n" + b"\r\n".join(SITES.splitlines()[1:])
        self.fake.serve(airnow_files.SITE_LIST_URL, doubled, NEWER)
        self.clock.advance(days=1)

        result = await store.site_list()

        self.assertEqual(len(result.rows), 194)
        self.assertEqual(result.provenance.last_modified, NEWER)
        self.assertEqual((self.root / "sites/Monitoring_Site_Locations_V2.dat").read_bytes(), SITES)
        self.assertEqual(sorted(p.name for p in (self.root / "daily/2026").glob("*.dat")), ["20261101.dat", "20261102.dat"])

    async def test_a_daily_file_that_cannot_be_deleted_is_not_counted_as_evicted(self):
        entry = await self._entry_bytes()
        store = self.make_store(max_bytes=3 * entry + entry // 2)
        days = [date(2026, 11, n) for n in (1, 2, 3, 4)]
        for day in days:
            self.fake.serve(airnow_files.daily_url(day), DAILY)
        for day in days[:3]:
            await store.daily(day)
        held_open = self.root / "daily/2026/20261101.dat"
        real_unlink = Path.unlink

        def unlink(path, *args, **kwargs):
            if path == held_open:
                raise PermissionError("the file is open")
            real_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", unlink):
            await store.daily(days[3])

        kept = sorted(p.name for p in (self.root / "daily/2026").glob("*.dat"))
        self.assertEqual(kept, ["20261101.dat", "20261103.dat", "20261104.dat"])
        self.assertTrue((self.root / "daily/2026/20261101.dat.json").exists())
        self.assertLessEqual(store.store_size_bytes(), 3 * entry + entry // 2)

    async def test_a_daily_file_evicted_after_it_was_found_is_fetched_again(self):
        day = date(2026, 11, 1)
        self.fake.serve(airnow_files.daily_url(day), DAILY)
        await self.store.daily(day)
        store = self.make_store()
        found = store._copy

        def found_then_evicted(spec):
            record = found(spec)
            store._remove_files(spec.relpath)
            store._copy = found
            return record

        store._copy = found_then_evicted

        result = await store.daily(day)

        self.assertEqual(len(result.rows), 33)
        self.assertFalse(result.stale)
        requests = self.fake.requests_for(airnow_files.daily_url(day))
        self.assertEqual(len(requests), 2)
        self.assertNotIn("If-Modified-Since", requests[1].headers)
        self.assertTrue((self.root / "daily/2026/20261101.dat").exists())


class ForecastFreshnessTests(_StoreTest):
    def setUp(self):
        super().setUp()
        self.fake.serve(airnow_files.REPORTING_AREA_URL, REPORTING)

    async def test_forecasts_are_refreshed_once_the_copy_is_30_minutes_old(self):
        await self.store.reporting_areas()
        self.clock.advance(minutes=29)
        await self.store.reporting_areas()
        self.assertEqual(len(self.fake.requests), 1)
        self.clock.advance(minutes=2)
        result = await self.store.reporting_areas()
        self.assertEqual(len(self.fake.requests), 2)
        self.assertEqual(len(result.rows), 18)
        self.assertTrue((self.root / "reporting/reportingarea.dat.json").exists())

    async def test_a_failed_refresh_uses_a_copy_under_six_hours_old(self):
        await self.store.reporting_areas()
        self.fake.failures[airnow_files.REPORTING_AREA_URL] = 502
        self.clock.advance(hours=5, minutes=59)

        result = await self.store.reporting_areas()

        self.assertTrue(result.stale)
        self.assertEqual(result.stale_age, timedelta(hours=5, minutes=59))
        self.assertEqual(len(result.rows), 18)

    async def test_a_failed_refresh_with_an_older_copy_is_unavailable(self):
        await self.store.reporting_areas()
        self.fake.failures[airnow_files.REPORTING_AREA_URL] = 502
        self.clock.advance(hours=6, minutes=1)

        with self.assertRaises(AirNowFileUnavailable):
            await self.store.reporting_areas()


class DefaultStoreTests(unittest.TestCase):
    def test_the_default_store_is_built_from_settings(self):
        airnow_files.reset_default_store()
        self.addCleanup(airnow_files.reset_default_store)
        settings = SimpleNamespace(airnow_store_dir="/tmp/airnow_store_test", airnow_store_max_bytes=1234)
        with patch.object(airnow_files, "get_settings", lambda: settings):
            store = airnow_files.default_store()
            self.assertIs(airnow_files.default_store(), store)
        self.assertEqual((store._root, store._max_bytes), (Path("/tmp/airnow_store_test"), 1234))

    def test_settings_default_to_the_documented_values(self):
        from tta_backend.infrastructure.settings import Settings

        with patch.dict("os.environ", {}, clear=False) as env:
            for name in ("AIRNOW_REQUESTS_PER_HOUR", "AIRNOW_STORE_DIR", "AIRNOW_STORE_MAX_BYTES"):
                env.pop(name, None)
            settings = Settings()
        self.assertEqual(settings.airnow_requests_per_hour, 200)
        self.assertEqual(settings.airnow_store_dir, "/app/airnow_store")
        self.assertEqual(settings.airnow_store_max_bytes, 512 * 1024 ** 2)


HOUR = datetime(2026, 11, 27, 9, tzinfo=timezone.utc)
HOURLY = (FIXTURES / "HourlyData_2026122312_nj.dat").read_bytes()


class HourlyFileTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.files = FakeFiles()
        self.clock = FakeClock()
        self.url = airnow_files.hourly_url(HOUR)

    def store(self, **kwargs):
        return AirNowFileStore(
            self._tmp.name, max_bytes=kwargs.pop("max_bytes", 10**9), transport=self.files.transport,
            clock=self.clock, retry_delays=(0.0, 0.0),
        )

    def test_weather_rows_are_read_with_utc_times_and_the_file_unit(self):
        parsed = airnow_files.parse_hourly(HOURLY.decode())
        self.assertEqual({row.parameter for row in parsed.rows} - airnow_files.WEATHER_PARAMETERS, set())
        row = next(r for r in parsed.rows if r.aqsid == "340170006" and r.parameter == "WS")
        self.assertEqual(
            (row.time, row.unit, row.value), (datetime(2026, 12, 23, 12, tzinfo=timezone.utc), "M/S", 2.2),
        )
        missing = airnow_files.parse_hourly("12/23/26|12:00|1|n|0|TEMP|C|-999|a\n")
        self.assertEqual((missing.rows, missing.skipped), ([], 0))
        unreadable = airnow_files.parse_hourly("12/23/26|12:00|1|n|0|TEMP|C|x|a\n")
        self.assertEqual(unreadable.skipped, 1)

    async def test_a_recent_hour_is_checked_again_and_an_old_one_is_final(self):
        self.files.serve(self.url, HOURLY)
        store = self.store()
        await store.hourly(HOUR)
        self.clock.advance(minutes=20)
        await store.hourly(HOUR)
        self.assertEqual(len(self.files.requests), 1)
        self.clock.advance(minutes=20)
        await store.hourly(HOUR)
        self.assertEqual(len(self.files.requests), 2)
        self.clock.advance(days=4)
        await store.hourly(HOUR)
        self.clock.advance(days=30)
        await store.hourly(HOUR)
        self.assertEqual(len(self.files.requests), 3)

    async def test_a_missing_hour_is_remembered_briefly(self):
        store = self.store()
        for _ in range(2):
            with self.assertRaises(airnow_files.AirNowHourlyNotPublished):
                await store.hourly(HOUR)
        self.assertEqual(len(self.files.requests), 1)
        self.clock.advance(minutes=6)
        self.files.serve(self.url, HOURLY)
        self.assertTrue((await store.hourly(HOUR)).rows)

    async def test_hourly_files_are_evicted_at_the_size_cap(self):
        later = HOUR + timedelta(hours=1)
        self.files.serve(self.url, HOURLY)
        self.files.serve(airnow_files.hourly_url(later), HOURLY)
        store = self.store(max_bytes=int(len(HOURLY) * 1.5))
        await store.hourly(HOUR)
        await store.hourly(later)
        kept = sorted(path.name for path in (Path(self._tmp.name) / "hourly").rglob("*.dat"))
        self.assertEqual(kept, ["2026112710.dat"])


if __name__ == "__main__":
    unittest.main()
