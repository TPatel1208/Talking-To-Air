"""Each shipped workflow run end to end in memory: the real capabilities on a fake earthdata service, AQS, AirNow, NOAA and EMBER archives."""
import dataclasses
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import xarray as xr

from tests.ember_fixture import FakeEmber
from tests.test_harness_grids import layered_retrieval
from tests.test_harness_sources_airnow import DAILY, REPORTING, SITES, FakeAirNow, FakeFiles
from tests.test_harness_sources_airnow import KEY as AIRNOW_KEY
from tests.test_harness_sources_airnow import NOW as AIRNOW_NOW
from tests.test_harness_sources_monitors import FakeAqs, daily_row, monitor_row
from tests.test_harness_sources_monitors import SECRET as AQS_SECRET
from tests.test_harness_sources_satellite import NO2, FakeService
from tests.test_harness_sources_imagery import gibs_image
from tests.test_harness_sources_smoke import smoke_archive
from tests.test_harness_workflow_runner import AREA_ENTRY, Fixture, three_days
from tta_backend.datasets.registry import load_registry
from tta_backend.domain.monitors import airnow as airnow_client
from tta_backend.domain.monitors import airnow_files
from tta_backend.domain.monitors import aqs as aqs_client
from tta_backend.domain.monitors.airnow_files import AirNowFileStore
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.capabilities.operations import fire_ozone
from tta_backend.harness.capabilities.sources import ember, imagery, smoke
from tta_backend.harness.handles import HandleRecord
from tta_backend.harness.results import Gap, Mode, Result
from tta_backend.harness.testing import FixedClock, StaticCredentials
from tta_backend.harness.workflows.loader import load_packs

PACKS = Path(__file__).resolve().parent.parent / "packs"
EDL_SECRET = "edl-packs-run-secret-5d2a"
JUNE = {"start": "2024-06-01", "end": "2024-06-03"}
JULY = {"start": "2024-06-10", "end": "2024-06-12"}
SMOKE_DATE = "2026-01-01"

GET_DATA = "sources.satellite.get_data"
MAP = "render.map"
TIMESERIES = "render.timeseries"
TABLE = "render.table"
POINT = "sources.satellite.get_point_series"
REGIONAL = "operations.regional_series"
STATISTIC = "operations.statistic"

# Two ozone monitors inside New Jersey; site A is above the 8-hour level on one day.
SITE_A = {"state_code": "34", "county_code": "003", "site_number": "0010", "latitude": 40.8, "longitude": -74.1,
          "local_site_name": "Bergen"}
SITE_B = {"state_code": "34", "county_code": "007", "site_number": "0003", "latitude": 39.9, "longitude": -75.0,
          "local_site_name": "Camden"}
# One plume over New Jersey and one far away.
PLUMES = [
    ((-75.0, 39.5, -74.0, 40.5), "Heavy", "2026001 1500", "2026001 1700"),
    ((-120.0, 35.0, -110.0, 40.0), "Light", "2026001 1200", "2026001 1400"),
]


def aqs_rows() -> dict[str, list[dict[str, Any]]]:
    return {
        "monitors": [monitor_row(SITE_A), monitor_row(SITE_B)],
        "sampleData": [],
        "dailyData": [
            daily_row(SITE_A, "2024-06-01", 0.075), daily_row(SITE_A, "2024-06-02", 0.065),
            daily_row(SITE_B, "2024-06-01", 0.060), daily_row(SITE_B, "2024-06-02", 0.055),
        ],
    }


def layered_for_new_jersey(day: str) -> xr.Dataset:
    ds = layered_retrieval(axes_as_variables=True, day=day)
    return ds.assign_coords(latitude=np.array([39.5, 40.5]), longitude=np.array([-75.0, -74.0]))


def step(capability: str, step_id: str, status: str = "done") -> tuple[str, str, str, str]:
    return ("use", capability, step_id, status)


def fetch(capability: str, step_id: str) -> list[tuple[str, str, str, str]]:
    """A retrieval is saved as waiting, then finishes."""
    return [step(capability, step_id, "waiting"), step(capability, step_id)]


class PackRun(unittest.IsolatedAsyncioTestCase):
    maxDiff = None

    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = FakeService()
        self.service.make_file = lambda day: three_days(day, 2e15 if day < "2024-06-05" else 3e15)
        self.aqs = FakeAqs(aqs_rows())
        registry = build_registry()
        self.catalogue = load_packs(PACKS, registry, load_registry())

        async def open_retrieval(user_id: str, record: HandleRecord) -> Any:
            return self.service.files[record.id]

        self.f = Fixture(
            tmp.name, registry, self.catalogue, earthdata=self.service.earthdata(), open_retrieval=open_retrieval,
            credentials={"earthdata": EDL_SECRET, "epa_aqs": AQS_SECRET},
        )
        aqs_client.reset_request_state()
        self.addCleanup(aqs_client.reset_request_state)
        real_fetcher = aqs_client.fetcher
        patches = (
            patch.object(aqs_client, "fetcher", lambda credential: real_fetcher(credential, transport=self.aqs.transport)),
            patch.object(aqs_client.asyncio, "sleep", AsyncMock()),
            patch.object(smoke, "download_archive", AsyncMock(return_value=smoke_archive(PLUMES))),
            patch.object(imagery, "fetch_image", AsyncMock(side_effect=gibs_image)),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    async def run_workflow(self, name: str, inputs: dict[str, Any]) -> tuple[Result, list[tuple[str, str | None, str | None, str]]]:
        result = await self.f.start(inputs, name=name)
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(result.mode, Mode.draft(name, 1))
        self.assertEqual(await self.f.run_status(result.trace_id), "done")
        return result, await self.f.entries(result.trace_id)

    def assert_charts_stored(self, result: Result, count: int = 1) -> None:
        self.assertEqual(len(result.charts), count)
        for chart in result.charts:
            self.assertIn(chart, self.f.artifacts.stored)

    def names(self, result: Result) -> list[str]:
        return [finding.name for finding in result.findings]


class SatelliteWorkflowRuns(PackRun):
    async def test_map(self):
        result, entries = await self.run_workflow("map", {"quantity": NO2, "area": "New Jersey", "dates": JUNE})
        self.assertEqual(entries, [AREA_ENTRY, *fetch(GET_DATA, "data"), step(MAP, "figure")])
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), [])
        self.assertEqual(result.handles, ("obs_1",))
        self.assertEqual(self.service.jobs, {"job_1": "obs_1"})

    async def test_map_with_a_named_product(self):
        result, entries = await self.run_workflow(
            "map", {"quantity": NO2, "area": "New Jersey", "dates": JUNE, "named": "TEMPO_NO2"},
        )
        self.assertEqual(entries, [AREA_ENTRY, *fetch(GET_DATA, "data"), step(MAP, "figure")])
        self.assert_charts_stored(result)
        self.assertTrue(result.disclosures[0].startswith("Product: TEMPO_NO2"))
        self.assertIn("it was named in the request", result.disclosures[0])

    async def test_timeseries_in_region_mode(self):
        result, entries = await self.run_workflow("timeseries", {"quantity": NO2, "area": "New Jersey", "dates": JUNE})
        # Steps ready together are written in the spec's file order, so a skipped branch interleaves with the live one.
        self.assertEqual(entries, [
            AREA_ENTRY,
            step(GET_DATA, "data", "waiting"),
            step(POINT, "point", "skipped"),
            step(GET_DATA, "data"),
            step(REGIONAL, "series"),
            step(TIMESERIES, "point_figure", "skipped"),
            step(STATISTIC, "point_average", "skipped"),
            step(TIMESERIES, "figure"),
            step(STATISTIC, "average"),
        ])
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), ["days_with_data", "series_mean", "series_max", "series_min"])

    async def test_timeseries_in_point_mode(self):
        self.service.series = pd.DataFrame({
            "time": ["2024-06-01T15:00:00Z", "2024-06-02T15:00:00Z", "2024-06-03T15:00:00Z"],
            "vertical_column_troposphere": [1.0e15, 2.0e15, 3.0e15],
        })
        result, entries = await self.run_workflow(
            "timeseries", {"quantity": NO2, "area": "New Jersey", "dates": JUNE, "mode": "point"},
        )
        self.assertEqual(entries, [
            AREA_ENTRY,
            step(GET_DATA, "data", "skipped"),
            step(POINT, "point", "waiting"),
            step(POINT, "point"),
            step(REGIONAL, "series", "skipped"),
            step(TIMESERIES, "point_figure"),
            step(STATISTIC, "point_average"),
            step(TIMESERIES, "figure", "skipped"),
            step(STATISTIC, "average", "skipped"),
        ])
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), ["point_days_with_data", "point_mean"])

    async def test_timeseries_with_a_named_product(self):
        result, _ = await self.run_workflow(
            "timeseries", {"quantity": NO2, "area": "New Jersey", "dates": JUNE, "named": "TEMPO_NO2"},
        )
        self.assertTrue(result.disclosures[0].startswith("Product: TEMPO_NO2"))
        self.assertIn("it was named in the request", result.disclosures[0])

    async def test_point_timeseries_with_a_named_product(self):
        self.service.series = pd.DataFrame({
            "time": ["2024-06-01T15:00:00Z", "2024-06-02T15:00:00Z"],
            "vertical_column_troposphere": [1.0e15, 2.0e15],
        })
        result, _ = await self.run_workflow(
            "timeseries", {"quantity": NO2, "area": "New Jersey", "dates": JUNE, "mode": "point", "named": "TEMPO_NO2"},
        )
        self.assertTrue(result.disclosures[0].startswith("Product: TEMPO_NO2"))

    async def test_vertical_profile_with_a_named_product(self):
        self.service.make_file = layered_for_new_jersey
        result, _ = await self.run_workflow(
            "vertical-profile",
            {"area": "New Jersey", "dates": {"start": "2024-06-01", "end": "2024-06-01"}, "named": "TEMPO_O3PROF"},
        )
        self.assertTrue(result.disclosures[0].startswith("Product: TEMPO_O3PROF"))
        self.assertIn("it was named in the request", result.disclosures[0])

    async def test_period_comparison_with_a_named_product_keeps_both_periods_on_it(self):
        result, _ = await self.run_workflow(
            "period-comparison",
            {"quantity": NO2, "area": "New Jersey", "first": JUNE, "second": JULY, "named": "TEMPO_NO2"},
        )
        self.assertEqual(result.status, "done", result.reason)
        self.assertTrue(result.disclosures[0].startswith("Product: TEMPO_NO2"))
        self.assertEqual(len(self.service.jobs), 2)

    async def test_vertical_profile(self):
        self.service.make_file = layered_for_new_jersey
        result, entries = await self.run_workflow(
            "vertical-profile", {"area": "New Jersey", "dates": {"start": "2024-06-01", "end": "2024-06-01"}},
        )
        self.assertEqual(entries, [
            AREA_ENTRY, *fetch(GET_DATA, "data"),
            step("operations.vertical_profile", "profile"),
            step("render.profile", "figure"),
        ])
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), ["layers"])

    async def test_period_comparison(self):
        result, entries = await self.run_workflow(
            "period-comparison", {"quantity": NO2, "area": "New Jersey", "first": JUNE, "second": JULY},
        )
        done = [e for e in entries if e[3] == "done"]
        self.assertEqual(entries[0], AREA_ENTRY)
        self.assertEqual(
            sorted(e[2] for e in done),
            sorted(["input.area", "first_data", "second_data", "first_mean", "second_mean", "diff", "figure", "stat"]),
        )
        self.assertEqual(len(self.service.jobs), 2)
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), ["mean_change", "percent_change", "largest_increase", "largest_decrease"])
        mean_change = next(f for f in result.findings if f.name == "mean_change")
        # The second period is the later, higher one, so the change is positive.
        self.assertAlmostEqual(float(mean_change.value) / 1e15, 1.0, places=6)


class CadenceWorkflowRuns(PackRun):
    """Version 2 of map, timeseries and period-comparison passes the requested cadence to every retrieval."""

    MONTHLY = "TROPOMI_NO2"

    async def start_v2(self, name: str, inputs: dict[str, Any]) -> Result:
        return await self.f.start({"quantity": NO2, "area": "New Jersey", **inputs}, name=name, version=2)

    async def test_a_daily_request_against_a_monthly_product_is_refused(self):
        cases = {
            "map": {"dates": JUNE},
            "timeseries": {"dates": JUNE},
            "period-comparison": {"first": JUNE, "second": JULY},
        }
        for name, inputs in cases.items():
            with self.subTest(name):
                result = await self.start_v2(name, {**inputs, "named": self.MONTHLY, "cadence": "daily"})
                self.assertEqual(result.status, "insufficient_evidence")
                self.assertIn("so daily values are not available", result.reason or "")
                self.assertEqual(result.mode, Mode.draft(name, 2))

    async def test_a_daily_point_request_is_refused_before_any_retrieval(self):
        result = await self.start_v2(
            "timeseries", {"dates": JUNE, "mode": "point", "named": self.MONTHLY, "cadence": "daily"},
        )
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIn("so daily values are not available", result.reason or "")
        self.assertEqual(self.service.jobs, {})

    async def test_a_monthly_request_is_accepted_by_a_monthly_product(self):
        result = await self.start_v2("map", {"dates": JUNE, "named": self.MONTHLY, "cadence": "monthly"})
        self.assertNotIn("values are not available", result.reason or "")

    async def test_no_cadence_keeps_the_monthly_product_as_before(self):
        result = await self.start_v2("map", {"dates": JUNE, "named": self.MONTHLY})
        self.assertNotIn("values are not available", result.reason or "")
        v1 = await self.f.start({"quantity": NO2, "area": "New Jersey", "dates": JUNE, "named": self.MONTHLY}, name="map")
        self.assertEqual(v1.status, result.status)

    async def test_version_one_ignores_a_cadence_input(self):
        result = await self.f.start(
            {"quantity": NO2, "area": "New Jersey", "dates": JUNE, "named": self.MONTHLY, "cadence": "daily"}, name="map",
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("not an input", result.reason or "")


class GroundWorkflowRuns(PackRun):
    inputs = {"pollutant": "o3", "area": "New Jersey", "dates": {"start": "2024-06-01", "end": "2024-06-02"}}
    EXCEEDANCE_FINDINGS = [
        "monitors_found", "exceedance_days", "monitor_days_exceeding", "naaqs_level", "highest_exceeding_value",
    ]

    def expected(self, view: str) -> list[tuple[str, str, str, str]]:
        def status(shown: bool) -> str:
            return "done" if shown else "skipped"

        # Steps ready together are written in the spec's file order.
        return [
            AREA_ENTRY,
            step("sources.monitors.find", "find"),
            step("sources.monitors.readings", "readings", status(view == "series")),
            step("sources.monitors.daily_summary", "summary", status(view in ("map", "table"))),
            step("sources.monitors.exceedance_days", "exceedances"),
            step(TIMESERIES, "figure_series", status(view == "series")),
            step("render.monitor_map", "figure_map", status(view == "map")),
            step(TABLE, "figure_table", status(view == "table")),
            step(TABLE, "figure_exceedances", status(view == "exceedances")),
        ]

    async def run_view(self, view: str) -> Result:
        result, entries = await self.run_workflow("monitor-readings", {**self.inputs, "view": view})
        self.assertEqual(entries, self.expected(view))
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), self.EXCEEDANCE_FINDINGS)
        return result

    async def test_series_view(self):
        await self.run_view("series")

    async def test_map_view(self):
        await self.run_view("map")

    async def test_table_view(self):
        await self.run_view("table")

    async def test_exceedances_view(self):
        result = await self.run_view("exceedances")
        days = next(f for f in result.findings if f.name == "exceedance_days")
        self.assertEqual(days.value, 1)

    async def test_the_default_view_is_a_series(self):
        result, entries = await self.run_workflow("monitor-readings", self.inputs)
        self.assertEqual(entries, self.expected("series"))
        self.assert_charts_stored(result)

    async def test_version_3_gives_the_reading_level_in_every_view(self):
        for view in ("series", "map", "table", "exceedances"):
            with self.subTest(view=view):
                result = await self.f.start({**self.inputs, "view": view}, name="monitor-readings", version=3)
                self.assertEqual(result.status, "done", result.reason)
                names = self.names(result)
                self.assertIn("reading_mean", names)
                self.assertIn("reading_max", names)
                self.assert_charts_stored(result)


def use_airnow_fakes(test: unittest.IsolatedAsyncioTestCase) -> tuple[FakeFiles, FakeAirNow]:
    """AirNow's recorded files, with 2026-11-25 the one daily file, in a temporary store, and its hourly
    replies, for the rest of ``test``."""
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    files = FakeFiles()
    files.files = {
        airnow_files.SITE_LIST_URL: SITES,
        airnow_files.daily_url(AIRNOW_NOW.date().replace(day=25)): DAILY,
        airnow_files.REPORTING_AREA_URL: REPORTING,
    }
    api = FakeAirNow()
    store = AirNowFileStore(
        tmp.name, max_bytes=10**9, transport=files.transport, clock=lambda: AIRNOW_NOW, retry_delays=(0.0, 0.0),
    )
    real_fetch_hourly = airnow_client.fetch_hourly

    async def fetch_hourly(*args: Any, transport: Any = None, **kwargs: Any) -> Any:
        return await real_fetch_hourly(*args, transport=api.transport, **kwargs)

    airnow_client.reset_request_state()
    test.addCleanup(airnow_client.reset_request_state)
    for patcher in (
        patch.object(airnow_files, "_default_store", store),
        patch.object(airnow_client, "fetch_hourly", fetch_hourly),
        patch.object(airnow_client.asyncio, "sleep", AsyncMock()),
    ):
        patcher.start()
        test.addCleanup(patcher.stop)
    return files, api


class NetworkRuleRuns(PackRun):
    """monitor-readings v4 on both sides of the network rule. AQS holds 2024-06-01 and 2024-06-02; AirNow holds
    the recorded New York City files, with 2026-11-25 the one daily file, and the clock reads 2026-11-27, so a
    period ending after 2026-05-28 is recent."""

    AQS_DATES = {"start": "2024-06-01", "end": "2024-06-02"}
    AIRNOW_DATES = {"start": "2026-11-25", "end": "2026-11-25"}
    CHECK = step("sources.monitors.choose_network", "aqs_check")
    EXCEEDANCE_FINDINGS = ["exceedance_days", "monitor_days_exceeding", "naaqs_level", "highest_exceeding_value"]
    AIRNOW_USED = "EPA AQS has no readings for {days}, so AirNow preliminary data was used for the whole period."
    NOT_YET = (
        "EPA AQS has no readings yet for {days}; recent data usually reaches AQS within a few months, "
        "and AirNow preliminary data is not mixed with certified data."
    )

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.use_credentials({"earthdata": EDL_SECRET, "epa_aqs": AQS_SECRET, "airnow": AIRNOW_KEY})
        self.f.context = dataclasses.replace(self.f.context, clock=FixedClock(AIRNOW_NOW))
        self.files, self.api = use_airnow_fakes(self)

    def use_credentials(self, credentials: dict[str, str]) -> None:
        self.f.context = dataclasses.replace(self.f.context, credentials=StaticCredentials(credentials))

    def aqs_has(self, *days: str) -> None:
        """Daily ozone readings at site A on ``days``, besides those every test has."""
        self.aqs.rows["dailyData"].extend(daily_row(SITE_A, day, 0.045) for day in days)

    async def run_v4(self, **inputs: Any) -> tuple[Result, list[tuple[str, str | None, str | None, str]]]:
        given = {"pollutant": "o3", "area": "New Jersey", "dates": self.AQS_DATES, **inputs}
        result = await self.f.start(given, name="monitor-readings", version=4)
        return result, await self.f.entries(result.trace_id)

    async def products(self, result: Result) -> set[str | None]:
        env = await self.f.env(result.trace_id)
        found = set()
        for finding in result.findings:
            record = await env.resolver.get(self.f.context.identity.user_id, finding.source_handle)
            found.add(record.descriptor.product)
        return found

    async def check_summary(self, result: Result) -> Any:
        found = await self.f.stores.traces.entries(self.f.context.identity.user_id, result.trace_id)
        [check] = [e for e in found if e.step == "aqs_check"]
        return check.result["summary"]

    def checked_days(self) -> list[str]:
        """The AQS daily requests, as endpoint and days, in the order sent."""
        return [
            f"{r.url.path.removeprefix('/data/api/')} {r.url.params['bdate']}-{r.url.params['edate']}"
            for r in self.aqs.requests if "dailyData" in r.url.path
        ]

    def aqs_entries(self) -> list[tuple[str, str | None, str | None, str]]:
        """The trace of a series view on AQS."""
        return [
            AREA_ENTRY,
            self.CHECK,
            step("sources.monitors.find", "find"),
            step("sources.airnow.find", "airnow_find", "skipped"),
            step("sources.monitors.readings", "readings"),
            step("sources.monitors.daily_summary", "summary", "skipped"),
            step("sources.monitors.exceedance_days", "exceedances"),
            step("sources.airnow.daily", "airnow_daily", "skipped"),
            step("sources.airnow.hourly", "airnow_hourly", "skipped"),
            ("stop", None, "airnow_no_view", "skipped"),
            ("stop", None, "airnow_no_exceedances", "skipped"),
            step(TIMESERIES, "figure_series"),
            step(STATISTIC, "reading_mean"),
            step(STATISTIC, "reading_max"),
            step("render.monitor_map", "figure_map", "skipped"),
            step(TABLE, "figure_table", "skipped"),
            step(TABLE, "figure_exceedances", "skipped"),
            step(TIMESERIES, "airnow_daily_series", "skipped"),
            step(STATISTIC, "airnow_daily_mean", "skipped"),
            step(STATISTIC, "airnow_daily_max", "skipped"),
            step(TIMESERIES, "airnow_hourly_series", "skipped"),
            step(STATISTIC, "airnow_hourly_mean", "skipped"),
            step(STATISTIC, "airnow_hourly_max", "skipped"),
        ]

    def airnow_daily_entries(self, *, view: str = "series") -> list[tuple[str, str | None, str | None, str]]:
        """The trace of a run on AirNow daily values."""
        def status(shown: bool) -> str:
            return "done" if shown else "skipped"

        return [
            AREA_ENTRY,
            self.CHECK,
            step("sources.monitors.find", "find", "skipped"),
            step("sources.airnow.find", "airnow_find"),
            step("sources.monitors.readings", "readings", "skipped"),
            step("sources.monitors.daily_summary", "summary", "skipped"),
            step("sources.monitors.exceedance_days", "exceedances", "skipped"),
            step("sources.airnow.daily", "airnow_daily"),
            step("sources.airnow.hourly", "airnow_hourly", "skipped"),
            ("stop", None, "airnow_no_view", status(view in ("map", "table"))),
            ("stop", None, "airnow_no_exceedances", status(view == "exceedances")),
            step(TIMESERIES, "figure_series", "skipped"),
            step(STATISTIC, "reading_mean", "skipped"),
            step(STATISTIC, "reading_max", "skipped"),
            step("render.monitor_map", "figure_map", "skipped"),
            step(TABLE, "figure_table", "skipped"),
            step(TABLE, "figure_exceedances", "skipped"),
            step(TIMESERIES, "airnow_daily_series", status(view == "series")),
            step(STATISTIC, "airnow_daily_mean"),
            step(STATISTIC, "airnow_daily_max"),
            step(TIMESERIES, "airnow_hourly_series", "skipped"),
            step(STATISTIC, "airnow_hourly_mean", "skipped"),
            step(STATISTIC, "airnow_hourly_max", "skipped"),
        ]

    def assert_on_aqs(self, result: Result, entries: list[Any]) -> None:
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(entries, self.aqs_entries())
        self.assertEqual(self.files.requests, [])
        self.assertEqual(self.api.requests, [])

    async def run_v5_table(self, **inputs: Any) -> tuple[Result, dict[str | None, str]]:
        given = {"pollutant": "o3", "area": "New Jersey", "dates": self.AQS_DATES, "view": "table", **inputs}
        result = await self.f.start(given, name="monitor-readings", version=5)
        return result, {entry[2]: entry[3] for entry in await self.f.entries(result.trace_id)}

    async def test_v5_tables_each_aqs_monitor_from_its_readings(self):
        result, steps = await self.run_v5_table()

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(
            (steps["summary"], steps["monitor_table"], steps["figure_table"]), ("skipped", "done", "done"),
        )
        self.assert_charts_stored(result)
        table = self.f.artifacts.stored[result.charts[0]]
        self.assertEqual({"series", "min", "mean", "max", "count"} - set(table["columns"]), set())

    async def test_v5_tables_airnow_monitors_instead_of_stopping(self):
        result, steps = await self.run_v5_table(network="airnow", dates=self.AIRNOW_DATES)

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(
            (steps["airnow_no_view"], steps["airnow_daily_monitors"], steps["airnow_daily_table"]),
            ("skipped", "done", "done"),
        )
        self.assert_charts_stored(result)

    async def run_v6(self, **inputs: Any) -> dict[str, Any]:
        """The findings of a version 6 run, by name."""
        given = {"pollutant": "o3", "area": "New Jersey", "dates": self.AQS_DATES, **inputs}
        result = await self.f.start(given, name="monitor-readings", version=6)
        self.assertEqual(result.status, "done", result.reason)
        return {f.name: f.value for f in result.findings}

    async def test_v6_counts_every_monitor_when_all_had_readings(self):
        both = await self.run_v6()
        self.assertEqual((both["monitors_found"], both["monitors_with_readings"]), (2, 2))

    async def test_v6_counts_the_monitors_that_had_readings_apart_from_those_listed(self):
        self.aqs.rows["dailyData"] = [daily_row(SITE_A, "2024-06-01", 0.045)]
        one = await self.run_v6()
        self.assertEqual((one["monitors_found"], one["monitors_with_readings"]), (2, 1))

    async def test_v7_dates_the_exceedance_days(self):
        given = {"pollutant": "o3", "area": "New Jersey", "dates": self.AQS_DATES}
        self.aqs.rows["dailyData"] = [
            daily_row(SITE_A, "2024-06-01", 0.085), daily_row(SITE_B, "2024-06-01", 0.092),
            daily_row(SITE_A, "2024-06-02", 0.045),
        ]
        result = await self.f.start(given, name="monitor-readings", version=7)
        found = {f.name: f.value for f in result.findings}
        self.assertEqual((found["exceedance_days"], found["exceedance_days_highest_values"]), (1, "2024-06-01=0.092"))

    async def test_v7_has_no_dates_when_no_day_exceeds(self):
        given = {"pollutant": "o3", "area": "New Jersey", "dates": self.AQS_DATES}
        self.aqs.rows["dailyData"] = [daily_row(SITE_A, "2024-06-01", 0.045)]
        none = await self.f.start(given, name="monitor-readings", version=7)
        self.assertEqual(none.status, "done", none.reason)
        self.assertIn("exceedance_days", self.names(none))
        self.assertNotIn("exceedance_days_highest_values", self.names(none))

    async def test_v6_counts_the_airnow_monitors_that_had_readings(self):
        for pollutant in ("o3", "no2"):
            with self.subTest(pollutant):
                found = await self.run_v6(pollutant=pollutant, network="airnow", dates=self.AIRNOW_DATES)
                self.assertGreaterEqual(found["monitors_found"], found["monitors_with_readings"])
                self.assertGreater(found["monitors_with_readings"], 0)

    async def test_a_period_older_than_183_days_stays_on_aqs_without_a_check(self):
        result, entries = await self.run_v4()

        self.assert_on_aqs(result, entries)
        self.assertEqual(result.mode, Mode.draft("monitor-readings", 4))
        self.assertEqual(await self.products(result), {"EPA AQS"})
        self.assertEqual(self.names(result), [
            "monitors_found", "reading_mean", "reading_max", *self.EXCEEDANCE_FINDINGS,
        ])
        self.assertFalse(any(line.startswith("EPA AQS has no readings") or "AirNow" in line for line in result.disclosures))
        self.assert_charts_stored(result)
        # The check asked AQS nothing for a period this old.
        self.assertEqual(await self.check_summary(result), {"named": False, "connected": True, "recent": False, "days": 2})

    async def test_an_old_period_missing_its_end_stays_on_aqs(self):
        result, entries = await self.run_v4(dates={"start": "2024-06-01", "end": "2024-06-05"})

        self.assert_on_aqs(result, entries)
        self.assertEqual(await self.products(result), {"EPA AQS"})
        self.assertFalse(any(line.startswith("EPA AQS has no readings") or "AirNow" in line for line in result.disclosures))

    async def test_a_recent_short_period_aqs_lacks_on_its_last_7_days_goes_to_airnow(self):
        result, entries = await self.run_v4(dates={"start": "2026-11-19", "end": "2026-11-25"})

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(entries, self.airnow_daily_entries())
        self.assertIn(self.AIRNOW_USED.format(days="2026-11-19 to 2026-11-25"), result.disclosures)
        self.assertIn(
            "AirNow data are preliminary and may change; they are not for regulatory use. Certified data comes from EPA AQS.",
            result.disclosures,
        )
        self.assertEqual(self.names(result), ["monitors_found", "reading_mean", "reading_max"])
        self.assertEqual(await self.products(result), {"AirNow"})
        # AQS was asked about the last 7 days in one box request, and only by the check.
        self.assertEqual(self.checked_days(), ["dailyData/byBox 20261119-20261125"])
        self.assertEqual(self.api.requests, [])
        self.assert_charts_stored(result)

    async def test_a_recent_single_day_aqs_lacks_goes_to_airnow(self):
        result, entries = await self.run_v4(dates=self.AIRNOW_DATES)

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(entries, self.airnow_daily_entries())
        self.assertIn(self.AIRNOW_USED.format(days="2026-11-25"), result.disclosures)
        self.assertEqual(self.checked_days(), ["dailyData/byBox 20261125-20261125"])

    async def test_a_recent_short_period_aqs_has_on_one_of_its_last_7_days_stays_on_aqs(self):
        self.aqs_has("2026-11-20")

        result, entries = await self.run_v4(dates={"start": "2026-11-19", "end": "2026-11-25"})

        self.assert_on_aqs(result, entries)
        self.assertEqual(await self.products(result), {"EPA AQS"})
        self.assertIn(self.NOT_YET.format(days="2026-11-21 to 2026-11-25"), result.disclosures)
        self.assertFalse(any(line.startswith("EPA AQS has no readings for") for line in result.disclosures))

    async def test_a_recent_period_over_31_days_stays_on_aqs_and_says_what_it_lacks(self):
        self.aqs_has("2026-10-10")

        result, entries = await self.run_v4(dates={"start": "2026-10-01", "end": "2026-11-25"})

        self.assert_on_aqs(result, entries)
        self.assertEqual(await self.products(result), {"EPA AQS"})
        self.assertIn(self.NOT_YET.format(days="2026-11-19 to 2026-11-25"), result.disclosures)

    async def test_a_user_without_the_epa_aqs_connector_starts_at_airnow(self):
        self.use_credentials({"earthdata": EDL_SECRET})

        result, entries = await self.run_v4(dates=self.AIRNOW_DATES)

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(entries, self.airnow_daily_entries())
        self.assertEqual(self.aqs.requests, [])
        self.assertIn(
            "EPA AQS is not connected for this account, so AirNow preliminary data was used for the whole period.",
            result.disclosures,
        )
        self.assertEqual(await self.products(result), {"AirNow"})

    async def test_a_named_network_is_used_without_asking_aqs_which_to_use(self):
        result, entries = await self.run_v4(network="airnow", dates=self.AIRNOW_DATES)
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(entries, self.airnow_daily_entries())
        self.assertEqual(self.aqs.requests, [])
        self.assertFalse(any(line.startswith("EPA AQS") for line in result.disclosures))

        # Named, AQS is used even for recent days it lacks, and the check asks AQS nothing.
        self.files.requests.clear()
        self.api.requests.clear()
        self.aqs_has("2026-11-20")
        result, entries = await self.run_v4(network="aqs", dates={"start": "2026-11-19", "end": "2026-11-25"})
        self.assert_on_aqs(result, entries)
        self.assertEqual(await self.check_summary(result), {"named": True})
        self.assertFalse(any(line.startswith("EPA AQS has no readings") or "AirNow" in line for line in result.disclosures))
        self.assertEqual(await self.products(result), {"EPA AQS"})

    async def test_aqs_named_without_its_connector_asks_for_it_before_any_step(self):
        self.use_credentials({"earthdata": EDL_SECRET, "airnow": AIRNOW_KEY})

        result, entries = await self.run_v4(network="aqs")

        self.assertEqual(result.status, "needs_input")
        self.assertEqual(
            result.reason, "This workflow needs the epa_aqs connector. Connect it in Settings -> Connectors, then run it again.",
        )
        self.assertEqual(entries, [])

    async def test_no2_on_airnow_is_read_hourly(self):
        result, entries = await self.run_v4(pollutant="no2", network="airnow", dates=self.AIRNOW_DATES)

        self.assertEqual(result.status, "done", result.reason)
        shown = {entry[2]: entry[3] for entry in entries}
        self.assertEqual(
            {k: shown[k] for k in ("airnow_daily", "airnow_hourly", "airnow_hourly_series", "airnow_hourly_mean")},
            {"airnow_daily": "skipped", "airnow_hourly": "done", "airnow_hourly_series": "done", "airnow_hourly_mean": "done"},
        )
        self.assertIn("Hourly values are measured 1-hour concentrations, not the NowCast.", result.disclosures)
        self.assertEqual(self.names(result), ["monitors_found", "reading_mean", "reading_max"])
        self.assertEqual(len(self.api.requests), 1)

    async def test_no2_on_airnow_without_the_airnow_connector_says_it_is_needed(self):
        self.use_credentials({"earthdata": EDL_SECRET, "epa_aqs": AQS_SECRET})

        result, _ = await self.run_v4(pollutant="no2", dates=self.AIRNOW_DATES)

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.reason, "sources.airnow.hourly needs the airnow connector, which is not connected.")
        self.assertEqual(self.api.requests, [])

    async def test_views_airnow_cannot_build_are_stated_gaps_and_the_readings_are_kept(self):
        expected = {
            "map": "The map view is built from EPA AQS daily summaries, which AirNow data does not have, so it is not "
                   "shown; the AirNow readings are given as findings and data.",
            "table": "The table view is built from EPA AQS daily summaries, which AirNow data does not have, so it is "
                     "not shown; the AirNow readings are given as findings and data.",
            "exceedances": "Exceedance days are counted only on certified EPA AQS data, not on AirNow preliminary data, "
                           "so none are given; the AirNow readings are given as findings and data.",
        }
        for view, reason in expected.items():
            with self.subTest(view=view):
                result, entries = await self.run_v4(network="airnow", dates=self.AIRNOW_DATES, view=view)
                self.assertEqual(result.status, "done", result.reason)
                self.assertEqual(entries, self.airnow_daily_entries(view=view))
                step_id = "airnow_no_exceedances" if view == "exceedances" else "airnow_no_view"
                self.assertEqual(result.gaps, (Gap(step=step_id, reason=reason),))
                self.assertEqual(result.charts, ())
                self.assertEqual(self.names(result), ["monitors_found", "reading_mean", "reading_max"])


class FireOzoneWorkflowRuns(PackRun):
    AT_MONITORS, READINGS = "sources.ember.at_monitors", "sources.monitors.readings"
    EXCEEDANCES, FIRE_MAP = "sources.monitors.exceedance_days", "sources.ember.fire_ozone_map"

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.ember = FakeEmber()
        patcher = self.ember.patched()
        patcher.start()
        self.addCleanup(patcher.stop)

    def serve(self, *readings: tuple[dict[str, Any], str, float]) -> None:
        self.aqs.rows["dailyData"] = [daily_row(site, day, value) for site, day, value in readings]

    async def start(self, start: str, end: str) -> Result:
        return await self.f.start({"area": "New Jersey", "dates": {"start": start, "end": end}}, name="fire-ozone-evidence")

    async def test_fire_parts_are_set_beside_the_readings(self):
        self.serve((SITE_A, "2023-06-06", 0.058), (SITE_A, "2023-06-07", 0.075), (SITE_A, "2023-06-08", 0.049),
                   (SITE_B, "2023-06-07", 0.060))
        result = await self.start("2023-06-06", "2023-06-08")
        self.assertEqual((result.status, result.gaps), ("done", ()), result.reason)
        self.assertEqual(await self.f.entries(result.trace_id), [
            AREA_ENTRY, step("sources.monitors.find", "find"), step(self.AT_MONITORS, "modelled"),
            step(self.READINGS, "readings"), step(self.EXCEEDANCES, "exceedances"),
            step("operations.match_fire_ozone", "matched"), step(TABLE, "figure_table"), step(self.FIRE_MAP, "fire_part"),
            step(MAP, "figure_map"),
        ])
        self.assert_charts_stored(result, 2)
        found = {f.name: f.value for f in result.findings}
        self.assertEqual(found["days_above_standard"], 1)
        self.assertEqual(found["days_above_standard_with_large_modelled_fire_part"], "June 7, 2023")
        self.assertEqual(found["days_above_standard_with_minimal_modelled_fire_part"], "none")
        self.assertEqual(found["readings_compared_with_the_model"], 4)
        self.assertRegex(found["largest_modelled_fire_part"], r"ppb \(large\) on June 7, 2023 at .+, where the model was .+ than measured")
        self.assertIn("June 7, 2023, ", found["modelled_fire_part_by_day_above_standard"])
        for line in (ember.SCREENING, fire_ozone.NOT_SUBTRACTED):
            self.assertIn(line, result.disclosures)

    async def test_event_data_aqs_flags_reaches_the_findings(self):
        self.aqs.rows["dailyData"] = [
            daily_row(SITE_A, "2023-06-07", 0.060, event_type="Events Excluded"),
            daily_row(SITE_A, "2023-06-07", 0.085, event_type="Events Included"),
            daily_row(SITE_B, "2023-06-07", 0.080, event_type="No Events"),
        ]
        found = {f.name: f.value for f in (await self.start("2023-06-06", "2023-06-08")).findings}
        self.assertRegex(found["readings_above_standard_flagged_as_exceptional_events"], r"^June 7, 2023 at [^;]+$")

    async def test_a_period_ember_does_not_cover_ends_with_that_reason_and_reads_nothing_else(self):
        self.serve((SITE_A, "2024-10-07", 0.075))
        result = await self.start("2024-10-06", "2024-10-08")
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIn("EMBER has no data for 2024-10-06 to 2024-10-08", result.reason or "")
        self.assertIn("not a finding of no fire effect", result.reason or "")
        self.assertEqual(result.findings, ())
        self.assertEqual(self.ember.requests, [])
        self.assertEqual([e[2] for e in await self.f.entries(result.trace_id)], ["input.area", "find", "modelled"])

    async def test_more_than_31_days_is_refused(self):
        result = await self.start("2023-06-01", "2023-07-02")
        self.assertEqual(result.status, "failed")
        self.assertIn("at most 31 days", result.reason or "")
        self.assertEqual(self.ember.requests, [])


class SmokeWorkflowRuns(PackRun):
    async def test_over_an_area(self):
        result, entries = await self.run_workflow("smoke-map", {"date": SMOKE_DATE, "area": "New Jersey"})
        self.assertEqual(entries, [AREA_ENTRY, step("sources.smoke.get_extent", "extent"), step("render.polygon_map", "figure")])
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), ["plumes", "smoke_area"])
        self.assertEqual(next(f for f in result.findings if f.name == "plumes").value, 1)

    async def test_the_whole_product_without_an_area(self):
        result, entries = await self.run_workflow("smoke-map", {"date": SMOKE_DATE})
        self.assertEqual(entries, [step("sources.smoke.get_extent", "extent"), step("render.polygon_map", "figure")])
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result), ["plumes", "smoke_area"])
        self.assertEqual(next(f for f in result.findings if f.name == "plumes").value, 2)
        self.assertEqual(self.f.places.asked, [])


class SatelliteImageWorkflowRuns(PackRun):
    async def test_the_image_is_the_figure(self):
        result, entries = await self.run_workflow("satellite-image", {"date": "2023-06-07", "area": "New Jersey"})
        self.assertEqual(entries, [AREA_ENTRY, step("sources.imagery.true_color", "image")])
        self.assert_charts_stored(result)
        self.assertEqual(self.f.artifacts.stored[result.charts[0]]["type"], "satellite_image")
        self.assertIn("The image was taken by NOAA-20 VIIRS on 2023-06-07.", result.disclosures)


if __name__ == "__main__":
    unittest.main()
