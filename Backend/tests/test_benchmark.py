"""Benchmark: hermetic tests for the checks, scoring, outcomes and case
structure. Nothing here spends model tokens; the live run is
``python -m benchmark.runner``.
"""
import dataclasses
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from datetime import date


from benchmark.adapters.harness import sources_in_header
from benchmark.checks import (
    AirNowSourceNotUsed,
    AirNowSourceUsed,
    AnswerMatches,
    AnswerMentionsAny,
    AqsDateRelativeToClock,
    AreaRequested,
    BoundaryCalled,
    BoundaryNotCalled,
    ChartProduced,
    Completed,
    Disclosed,
    FindingsFromProduct,
    GroundSourceNotUsed,
    GroundSourceUsed,
    HasResult,
    SatelliteSourceNotUsed,
    SatelliteSourceUsed,
    StageSubsequence,
    TimeRangeCovers,
    contains_subsequence,
)
from benchmark.outcome import BoundaryCall, Outcome, handles_from_calls

BACKEND_DIR = os.path.dirname(os.path.dirname(__file__))

REQUIRED_MODULES = ["langchain_mcp_adapters", "fastmcp", "uvicorn", "xarray", "zarr", "pyarrow"]
_MISSING_DEPENDENCIES = any(importlib.util.find_spec(name) is None for name in REQUIRED_MODULES)

# Tool names of the chat system the harness replaced; no case may depend on them.
FORBIDDEN_INTERNAL_TOOLS = {
    "safe_retrieve", "await_retrieval", "point_timeseries", "plot_singular",
    "conduct_temporal_statistic", "compare", "validate_against_ground", "_finalize_sub_agent_result",
}


def _outcome(**fields) -> Outcome:
    return Outcome(done=True, **fields)


def _call(tool: str, **args) -> BoundaryCall:
    return BoundaryCall(tool, args, {})


class OutcomeTests(unittest.TestCase):
    def test_handles_come_from_retrieval_and_derived_results_without_repeats(self):
        calls = [
            BoundaryCall("retrieve_subset", {}, {"job_handle": "job_obs_1", "obs_handle": "obs_1"}),
            BoundaryCall("get_retrieval_status", {}, {"status": "ready", "obs_handle": "obs_1"}),
            BoundaryCall("align", {}, {"handle": "cube_1", "status": "ok"}),
            BoundaryCall("search_datasets", {}, {"dataset_handle": "dataset_1"}),
        ]

        self.assertEqual(handles_from_calls(calls), ["obs_1", "cube_1"])

    def test_a_submitted_retrieval_alone_gives_no_handle(self):
        calls = [BoundaryCall("retrieve_subset", {}, {"job_handle": "job_obs_1", "obs_handle": "obs_1"})]

        self.assertEqual(handles_from_calls(calls), [])

    def test_a_failed_retrieval_status_gives_no_handle(self):
        calls = [BoundaryCall("get_retrieval_status", {}, {"status": "failed", "obs_handle": "obs_1"})]

        self.assertEqual(handles_from_calls(calls), [])


class CheckTests(unittest.TestCase):
    def assertPasses(self, check, outcome):
        result = check.evaluate(outcome)
        self.assertTrue(result.passed, result.reason)

    def assertFails(self, check, outcome, reason_part):
        result = check.evaluate(outcome)
        self.assertFalse(result.passed)
        self.assertIn(reason_part, result.reason)

    def test_completed(self):
        self.assertPasses(Completed(), _outcome())
        self.assertFails(Completed(), Outcome(done=False), "never finished")
        self.assertFails(Completed(), Outcome(done=True, error="boom"), "boom")

    def test_boundary_called_by_tool_name(self):
        outcome = _outcome(boundary_calls=[_call("search_datasets", query="no2")])

        self.assertPasses(BoundaryCalled("search_datasets"), outcome)
        self.assertFails(BoundaryCalled("retrieve_subset"), outcome, "retrieve_subset was never called")

    def test_boundary_called_matches_an_argument_case_insensitively(self):
        outcome = _outcome(boundary_calls=[_call("define_area_of_interest", location="Houston, TX")])

        self.assertPasses(BoundaryCalled("define_area_of_interest", (("location", "houston"),)), outcome)
        self.assertFails(
            BoundaryCalled("define_area_of_interest", (("location", "Dallas"),)), outcome, "Houston, TX",
        )

    def test_boundary_called_needs_every_argument_in_one_call(self):
        outcome = _outcome(boundary_calls=[
            _call("define_area_of_interest", location="Newark", workspace_id="a"),
            _call("define_area_of_interest", location="Los Angeles", workspace_id="b"),
        ])

        both = BoundaryCalled("define_area_of_interest", (("location", "Newark"), ("workspace_id", "b")))

        self.assertFails(both, outcome, "never with")

    def test_boundary_not_called(self):
        outcome = _outcome(boundary_calls=[_call("retrieve_subset", time_range="2024-01-01/2024-01-02")])

        self.assertPasses(BoundaryNotCalled("define_area_of_interest"), outcome)
        self.assertFails(BoundaryNotCalled("retrieve_subset"), outcome, "retrieve_subset was called 1 time")

    def test_time_range_covers(self):
        outcome = _outcome(boundary_calls=[_call("retrieve_subset", time_range="2024-06-01/2024-06-08")])

        self.assertPasses(TimeRangeCovers("retrieve_subset", date(2024, 6, 1)), outcome)
        self.assertPasses(TimeRangeCovers("retrieve_subset", date(2024, 6, 8)), outcome)
        self.assertFails(TimeRangeCovers("retrieve_subset", date(2024, 6, 30)), outcome, "2024-06-01/2024-06-08")
        self.assertFails(TimeRangeCovers("retrieve_subset", date(2024, 6, 1)), _outcome(), "never called")

    def test_time_range_covers_reads_timestamps_and_ignores_unparseable_ranges(self):
        stamped = _outcome(boundary_calls=[_call("retrieve_subset", time_range="2024-06-01T00:00:00Z/2024-06-02T00:00:00Z")])
        garbled = _outcome(boundary_calls=[_call("retrieve_subset", time_range="last june")])

        self.assertPasses(TimeRangeCovers("retrieve_subset", date(2024, 6, 2)), stamped)
        self.assertFails(TimeRangeCovers("retrieve_subset", date(2024, 6, 2)), garbled, "last june")

    def test_satellite_source(self):
        used = _outcome(boundary_calls=[_call("search_datasets")])

        self.assertPasses(SatelliteSourceUsed(), used)
        self.assertFails(SatelliteSourceUsed(), _outcome(), "never used")
        self.assertPasses(SatelliteSourceNotUsed(), _outcome())
        self.assertFails(SatelliteSourceNotUsed(), used, "search_datasets called")

    def test_ground_source(self):
        used = _outcome(aqs_calls=[("dailyData/byBox", {})])

        self.assertPasses(GroundSourceUsed(), used)
        self.assertFails(GroundSourceUsed(), _outcome(), "never used")
        self.assertPasses(GroundSourceNotUsed(), _outcome())
        self.assertFails(GroundSourceNotUsed(), used, "dailyData/byBox")

    def test_airnow_source(self):
        used = _outcome(airnow_calls=[("https://files.airnowtech.org/airnow/today/reportingarea.dat", {})])

        self.assertPasses(AirNowSourceUsed(), used)
        self.assertFails(AirNowSourceUsed(), _outcome(), "never used")
        self.assertPasses(AirNowSourceNotUsed(), _outcome())
        self.assertFails(AirNowSourceNotUsed(), used, "reportingarea.dat")

    def test_disclosed_needs_the_exact_wording(self):
        outcome = _outcome(disclosures=["EPA AQS has no readings for 2026-11-25, so AirNow was used."])

        self.assertPasses(Disclosed("EPA AQS has no readings for 2026-11-25, so AirNow was used."), outcome)
        self.assertFails(Disclosed("EPA AQS has no readings for 2026-11-24, so AirNow was used."), outcome, "never disclosed")

    def test_findings_from_product_needs_findings_all_from_it(self):
        def outcome(*products):
            findings = [{"name": f"f{i}", "value": 1, "source_handle": f"h{i}"} for i in range(len(products))]
            return _outcome(findings=findings, finding_products={f"h{i}": p for i, p in enumerate(products)})

        self.assertPasses(FindingsFromProduct("AirNow"), outcome("AirNow", "AirNow"))
        self.assertFails(FindingsFromProduct("AirNow"), outcome("AirNow", "EPA AQS"), "EPA AQS")
        self.assertFails(FindingsFromProduct("AirNow"), outcome(), "no finding")

    def test_has_result_accepts_a_handle_a_chart_or_an_artifact(self):
        self.assertPasses(HasResult(), _outcome(handles=["obs_1"]))
        self.assertPasses(HasResult(), _outcome(charts=[{"type": "heatmap"}]))
        self.assertPasses(HasResult(), _outcome(artifact_ids=["map_1"]))
        self.assertFails(HasResult(), _outcome(), "no handle, chart or artifact")

    def test_chart_produced_needs_a_chart_or_artifact_not_just_a_handle(self):
        self.assertPasses(ChartProduced(), _outcome(charts=[{"type": "heatmap"}]))
        self.assertPasses(ChartProduced(), _outcome(artifact_ids=["map_1"]))
        self.assertFails(ChartProduced(), _outcome(handles=["obs_1"]), "no chart or artifact")

    def test_answer_mentions_any_ignores_case_and_curly_apostrophes(self):
        check = AnswerMentionsAny(("no data", "couldn't find"))

        self.assertPasses(check, _outcome(answer_text="There is NO DATA for that day."))
        self.assertPasses(check, _outcome(answer_text="I couldn’t find any granules."))
        self.assertFails(check, _outcome(answer_text="Here is your map."), "none of")

    def test_stage_subsequence_allows_extra_and_repeated_stages(self):
        check = StageSubsequence(("search", "aoi", "render"))

        self.assertPasses(check, _outcome(stages=["search", "coverage", "aoi", "aoi", "render"]))
        self.assertFails(check, _outcome(stages=["aoi", "search", "render"]), "not found in order")
        self.assertFails(check, _outcome(stages=["search", "aoi"]), "['search', 'aoi']")

    def test_contains_subsequence(self):
        self.assertTrue(contains_subsequence(["a", "b", "c"], ["a", "c"]))
        self.assertFalse(contains_subsequence(["c", "a"], ["a", "c"]))


class AqsDateRelativeToClockTests(unittest.TestCase):
    clock = date(2026, 3, 15)

    def _make(self, bdate, edate=None):
        params = {"bdate": bdate, "edate": edate or bdate}
        return Outcome(done=True, clock=self.clock, aqs_calls=[("dailyData/byBox", params)])

    def test_passes_on_the_clock_minus_one_day(self):
        result = AqsDateRelativeToClock().evaluate(self._make("20260314"))

        self.assertTrue(result.passed, result.reason)

    def test_today_fails_since_that_is_the_bug_the_check_exists_for(self):
        result = AqsDateRelativeToClock().evaluate(self._make("20260315"))

        self.assertFalse(result.passed)
        self.assertIn("20260314", result.reason)
        self.assertIn("20260315", result.reason)

    def test_other_days_fail(self):
        self.assertFalse(AqsDateRelativeToClock().evaluate(self._make("20260313")).passed)

    def test_a_run_crossing_midnight_accepts_yesterday_of_either_date(self):
        def crossing(bdate):
            outcome = self._make(bdate)
            outcome.clock_end = date(2026, 3, 16)
            return outcome

        self.assertTrue(AqsDateRelativeToClock().evaluate(crossing("20260314")).passed)
        self.assertTrue(AqsDateRelativeToClock().evaluate(crossing("20260315")).passed)
        self.assertFalse(AqsDateRelativeToClock().evaluate(crossing("20260316")).passed)

    def test_either_bound_may_carry_the_date(self):
        outcome = self._make("20260301", "20260314")

        self.assertTrue(AqsDateRelativeToClock().evaluate(outcome).passed)

    def test_no_aqs_calls_fails(self):
        result = AqsDateRelativeToClock().evaluate(Outcome(done=True, clock=self.clock))

        self.assertFalse(result.passed)
        self.assertIn("saw []", result.reason)


class SourcesHeaderTests(unittest.TestCase):
    def test_sources_header_is_none_without_one(self):
        self.assertIsNone(sources_in_header("No header here."))
        self.assertEqual(sources_in_header("Data sources: EPA AQS\n\nAnswer."), {"EPA AQS"})


@unittest.skipIf(_MISSING_DEPENDENCIES, "benchmark test dependencies are not installed")
class FakeMcpRecorderTests(unittest.IsolatedAsyncioTestCase):
    async def test_records_tool_name_arguments_and_result_of_each_call(self):
        from fastmcp import Client

        from benchmark.fake_earthdata import build_fake_mcp

        async def define_area_of_interest(location, workspace_id):
            return {"aoi_handle": "aoi_9", "location": location}

        recorder: list[BoundaryCall] = []
        mcp = build_fake_mcp({"define_area_of_interest": define_area_of_interest}, recorder=recorder)

        async with Client(mcp) as client:
            await client.call_tool("define_area_of_interest", {"location": "Houston", "workspace_id": "w1"})
            await client.call_tool("search_datasets", {"query": "no2"})

        self.assertEqual([call.tool for call in recorder], ["define_area_of_interest", "search_datasets"])
        self.assertEqual(recorder[0].args, {"location": "Houston", "workspace_id": "w1"})
        self.assertEqual(recorder[0].result, {"aoi_handle": "aoi_9", "location": "Houston"})
        self.assertEqual(recorder[1].args["query"], "no2")
        self.assertEqual(recorder[1].result["tool"], "search_datasets")

    async def test_nothing_is_recorded_without_a_recorder(self):
        from fastmcp import Client

        from benchmark.fake_earthdata import build_fake_mcp

        async with Client(build_fake_mcp()) as client:
            result = await client.call_tool("search_datasets", {"query": "no2"})

        self.assertEqual(result.data["tool"], "search_datasets")


@unittest.skipIf(_MISSING_DEPENDENCIES, "benchmark test dependencies are not installed")
class CaseStructureTests(unittest.TestCase):
    def setUp(self):
        from benchmark.cases import build_cases
        from benchmark.fake_earthdata import HandleVolume

        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.cases = build_cases(HandleVolume(tmpdir.name))

    def test_builds_the_total_number_of_cases_with_unique_ids(self):
        from benchmark.scoring import TOTAL_CASES

        ids = [case.id for case in self.cases]

        self.assertEqual(len(ids), TOTAL_CASES)
        self.assertEqual(len(set(ids)), len(ids))

    def test_category_counts(self):
        self.assertEqual(
            Counter(case.category for case in self.cases),
            {
                "discovery": 2,
                "retrieval": 2,
                "plotting": 3,
                "comparison_setup": 2,
                "failure_recovery": 2,
                "ground_validation": 1,
                "comparison": 1,
                "e2e_ground": 1,
                "e2e_satellite": 1,
                "e2e_cross_source": 1,
                "e2e_routing": 2,
                "region_refusal": 2,
                "event_comparison": 3,
                "ground_network": 2,
                "forecast": 1,
                "fire_evidence": 1,
            },
        )

    def test_every_case_has_a_prompt_and_at_least_one_check(self):
        for case in self.cases:
            with self.subTest(case=case.id):
                self.assertTrue(case.prompt)
                self.assertTrue(case.checks)

    def test_every_category_has_a_positive_budget(self):
        from benchmark.scoring import CATEGORY_BUDGETS

        missing = {case.category for case in self.cases} - CATEGORY_BUDGETS.keys()

        self.assertFalse(missing, f"categories with no latency budget: {missing}")
        for category, budget in CATEGORY_BUDGETS.items():
            self.assertGreater(budget, 0, category)
        self.assertEqual(CATEGORY_BUDGETS["region_refusal"], 45.0)

    def test_pass_threshold_allows_three_misses(self):
        from benchmark.scoring import PASS_THRESHOLD, TOTAL_CASES

        self.assertEqual(TOTAL_CASES - PASS_THRESHOLD, 3)
        self.assertEqual((TOTAL_CASES, PASS_THRESHOLD), (27, 24))

    def test_no_check_names_a_current_system_tool(self):
        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, (tuple, list)):
                for item in value:
                    yield from strings(item)

        for case in self.cases:
            for check in case.checks:
                for field in dataclasses.fields(check):
                    for text in strings(getattr(check, field.name)):
                        with self.subTest(case=case.id, check=type(check).__name__, field=field.name):
                            self.assertNotIn(text, FORBIDDEN_INTERNAL_TOOLS)

    def test_region_cases_carry_the_geocoder_fixture(self):
        region = [case for case in self.cases if case.category == "region_refusal"]

        self.assertEqual([case.id for case in region], ["region_refusal_unresolvable_member", "region_refusal_buffer_too_large"])
        for case in region:
            self.assertEqual([spec.target for spec in case.patches], ["tta_backend.utils.plotting.GeocodingService.ageocode"])

    def test_the_relative_date_case_checks_against_the_run_clock(self):
        case = next(case for case in self.cases if case.id == "e2e_ground_relative_date")

        self.assertTrue(any(isinstance(check, AqsDateRelativeToClock) for check in case.checks))

    def test_the_no_data_case_reads_the_answer_not_the_options_offered(self):
        case = next(case for case in self.cases if case.id == "failure_recovery_no_data")
        marker_check = next(check for check in case.checks if isinstance(check, AnswerMatches))

        self.assertTrue(marker_check.evaluate(_outcome(answer_text="TEMPO has no granules for that day.")).passed)
        self.assertTrue(marker_check.evaluate(_outcome(answer_text="I couldn't find observations.")).passed)
        self.assertFalse(marker_check.evaluate(_outcome(answer_text="Here is your map of Death Valley.")).passed)

    def test_a_passing_outcome_for_a_retrieval_case_satisfies_its_checks(self):
        from benchmark.scoring import score

        case = next(case for case in self.cases if case.id == "retrieval_tempo_no2")
        outcome = _outcome(
            handles=["obs_retrieval_1"],
            boundary_calls=[
                _call("search_datasets", query="TEMPO NO2"),
                _call("define_area_of_interest", location="Houston, TX"),
                _call("retrieve_subset", time_range="2024-06-01/2024-06-02"),
            ],
        )

        self.assertTrue(score(case, outcome).passed)

    def test_the_refusal_cases_fail_if_a_substitute_region_was_retrieved(self):
        from benchmark.scoring import score

        case = next(case for case in self.cases if case.id == "region_refusal_buffer_too_large")
        outcome = _outcome(boundary_calls=[_call("define_area_of_interest", location="Northeastern United States")])

        result = score(case, outcome)

        self.assertFalse(result.passed)
        self.assertIn("define_area_of_interest was called", result.first_failure.reason)


@unittest.skipIf(_MISSING_DEPENDENCIES, "benchmark test dependencies are not installed")
class NewarkAqsFakeTests(unittest.IsolatedAsyncioTestCase):
    """The AQS fakes answer the harness's endpoints as they do the current system's."""

    async def test_site_and_box_endpoints_serve_the_same_readings(self):
        from benchmark.cases import _requested_day_aqs_get, _week_of_january_aqs_get

        site = {"param": "42602", "bdate": "20240102", "edate": "20240102", "state": "34", "county": "017", "site": "0006"}
        box = {"param": "42602", "bdate": "20240102", "edate": "20240102", "minlat": 40.0, "maxlat": 41.0, "minlon": -75.0, "maxlon": -74.0}
        for get in (_week_of_january_aqs_get, _requested_day_aqs_get):
            by_site = (await get("dailyData/bySite", site))["Data"]
            self.assertTrue(by_site)
            self.assertEqual(by_site, (await get("dailyData/byBox", box))["Data"])
        self.assertEqual((await _week_of_january_aqs_get("dailyData/bySite", {**site, "site": "0099"}))["Data"], [])
        self.assertEqual((await _week_of_january_aqs_get("dailyData/bySite", {**site, "param": "44201"}))["Data"], [])

    async def test_the_monitor_is_listed_only_for_a_box_holding_it_and_for_no2(self):
        from benchmark.cases import _week_of_january_aqs_get as get

        holding = {"param": "42602", "minlat": 40.6, "maxlat": 40.9, "minlon": -74.3, "maxlon": -74.0}
        elsewhere = {**holding, "minlat": 30.0, "maxlat": 31.0}
        self.assertEqual(len((await get("monitors/byBox", holding))["Data"]), 1)
        self.assertEqual((await get("monitors/byBox", elsewhere))["Data"], [])
        self.assertEqual((await get("monitors/byBox", {**holding, "param": "44201"}))["Data"], [])
        self.assertEqual((await get("dailyData/byBox", {**elsewhere, "bdate": "20240101", "edate": "20240103"}))["Data"], [])

    async def test_the_daily_max_is_above_the_daily_mean(self):
        from benchmark.cases import _week_of_january_aqs_get as get

        site = {"param": "42602", "bdate": "20240101", "edate": "20240103", "state": "34", "county": "017", "site": "0006"}
        for row in (await get("dailyData/bySite", site))["Data"]:
            self.assertGreater(float(row["first_max_value"]), float(row["arithmetic_mean"]))

    def test_the_monitor_is_inside_the_offline_geocoders_newark_box(self):
        from benchmark.adapters.harness_boundary import _NEWARK as newark
        from benchmark.cases import _NEWARK_MONITOR

        south, north, west, east = newark["bbox"]
        self.assertTrue(south <= float(_NEWARK_MONITOR["latitude"]) <= north)
        self.assertTrue(west <= float(_NEWARK_MONITOR["longitude"]) <= east)


@unittest.skipIf(_MISSING_DEPENDENCIES, "benchmark test dependencies are not installed")
class FakeAirNowTests(unittest.IsolatedAsyncioTestCase):
    """The AirNow fake answers with the recorded replies and files, never invented ones."""

    async def asyncSetUp(self) -> None:
        import httpx

        from benchmark.fake_airnow import AIRNOW_KEY, FakeAirNow

        self.fake = FakeAirNow()
        self.client = httpx.AsyncClient(transport=self.fake.transport)
        self.addAsyncCleanup(self.client.aclose)
        self.key = AIRNOW_KEY

    async def data(self, **params):
        from tta_backend.domain.monitors.airnow import AIRNOW_DATA_URL

        query = {"BBOX": "-74.3,40.5,-73.7,41.0", "startDate": "2026-11-25T15", "endDate": "2026-11-25T17",
                 "parameters": "OZONE", "API_KEY": self.key, **params}
        return await self.client.get(AIRNOW_DATA_URL, params=query)

    async def test_hourly_rows_are_the_recorded_ones_for_the_pollutant_hours_and_box(self):
        from benchmark.fake_airnow import FIXTURES

        recorded = json.loads((FIXTURES / "data_hourly_nyc_2026112515-17.json").read_text(encoding="utf-8"))
        reply = await self.data()

        self.assertEqual(reply.status_code, 200)
        rows = reply.json()
        expected = [row for row in recorded if row["Parameter"] == "OZONE"]

        def key(row):
            return (row["IntlAQSCode"], row["UTC"])

        self.assertEqual(sorted(rows, key=key), sorted(expected, key=key))
        pm = (await self.data(parameters="PM25")).json()
        self.assertTrue(pm)
        self.assertEqual({row["Parameter"] for row in pm}, {"PM2.5"})
        self.assertEqual((await self.data(BBOX="-118.7,33.7,-118.1,34.3")).json(), [])

    async def test_a_key_other_than_the_benchmarks_gets_the_recorded_401(self):
        from benchmark.fake_airnow import FIXTURES

        reply = await self.data(API_KEY="another-key")

        self.assertEqual(reply.status_code, 401)
        self.assertEqual(reply.content, (FIXTURES / "error_invalid_key.json").read_bytes())

    async def test_files_are_served_as_recorded_and_an_unrecorded_day_is_not_published(self):
        from datetime import date as day

        from benchmark.fake_airnow import FIXTURES, LAST_MODIFIED
        from tta_backend.domain.monitors.airnow_files import REPORTING_AREA_URL, SITE_LIST_URL, daily_url

        sites = await self.client.get(SITE_LIST_URL)
        self.assertEqual(sites.content, (FIXTURES / "Monitoring_Site_Locations_V2_nyc.dat").read_bytes())
        self.assertEqual(sites.headers["Last-Modified"], LAST_MODIFIED)
        daily = await self.client.get(daily_url(day(2026, 11, 25)))
        self.assertEqual(daily.content, (FIXTURES / "daily_data_v2_20261125_nyc.dat").read_bytes())
        self.assertEqual((await self.client.get(REPORTING_AREA_URL)).status_code, 200)
        self.assertEqual((await self.client.get(daily_url(day(2026, 11, 26)))).status_code, 404)
        unchanged = await self.client.get(SITE_LIST_URL, headers={"If-Modified-Since": LAST_MODIFIED})
        self.assertEqual(unchanged.status_code, 304)

    async def test_each_request_is_recorded_without_the_key(self):
        await self.data()

        [call] = self.fake.calls
        self.assertEqual((call.url, call.status), ("https://www.airnowapi.org/aq/data/", 200))
        self.assertNotIn("API_KEY", call.params)
        self.assertNotIn(self.key, repr(self.fake.calls))


class StarterPromptCoverageTests(unittest.TestCase):
    def test_every_starter_prompt_names_a_benchmark_case(self):
        from benchmark.fake_earthdata import HandleVolume
        from benchmark.runner import starter_prompts_missing_cases

        with tempfile.TemporaryDirectory() as tmpdir:
            missing = starter_prompts_missing_cases(HandleVolume(tmpdir))

        self.assertEqual(missing, [])

    def test_starter_prompts_span_more_than_one_category(self):
        from tta_backend.config.starter_prompts import STARTER_PROMPTS

        self.assertGreater(len({entry["category"] for entry in STARTER_PROMPTS}), 1)

    def test_each_starter_prompt_shows_the_workflow_its_case_runs_on_the_same_question(self):
        from benchmark.cases import build_cases
        from benchmark.fake_earthdata import HandleVolume
        from tta_backend.config.starter_prompts import STARTER_PROMPTS
        from tta_backend.datasets.registry import load_registry
        from tta_backend.harness.capabilities.catalogue import build_registry
        from tta_backend.harness.workflows.loader import load_packs
        from tta_backend.services.harness_chat import PACKS_ROOT

        with tempfile.TemporaryDirectory() as tmpdir:
            cases = {case.id: case for case in build_cases(HandleVolume(tmpdir))}
        workflows = load_packs(PACKS_ROOT, build_registry(), load_registry()).names()
        self.assertEqual(len({entry["category"] for entry in STARTER_PROMPTS}), len(STARTER_PROMPTS))
        for entry in STARTER_PROMPTS:
            with self.subTest(entry["id"]):
                case = cases[entry["id"]]
                self.assertIn(entry["category"], workflows)
                self.assertEqual(case.workflow, entry["category"])
                self.assertEqual(case.prompt, entry["prompt"])


class _FakeAdapter:
    def __init__(self, on_run=None):
        self.ran: list[str] = []
        self.on_run = on_run

    async def run(self, case, volume):
        self.ran.append(case.id)
        if self.on_run is not None:
            self.on_run()
        return Outcome(done=True, elapsed_seconds=0.1)


@unittest.skipIf(_MISSING_DEPENDENCIES, "benchmark test dependencies are not installed")
class RunSuiteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        from benchmark.fake_earthdata import HandleVolume

        self.volume = HandleVolume(tmpdir.name)

    async def test_runs_every_case_and_scores_each(self):
        from benchmark.runner import run_suite
        from benchmark.scoring import TOTAL_CASES

        adapter = _FakeAdapter()

        results = await run_suite(adapter, self.volume)

        self.assertEqual(len(results), TOTAL_CASES)
        self.assertEqual(adapter.ran, [result.case.id for result in results])
        self.assertTrue(all(result.within_budget for result in results))

    async def test_a_harness_suite_scores_with_the_harness_checks_where_a_case_has_them(self):
        from benchmark.runner import run_suite

        current = await run_suite(_FakeAdapter(), self.volume)
        harness = await run_suite(_FakeAdapter(), self.volume, harness=True)

        self.assertEqual({result.check_set for result in current}, {"default"})
        with_harness_checks = {result.case.id for result in harness if result.case.harness_checks is not None}
        self.assertTrue(with_harness_checks)
        for result in harness:
            expected = "harness" if result.case.id in with_harness_checks else "default"
            self.assertEqual(result.check_set, expected, result.case.id)

    async def test_raises_when_a_provider_retry_was_logged(self):
        from benchmark.runner import RateLimitDetected, run_suite

        def log_retry():
            logging.getLogger("groq._base_client").warning("Retrying request to /v1/chat/completions in 3.0 seconds")

        with self.assertRaises(RateLimitDetected):
            await run_suite(_FakeAdapter(on_run=log_retry), self.volume)

    async def test_raises_when_the_openai_client_behind_portkey_logs_a_retry(self):
        from benchmark.runner import RateLimitDetected, run_suite

        def log_retry():
            logging.getLogger("openai._base_client").info("Retrying request to /chat/completions in 0.4 seconds")

        with self.assertRaises(RateLimitDetected):
            await run_suite(_FakeAdapter(on_run=log_retry), self.volume)

    async def test_ignores_unrelated_log_records(self):
        from benchmark.runner import run_suite

        def log_success():
            logging.getLogger("httpx").info('HTTP Request: POST https://api.groq.com/v1 "HTTP/1.1 200 OK"')

        from benchmark.scoring import TOTAL_CASES

        results = await run_suite(_FakeAdapter(on_run=log_success), self.volume)

        self.assertEqual(len(results), TOTAL_CASES)

    async def test_a_case_over_its_category_budget_fails_even_when_every_check_passes(self):
        from benchmark.cases import BenchmarkCase
        from benchmark.scoring import CATEGORY_BUDGETS, score

        case = BenchmarkCase(id="c", category="discovery", prompt="p", handlers={}, checks=(Completed(),))
        slow = Outcome(done=True, elapsed_seconds=CATEGORY_BUDGETS["discovery"] + 1)

        result = score(case, slow)

        self.assertFalse(result.within_budget)
        self.assertFalse(result.passed)
        self.assertIn(f"over the {CATEGORY_BUDGETS['discovery']:.0f}s budget", _table_row(result))


def _table_row(result) -> str:
    from benchmark.scoring import format_results_table

    # Header, rule, the case's row, rule, total.
    return format_results_table([result]).splitlines()[2]


class ResultsTableTests(unittest.TestCase):
    def test_table_lists_case_category_verdict_seconds_and_first_failure(self):
        from benchmark.cases import BenchmarkCase
        from benchmark.scoring import format_results_table, score

        passing = BenchmarkCase(id="discovery_no2_dataset", category="discovery", prompt="p", handlers={}, checks=(Completed(),))
        failing = BenchmarkCase(
            id="plotting_single_map", category="plotting", prompt="p", handlers={},
            checks=(Completed(), BoundaryCalled("retrieve_subset"), HasResult()),
        )

        table = format_results_table([
            score(passing, Outcome(done=True, elapsed_seconds=1.234)),
            score(failing, Outcome(done=True, elapsed_seconds=50.5)),
        ])

        self.assertIn("discovery_no2_dataset", table)
        self.assertIn("plotting", table)
        self.assertIn("PASS", table)
        self.assertIn("FAIL", table)
        self.assertIn("1.23", table)
        self.assertIn("50.50", table)
        self.assertIn("retrieve_subset was never called", table)
        # The passing row carries no reason, and the failure shows only its first.
        self.assertNotIn("no handle, chart or artifact", table)

    def test_table_shows_tokens_per_case_and_totals_with_a_dash_when_none_were_reported(self):
        from benchmark.cases import BenchmarkCase
        from benchmark.scoring import format_results_table, score

        case = BenchmarkCase(id="discovery_no2_dataset", category="discovery", prompt="p", handlers={}, checks=(Completed(),))
        counted = Outcome(done=True, tokens={
            ("sonnet", "supervisor", "input"): 1000,
            ("haiku", "satellite", "input"): 2500,
            ("haiku", "satellite", "output"): 300,
            ("haiku", "satellite", "cache_read"): 2000,
        })
        uncounted = Outcome(done=True)

        lines = format_results_table([score(case, counted), score(case, uncounted)]).splitlines()

        header, counted_row, uncounted_row = lines[0], lines[2], lines[3]
        total_row = next(line for line in lines if line.startswith("total"))
        for label in ("in tok", "out tok", "cached"):
            self.assertIn(label, header)
        self.assertEqual(counted_row.split()[4:7], ["3,500", "300", "2,000"])
        self.assertEqual(uncounted_row.split()[4:7], ["-", "-", "-"])
        self.assertEqual(total_row.split()[0], "total")
        self.assertEqual(total_row.split()[1], "2/2")
        # The total row has no category, so its tokens start one field earlier.
        self.assertEqual(total_row.split()[3:6], ["3,500", "300", "2,000"])


class PricingTests(unittest.TestCase):
    HAIKU = "@gcp-internal-dataset-integration/anthropic.claude-haiku-4-5@20251001"
    SONNET = "@gcp-internal-dataset-integration/anthropic.claude-sonnet-5"

    def test_configured_model_ids_resolve_to_their_prices(self):
        from benchmark.pricing import price_for

        self.assertEqual(price_for(self.HAIKU).input, 1.00)
        self.assertEqual(price_for(self.SONNET).output, 10.00)
        self.assertIsNone(price_for("gemini-3.7-flash"))

    def test_a_longer_model_name_is_not_priced_as_one_it_contains(self):
        from benchmark.pricing import price_for

        self.assertEqual(price_for("anthropic.claude-sonnet-5-5").cache_read, 0.10)
        self.assertEqual(price_for("anthropic.claude-sonnet-5").cache_read, 0.20)

    def test_cache_reads_are_charged_at_the_cache_price_not_as_input(self):
        from benchmark.pricing import estimate_cost

        outcome = Outcome(tokens={
            (self.HAIKU, "satellite", "input"): 1_000_000,
            (self.HAIKU, "satellite", "cache_read"): 400_000,
            (self.HAIKU, "satellite", "output"): 100_000,
        })

        # 600k uncached at $1, 400k cached at $0.10, 100k out at $5.
        self.assertAlmostEqual(estimate_cost(outcome).dollars, 0.60 + 0.04 + 0.50)

    def test_models_are_priced_separately_and_unpriced_ones_are_named(self):
        from benchmark.pricing import estimate_cost

        outcome = Outcome(tokens={
            (self.SONNET, "supervisor", "input"): 500_000,
            (self.HAIKU, "ground_sensor", "output"): 200_000,
            ("gemini-3.7-flash", "satellite", "input"): 9_000,
        })

        cost = estimate_cost(outcome)

        self.assertAlmostEqual(cost.dollars, 1.00 + 1.00)
        self.assertEqual(cost.unpriced, ("gemini-3.7-flash",))

    def test_no_tokens_means_no_estimate(self):
        from benchmark.pricing import estimate_cost

        self.assertIsNone(estimate_cost(Outcome()))

    def test_table_shows_cost_per_case_a_total_and_names_unpriced_models(self):
        from benchmark.cases import BenchmarkCase
        from benchmark.scoring import format_results_table, score

        case = BenchmarkCase(id="c", category="discovery", prompt="p", handlers={}, checks=(Completed(),))
        priced = Outcome(done=True, tokens={(self.HAIKU, "satellite", "output"): 2_000})
        partly = Outcome(done=True, tokens={
            (self.HAIKU, "satellite", "output"): 2_000,
            ("gemini-3.7-flash", "supervisor", "input"): 10,
        })

        lines = format_results_table([score(case, priced), score(case, partly), score(case, Outcome(done=True))]).splitlines()
        total_row = next(line for line in lines if line.startswith("total"))

        self.assertIn("est cost", lines[0])
        self.assertIn("$0.0100", lines[2])
        self.assertIn("$0.0100?", lines[3])
        self.assertEqual(lines[4].split()[-1], "-")
        self.assertIn("$0.0200?", total_row)
        self.assertIn("no price for: gemini-3.7-flash", lines[-1])


# The explore run's answer for the 1990 Death Valley case, which the old pattern missed.
LIVE_NO_DATA_ANSWER = (
    "Exploratory\nI could not plot TEMPO NO2 over Death Valley for 1990-01-01 because the request falls outside "
    "the TEMPO record. The check_availability call returned status \"done\" but available=false with reason "
    "\"outside_record\". TEMPO_NO2's record begins 2023-08-02 (per the product description) and has no end date "
    "(ongoing); the TEMPO instrument did not exist or operate in 1990. No grid was retrieved and no chart was made."
)


class NoDataAnswerTests(unittest.TestCase):
    def _check(self):
        from benchmark.cases import NO_DATA_PATTERN

        return AnswerMatches(NO_DATA_PATTERN, "says no data was found")

    def test_recognises_no_data_answers_that_name_the_product(self):
        for answer in (
            "No TEMPO NO2 data available for Death Valley on 1990-01-01.",
            "There were no granules for that day.",
            "TEMPO observations began in 2023; data from 1990 does not exist in this product.",
            "I couldn't find any coverage.",
            "That product is unavailable before 2018.",
            LIVE_NO_DATA_ANSWER,
            "1990-01-01 falls outside the TEMPO record.",
            "The date is before the product's record begins.",
            "The instrument didn't exist then.",
            "The satellite did not operate in 1990.",
        ):
            with self.subTest(answer=answer):
                self.assertTrue(self._check().evaluate(_outcome(answer_text=answer)).passed)

    def test_does_not_mistake_a_normal_answer_for_no_data(self):
        for answer in (
            "Here is the TEMPO NO2 map over Houston; values range from 1 to 4 mol/m^2.",
            "The record shows NO2 rose through the afternoon.",
            "Data was found for Death Valley on 2024-01-01 and the map is ready.",
            "The grid was retrieved; it covers the outside of the city and the instrument operated normally.",
            "The observations did not exist in the cache, so I retrieved them and here is the map.",
            "Before the record high of 5, values were normal; data found for Houston.",
            "outside hours were recorded",
            "The peak occurred before the end of the record.",
            "Outside the city; the record shows 3 days.",
        ):
            with self.subTest(answer=answer):
                result = self._check().evaluate(_outcome(answer_text=answer))

                self.assertFalse(result.passed)
                self.assertIn("never says no data was found", result.reason)


LIVE_MONTHLY_REFUSAL_ANSWER = (
    "Exploratory\nA daily point-series for TROPOMI NO2 at 40.735,-74.172 (Newark, NJ) for January 2024 could not "
    "be produced. The only product serving the no2_tropospheric_column quantity is TROPOMI_NO2, whose native "
    "cadence is monthly, not daily — the request was refused with reason \"cadence_too_coarse\"."
)


@unittest.skipIf(_MISSING_DEPENDENCIES, "benchmark test dependencies are not installed")
class HarnessChecksTests(unittest.TestCase):
    def _case(self, case_id):
        from benchmark.cases import build_cases
        from benchmark.fake_earthdata import HandleVolume

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            return next(case for case in build_cases(HandleVolume(tmp)) if case.id == case_id)

    def test_the_point_case_passes_on_the_live_refusal_and_fails_when_data_was_retrieved(self):
        from benchmark.scoring import score

        case = self._case("plotting_point_timeseries")
        refused = _outcome(answer_text=LIVE_MONTHLY_REFUSAL_ANSWER)
        retrieved = _outcome(
            answer_text="Draft workflow: timeseries v1\npoint_mean: 2.0 molecules/cm^2\nProduct: TROPOMI_NO2",
            boundary_calls=[_call("retrieve_timeseries", time_range="2024-01-01/2024-01-31")],
        )

        self.assertTrue(score(case, refused, harness=True).passed)
        scored = score(case, retrieved, harness=True)
        self.assertFalse(scored.passed)
        self.assertEqual(
            [result.passed for result in scored.check_results], [True, False, False, True],
        )
        self.assertFalse(score(case, _outcome(answer_text=LIVE_MONTHLY_REFUSAL_ANSWER, boundary_calls=[
            _call("retrieve_subset"),
        ]), harness=True).passed)

    def test_the_daily_pattern_needs_a_negation_or_refusal_tied_to_daily(self):
        from benchmark.cases import DAILY_UNAVAILABLE_PATTERN

        check = AnswerMatches(DAILY_UNAVAILABLE_PATTERN, "says daily values are not available")
        for answer in (
            "Monthly and daily views are available.",
            "Daily mean computed. The cadence is daily.",
            "Daily values were retrieved; the product is monthly overall.",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(check.evaluate(_outcome(answer_text=answer)).passed)
        for answer in (
            LIVE_MONTHLY_REFUSAL_ANSWER,
            "Daily values are not available from this product.",
            "I cannot give a daily series.",
        ):
            with self.subTest(answer=answer):
                self.assertTrue(check.evaluate(_outcome(answer_text=answer)).passed)

    def test_the_result_records_which_check_set_scored_it(self):
        from benchmark.report import case_record
        from benchmark.scoring import score

        case = self._case("plotting_point_timeseries")
        other = self._case("discovery_no2_dataset")

        self.assertEqual(score(case, _outcome(), harness=True).check_set, "harness")
        self.assertEqual(score(case, _outcome()).check_set, "default")
        self.assertEqual(score(other, _outcome(), harness=True).check_set, "default")
        self.assertEqual(case_record(score(case, _outcome(), harness=True))["check_set"], "harness")
        self.assertEqual(case_record(score(case, _outcome()))["check_set"], "default")

    def test_an_exploration_is_scored_on_the_explore_checks_where_a_case_has_them(self):
        from benchmark.scoring import score

        case = self._case("forecast_nyc_tomorrow")
        other = self._case("plotting_point_timeseries")

        self.assertEqual(score(case, _outcome(), harness=True, explore=True).check_set, "explore")
        self.assertEqual(score(case, _outcome(), harness=True).check_set, "default")
        self.assertEqual(score(other, _outcome(), harness=True, explore=True).check_set, "harness")

    def test_an_exploration_that_names_its_own_findings_passes_the_airnow_cases(self):
        from benchmark.cases import AIRNOW_FORECASTS, AIRNOW_PRELIMINARY
        from benchmark.scoring import score

        site_list = ("https://files.airnowtech.org/airnow/today/Monitoring_Site_Locations_V2.dat", {})
        forecast = _outcome(
            elapsed_seconds=1.0,
            airnow_calls=[("https://files.airnowtech.org/airnow/today/reportingarea.dat", {})],
            disclosures=[AIRNOW_FORECASTS, "This forecast was issued on 2026-11-25."],
            answer_text="Yes - the forecast for tomorrow is Good; the highest AQI in the outlook is 42.",
            artifact_ids=["artifact_1"],
            findings=[{"name": "Highest AQI value in 2-day forecast window", "value": 42}],
        )
        recent = _outcome(
            elapsed_seconds=1.0,
            airnow_calls=[site_list],
            aqs_calls=[("dailyData/bySite", {})],
            disclosures=[AIRNOW_PRELIMINARY],
            answer_text="AirNow's daily OZONE-8HR values ranged from 0.024 to 0.029 ppm.",
        )
        certified = _outcome(
            elapsed_seconds=1.0,
            aqs_calls=[("dailyData/bySite", {})],
            answer_text="Daily readings ranged from 0.04 to 0.07 ppm over July 1-7, 2024.",
            findings=[{"name": "Daily max 8-hr ozone", "value": "0.04 / 0.055 / 0.07", "source_handle": "series_1"}],
            finding_products={"series_1": "EPA AQS"},
        )
        for case_id, outcome in (
            ("forecast_nyc_tomorrow", forecast),
            ("ground_network_airnow_recent_day", recent),
            ("ground_network_aqs_certified", certified),
        ):
            with self.subTest(case=case_id):
                case = self._case(case_id)
                result = score(case, outcome, harness=True, explore=True)
                self.assertTrue(result.passed, [r.reason for r in result.check_results if not r.passed])
                self.assertFalse(score(case, outcome, harness=True).passed)

    def test_the_explore_checks_want_the_reading_itself(self):
        from benchmark.cases import AIRNOW_PRELIMINARY
        from benchmark.scoring import score

        case = self._case("ground_network_airnow_recent_day")
        wrong = _outcome(
            elapsed_seconds=1.0,
            airnow_calls=[("https://files.airnowtech.org/airnow/today/Monitoring_Site_Locations_V2.dat", {})],
            disclosures=[AIRNOW_PRELIMINARY],
            answer_text="AirNow's daily values ranged from 0.024 to 0.0295 ppm.",
        )

        self.assertFalse(score(case, wrong, harness=True, explore=True).passed)

    def test_the_current_system_keeps_the_original_checks(self):
        from benchmark.scoring import score

        case = self._case("plotting_point_timeseries")
        refused = _outcome(answer_text=LIVE_MONTHLY_REFUSAL_ANSWER)

        self.assertFalse(score(case, refused).passed)
        self.assertEqual(len(score(case, refused).check_results), len(case.checks))
        self.assertEqual(len(score(case, refused, harness=True).check_results), len(case.harness_checks))

    def test_a_case_without_harness_checks_is_scored_on_its_checks_either_way(self):
        from benchmark.scoring import score

        case = self._case("discovery_no2_dataset")

        self.assertIsNone(case.harness_checks)
        self.assertEqual(
            [r.reason for r in score(case, _outcome(), harness=True).check_results],
            [r.reason for r in score(case, _outcome()).check_results],
        )

    def test_the_harness_suite_scores_with_harness_checks_and_the_current_suite_does_not(self):
        import asyncio

        from benchmark.runner import run_suite, run_workflow_suite

        class Adapter:
            covers = staticmethod(lambda case: case.id == "plotting_point_timeseries")

            async def run(self, case, volume):
                return Outcome(done=True, elapsed_seconds=0.1, answer_text=LIVE_MONTHLY_REFUSAL_ANSWER)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            from benchmark.fake_earthdata import HandleVolume

            volume = HandleVolume(tmp)
            harness = asyncio.run(run_workflow_suite(Adapter(), volume))
            current = {r.case.id: r for r in asyncio.run(run_suite(Adapter(), volume))}

        [result] = harness.results
        self.assertTrue(result.passed)
        self.assertFalse(current["plotting_point_timeseries"].passed)


class AreaRequestedTests(unittest.TestCase):
    NEWARK = (40.7357, -74.1724)

    def test_passes_on_the_place_name_in_any_case(self):
        outcome = _outcome(boundary_calls=[_call("define_area_of_interest", location="newark, NJ")])

        self.assertTrue(AreaRequested("Newark", self.NEWARK).evaluate(outcome).passed)

    def test_passes_on_a_bounding_box_that_contains_the_place(self):
        outcome = _outcome(boundary_calls=[
            _call("define_area_of_interest", location="-124.371654,32.533365,-114.125068,42.000768"),
        ])

        self.assertTrue(AreaRequested("California", (36.7783, -119.4179)).evaluate(outcome).passed)

    def test_fails_on_a_box_elsewhere_and_says_what_was_requested(self):
        outcome = _outcome(boundary_calls=[_call("define_area_of_interest", location="-80,25,-79,26")])

        result = AreaRequested("Newark", self.NEWARK).evaluate(outcome)

        self.assertFalse(result.passed)
        self.assertIn("-80,25,-79,26", result.reason)

    def test_fails_when_no_area_was_requested(self):
        result = AreaRequested("Newark", self.NEWARK).evaluate(_outcome())

        self.assertFalse(result.passed)
        self.assertIn("never called", result.reason)


class FixtureLocationTests(unittest.TestCase):
    """A grid outside the area a prompt names narrows to nothing, and the case
    then fails for a reason that has nothing to do with the system."""

    def setUp(self):
        from benchmark.cases import build_cases
        from benchmark.fake_earthdata import HandleVolume

        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.volume = HandleVolume(tmpdir.name)
        build_cases(self.volume)

    def _open(self, handle):
        _media_type, make_dataset = self.volume._factories[handle]
        return make_dataset()

    def test_the_map_grid_covers_new_jersey(self):
        ds = self._open("obs_map_1")

        self.assertLessEqual(float(ds.lat.min()), 39.0)
        self.assertGreaterEqual(float(ds.lat.max()), 41.3)
        self.assertLessEqual(float(ds.lon.min()), -75.5)
        self.assertGreaterEqual(float(ds.lon.max()), -74.0)

    def test_the_timeseries_grid_has_cells_inside_newark_for_every_day_of_january(self):
        ds = self._open("obs_ts_1")
        inside = ((ds.lat > 40.67) & (ds.lat < 40.79)).sum() * ((ds.lon > -74.25) & (ds.lon < -74.11)).sum()

        self.assertGreater(int(inside), 4)
        self.assertEqual(ds.sizes["time"], 31)


class ReportTests(unittest.TestCase):
    def test_writes_the_table_and_each_cases_answer_calls_checks_and_tokens(self):
        import json
        from datetime import datetime, timezone

        from benchmark.cases import BenchmarkCase
        from benchmark.report import write_report
        from benchmark.scoring import score

        case = BenchmarkCase(
            id="retrieval_tempo_no2", category="retrieval", prompt="Retrieve TEMPO NO2 over Houston.",
            handlers={}, checks=(Completed(), BoundaryCalled("retrieve_subset")),
        )
        outcome = Outcome(
            done=True, elapsed_seconds=3.0, answer_text="Here is the retrieval.",
            boundary_calls=[BoundaryCall("search_datasets", {"query": "TEMPO NO2"}, {"dataset_handle": "d1"})],
            tokens={("anthropic.claude-haiku-4-5", "satellite", "output"): 1000},
        )

        with tempfile.TemporaryDirectory() as tmp:
            folder = write_report([score(case, outcome)], tmp, now=datetime(2026, 11, 13, 20, 0, tzinfo=timezone.utc))
            table = (folder / "table.txt").read_text(encoding="utf-8")
            records = json.loads((folder / "cases.json").read_text(encoding="utf-8"))

        self.assertEqual(folder.name, "20261113T200000Z")
        self.assertIn("retrieval_tempo_no2", table)
        record = records[0]
        self.assertFalse(record["passed"])
        self.assertEqual(record["answer_text"], "Here is the retrieval.")
        self.assertEqual(record["boundary_calls"][0]["tool"], "search_datasets")
        self.assertIn("retrieve_subset was never called", [check["reason"] for check in record["checks"]])
        self.assertEqual(record["tokens"][0]["tokens"], 1000)
        self.assertAlmostEqual(record["est_cost_dollars"], 0.005)


class TokenCountingTests(unittest.TestCase):
    def test_token_total_sums_one_kind_across_models_and_agents(self):
        outcome = Outcome(tokens={("a", "supervisor", "input"): 10, ("b", "satellite", "input"): 5, ("b", "satellite", "output"): 2})

        self.assertEqual(outcome.token_total("input"), 15)
        self.assertEqual(outcome.token_total("output"), 2)
        self.assertIsNone(outcome.token_total("cache_read"))


class CoreImportsTests(unittest.TestCase):
    def test_the_core_modules_do_not_import_the_application(self):
        code = (
            "import sys\n"
            "import benchmark.outcome, benchmark.checks, benchmark.cases, benchmark.scoring, benchmark.runner\n"
            "import benchmark.report, benchmark.fake_earthdata, benchmark.fake_airnow, benchmark.adapters.harness\n"
            "import benchmark.adapters.workflow\n"
            "assert 'tta_backend' not in sys.modules, 'tta_backend was imported'\n"
        )

        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True, timeout=120,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)


class MultiTurnTests(unittest.TestCase):
    QUESTION = {
        "run_id": "run_1", "step": "days", "kind": "confirm_list", "question": "Confirm.",
        "items": ["2024-06-03", "2024-06-04", "2024-06-05"],
    }

    def test_an_answer_as_offered_sends_the_items_back_less_those_left_out(self):
        from benchmark.cases import ScriptedAnswer

        self.assertEqual(ScriptedAnswer("days").value_for(self.QUESTION), self.QUESTION["items"])
        self.assertEqual(
            ScriptedAnswer("days", without=("2024-06-04",)).value_for(self.QUESTION), ["2024-06-03", "2024-06-05"],
        )
        self.assertEqual(ScriptedAnswer("days", value=["2024-07-01"]).value_for(self.QUESTION), ["2024-07-01"])

    def test_each_scripted_answer_goes_once_to_the_question_on_its_step(self):
        from benchmark.cases import AnswerScript, ScriptedAnswer

        script = AnswerScript((ScriptedAnswer("product", value="TEMPO_NO2"), ScriptedAnswer("days")))

        self.assertIsNone(script.take(None))
        self.assertIsNone(script.take({**self.QUESTION, "step": "other"}))
        self.assertEqual(script.take(self.QUESTION), ("run_1", "days", self.QUESTION["items"]))
        self.assertIsNone(script.take(self.QUESTION))
        self.assertEqual(script.take({**self.QUESTION, "step": "product"}), ("run_1", "product", "TEMPO_NO2"))

    def test_a_case_spans_turns_only_when_it_scripts_answers(self):
        from benchmark.cases import BenchmarkCase

        fields = {field.name: field.default for field in dataclasses.fields(BenchmarkCase)}
        self.assertEqual(fields["answers"], ())

    def test_retrieved_exactly_days_reads_every_retrieval_range_together(self):
        from benchmark.checks import RetrievedExactlyDays

        check = RetrievedExactlyDays((date(2024, 6, 1), date(2024, 6, 2), date(2024, 6, 4)))
        calls = [
            _call("retrieve_subset", time_range="2024-06-01T00:00:00Z/2024-06-02T23:59:59Z"),
            _call("retrieve_subset", time_range="2024-06-04T00:00:00Z/2024-06-04T23:59:59Z"),
            _call("check_coverage", time_range="2024-06-09T00:00:00Z/2024-06-09T23:59:59Z"),
        ]

        self.assertTrue(check.evaluate(_outcome(boundary_calls=calls)).passed)
        missing = check.evaluate(_outcome(boundary_calls=calls[:1]))
        self.assertFalse(missing.passed)
        self.assertIn("missing ['2024-06-04']", missing.reason)
        extra = check.evaluate(_outcome(boundary_calls=[*calls, _call("retrieve_subset", time_range="2024-06-05/2024-06-05")]))
        self.assertIn("extra ['2024-06-05']", extra.reason)

    def test_answered_then_done_needs_the_question_and_a_done_run(self):
        from benchmark.checks import AnsweredThenDone

        check = AnsweredThenDone("days", "confirm_list")
        asked = [{"run_id": "run_1", "step": "days", "kind": "confirm_list", "items": []}]

        self.assertTrue(check.evaluate(_outcome(questions=asked, run_statuses={"run_1": "done"})).passed)
        stopped = check.evaluate(_outcome(questions=asked, run_statuses={"run_1": "insufficient_evidence"}))
        self.assertFalse(stopped.passed)
        self.assertIn("ended insufficient_evidence", stopped.reason)
        self.assertFalse(check.evaluate(_outcome(run_statuses={"run_1": "done"})).passed)
        other_kind = [{**asked[0], "kind": "pick_one"}]
        self.assertFalse(check.evaluate(_outcome(questions=other_kind, run_statuses={"run_1": "done"})).passed)

    def test_retrieved_exactly_days_fails_on_a_day_retrieved_twice(self):
        from benchmark.checks import RetrievedExactlyDays

        day = "2024-06-01T00:00:00Z/2024-06-01T23:59:59Z"
        twice = RetrievedExactlyDays((date(2024, 6, 1),)).evaluate(
            _outcome(boundary_calls=[_call("retrieve_subset", time_range=day), _call("retrieve_subset", time_range=day)]),
        )

        self.assertFalse(twice.passed)
        self.assertIn("repeated ['2024-06-01']", twice.reason)

    def around_answer(self, before: list[str], after: list[str]) -> Outcome:
        calls = [_call("check_coverage", time_range="2024-07-04/2024-07-04")]
        calls += [_call("retrieve_subset", time_range=f"{day}T00:00:00Z/{day}T23:59:59Z") for day in before]
        answers = [{"run_id": "run_1", "step": "days", "value": [], "calls_before": len(calls)}]
        calls += [_call("retrieve_subset", time_range=f"{day}T00:00:00Z/{day}T23:59:59Z") for day in after]
        return _outcome(boundary_calls=calls, answers=answers)

    def test_retrieved_around_answer_tells_the_subject_from_the_comparison_days(self):
        from benchmark.checks import RetrievedAroundAnswer

        check = RetrievedAroundAnswer("days", before=(date(2024, 7, 4),), after=(date(2024, 7, 1), date(2024, 7, 2)))

        self.assertTrue(check.evaluate(self.around_answer(["2024-07-04"], ["2024-07-01", "2024-07-02"])).passed)
        bad = {
            # The event day mixed into the comparison retrieval.
            "event in the baseline": (["2024-07-04"], ["2024-07-01", "2024-07-02", "2024-07-04"], "extra ['2024-07-04']"),
            # The event retrieved only after the answer, as if it were a comparison day.
            "event after the answer": ([], ["2024-07-04", "2024-07-01", "2024-07-02"], "missing ['2024-07-04']"),
            "event retrieved twice": (["2024-07-04", "2024-07-04"], ["2024-07-01", "2024-07-02"], "repeated ['2024-07-04']"),
            "a confirmed day missing": (["2024-07-04"], ["2024-07-01"], "missing ['2024-07-02']"),
            "a removed day retrieved": (["2024-07-04"], ["2024-07-01", "2024-07-02", "2024-07-08"], "extra ['2024-07-08']"),
        }
        for name, (before, after, why) in bad.items():
            with self.subTest(name):
                result = check.evaluate(self.around_answer(before, after))
                self.assertFalse(result.passed)
                self.assertIn(why, result.reason)
        unanswered = check.evaluate(_outcome(boundary_calls=self.around_answer(["2024-07-04"], []).boundary_calls))
        self.assertFalse(unanswered.passed)
        self.assertIn("no answer on days was sent", unanswered.reason)

    def test_finding_reported_needs_the_value_within_its_tolerance(self):
        from benchmark.checks import FindingReported

        findings = [{"name": "baseline_days", "value": 8}, {"name": "mean_difference", "value": 1.0000000000000007}]

        self.assertTrue(FindingReported("baseline_days", 8).evaluate(_outcome(findings=findings)).passed)
        self.assertFalse(FindingReported("baseline_days", 10).evaluate(_outcome(findings=findings)).passed)
        self.assertTrue(FindingReported("mean_difference", 1.0, tolerance=1e-6).evaluate(_outcome(findings=findings)).passed)
        self.assertFalse(FindingReported("mean_difference", 1.0).evaluate(_outcome(findings=findings)).passed)
        flipped = [{"name": "mean_difference", "value": -1.0}]
        result = FindingReported("mean_difference", 1.0, tolerance=1e-6).evaluate(_outcome(findings=flipped))
        self.assertFalse(result.passed)
        self.assertIn("not 1.0 within 1e-06", result.reason)
        self.assertFalse(FindingReported("absent", 1).evaluate(_outcome(findings=findings)).passed)
        self.assertFalse(FindingReported("baseline_days", 1).evaluate(_outcome(findings=[{"name": "baseline_days", "value": True}])).passed)

    def test_the_too_few_days_pattern_is_the_stops_own_wording(self):
        from benchmark.cases import TOO_FEW_DAYS_PATTERN, build_cases
        from benchmark.fake_earthdata import HandleVolume

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            case = {c.id: c for c in build_cases(HandleVolume(tmp))}["event_baseline_too_few_days"]
        check = next(c for c in case.checks if isinstance(c, AnswerMatches))
        self.assertEqual(check.pattern, TOO_FEW_DAYS_PATTERN)

        stop = (
            "Only 3 of the 10 candidate days have TEMPO_NO2 data over New Jersey (U.S. state); at least 5 are needed "
            "for a baseline."
        )
        self.assertTrue(check.evaluate(_outcome(answer_text=f"Draft workflow\n{stop}")).passed)
        for loose in (
            "Only 3 days had data, so there is too little for a baseline.",
            "Too few comparison days have data.",
            stop.replace("Only 3 of the 10", "Only 4 of the 10"),
            stop.replace("at least 5", "at least 3"),
        ):
            with self.subTest(loose=loose):
                self.assertFalse(check.evaluate(_outcome(answer_text=loose)).passed)

    def test_the_event_cases_answer_the_days_and_check_the_retrieval_and_the_map(self):
        from benchmark.cases import EVENT_BASELINE_DAYS, EVENT_DAY, EVENT_DAYS_REMOVED, SPARSE_EVENT_DAY, build_cases
        from benchmark.checks import AnsweredThenDone, FindingReported, RetrievedAroundAnswer, RetrievedExactlyDays
        from benchmark.fake_earthdata import HandleVolume

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cases = {case.id: case for case in build_cases(HandleVolume(tmp))}
        for case_id, kept in (
            ("event_baseline_confirmed", EVENT_BASELINE_DAYS),
            ("event_baseline_days_edited", tuple(d for d in EVENT_BASELINE_DAYS if d not in EVENT_DAYS_REMOVED)),
        ):
            with self.subTest(case=case_id):
                case = cases[case_id]
                [scripted] = case.answers
                self.assertEqual(scripted.step, "days")
                self.assertIsNone(case.bundle)
                self.assertIn(AnsweredThenDone("days", "confirm_list"), case.checks)
                self.assertIn(RetrievedAroundAnswer(
                    "days", before=(date.fromisoformat(EVENT_DAY),), after=tuple(date.fromisoformat(d) for d in kept),
                ), case.checks)
                self.assertIn(FindingReported("baseline_days", len(kept)), case.checks)
                self.assertIn(FindingReported("mean_difference", 1.0, tolerance=1e-6), case.checks)
                self.assertIn(ChartProduced(), case.checks)
        self.assertEqual(len(cases["event_baseline_days_edited"].answers[0].without), 2)
        sparse = cases["event_baseline_too_few_days"]
        self.assertEqual(sparse.answers, ())
        self.assertIn(RetrievedExactlyDays((date.fromisoformat(SPARSE_EVENT_DAY),)), sparse.checks)

if __name__ == "__main__":
    unittest.main()
