"""The exceptional event workflows end to end on a fake EPA AQS, checked against values Connecticut published.

The daily values are Groton Fort Griswold's highest 2023 days and the 4th
highs of 2021 to 2023 from Connecticut's demonstration for 2023; lower days
are filled in so that each year has enough of them.
"""
import csv
import datetime
import unittest
from pathlib import Path
from typing import Any

from tests.test_harness_sources_monitors import FakeAqs
from tests.test_harness_workflow_packs_run import PackRun
from tta_backend.domain.monitors import aqs as aqs_client
from tta_backend.domain.monitors.design_values import DesignValue, design_value, nth_high, rank_in, whole_ppb
from tta_backend.domain.monitors.seasons import OZONE_SEASONS, season_of
from tta_backend.harness.results import Result

GROTON = {"state_code": "09", "county_code": "011", "site_number": "0124", "latitude": 41.35, "longitude": -72.08,
          "local_site_name": "Groton Fort Griswold", "city_name": "Groton"}
CORNWALL = {"state_code": "09", "county_code": "005", "site_number": "0005", "latitude": 41.82, "longitude": -73.30,
            "local_site_name": "Mohawk Mt-Cornwall", "city_name": "Cornwall"}
GROTON_ID, CORNWALL_ID = "09-011-0124", "09-005-0005"
SMOKE_DAYS = ["2023-04-13", "2023-04-14", "2023-06-30", "2023-07-01", "2023-07-12"]
GROTON_2023 = {
    "2023-07-12": 81, "2023-07-01": 76, "2023-04-13": 76, "2023-04-14": 73, "2023-07-29": 71, "2023-06-30": 70,
    "2023-05-12": 70, "2023-07-28": 69, "2023-09-07": 64,
    "2023-07-06": 62,
}
CORNWALL_2023 = {
    "2023-04-14": 82, "2023-07-01": 79, "2023-06-30": 78, "2023-06-01": 76, "2023-04-13": 67, "2023-07-26": 67,
    "2023-05-12": 65, "2023-06-11": 65, "2023-04-12": 62, "2023-07-13": 62, "2023-07-12": 57,
}


def daily(site: dict[str, Any], day: str, ppb: float, **extra: Any) -> dict[str, Any]:
    return {**site, "poc": 1, "date_local": day, "pollutant_standard": "Ozone 8-hour 2015", "first_max_value": ppb / 1000,
            "arithmetic_mean": ppb / 2000, "units_of_measure": "Parts per million", "event_type": "No Events",
            "sample_duration": "8-HR RUN AVG BEGIN HOUR", "validity_indicator": "Y", **extra}


def year_of(site: dict[str, Any], year: int, top: dict[str, int], floor: int = 30) -> list[dict[str, Any]]:
    """March to September of ``year``: ``top`` as given and every other day between ``floor`` and 20 ppb above it."""
    first, last = datetime.date(year, 3, 1), datetime.date(year, 9, 30)
    days = [(first + datetime.timedelta(days=n)).isoformat() for n in range((last - first).days + 1)]
    return [daily(site, day, top.get(day, floor + n % 21)) for n, day in enumerate(days)]


def highs(year: int, *ppb: int) -> dict[str, int]:
    return {f"{year}-07-{n + 1:02d}": value for n, value in enumerate(ppb)}


def annual(site: dict[str, Any], year: int, fourth: int, valid: int = 210, required: int = 214) -> dict[str, Any]:
    return {**site, "poc": 1, "year": str(year), "pollutant_standard": "Ozone 8-hour 2015", "event_type": "No Events",
            "sample_duration": "8-HR RUN AVG BEGIN HOUR", "units_of_measure": "Parts per million",
            "fourth_max_value": fourth / 1000, "valid_day_count": valid, "required_day_count": required}


def hour(site: dict[str, Any], param: str, day: str, at: int, value: float) -> dict[str, Any]:
    gmt = datetime.datetime.fromisoformat(day) + datetime.timedelta(hours=at + 5)
    unit = "Parts per million" if param == "44201" else "Micrograms/cubic meter (LC)"
    return {**site, "poc": 1, "parameter_code": param, "date_local": day, "time_local": f"{at:02d}:00",
            "date_gmt": f"{gmt:%Y-%m-%d}", "time_gmt": f"{gmt:%H:%M}", "sample_measurement": value,
            "units_of_measure": unit, "sample_duration": "1 HOUR", "qualifier": None}


class ParameterAqs(FakeAqs):
    """Also keeps rows of another parameter out, as AQS does."""

    @staticmethod
    def _matches(row: dict[str, Any], how: str, q: Any) -> bool:
        return row.get("parameter_code", q["param"]) == q["param"] and FakeAqs._matches(row, how, q)


def monitor(site: dict[str, Any]) -> dict[str, Any]:
    return {**site, "poc": 1, "parameter_name": "Ozone", "open_date": "1990-01-01", "close_date": None}


def connecticut() -> dict[str, list[dict[str, Any]]]:
    return {
        "monitors": [monitor(GROTON), monitor(CORNWALL)],
        "dailyData": [
            *(row for year in (2019, 2020) for row in year_of(GROTON, year, highs(year, 74, 73, 72, 70))),
            *year_of(GROTON, 2021, highs(2021, 80, 78, 76, 75)), *year_of(GROTON, 2022, highs(2022, 77, 74, 72, 71)),
            *year_of(GROTON, 2023, GROTON_2023),
            *year_of(CORNWALL, 2021, highs(2021, 72, 70, 69, 68)), *year_of(CORNWALL, 2022, highs(2022, 74, 72, 71, 70)),
            *year_of(CORNWALL, 2023, CORNWALL_2023),
        ],
        "annualData": [annual(GROTON, 2021, 75), annual(GROTON, 2022, 71), annual(GROTON, 2023, 73),
                       annual(CORNWALL, 2021, 68), annual(CORNWALL, 2022, 70), annual(CORNWALL, 2023, 76)],
    }


class DesignValueTests(unittest.TestCase):
    # 4th highs of 2021, 2022 and 2023, 2023's without the days, and Connecticut's design values with and without them.
    PUBLISHED = {
        "Abington": (68, 64, 63, 61, 65, 64), "Cornwall": (68, 70, 76, 65, 71, 67), "East Hartford": (66, 74, 73, 69, 71, 69),
        "Groton": (75, 71, 73, 64, 73, 70), "Stafford": (67, 68, 70, 63, 68, 66),
    }

    @staticmethod
    def days(first: int, second: int, third: int) -> dict[str, int]:
        return {f"{year}-07-{n:02d}": high for year, high in ((2021, first), (2022, second), (2023, third)) for n in range(1, 5)}

    def test_the_published_design_values_are_reproduced(self):
        for site, (first, second, third, without, value, value_without) in self.PUBLISHED.items():
            with self.subTest(site):
                self.assertEqual(design_value(self.days(first, second, third), 2023).value, value)
                self.assertEqual(design_value(self.days(first, second, without), 2023).value, value_without)

    def test_the_critical_value_is_the_last_one_that_meets_the_standard(self):
        # Connecticut: Cornwall must be under 75 ppb and East Hartford under 73.
        for first, second, critical in ((68, 70, 74), (66, 74, 72)):
            self.assertEqual(design_value(self.days(first, second, 80), 2023).critical, critical)
            self.assertTrue(design_value(self.days(first, second, critical), 2023).meets)
            self.assertFalse(design_value(self.days(first, second, critical + 1), 2023).meets)

    def test_a_value_is_truncated_and_never_loses_a_ppb_to_floating_point(self):
        self.assertEqual([whole_ppb(n / 1000) for n in range(400)], list(range(400)))
        self.assertEqual((whole_ppb(0.0709), whole_ppb(0.07099)), (70, 70))

    def test_tied_days_each_count_towards_the_4th_high_and_too_few_days_have_none(self):
        self.assertEqual(nth_high({"a": 80, "b": 80, "c": 71, "d": 70}), 70)
        self.assertIsNone(nth_high({"a": 80, "b": 80, "c": 71}))
        self.assertEqual(rank_in([81, 76, 76, 73], 76), (2, 2))

    def test_no_critical_value_when_the_other_years_are_unknown_or_too_high(self):
        self.assertIsNone(DesignValue((2021, 2022, 2023), (None, 70, 70), None).critical)
        self.assertIsNone(DesignValue((2021, 2022, 2023), (120, 110, 70), 100).critical)


class EventRun(PackRun):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.aqs.__class__ = ParameterAqs
        self.aqs.rows = connecticut()

    def value(self, result: Result, name: str) -> Any:
        return next(f.value for f in result.findings if f.name == name)

    def assert_says(self, result: Result, text: str) -> None:
        self.assertTrue(any(text in d for d in result.disclosures), (text, result.disclosures))


class DesignValueWorkflowTests(EventRun):
    async def test_groton_with_and_without_the_smoke_days(self):
        result, _ = await self.run_workflow(
            "design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID], "days": SMOKE_DAYS},
        )
        name = f"Groton Fort Griswold ({GROTON_ID})"
        self.assertEqual(self.value(result, "design_values"), f"{name} 0.073")
        self.assertEqual(self.value(result, "design_values_without_the_days"), f"{name} 0.070")
        self.assertEqual(self.value(result, "critical_4th_highs"), f"{name} 0.066")
        self.assertEqual(self.value(result, "monitors_brought_to_the_standard"), name)
        self.assert_says(result, "Every yearly 4th high matches the one EPA AQS publishes.")
        self.assert_says(result, "EPA's decision")
        self.assert_charts_stored(result, 2)

    async def test_epas_own_partial_decision_gives_72_at_groton_and_68_at_cornwall(self):
        # EPA agreed to June 30 and July 1 at Groton, and to July 1 alone at Cornwall.
        for site, days, value in ((GROTON_ID, ["2023-06-30", "2023-07-01"], "0.072"), (CORNWALL_ID, ["2023-07-01"], "0.068")):
            with self.subTest(site):
                result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [site], "days": days})
                self.assertTrue(self.value(result, "design_values_without_the_days").endswith(value))

    async def test_days_epa_already_agreed_to_exclude_are_shown_apart(self):
        rows = self.aqs.rows["annualData"]
        rows[2] = {**rows[2], "event_type": "Events Included"}
        rows += [{**annual(GROTON, 2023, 64), "event_type": "Events Excluded"},
                 {**annual(GROTON, 2023, 71), "event_type": "Concurred Events Excluded"}]
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID]})
        self.assertTrue(self.value(result, "design_values").endswith("0.073"))
        self.assertTrue(self.value(result, "design_values_without_days_epa_agreed_to_exclude").endswith("0.072"))

    async def test_a_replaced_instrument_does_not_hide_the_days_it_did_not_measure(self):
        for changed in ("2023-01-01", "2023-06-01"):
            with self.subTest(changed):
                aqs_client.reset_request_state()
                for row in self.aqs.rows["dailyData"]:
                    if row["site_number"] == "0124":
                        row["poc"] = 2 if row["date_local"] >= changed else 1
                result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID]})
                self.assertTrue(self.value(result, "design_values").endswith("0.073"))
                self.assert_says(result, "more than one instrument")
                self.assert_says(result, "Every yearly 4th high matches")

    async def test_two_instruments_that_cover_the_season_together_are_complete(self):
        season = [datetime.date(2023, 3, 1) + datetime.timedelta(n) for n in range(214)]
        rows = self.aqs.rows
        have = {r["date_local"] for r in rows["dailyData"] if r["site_number"] == "0124"}
        rows["dailyData"] += [daily(GROTON, day.isoformat(), 30) for day in season if day.isoformat() not in have]
        for row in rows["dailyData"]:
            if row["site_number"] == "0124":
                row["poc"] = 2 if row["date_local"] >= "2023-06-01" else 1
        rows["annualData"][2:3] = [annual(GROTON, 2023, 76, valid=92), {**annual(GROTON, 2023, 70, valid=122), "poc": 2}]
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID], "days": SMOKE_DAYS})
        self.assertNotIn("not complete enough", self.value(result, "monitors_brought_to_the_standard"))
        said = " ".join(result.disclosures)
        self.assertNotIn("under 75%", said)
        self.assertNotIn("check this year", said)
        self.assertNotIn("Every yearly 4th high matches", said)
        self.assertIn("each of several instruments", said)

    async def test_one_year_known_to_be_short_is_enough_to_doubt_the_result(self):
        self.aqs.rows["annualData"][0] = annual(GROTON, 2021, 75, valid=100)
        self.aqs.rows["annualData"][1]["required_day_count"] = None
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID], "days": SMOKE_DAYS})
        self.assertIn("not complete enough to count", self.value(result, "monitors_brought_to_the_standard"))
        self.assert_says(result, "2021 (46.7%) under 75%, and is not known for every year")

    async def test_unchecked_completeness_is_said_beside_the_result(self):
        self.aqs.rows["annualData"][1]["required_day_count"] = None
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID], "days": SMOKE_DAYS})
        self.assertIn("completeness not checked", self.value(result, "monitors_brought_to_the_standard"))

    async def test_agreed_days_are_mentioned_when_their_effect_cannot_be_worked_out(self):
        rows = self.aqs.rows["annualData"]
        rows[2] = {**rows[2], "event_type": "Events Included"}
        rows += [{**annual(GROTON, 2023, 71), "event_type": "Concurred Events Excluded"}, {**annual(GROTON, 2022, 70), "poc": 2}]
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID]})
        self.assert_says(result, "EPA has agreed to exclude some days at Groton")

    async def test_a_year_epa_has_and_this_lacks_is_not_said_to_match(self):
        self.aqs.rows["dailyData"] = [
            r for r in self.aqs.rows["dailyData"] if not (r["site_number"] == "0005" and r["date_local"].startswith("2022"))
        ]
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID, CORNWALL_ID]})
        self.assertFalse(any("Every yearly 4th high" in d for d in result.disclosures))

    async def test_a_lower_value_from_an_incomplete_record_is_not_said_to_meet_the_standard(self):
        self.aqs.rows["annualData"][:3] = [annual(GROTON, year, high, valid=139) for year, high in ((2021, 75), (2022, 71), (2023, 73))]
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID], "days": SMOKE_DAYS})
        self.assertIn("not complete enough to count", self.value(result, "monitors_brought_to_the_standard"))
        self.assert_says(result, "0.070 ppm or below is not complete enough to show the standard was met")

    async def test_a_monitor_without_a_design_value_is_still_compared_with_epa(self):
        rows = self.aqs.rows
        rows["dailyData"] = [r for r in rows["dailyData"] if not (r["site_number"] == "0005" and r["date_local"].startswith("2022"))]
        rows["annualData"][3] = annual(CORNWALL, 2021, 60)
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID, CORNWALL_ID]})
        self.assert_says(result, "the 2021 4th high worked out here is 0.068 ppm and the one EPA AQS publishes is 0.060 ppm")
        self.assertFalse(any("Every yearly 4th high" in d for d in result.disclosures))

    async def test_a_name_an_unknown_id_and_a_year_not_begun_are_each_explained(self):
        for inputs, status, text in (
            ({"monitors": ["Groton"], "year": 2023}, "failed", "give it as the place"),
            ({"monitors": ["99-001-0001"], "year": 2023}, "insufficient_evidence", "lists no Ozone monitor with the id 99-001-0001"),
            ({"monitors": [GROTON_ID], "year": 2090}, "failed", "2090 has not started"),
        ):
            with self.subTest(text):
                result = await self.f.start(inputs, name="design-value-exclusion")
                self.assertEqual(result.status, status)
                self.assertIn(text, result.reason)

    async def test_without_days_it_gives_the_design_and_critical_values_alone(self):
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID, CORNWALL_ID]})
        self.assertEqual(self.names(result), ["design_values", "critical_4th_highs"])
        self.assertIn(f"Mohawk Mt-Cornwall ({CORNWALL_ID}) 0.071", self.value(result, "design_values"))
        self.assert_charts_stored(result, 1)

    async def test_a_4th_high_that_differs_from_epas_is_pointed_out(self):
        self.aqs.rows["annualData"][2] = annual(GROTON, 2023, 74)
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID]})
        self.assert_says(result, "the 2023 4th high worked out here is 0.073 ppm and the one EPA AQS publishes is 0.074 ppm")
        self.assertFalse(any("Every yearly 4th high" in d for d in result.disclosures))

    async def test_a_short_day_counts_only_above_the_standard(self):
        rows = self.aqs.rows["dailyData"]
        for row in rows:
            if row["site_number"] == "0124" and row["date_local"] in ("2023-07-12", "2023-06-30"):
                row["validity_indicator"] = "N"
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [GROTON_ID]})
        self.assertTrue(self.value(result, "design_values").endswith("0.073"))
        self.assert_says(result, "had 1 day with too few hours measured to count")

    async def test_an_incomplete_record_under_the_standard_is_not_called_enough(self):
        self.aqs.rows["annualData"] = [annual(CORNWALL, year, high, valid=140) for year, high in ((2021, 68), (2022, 70), (2023, 65))]
        self.aqs.rows["dailyData"] = [
            row for year, high in ((2021, 68), (2022, 70), (2023, 65)) for row in year_of(CORNWALL, year, highs(year, high, high, high, high))
        ]
        result, _ = await self.run_workflow("design-value-exclusion", {"year": 2023, "monitors": [CORNWALL_ID]})
        self.assert_says(result, "not complete enough to show the standard was met")

    async def test_days_outside_the_three_years_are_refused(self):
        result = await self.f.start(
            {"year": 2023, "monitors": [GROTON_ID], "days": ["2020-07-01"]}, name="design-value-exclusion",
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("2021-01-01 to 2023-12-31", result.reason)

    async def test_with_neither_a_monitor_nor_a_place_it_says_what_to_give(self):
        result = await self.f.start({"year": 2023}, name="design-value-exclusion")
        self.assertEqual(result.status, "failed")
        self.assertIn("give a place", result.reason)


class HistoryWorkflowTests(EventRun):
    INPUTS = {"monitor": GROTON_ID, "year": 2023, "days": [*SMOKE_DAYS, "2023-07-29"]}

    async def test_each_day_is_placed_in_five_years_and_in_its_year(self):
        result, _ = await self.run_workflow("monitor-history", self.INPUTS)
        self.assertEqual(self.value(result, "season_days_compared"), 5 * 214)
        self.assertIn("2023-07-12 0.081 ppm, percentile 100.0, rank 1", self.value(result, "each_day"))
        # 1,063 of the other 1,069 season days are lower; July 1 and April 13 tie at 76 ppb.
        self.assertIn("2023-04-13 0.076 ppm, percentile 99.4, rank 2", self.value(result, "each_day"))
        self.assertEqual(self.value(result, "days_among_the_4_highest_of_their_year"), "April 13, 14, July 1 and 12, 2023")
        self.assert_says(result, "March to September")
        self.assert_says(result, "PERCENTILE.INC")
        self.assert_charts_stored(result, 3)
        ranked = next(c for c in self.f.artifacts.stored.values() if c.get("type") == "ranked")
        self.assertEqual(ranked["values"], sorted(ranked["values"], reverse=True))
        self.assertEqual({h["date"] for h in ranked["highlighted"]}, set(self.INPUTS["days"]))

    async def test_a_chosen_day_outside_the_season_is_said_to_be_off_the_ranked_chart(self):
        result, _ = await self.run_workflow("monitor-history", {**self.INPUTS, "days": ["2023-04-13", "2023-07-12"], "first_month": 5})
        self.assert_says(result, "are not on it: April 13, 2023")
        [chart] = [c for c in self.f.artifacts.stored.values() if c.get("type") == "ranked"]
        self.assertEqual(chart["unmarked"], ["2023-04-13"])
        self.assertIn("May to September", chart["title"])

    async def test_one_month_alone_keeps_the_seasons_other_end(self):
        result, _ = await self.run_workflow("monitor-history", {**self.INPUTS, "first_month": 5})
        self.assert_says(result, "May to September")

    async def test_a_second_instrument_gives_the_day_the_main_one_missed(self):
        rows = self.aqs.rows["dailyData"]
        missed = next(r for r in rows if r["site_number"] == "0124" and r["date_local"] == "2023-07-12")
        missed["poc"] = 3
        result, _ = await self.run_workflow("monitor-history", self.INPUTS)
        self.assertIn("2023-07-12 0.081 ppm", self.value(result, "each_day"))
        self.assert_says(result, "on 1 day its main one had no valid value")

    async def test_a_season_the_user_names_is_used(self):
        result, _ = await self.run_workflow("monitor-history", {**self.INPUTS, "first_month": 5, "last_month": 9})
        self.assertEqual(self.value(result, "season_days_compared"), 5 * 153)
        self.assert_says(result, "Outside the season, but compared with its days all the same: April 13 and 14, 2023")


class PublishedPercentileTests(EventRun):
    """The daily values are read off the charts of Connecticut's demonstration, April to September of 2019 to 2023."""

    async def check(self, column: str, days: int, drawn: float, published: int) -> None:
        with (Path(__file__).parent / "fixtures" / "connecticut_ozone_2019_2023.csv").open(newline="") as file:
            table = list(csv.DictReader(file))
        self.aqs.rows["dailyData"] = [daily(CORNWALL, r["date"], float(r[column])) for r in table if r[column]]
        result, _ = await self.run_workflow("monitor-history", {
            "monitor": CORNWALL_ID, "year": 2023, "days": ["2023-07-01"], "first_month": 4, "last_month": 9,
        })
        self.assertEqual(self.value(result, "season_days_compared"), days)
        self.assertEqual(self.value(result, "percentile_99"), f"{drawn:.5f} ppm")
        self.assertEqual(whole_ppb(drawn), published)

    # The published figures drop the digits after whole ppb; the charts draw the lines at the values given here.
    async def test_cornwalls_99th_percentile_is_reproduced(self):
        await self.check("cornwall", 909, 0.06992, 69)

    async def test_east_hartfords_99th_percentile_is_reproduced(self):
        await self.check("east_hartford", 913, 0.07388, 73)


class SeasonTests(unittest.TestCase):
    def test_seasons_follow_the_monitors_state(self):
        self.assertEqual(season_of("o3", GROTON_ID)[:2], (3, 9))
        self.assertEqual(season_of("o3", "34-003-0010")[:2], (3, 10))
        self.assertEqual(season_of("o3", "06-037-1103")[:2], (1, 12))
        self.assertEqual(season_of("pm25", GROTON_ID)[:2], (1, 12))
        # Every state, the District of Columbia and four territories.
        self.assertEqual(len(OZONE_SEASONS), 55)


class HoursWorkflowTests(EventRun):
    DATES = {"start": "2023-07-12", "end": "2023-07-12"}

    def hours(self, *params: str) -> None:
        self.aqs.rows["sampleData"] = [
            hour(GROTON, param, "2023-07-12", at, (0.05 + at / 1000) if param == "44201" else 10.0 + at)
            for param in params for at in range(24)
        ]

    async def test_ozone_and_particles_share_one_chart_in_local_standard_time(self):
        self.hours("44201", "88101")
        result, _ = await self.run_workflow("event-hours", {"dates": self.DATES, "monitors": [GROTON_ID]})
        self.assertEqual(self.value(result, "highest_hourly_ozone"), f"Groton Fort Griswold ({GROTON_ID}) 0.073 ppm at 2023-07-12 23:00")
        self.assertIn("33 ug/m3 at 2023-07-12 23:00", self.value(result, "highest_hourly_pm25"))
        self.assert_says(result, "local standard time")
        [chart] = [c for c in self.f.artifacts.stored.values() if c.get("type") == "timeseries"]
        self.assertEqual([s["label"].split(" · ")[0] for s in chart["series"]],
                         ["Groton Fort Griswold Ozone", "Groton Fort Griswold PM2.5"])
        self.assertTrue(chart["times"][0].startswith("2023-07-12T00:00"))
        self.assertEqual(len(chart["axes"]), 2)

    async def test_a_monitor_without_particles_still_shows_its_ozone_and_says_what_is_missing(self):
        self.hours("44201")
        result, _ = await self.run_workflow("event-hours", {"dates": self.DATES, "monitors": [GROTON_ID]})
        self.assert_charts_stored(result, 1)
        self.assertIn("PM2.5", " ".join(gap.reason for gap in result.gaps))

    async def test_an_hour_the_main_instrument_missed_comes_from_another(self):
        self.hours("44201")
        for row in self.aqs.rows["sampleData"]:
            row["poc"] = 1 if row["time_local"] <= "12:00" else 2
        result, _ = await self.run_workflow("event-hours", {"dates": self.DATES, "monitors": [GROTON_ID]})
        self.assertIn("0.073 ppm at 2023-07-12 23:00", self.value(result, "highest_hourly_ozone"))
        self.assert_says(result, "were read from another (11 hours)")
        self.assertFalse(any("has no Ozone value" in d for d in result.disclosures))

    async def test_dates_still_to_come_are_refused(self):
        result = await self.f.start(
            {"dates": {"start": "2090-07-12", "end": "2090-07-12"}, "monitors": [GROTON_ID]}, name="event-hours",
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("have not come yet", result.reason)

    async def test_missing_hours_and_a_tied_peak_are_stated(self):
        self.hours("44201")
        rows = [r for r in self.aqs.rows["sampleData"] if not "08:00" <= r["time_local"] <= "15:00"]
        rows[5]["sample_measurement"] = 0.073
        self.aqs.rows["sampleData"] = rows
        result, _ = await self.run_workflow("event-hours", {"dates": self.DATES, "monitors": [GROTON_ID]})
        self.assertTrue(self.value(result, "highest_hourly_ozone").endswith("0.073 ppm at 2023-07-12 05:00 and 1 later hour"))
        self.assert_says(result, "no Ozone value for 8 hours of the period")

    async def test_no_hours_at_all_ends_with_a_reason(self):
        result = await self.f.start({"dates": self.DATES, "monitors": [GROTON_ID]}, name="event-hours")
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIn("Groton Fort Griswold", result.reason)


class ChoosingMonitorTests(EventRun):
    """A place with more monitors than fit is asked about; New Jersey is the place the fixture resolves."""

    def in_new_jersey(self, count: int) -> None:
        self.aqs.rows["monitors"] = [
            monitor({**GROTON, "state_code": "34", "county_code": "003", "site_number": f"{n:04d}", "latitude": 40.2 + n / 20,
                     "longitude": -74.5, "local_site_name": f"Site {n}"}) for n in range(1, count + 1)
        ]
        self.aqs.rows["dailyData"] = [
            row for m in self.aqs.rows["monitors"] for row in year_of({k: m[k] for k in GROTON}, 2023, GROTON_2023)
        ]

    async def test_several_monitors_are_a_question_and_the_answer_is_used(self):
        self.in_new_jersey(3)
        paused = await self.f.start({"area": "New Jersey", "year": 2023, "days": ["2023-07-12"]}, name="monitor-history")
        self.assertEqual(paused.status, "needs_input", paused.reason)
        self.assertEqual(paused.question["options"], ["Site 1 (34-003-0001)", "Site 2 (34-003-0002)", "Site 3 (34-003-0003)"])
        result = await self.f.new_runner().resume(await self.f.env(paused.trace_id), "Site 2 (34-003-0002)")
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(result.findings[0].region, "Site 2 (34-003-0002)")

    async def test_a_monitor_without_a_name_can_be_picked(self):
        self.in_new_jersey(2)
        for row in self.aqs.rows["monitors"]:
            row["local_site_name"], row["city_name"] = None, "Not in a city"
        paused = await self.f.start({"area": "New Jersey", "year": 2023, "days": ["2023-07-12"]}, name="monitor-history")
        result = await self.f.new_runner().resume(await self.f.env(paused.trace_id), paused.question["options"][1])
        self.assertEqual((result.status, result.findings[0].region), ("done", "34-003-0002"))

    async def test_picking_too_many_asks_again(self):
        self.in_new_jersey(6)
        paused = await self.f.start({"area": "New Jersey", "year": 2023}, name="design-value-exclusion")
        self.assertEqual(paused.question["kind"], "pick_many")
        again = await self.f.new_runner().resume(await self.f.env(paused.trace_id), paused.question["options"][:5])
        self.assertEqual(again.status, "needs_input", again.reason)
        self.assertIn("At most 4", again.question["prompt"])
        result = await self.f.new_runner().resume(await self.f.env(paused.trace_id), again.question["options"][:1])
        self.assertIn("34-003-0001", " ".join([result.reason or "", *result.disclosures]))

    async def test_event_hours_offers_monitors_of_either_pollutant(self):
        self.in_new_jersey(5)
        for n, row in enumerate(self.aqs.rows["monitors"]):
            row["parameter_code"] = "88101" if n == 4 else "44201"
        paused = await self.f.start(
            {"area": "New Jersey", "dates": {"start": "2023-07-12", "end": "2023-07-12"}}, name="event-hours",
        )
        self.assertEqual(paused.status, "needs_input", paused.reason)
        self.assertIn("Site 5, PM2.5 only (34-003-0005)", paused.question["options"])

    async def test_the_only_monitor_in_a_place_is_used_without_asking(self):
        self.in_new_jersey(1)
        result, _ = await self.run_workflow("monitor-history", {"area": "New Jersey", "year": 2023, "days": ["2023-07-12"]})
        self.assertEqual(result.findings[0].region, "Site 1 (34-003-0001)")

    async def test_a_place_with_no_monitor_inside_says_the_nearest_is_used(self):
        self.in_new_jersey(1)
        outside = {**self.aqs.rows["monitors"][0], "latitude": 40.0, "longitude": -76.2}
        self.aqs.rows["monitors"] = [outside]
        result, _ = await self.run_workflow("monitor-history", {"area": "New Jersey", "year": 2023, "days": ["2023-07-12"]})
        self.assert_says(result, "No Ozone monitor lies inside")


if __name__ == "__main__":
    unittest.main()
