"""operations.match_fire_ozone: units, pairing by monitor and day, gaps, bands and what it says."""
import unittest
from typing import Any

import numpy as np
import pandas as pd

from tests.test_harness_operations import NOW, REGION, OperationsCase
from tta_backend.documents.report_tables import report_table
from tta_backend.domain.charts.table import table_rows
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.operations import fire_ozone
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.capabilities.sources.ember import band
from tta_backend.harness.handles import Descriptor
from tta_backend.harness.results import BELOW_STANDARD, FLAGGED_EVENTS, MODEL_TOO_LOW, cautions
from tta_backend.harness.trace import StepFailure, serialize_json

NEWARK, BAYONNE, CAMDEN = "34-013-0003", "34-017-0006", "34-007-0002"
# Newark and Bayonne lie in one 36 km cell, Camden in another.
SITES = {NEWARK: ("Newark Firehouse", 40.7210, -74.1929), BAYONNE: ("Bayonne", 40.6702, -74.1261),
         CAMDEN: ("Camden", 39.9345, -75.1253)}

# (day, site): (modelled with fires, fire part, foreign part), in ppb.
Model = dict[tuple[str, str], tuple[float, float, float]]


class FireOzoneCase(OperationsCase):
    async def mint(self, kind: str, data: Any, parameters: dict[str, Any] | None = None, **fields: Any) -> str:
        record = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind=kind, data=data,
            descriptor=Descriptor(summary="made", region=REGION, **fields), operation="made", created_at=NOW,
            parameters=parameters or {},
        )
        return record.id

    async def match(
        self, model: Model, readings: dict[tuple[str, str], float], high: list[tuple[str, str]], *,
        sites: dict[str, tuple[str, float, float]] | None = None, unit: str = "ppm",
        quantity: str = "Ozone concentration", flagged: list[str] | None = None, **params: Any,
    ) -> Any:
        sites = sites or SITES
        modelled = pd.DataFrame([
            {"date": day, "site_id": site, "name": sites[site][0], "lat": sites[site][1], "lon": sites[site][2],
             "modelled_ozone": ozone, "fire_ozone": fire, "foreign_fire_ozone": foreign, "band": band(fire)}
            for (day, site), (ozone, fire, foreign) in model.items()
        ])
        lines = pd.DataFrame(
            [{"time": f"{day}T00:00:00Z", "value": value, "series": site} for (day, site), value in readings.items()],
            columns=["time", "value", "series"],
        )
        points = pd.DataFrame([{"id": k, "name": name, "lat": lat, "lon": lon} for k, (name, lat, lon) in sites.items()])
        return await invoke(self.env, fire_ozone.match_fire_ozone, {
            "modelled": await self.mint("table", modelled, quantity="fire_ozone_impact", unit="ppb", product="EPA EMBER"),
            "readings": await self.mint("series", series_frame(lines), quantity=quantity, unit=unit, product="EPA AQS"),
            "exceedances": await self.mint("table", pd.DataFrame(high, columns=["date", "site_id"], dtype=object),
                                           {"event_flagged": flagged} if flagged else None),
            "monitors": await self.mint("points", points_frame(points)),
            "start": "2024-06-06", "end": "2024-06-10", **params,
        })


class MatchTests(FireOzoneCase):
    async def test_readings_are_put_in_ppb_and_paired_by_monitor_and_day(self):
        result = await self.match(
            {("2024-06-06", CAMDEN): (60.0, 1.0, 0.5), ("2024-06-07", NEWARK): (80.04, 30.9, 30.8),
             ("2024-06-07", CAMDEN): (66.0, 2.4, 1.0)},
            {("2024-06-07", CAMDEN): 0.061, ("2024-06-07", NEWARK): 0.082, ("2024-06-06", CAMDEN): 0.0709},
            [("2024-06-07", NEWARK)],
        )
        self.assertEqual(result.status, "done", result.reason)
        frame = await self.opened(result.handle)
        self.assertEqual(list(frame["date"]), ["2024-06-06", "2024-06-07", "2024-06-07"])
        self.assertEqual(list(frame["monitor"]), ["Camden", "Camden", "Newark Firehouse"])
        self.assertEqual(list(frame[fire_ozone.MEASURED]), [70.9, 61.0, 82.0])
        # 70.9 ppb is not above the standard: EPA drops the digits past 0.001 ppm.
        self.assertEqual(list(frame[fire_ozone.ABOVE_STANDARD]), ["no", "no", "yes"])
        self.assertEqual(list(frame[fire_ozone.FIRE]), [1.0, 2.4, 30.9])
        self.assertEqual(list(frame[fire_ozone.BAND]), ["minimal", "between minimal and moderate", "large"])
        self.assertEqual(list(frame[fire_ozone.DIFFERENCE]), [-10.9, 5.0, -2.0])
        self.assertEqual(result.summary, {
            "monitor_days_compared": 3, "days_with_readings": 2, "days_above_standard": 1,
            "above_with_large_impact": "June 7, 2024", "above_with_moderate_impact": "none",
            "above_between_minimal_and_moderate": "none", "above_with_minimal_impact": "none", "above_not_modelled": "none",
            "largest_fire_impact": "30.9 ppb (large) on June 7, 2024 at Newark Firehouse, where the model was 2 ppb lower than measured",
            "fire_part_by_day_above_standard": (
                "June 7, 2024, 30.9 ppb (large) at Newark Firehouse, where the model was 2 ppb lower than measured"
            ),
            "model_too_low_above_standard": "none", "event_flagged_above_standard": "none",
            "mean_bias": -2.6, "mean_bias_above_standard": -2.0,
        })
        self.assertEqual(result.values["largest_impact_day"], "2024-06-07")
        record = await self.record(result.handle)
        self.assertEqual((record.descriptor.unit, record.descriptor.quantity), ("ppb", "Ozone concentration and modelled fire part"))
        self.assertEqual(record.parameters["products"], ["EPA EMBER", "EPA AQS"])

    async def test_a_day_takes_the_band_of_the_monitors_above_the_standard_only(self):
        result = await self.match(
            {("2024-06-07", NEWARK): (70.0, 1.0, 0.0), ("2024-06-07", CAMDEN): (70.0, 15.0, 0.0)},
            {("2024-06-07", NEWARK): 0.075, ("2024-06-07", CAMDEN): 0.05}, [("2024-06-07", NEWARK)],
        )
        self.assertEqual(result.summary["above_with_minimal_impact"], "June 7, 2024")
        self.assertEqual(result.summary["above_with_large_impact"], "none")

    async def test_each_band_edge_falls_in_the_band_above(self):
        days = ["2024-06-06", "2024-06-07", "2024-06-08", "2024-06-09"]
        result = await self.match(
            {(day, NEWARK): (70.0, fire, 0.0) for day, fire in zip(days, (10.0, 3.0, 2.0, -0.4), strict=True)},
            {(day, NEWARK): 0.08 for day in days}, [(day, NEWARK) for day in days],
        )
        self.assertEqual(
            [result.summary[k] for k in ("above_with_large_impact", "above_with_moderate_impact",
                                         "above_between_minimal_and_moderate", "above_with_minimal_impact")],
            ["June 6, 2024", "June 7, 2024", "June 8, 2024", "June 9, 2024"],
        )

    async def test_gaps_on_either_side_are_shown_and_never_read_as_no_fire(self):
        nan = float("nan")
        result = await self.match(
            {("2024-06-06", NEWARK): (60.0, 4.0, 0.0), ("2024-06-07", NEWARK): (65.0, 12.0, 0.0),
             ("2024-06-08", NEWARK): (nan, nan, nan), ("2024-06-06", CAMDEN): (50.0, 3.5, 0.0)},
            {("2024-06-06", NEWARK): 0.072, ("2024-06-08", NEWARK): 0.073, ("2024-06-09", NEWARK): 0.074,
             ("2024-06-06", BAYONNE): 0.071},
            [("2024-06-06", NEWARK), ("2024-06-06", BAYONNE), ("2024-06-08", NEWARK), ("2024-06-09", NEWARK)],
        )
        frame = (await self.opened(result.handle)).set_index(["date", "monitor"])
        self.assertEqual(len(frame), 6)
        unread = frame.loc[("2024-06-07", "Newark Firehouse")]
        self.assertTrue(np.isnan(unread[fire_ozone.MEASURED]))
        self.assertTrue(pd.isna(unread[fire_ozone.ABOVE_STANDARD]))
        unmodelled = frame.loc[("2024-06-08", "Newark Firehouse")]
        self.assertEqual(unmodelled[fire_ozone.ABOVE_STANDARD], "yes")
        self.assertTrue(np.isnan(unmodelled[fire_ozone.FIRE]))
        self.assertTrue(pd.isna(unmodelled[fire_ozone.BAND]))
        self.assertEqual(result.summary["above_not_modelled"], "June 8 and 9, 2024")
        self.assertEqual(result.summary["above_with_minimal_impact"], "none")
        self.assertEqual((result.summary["days_above_standard"], result.summary["monitor_days_compared"]), (3, 1))
        said = result.disclosures
        self.assertIn(fire_ozone.NOT_MODELLED.format(dates="June 8 and 9, 2024"), said)
        self.assertIn(fire_ozone.SOME_NOT_MODELLED.format(dates="June 6, 2024"), said)
        self.assertIn("3 monitor-days with a reading had no EMBER value and could not be compared.", said)
        self.assertIn("2 monitor-days with an EMBER value had no reading and could not be compared.", said)

    async def test_each_day_above_the_standard_says_how_much_and_how_well_the_model_fits(self):
        result = await self.match(
            {("2024-06-06", NEWARK): (60.0, 7.84, 0.0), ("2024-06-06", CAMDEN): (72.0, 2.9, 0.0),
             ("2024-06-07", NEWARK): (74.3, 33.1, 33.1)},
            {("2024-06-06", NEWARK): 0.092, ("2024-06-06", CAMDEN): 0.072, ("2024-06-07", NEWARK): 0.042},
            [("2024-06-06", NEWARK), ("2024-06-06", CAMDEN)],
        )
        parts = "June 6, 2024, 7.8 ppb (moderate) at Newark Firehouse, where the model was 32 ppb lower than measured"
        largest = "33.1 ppb (large) on June 7, 2024 at Newark Firehouse, where the model was 32.3 ppb higher than measured"
        self.assertEqual(result.summary["fire_part_by_day_above_standard"], parts)
        self.assertEqual(result.summary["largest_fire_impact"], largest)
        for line in (
            fire_ozone.ON_DAYS.format(which="by day", parts=parts), fire_ozone.LARGEST.format(largest=largest),
            "EMBER's ozone was on average 0.1 ppb higher than measured over 3 monitor-days with both, and 16 ppb lower than "
            "measured over the 2 monitor-days above the standard.",
        ):
            self.assertIn(line, result.disclosures)

    async def test_many_days_above_the_standard_list_those_with_the_highest_readings(self):
        days = [f"2024-06-{n:02d}" for n in range(6, 18)]
        result = await self.match(
            {(day, NEWARK): (70.0, 5.0, 0.0) for day in days},
            {(day, NEWARK): 0.08 + n / 1000 for n, day in enumerate(days)}, [(day, NEWARK) for day in days], end="2024-06-17",
        )
        parts = result.summary["fire_part_by_day_above_standard"]
        self.assertEqual(parts.count(";"), 2)
        self.assertTrue(parts.startswith("June 15, 2024, 5.0 ppb (moderate)"), parts)
        self.assertTrue(any("on the 3 days with the highest readings" in line for line in result.disclosures))

    async def test_a_smoky_month_with_long_names_still_fits_a_result(self):
        # Every other day of the 31 the workflow takes at most, so no dates join into a range.
        days = [f"2024-05-{n:02d}" for n in range(1, 32, 2)]
        name = "Department of Environmental Protection Monitoring Station Number "
        sites = {f"34-013-{n:04d}": (f"{name}{n}", 40.0 + n / 2, -75.0) for n in range(10)}
        keys = [(day, site) for day in days for site in sites]
        result = await self.match(
            {key: (60.0, (1.0, 2.5, 5.0, 12.0)[days.index(key[0]) % 4], 1.0) for key in keys if key != keys[0]},
            {key: 0.092 for key in keys}, keys, sites=sites, flagged=[f"{day} {site}" for day, site in keys],
            start="2024-05-01", end="2024-05-31",
        )
        self.assertEqual((result.status, result.summary["days_above_standard"]), ("done", 16))
        self.assertTrue(result.summary["event_flagged_above_standard"].endswith("; and 156 more"))
        self.assertLess(len(serialize_json(result.recorded(), "result").encode()), 3900)

    async def test_a_month_partly_under_the_standard_with_long_names_still_fits_a_result(self):
        days = [f"2024-09-{n:02d}" for n in range(1, 31)]
        name = "Department of Environmental Protection Monitoring Station Number "
        sites = {f"34-013-{n:04d}": (f"{name}{n}", 40.0 + n / 2, -75.0) for n in range(10)}
        keys = [(day, site) for day in days for site in sites]
        high = [key for key in keys if days.index(key[0]) % 2 == 0]
        result = await self.match(
            {key: (60.0, (1.0, 2.5, 5.0, 12.0)[days.index(key[0]) // 2 % 4], 1.0) for key in keys},
            {key: 0.092 if key in high else 0.05 for key in keys}, high, sites=sites, flagged=[f"{day} {site}" for day, site in high],
            start="2024-09-01", end="2024-09-30",
        )
        self.assertEqual((result.status, result.summary["days_above_standard"]), ("done", 15))
        self.assertTrue(any(line.startswith(BELOW_STANDARD) for line in result.disclosures))
        self.assertLess(len(serialize_json(result.recorded(), "result").encode()), 4000)

    async def test_a_model_well_below_the_reading_does_not_rule_fires_out(self):
        line = fire_ozone.TOO_LOW.format(dates="June 7, 2024", least=3.0)
        for modelled, said in ((77.1, False), (77.0, True), (60.0, True)):
            with self.subTest(modelled):
                result = await self.match(
                    {("2024-06-07", NEWARK): (modelled, 1.0, 0.0)}, {("2024-06-07", NEWARK): 0.08}, [("2024-06-07", NEWARK)],
                )
                self.assertEqual(line in result.disclosures, said)
                self.assertEqual(result.summary["model_too_low_above_standard"], "June 7, 2024" if said else "none")

    async def test_flagged_event_data_above_the_standard_is_named(self):
        days = [("2024-06-06", NEWARK), ("2024-06-07", CAMDEN)]
        result = await self.match(
            {key: (80.0, 1.0, 0.0) for key in days}, {key: 0.08 for key in days}, days, flagged=[f"2024-06-07 {CAMDEN}"],
        )
        self.assertEqual(result.summary["event_flagged_above_standard"], "June 7, 2024 at Camden")
        self.assertIn(fire_ozone.FLAGGED.format(dates="June 7, 2024"), result.disclosures)

    async def test_a_day_under_the_standard_still_shows_its_fire_part(self):
        result = await self.match(
            {("2024-06-06", NEWARK): (60.0, 12.0, 0.0), ("2024-06-06", CAMDEN): (60.0, 4.0, 0.0),
             ("2024-06-07", NEWARK): (80.0, 20.0, 0.0), ("2024-06-07", CAMDEN): (60.0, 25.0, 0.0)},
            {("2024-06-06", NEWARK): 0.058, ("2024-06-06", CAMDEN): 0.05, ("2024-06-07", NEWARK): 0.08, ("2024-06-07", CAMDEN): 0.06},
            [("2024-06-07", NEWARK)],
        )
        parts = "June 6, 2024, 12.0 ppb (large) at Newark Firehouse, where the model was 2 ppb higher than measured"
        self.assertIn(fire_ozone.STAYED_BELOW.format(days="1 day", which="by day", parts=parts), result.disclosures)

    async def test_no_line_about_days_under_the_standard_when_none_has_a_fire_part(self):
        result = await self.match(
            {("2024-06-07", NEWARK): (80.0, 20.0, 0.0)}, {("2024-06-06", NEWARK): 0.05, ("2024-06-07", NEWARK): 0.08},
            [("2024-06-07", NEWARK)],
        )
        self.assertFalse(any(line.startswith(BELOW_STANDARD) for line in result.disclosures))

    async def test_the_answer_is_shown_the_limits_on_what_the_match_can_say(self):
        days = [("2024-06-06", NEWARK), ("2024-06-07", NEWARK)]
        result = await self.match(
            {days[0]: (60.0, 12.0, 0.0), days[1]: (60.0, 1.0, 0.0)}, {days[0]: 0.05, days[1]: 0.08}, [days[1]],
            flagged=[f"2024-06-07 {NEWARK}"],
        )
        self.assertEqual(
            {line.split(": ")[0] + ": " for line in cautions(result.disclosures)}, {BELOW_STANDARD, MODEL_TOO_LOW, FLAGGED_EVENTS},
        )

    async def test_a_largest_fire_part_without_a_reading_says_it_cannot_be_checked(self):
        result = await self.match(
            {("2024-06-06", NEWARK): (60.0, 4.0, 0.0), ("2024-06-07", NEWARK): (65.0, 12.0, 0.0)},
            {("2024-06-06", NEWARK): 0.06}, [],
        )
        self.assertEqual(
            result.summary["largest_fire_impact"], f"12.0 ppb (large) on June 7, 2024 at Newark Firehouse, {fire_ozone.NO_CHECK}",
        )
        self.assertEqual(result.summary["fire_part_by_day_above_standard"], "none")

    async def test_monitors_with_one_name_are_told_apart(self):
        sites = {NEWARK: ("Airport", 40.7210, -74.1929), CAMDEN: ("Airport", 39.9345, -75.1253)}
        result = await self.match(
            {("2024-06-07", NEWARK): (70.0, 5.0, 0.0), ("2024-06-07", CAMDEN): (70.0, 4.0, 0.0)},
            {("2024-06-07", NEWARK): 0.06, ("2024-06-07", CAMDEN): 0.05}, [], sites=sites,
        )
        frame = await self.opened(result.handle)
        self.assertEqual(list(frame["monitor"]), [f"Airport ({CAMDEN})", f"Airport ({NEWARK})"])
        self.assertEqual(list(frame[fire_ozone.MEASURED]), [50.0, 60.0])

    async def test_it_says_what_the_model_cannot_show(self):
        result = await self.match(
            {("2024-06-07", NEWARK): (90.0, 30.0, 29.0)}, {("2024-06-07", NEWARK): 0.08}, [("2024-06-07", NEWARK)],
        )
        self.assertIn(fire_ozone.NOT_SUBTRACTED, result.disclosures)
        # Measured minus the fire part, 50 ppb, appears nowhere.
        frame = await self.opened(result.handle)
        self.assertNotIn(50.0, frame.select_dtypes("number").to_numpy())

    async def test_no_day_above_the_standard(self):
        result = await self.match({("2024-06-07", NEWARK): (60.0, 20.0, 0.0)}, {("2024-06-07", NEWARK): 0.06}, [])
        self.assertEqual(result.summary["days_above_standard"], 0)
        self.assertNotIn("mean_bias_above_standard", result.summary)
        self.assertIn(fire_ozone.NO_HIGH.format(read="1 day"), result.disclosures)

    async def test_nothing_to_pair_is_insufficient_and_not_a_finding_of_no_effect(self):
        result = await self.match({("2024-06-07", NEWARK): (60.0, 1.0, 0.0)}, {("2024-06-08", NEWARK): 0.08}, [("2024-06-08", NEWARK)])
        self.assertEqual((result.status, result.reason), ("insufficient_evidence", fire_ozone.NO_PAIRS))

    async def test_in_2023_the_foreign_part_is_canadian_only(self):
        for year, header in (("2023", fire_ozone.FOREIGN_2023), ("2024", fire_ozone.FOREIGN)):
            day = f"{year}-06-07"
            result = await self.match(
                {(day, NEWARK): (70.0, 5.0, 4.0)}, {(day, NEWARK): 0.06}, [], start=f"{year}-06-06", end=f"{year}-06-10",
            )
            self.assertIn(header, (await self.opened(result.handle)).columns)

    async def test_readings_of_another_pollutant_or_unit_are_refused(self):
        model: Model = {("2024-06-07", NEWARK): (70.0, 5.0, 0.0)}
        for changes in ({"quantity": "PM2.5 concentration"}, {"unit": "ug/m3"}):
            with self.subTest(changes), self.assertRaises(StepFailure):
                await self.match(model, {("2024-06-07", NEWARK): 0.06}, [], **changes)

    async def test_the_table_prints_in_a_report(self):
        result = await self.match(
            {("2024-06-07", NEWARK): (80.04, 30.9, 30.8)}, {("2024-06-07", NEWARK): 0.082}, [("2024-06-07", NEWARK)],
        )
        columns, rows = table_rows(await self.opened(result.handle), 50)
        table = report_table(columns, rows, pollutant="o3", unit="ppb")
        self.assertEqual(
            [c.text for c in table.rows[0]], ["Jun 7, 2024", "Newark Firehouse", "82", "yes", "80", "30.9", "30.8", "large", "-2"],
        )


if __name__ == "__main__":
    unittest.main()
