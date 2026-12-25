"""Averaging over chosen days: local days, whole days, equal weight, wind as a vector, and what is refused."""
import datetime
import unittest
from typing import Any

import numpy as np
import pandas as pd

from tests.test_harness_operations import OperationsCase, cube
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.operations.chosen_days import average_days
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.handles import Descriptor
from tta_backend.harness.handles.model import Period

SALT_LAKE = {"name": "Salt Lake City", "point": [40.76, -111.89]}


def hourly(start: str, end: str, value: Any, *, series: str = "a", offset: int = -7) -> pd.DataFrame:
    """Hourly rows from ``start`` up to ``end`` (UTC), valued by ``value`` of the local time."""
    times = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    local = times + pd.Timedelta(hours=offset)
    return pd.DataFrame({"time": times, "value": [float(value(t)) for t in local], "series": series})


class AverageDaysTests(OperationsCase):
    async def stored(
        self, frame: pd.DataFrame, *, quantity: str = "mixing_height", unit: str = "m", region: Any = SALT_LAKE,
        product: str = "NOAA HRRR", operation: str = "sources.hrrr.point_series",
    ) -> str:
        record = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind="series", data=series_frame(frame),
            descriptor=Descriptor(
                summary="A measurement", quantity=quantity, unit=unit, product=product, region=region,
                period=Period(start="2024-01-01", end="2024-01-31"),
            ),
            operation=operation, created_at=datetime.datetime(2024, 7, 1, tzinfo=datetime.UTC),
        )
        return record.id

    async def average(self, data: str, **params: Any) -> Any:
        return await invoke(self.env, average_days, {"data": data, **params})

    async def test_hours_count_for_the_local_day_not_the_utc_day(self):
        # Every local hour of 2 January is 100 and every other hour 0.
        frame = hourly("2024-01-01", "2024-01-05", lambda t: 100 if t.day == 2 else 0)
        result = await self.average(await self.stored(frame), days=["2024-01-02"], compare_days=["2024-01-03"])
        self.assertEqual((result.summary["mean"], result.summary["compared_mean"], result.summary["difference"]), (100.0, 0.0, 100.0))
        self.assertIn("UTC-7", result.disclosures[0])
        self.assertEqual(result.values["day_means"], ["2024-01-02=100"])

    async def test_each_day_counts_the_same_however_many_hours_it_has(self):
        frame = hourly("2024-01-01", "2024-01-05", lambda t: 10 * t.day)
        local = frame["time"] + pd.Timedelta(hours=-7)
        frame = frame[~((local.dt.day == 3) & (local.dt.hour >= 20))]
        result = await self.average(await self.stored(frame), days=["2024-01-02", "2024-01-03"])
        self.assertAlmostEqual(result.summary["mean"], 25.0)
        self.assertTrue(any("1 daily mean was averaged from fewer than all 24 hours; the lowest had 20." in d for d in result.disclosures))
        self.assertTrue(any("one more UTC day" in d for d in result.disclosures))

    async def test_a_day_cut_short_by_the_fetch_is_left_out_and_named(self):
        # Fetched by UTC day, so local 3 January holds 17 of its 24 hours.
        frame = hourly("2024-01-01", "2024-01-04", lambda t: t.day)
        result = await self.average(await self.stored(frame), days=["2024-01-02", "2024-01-03"])
        self.assertEqual((result.summary["mean"], result.summary["days_used"], result.summary["days_asked"]), (2.0, 1, 2))
        self.assertTrue(any("three quarters of the 24 hours" in d and "2024-01-03" in d for d in result.disclosures))

    async def test_chosen_hours_are_local(self):
        frame = hourly("2024-01-01", "2024-01-04", lambda t: t.hour)
        result = await self.average(await self.stored(frame), days=["2024-01-02"], start_hour=12, end_hour=16)
        self.assertEqual(result.summary["mean"], 13.5)

    async def test_wind_from_either_side_of_north_averages_to_north(self):
        speed = hourly("2024-01-01", "2024-01-04", lambda t: 4)
        direction = hourly("2024-01-01", "2024-01-04", lambda t: 350 if t.hour % 2 else 10)
        result = await self.average(
            await self.stored(speed, quantity="wind_speed", unit="m/s"), days=["2024-01-02"],
            direction=await self.stored(direction, quantity="wind_direction", unit="degrees"),
        )
        self.assertEqual(result.summary["mean"], 4.0)
        self.assertAlmostEqual((result.summary["direction"] + 180) % 360, 180.0)
        self.assertAlmostEqual((await self.opened(result.handle))["vector_speed"].iloc[0], 4 * np.cos(np.radians(10)))

    async def test_a_wind_direction_alone_is_refused(self):
        data = await self.stored(hourly("2024-01-01", "2024-01-04", lambda t: 10), quantity="wind_direction", unit="degrees")
        failure = await self.refusal(average_days, {"data": data, "days": ["2024-01-02"]})
        self.assertEqual(failure.result, {"refusal": "circular_quantity"})

    async def test_daily_values_keep_their_own_dates(self):
        frame = pd.DataFrame({"time": ["2024-01-01", "2024-01-02", "2024-01-07"], "value": [42.0, 31.6, 1.3], "series": "a"})
        data = await self.stored(frame, quantity="PM2.5 concentration", unit="ug/m3", region={"monitors": ["a"]})
        result = await self.average(data, days=["2024-01-01", "2024-01-02"], compare_days=["2024-01-07"])
        self.assertAlmostEqual(result.summary["mean"], 36.8)
        self.assertAlmostEqual(result.summary["compared_mean"], 1.3)
        failure = await self.refusal(average_days, {"data": data, "days": ["2024-01-01"], "start_hour": 1, "end_hour": 3})
        self.assertEqual(failure.result, {"refusal": "no_hours"})

    async def test_weather_read_only_at_midnight_utc_is_still_moved_to_its_local_day(self):
        frame = pd.DataFrame({"time": ["2024-01-02T00Z", "2024-01-03T00Z"], "value": [1.0, 2.0], "series": "a"})
        result = await self.average(await self.stored(frame), days=["2024-01-02"])
        self.assertEqual(result.summary["mean"], 2.0)

    async def test_hours_already_in_local_time_are_not_moved(self):
        frame = hourly("2024-01-02", "2024-01-03", lambda t: t.day, offset=0)
        data = await self.stored(frame, quantity="ozone concentration", operation="sources.monitors.local_hours")
        result = await self.average(data, days=["2024-01-02"])
        self.assertEqual((result.summary["mean"], result.summary["days_used"]), (2.0, 1))

    async def test_a_place_not_recorded_needs_its_offset_and_a_wrong_sign_is_caught(self):
        frame = hourly("2024-01-01", "2024-01-05", lambda t: 100 if t.day == 2 else 0)
        unplaced = await self.stored(frame, region={"monitors": ["a"]})
        failure = await self.refusal(average_days, {"data": unplaced, "days": ["2024-01-02"]})
        self.assertEqual(failure.result, {"refusal": "place_unknown"})
        result = await self.average(unplaced, days=["2024-01-02"], utc_offset_hours=-7)
        self.assertEqual(result.summary["mean"], 100.0)
        failure = await self.refusal(
            average_days, {"data": await self.stored(frame), "days": ["2024-01-02"], "utc_offset_hours": 7},
        )
        self.assertEqual(failure.result, {"refusal": "offset_unlikely"})

    async def test_a_day_that_breaks_the_pattern_is_named(self):
        # Afternoon mixing heights at Salt Lake City, January 2024: five polluted days, then five clean ones.
        heights = {1: 440.38, 2: 486.0, 29: 483.62, 30: 480.44, 20: 354.81, 7: 1011.75, 10: 571.88, 13: 437.5, 12: 1166.5, 6: 736.25}
        data = await self.stored(hourly("2024-01-01T07", "2024-02-01T07", lambda t: heights.get(t.day, 0)))
        days = [f"2024-01-{d:02d}" for d in heights]
        result = await self.average(data, days=days[:5], compare_days=days[5:])
        [overlap] = [d for d in result.disclosures if d.startswith("Overlap: ")]
        self.assertIn("2024-01-13 (437.5) reaches into the other set's range", overlap)
        self.assertIn("not for every day", overlap)
        self.assertIn("Ratio: the chosen days' mean is 57% of the comparison days' mean.", result.disclosures)

    async def test_two_sets_wholly_apart_say_so_and_by_how_much(self):
        temps = {1: -0.66, 2: -0.59, 3: -2.7, 4: -1.06}
        data = await self.stored(
            hourly("2024-01-01T07", "2024-01-05T07", lambda t: temps[t.day]), quantity="air_temperature", unit="degC",
        )
        result = await self.average(data, days=["2024-01-01", "2024-01-02"], compare_days=["2024-01-03", "2024-01-04"])
        self.assertIn("Overlap: none; every chosen day was higher than every comparison day, by at least 0.4 degC.", result.disclosures)
        self.assertTrue(any(d.startswith("Inversion: ") for d in result.disclosures))
        self.assertFalse(any(d.startswith("Ratio: ") for d in result.disclosures))

    async def test_a_much_larger_mean_is_given_as_times(self):
        frame = pd.DataFrame({"time": ["2024-01-01", "2024-01-07"], "value": [30.0, 2.0], "series": "a"})
        result = await self.average(
            await self.stored(frame, quantity="PM2.5 concentration", unit="ug/m3"), days=["2024-01-01"], compare_days=["2024-01-07"],
        )
        self.assertIn("Ratio: the chosen days' mean is 15.0 times the comparison days' mean.", result.disclosures)

    async def test_lines_are_compared_only_where_both_groups_have_data(self):
        both = hourly("2024-01-01", "2024-01-05", lambda t: t.day)
        one = hourly("2024-01-01", "2024-01-03T07", lambda t: 50, series="b")
        result = await self.average(
            await self.stored(pd.concat([both, one])), days=["2024-01-02"], compare_days=["2024-01-03"],
        )
        self.assertEqual((result.summary["lines"], result.summary["mean"], result.summary["difference"]), (1, 2.0, -1.0))
        table = await self.opened(result.handle)
        self.assertEqual(table["series"].tolist(), ["a", "b"])
        self.assertTrue(np.isnan(table["difference"].iloc[1]))
        self.assertTrue(any(d.startswith("1 of 2 lines") for d in result.disclosures))

    async def test_a_day_with_no_data_is_named_and_none_at_all_is_insufficient(self):
        data = await self.stored(hourly("2024-01-01", "2024-01-04", lambda t: 1))
        result = await self.average(data, days=["2024-01-02", "2024-02-09"])
        self.assertIn("No data for 2024-02-09.", result.disclosures)
        result = await self.average(data, days=["2024-02-09"])
        self.assertEqual(result.status, "insufficient_evidence")

    async def test_a_grid_is_averaged_over_its_area_first(self):
        times = [t.isoformat() for t in pd.date_range("2024-06-01", "2024-06-03T23:00", freq="h")]
        values = np.full((72, 2, 3), 5.0)
        data = await self.grid(cube(values, times))
        result = await self.average(data, days=["2024-06-02"])
        self.assertAlmostEqual(result.summary["mean"], 5.0)
        self.assertIn("UTC-5", result.disclosures[0])

    async def test_a_day_cannot_be_in_both_groups(self):
        data = await self.stored(hourly("2024-01-01", "2024-01-04", lambda t: 1))
        await self.refusal(average_days, {"data": data, "days": ["2024-01-02"], "compare_days": ["2024-01-02"]})

    async def test_a_hundred_days_stay_within_the_result_bound(self):
        days = [d.date().isoformat() for d in pd.date_range("2023-01-01", periods=200)]
        frame = pd.DataFrame({"time": days, "value": np.arange(200.0), "series": "a"})
        result = await self.average(
            await self.stored(frame, quantity="PM2.5 concentration"), days=days[:100], compare_days=days[100:],
        )
        self.assert_bounded(result)


if __name__ == "__main__":
    unittest.main()
