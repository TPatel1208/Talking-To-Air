"""The wind operations: components to speed and direction, vector means, and no ordinary mean of an angle."""
from typing import Any

import numpy as np
import pandas as pd

from tests.test_harness_operations import LATS, LONS, OperationsCase, cube, flat
from tta_backend.domain.analysis.wind import mean_winds
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.operations import compare, reduce, wind
from tta_backend.harness.capabilities.render import maps, timeseries
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.handles import Descriptor, Period

NOW_HOURS = ["2024-08-15T00:00", "2024-08-15T01:00"]


def frame(values: list[float], *, line: str = "EWR", start: str = "2024-08-15T00:00Z") -> pd.DataFrame:
    return series_frame(pd.DataFrame({"time": pd.date_range(start, periods=len(values), freq="h"), "value": values, "series": line}))


class WindCase(OperationsCase):
    async def part(self, data: Any, quantity: str, *, product: str = "NOAA HRRR", unit: str = "m/s") -> str:
        return await self.grid(data, quantity=quantity, unit=unit, product=product)

    async def wind_series(self, values: list[float], quantity: str, *, unit: str = "m/s", product: str = "NOAA NCEI hourly stations") -> str:
        record = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind="series", data=frame(values),
            descriptor=Descriptor(summary=quantity, quantity=quantity, unit=unit, product=product,
                                  period=Period(start="2024-08-15", end="2024-08-15")),
            operation="sources.noaa_stations.hourly", created_at=self.env.context.clock.now(),
        )
        return record.id


class ComponentTests(WindCase):
    async def _combined(self, u: float, v: float, output: str) -> float:
        a = await self.part(flat(np.full((2, 3), u), units="m/s"), "eastward_wind")
        b = await self.part(flat(np.full((2, 3), v), units="m/s"), "northward_wind")
        result = await invoke(self.env, wind.wind_from_components, {"eastward": a, "northward": b, "output": output})
        self.assertEqual(result.unit, "m/s" if output == "speed" else "degrees")
        self.assertEqual((await self.record(result.handle)).descriptor.quantity, f"wind_{output}")
        return float((await self.opened(result.handle))[f"wind_{output}"].values[0, 0])

    async def test_direction_is_where_the_wind_blows_from(self):
        for (u, v), degrees in {(0, -5): 0, (-5, 0): 90, (0, 5): 180, (5, 0): 270, (5, 5): 225}.items():
            self.assertAlmostEqual(await self._combined(u, v, "direction") % 360, degrees, places=5)

    async def test_speed_is_the_length_of_the_wind(self):
        self.assertAlmostEqual(await self._combined(3, -4, "speed"), 5.0)

    async def _hourly(self, values: Any, quantity: str) -> str:
        data = cube(values, NOW_HOURS, units="m/s")
        for name in data.data_vars:
            data[name].attrs["cadence"] = "hourly"
        return await self.part(data, quantity)

    async def test_an_hourly_grid_keeps_its_times(self):
        u, v = np.full((2, 2, 3), 3.0), np.full((2, 2, 3), 4.0)
        u[1] = 0.0
        a, b = [await self._hourly(d, q) for d, q in ((u, "eastward_wind"), (v, "northward_wind"))]
        for output, first in (("speed", 5.0), ("direction", 216.8699)):
            result = await invoke(self.env, wind.wind_from_components, {"eastward": a, "northward": b, "output": output})
            stored = (await self.opened(result.handle))[f"wind_{output}"]
            self.assertEqual(stored.attrs["cadence"], "hourly")
            values = stored.transpose("time", "lat", "lon").values
            self.assertAlmostEqual(values[0, 0, 0], first, places=3)
            self.assertEqual(result.summary["time_steps"], 2)
            self.assertEqual("max" in result.summary, output == "speed")

    async def test_swapped_components_and_two_sources_are_refused(self):
        a = await self.part(flat(np.ones((2, 3)), units="m/s"), "eastward_wind")
        b = await self.part(flat(np.ones((2, 3)), units="m/s"), "northward_wind")
        other = await self.part(flat(np.ones((2, 3)), units="m/s"), "northward_wind", product="MERRA2_V10M")
        swapped = await self.refusal(wind.wind_from_components, {"eastward": b, "northward": a, "output": "speed"})
        mixed = await self.refusal(wind.wind_from_components, {"eastward": a, "northward": other, "output": "speed"})
        self.assertIn("needs eastward_wind", str(swapped))
        self.assertIn("different sources", str(mixed))

    async def test_series_components_combine_at_shared_times(self):
        a = await self.wind_series([3.0, 0.0, 1.0], "eastward_wind")
        b = await self.wind_series([4.0, -2.0], "northward_wind")
        result = await invoke(self.env, wind.wind_series_from_components, {"eastward": a, "northward": b, "output": "speed"})
        self.assertEqual(list((await self.opened(result.handle))["value"]), [5.0, 2.0])


class MeanWindTests(WindCase):
    async def test_winds_either_side_of_north_average_to_north(self):
        speed = await self.wind_series([5.0, 5.0], "wind_speed")
        direction = await self.wind_series([350.0, 10.0], "wind_direction", unit="degrees")
        result = await invoke(self.env, wind.mean_wind, {"speed": speed, "direction": direction})
        row = (await self.opened(result.handle)).iloc[0]
        self.assertAlmostEqual(min(row["direction"], 360 - row["direction"]), 0.0, places=5)
        self.assertAlmostEqual(row["mean_speed"], 5.0)
        self.assertAlmostEqual(row["vector_speed"], 5 * np.cos(np.radians(10)))

    def test_a_calm_hour_counts_as_no_wind_and_an_hour_without_a_direction_is_left_out(self):
        table = mean_winds(frame([4.0, 0.0, 6.0]), frame([90.0]), by_day=False)
        row = table.iloc[0]
        self.assertEqual((row["hours"], row["calm_hours"]), (2, 1))
        self.assertAlmostEqual(row["mean_speed"], 2.0)
        self.assertAlmostEqual(row["direction"], 90.0)

    def test_opposite_winds_have_no_direction(self):
        row = mean_winds(frame([4.0, 4.0]), frame([0.0, 180.0]), by_day=False).iloc[0]
        self.assertIsNone(row["direction"])
        self.assertAlmostEqual(row["steadiness"], 0.0)

    def test_a_row_per_day(self):
        table = mean_winds(frame([4.0] * 30), frame([90.0] * 30), by_day=True)
        self.assertEqual(list(table["date"]), ["2024-08-15", "2024-08-16"])


class AngleGuardTests(WindCase):
    async def test_no_ordinary_operation_takes_a_direction(self):
        grid = await self.part(cube(np.ones((2, 2, 3)), NOW_HOURS, units="degrees", lats=LATS, lons=LONS), "wind_direction", unit="degrees")
        line = await self.wind_series([350.0, 10.0], "wind_direction", unit="degrees")
        for capability, params in (
            (reduce.aggregate_time, {"data": grid}), (reduce.regional_series_capability, {"data": grid}),
            (reduce.statistic, {"data": grid}), (reduce.statistic, {"data": line}), (reduce.line_summary, {"data": line}),
            (compare.difference, {"a": grid, "b": grid}),
        ):
            self.assertIn("an angle", str(await self.refusal(capability, params)), capability.name)

    async def test_a_direction_at_several_times_is_not_mapped_as_a_mean(self):
        grid = await self.part(cube(np.ones((2, 2, 3)), NOW_HOURS, units="degrees"), "wind_direction", unit="degrees")
        self.assertIn("no ordinary mean", str(await self.refusal(maps.render_map, {"grid": grid})))

    async def test_a_direction_chart_carries_no_mean_or_extremes(self):
        grid = await self.part(flat([[350.0] * 3, [10.0] * 3], name="wind_direction", units="degrees"), "wind_direction", unit="degrees")
        line = await self.wind_series([350.0, 10.0], "wind_direction", unit="degrees")
        for capability, params in ((maps.render_map, {"grid": grid}), (timeseries.render_timeseries, {"series": [line]})):
            result = await invoke(self.env, capability, params)
            payload = self.env.context.artifacts.stored[result.charts[0]]
            self.assertTrue(payload["angle"])
            self.assertTrue(payload["title"].startswith("Wind direction over "))
            self.assertFalse({"mean", "min", "max"} & set(payload.get("statistics", {})))


class AveragedComponentTests(WindCase):
    async def _averaged(self, quantity: str, stat: str, hours: list[str]) -> str:
        grid = await self.part(cube(np.arange(6.0 * len(hours)).reshape(len(hours), 2, 3), hours, units="m/s"), quantity)
        return str((await invoke(self.env, reduce.aggregate_time, {"data": grid, "stat": stat})).handle)

    async def test_means_over_the_same_hours_combine(self):
        params = {"eastward": await self._averaged("eastward_wind", "mean", NOW_HOURS),
                  "northward": await self._averaged("northward_wind", "mean", NOW_HOURS), "output": "speed"}
        self.assertEqual((await invoke(self.env, wind.wind_from_components, params)).status, "done")

    async def test_extremes_and_different_hours_are_refused(self):
        u = await self._averaged("eastward_wind", "mean", NOW_HOURS)
        extreme = await self._averaged("northward_wind", "max", NOW_HOURS)
        other = await self._averaged("northward_wind", "mean", ["2024-08-15T00:00", "2024-08-15T05:00"])
        for v, words in ((extreme, "needs northward_wind"), (other, "same times")):
            self.assertIn(words, str(await self.refusal(wind.wind_from_components, {"eastward": u, "northward": v, "output": "speed"})))
