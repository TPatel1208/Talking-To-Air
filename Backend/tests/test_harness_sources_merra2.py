"""sources.merra2 on fakes: units, small areas, dates, sizes, and that nothing chooses it by default."""
import datetime
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from tests.test_harness_sources_satellite import SECRET, FakeService
from tta_backend.datasets.registry import load_registry
from tta_backend.documents.captions import product_name
from tta_backend.documents.references import is_catalogued, reference_text
from tta_backend.domain.weather.variables import VARIABLES
from tta_backend.harness.capabilities import CapabilityResult, invoke
from tta_backend.harness.capabilities.operations import reduce, wind
from tta_backend.harness.capabilities.render import maps
from tta_backend.harness.capabilities.sources import areas, merra2, satellite
from tta_backend.harness.handles import HandleRecord
from tta_backend.harness.knowledge import load_notes
from tta_backend.harness.run_context import Limits, Region, RunEnv
from tta_backend.harness.testing import (
    FakePlaces,
    FixedClock,
    StaticCredentials,
    box_region,
    make_run_context,
    make_run_env,
)
from tta_backend.harness.trace import FailureCategory, StepFailure
from tta_backend.harness.workflows.runner import _known_quantities

TODAY = datetime.datetime(2026, 12, 24, 12, tzinfo=datetime.UTC)
DAY = "2026-11-28"
GET = merra2.get_data
NJ = box_region("New Jersey", -75.6, 38.9, -73.9, 41.4, region_type="polygon")
# Inside one cell and away from its centre (-74.375, 40.5).
TOWN = box_region("Smalltown", -74.25, 40.60, -74.15, 40.70, region_type="polygon")
EDGE = box_region("Edge", 179.8, 10.0, 179.9, 10.1, region_type="polygon")

# Published values and the shared values they stand for.
PUBLISHED = {
    "T2M": ("K", 293.15), "T2MDEW": ("K", 283.15), "U10M": ("m s-1", 3.0), "V10M": ("m s-1", -4.0),
    "SLP": ("Pa", 101325.0), "PRECTOTCORR": ("kg m-2 s-1", 0.001), "SWGDN": ("W m-2", 512.0), "CLDTOT": ("1", 0.25),
    "PBLH": ("m", 850.0), "T850": ("K", 280.15), "H850": ("m", 1500.0), "U850": ("m s-1", 8.0), "V850": ("m s-1", -6.0),
    "H500": ("m", 5600.0), "QV2M": ("kg kg-1", 0.007), "PS": ("Pa", 100000.0),
}
SHARED = {
    "air_temperature": 20.0, "dew_point": 10.0, "eastward_wind": 3.0, "northward_wind": -4.0, "sea_level_pressure": 1013.25,
    "precipitation": 3.6, "solar_radiation": 512.0, "cloud_cover": 25.0, "mixing_height": 850.0, "temperature_850hpa": 7.0,
    "height_850hpa": 1500.0, "eastward_wind_850hpa": 8.0, "northward_wind_850hpa": -6.0, "height_500hpa": 5600.0,
    "surface_pressure": 1000.0,
}


class Merra2Service(FakeService):
    """The scripted service answering a MERRA-2 request as its files are laid out: the cells whose
    boxes the request touches, 24 half-hour stamps a day, only the variables asked for."""

    def __init__(self) -> None:
        super().__init__()
        self.values = {name: value for name, (_, value) in PUBLISHED.items()}
        self.units = {name: unit for name, (unit, _) in PUBLISHED.items()}
        self.location = ""
        self.requests: list[dict[str, Any]] = []
        self.same_handle = False

    def submit(self, args: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(args)
        index = 1 if self.same_handle else len(self.jobs) + 1
        job, obs = f"job_{index}", f"obs_{index}"
        days = [d for d in self._days(args["time_range"]) if self.days_with_data is None or d in self.days_with_data]
        self.files[obs] = self.file(days, args["variables"])
        self.jobs[job] = obs
        return {"job_handle": job, "obs_handle": obs, "status": "pending", "provider": "harmony"}

    def file(self, days: list[str], names: list[str]) -> xr.Dataset:
        west, south, east, north = (float(v) for v in self.location.split(","))
        lats, lons = np.arange(-90, 90.1, 0.5), np.arange(-180, 179.9, 0.625)
        lats = lats[(lats > south - 0.25) & (lats < north + 0.25)]
        lons = lons[(lons > west - 0.3125) & (lons < east + 0.3125)]
        times = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(minutes=30 + 60 * h) for d in days for h in range(24)])
        shape = (len(times), lats.size, lons.size)
        return xr.Dataset(
            {n: (("time", "lat", "lon"), np.full(shape, self.values[n], dtype="float32"), {"units": self.units[n]}) for n in names},
            coords={
                "time": times, "lat": ("lat", lats, {"units": "degrees_north"}), "lon": ("lon", lons, {"units": "degrees_east"}),
            },
            attrs={"ShortName": "M2T1NXSLV"},
        )

    def earthdata(self) -> Any:
        fake = super().earthdata()

        def aoi(args: dict[str, Any]) -> dict[str, Any]:
            self.location = args["location"]
            return {"handle": "aoi_1", "bbox": [float(v) for v in args["location"].split(",")], "source": "bbox"}

        fake.tools["define_area_of_interest"] = aoi
        return fake


class Merra2Case(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.service = Merra2Service()
        self.earthdata = self.service.earthdata()
        self.env = await self.make_env()
        self.area = await self.resolve("New Jersey")

    async def make_env(self, limits: Limits | None = None) -> RunEnv:
        async def open_retrieval(user_id: str, record: HandleRecord) -> Any:
            return self.service.files[record.id]

        self.context = make_run_context(credentials=StaticCredentials({"earthdata": SECRET}), clock=FixedClock(TODAY))
        return await make_run_env(
            self._tmp.name, context=self.context, earthdata=self.earthdata, open_retrieval=open_retrieval, limits=limits,
            places=FakePlaces({"new jersey": NJ, "smalltown": TOWN, "edge": EDGE}),
        )

    async def resolve(self, place: str) -> str:
        return str((await invoke(self.env, areas.resolve, {"place": place})).handle)

    async def get(self, **over: Any) -> CapabilityResult:
        return await invoke(self.env, GET, {
            "variable": "air_temperature", "area": self.area, "dates": DAY, "date_role": "subject", **over,
        })

    async def grid(self, result: CapabilityResult) -> xr.DataArray:
        ds = await self.env.resolver.open("user-a", str(result.handle), "grid")
        [name] = ds.data_vars
        return ds[name].load()

    async def failure(self, **over: Any) -> StepFailure:
        with self.assertRaises(StepFailure) as caught:
            await self.get(**over)
        return caught.exception


class UnitTests(Merra2Case):
    async def test_every_variable_is_converted_and_says_so_everywhere(self):
        self.assertEqual({*SHARED, "relative_humidity"}, set(merra2.SOURCES))
        for key, expected in SHARED.items():
            with self.subTest(key):
                result = await self.get(variable=key)
                data = await self.grid(result)
                record = await self.env.resolver.get("user-a", str(result.handle), "grid")
                unit = VARIABLES[key].unit
                self.assertEqual((result.unit, record.descriptor.unit, data.attrs["units"]), (unit,) * 3)
                self.assertEqual((record.descriptor.quantity, data.name), (key, key))
                self.assertEqual(record.origin, "derived")
                np.testing.assert_allclose(data.values[np.isfinite(data.values)], expected, rtol=1e-4)
                self.assertEqual(result.product, merra2.SOURCES[key].product)

    async def test_the_declared_fields_exist_in_the_catalogue_record_with_their_units(self):
        folder = Path(__file__).parent / "fixtures" / "variable_inventories"
        for key, source in merra2.SOURCES.items():
            listed = json.loads((folder / f"{source.product}.json").read_text(encoding="utf-8"))["variables"]
            units = {v["name"]: v["units"] for v in listed}
            for name, unit in source.fields.items():
                self.assertEqual(units[name], unit, (key, name))
                self.assertIn(name, load_registry()[source.product].variables)

    async def test_relative_humidity_agrees_with_the_dew_point(self):
        result = await self.get(variable="relative_humidity")
        data = await self.grid(result)
        # 0.007 kg/kg at 1000 hPa is a vapour pressure of 11.21 hPa; saturation at 20 degC is 23.33 hPa.
        np.testing.assert_allclose(data.values[np.isfinite(data.values)], 48.0, atol=0.3)
        self.assertEqual(self.service.requests[0]["variables"], ["T2M", "QV2M", "PS"])
        self.assertTrue(any("computed here" in line for line in result.disclosures))
        self.service.values["QV2M"] = 0.02
        data = await self.grid(await self.get(variable="relative_humidity", dates="2026-11-27"))
        self.assertEqual(float(data.max()), 100.0)

    async def test_a_file_in_another_unit_is_refused(self):
        self.service.units["T2M"] = "degC"
        failure = await self.failure()
        self.assertEqual(failure.category, FailureCategory.INTERNAL_ERROR)
        self.assertIn("T2M arrived in degC, not K", failure.reason)

    async def test_the_fill_value_is_never_converted(self):
        self.service.values["T850"] = float(np.float32(1e15))
        result = await self.get(variable="temperature_850hpa")
        self.assertEqual((result.status, result.read("situation")), ("insufficient_evidence", "too_little_valid"))
        self.assertIn("ground is higher", result.disclosures[-1])

    async def test_a_map_and_a_regional_series_report_the_converted_unit_and_values(self):
        result = await self.get()
        drawn = await invoke(self.env, maps.render_map, {"grid": result.handle})
        self.assertEqual(drawn.status, "done")
        [payload] = [self.context.artifacts.stored[chart] for chart in drawn.charts]
        self.assertEqual((payload["units"], payload["provenance"]["units"], payload["export"]["units"]), ("degC",) * 3)
        shown = [v for row in payload["values"] for v in row if v is not None]
        self.assertTrue(shown)
        np.testing.assert_allclose(shown, 20.0, atol=1e-3)
        self.assertEqual(payload["provenance"]["sources"][0]["quantity"], "air_temperature")

        series = await invoke(self.env, reduce.regional_series_capability, {"data": result.handle})
        frame = await self.env.resolver.open("user-a", str(series.handle), "series")
        self.assertEqual((series.unit, len(frame)), ("degC", 24))
        np.testing.assert_allclose(frame["value"], 20.0, atol=1e-3)
        self.assertEqual([frame["time"].min().isoformat(), frame["time"].max().isoformat()],
                         ["2026-11-28T00:30:00+00:00", "2026-11-28T23:30:00+00:00"])

    async def test_the_averaged_wind_parts_combine_into_a_speed(self):
        u, v = [
            await invoke(self.env, reduce.aggregate_time, {"data": (await self.get(variable=part)).handle})
            for part in ("eastward_wind", "northward_wind")
        ]
        speed = await invoke(self.env, wind.wind_from_components, {"eastward": u.handle, "northward": v.handle, "output": "speed"})
        data = await self.grid(speed)
        np.testing.assert_allclose(data.values[np.isfinite(data.values)], 5.0, rtol=1e-4)


class AreaTests(Merra2Case):
    async def test_an_area_inside_one_cell_gets_that_cell_and_says_so(self):
        town = await self.resolve("Smalltown")
        result = await self.get(area=town)
        data = await self.grid(result)
        self.assertEqual(result.read("masking")["region"], "boundary_cells")
        valid = data.where(np.isfinite(data), drop=True)
        self.assertEqual((valid["lat"].values.tolist(), valid["lon"].values.tolist()), ([40.5], [-74.375]))
        # The empty neighbours give a map the cell's true size.
        self.assertEqual((float(np.diff(data["lat"])[0]), float(np.diff(data["lon"])[0])), (0.5, 0.625))
        self.assertIn("holds no cell centre", result.disclosures[1])
        self.assertIn("1 cell it touches", result.disclosures[1])
        record = await self.env.resolver.get("user-a", str(result.handle), "grid")
        self.assertEqual(record.descriptor.region["bounds"], [-74.25, 40.60, -74.15, 40.70])
        drawn = await invoke(self.env, maps.render_map, {"grid": result.handle})
        self.assertEqual(drawn.status, "done")
        series = await invoke(self.env, reduce.regional_series_capability, {"data": result.handle})
        self.assertEqual((series.summary or {})["points"], 24)

    async def test_a_state_keeps_the_cells_whose_centres_it_holds(self):
        result = await self.get()
        data = await self.grid(result)
        self.assertEqual(data["lat"].values.tolist(), [39.0, 39.5, 40.0, 40.5, 41.0])
        self.assertEqual(data["lon"].values.tolist(), [-75.0, -74.375])
        self.assertIn("holds the centres of 10 cells", result.disclosures[1])

    async def test_an_area_no_cell_touches_is_refused_clearly(self):
        result = await self.get(area=await self.resolve("Edge"))
        self.assertEqual(result.reason, "No data: no MERRA-2 grid cell touches Edge.")

    async def test_areas_sharing_a_retrieval_are_each_masked_to_their_own_outline(self):
        self.service.same_handle = True
        self.env.places.regions["corner"] = Region(  # type: ignore[attr-defined]
            name="Corner", bounds=NJ.bounds, region_type="polygon",
            geometry={"type": "Polygon", "coordinates": [[[-75.6, 38.9], [-73.9, 38.9], [-75.6, 41.4], [-75.6, 38.9]]]},
        )
        whole = await self.get()
        corner = await self.get(area=await self.resolve("Corner"))
        self.assertLess(corner.summary["cells"], whole.summary["cells"])


class DateTests(Merra2Case):
    async def test_what_is_disclosed(self):
        result = await self.get()
        text = " ".join(result.disclosures)
        self.assertIn("not measured", result.disclosures[0])
        self.assertIn("stamped at its half hour", text)
        self.assertIn("no quality screening was applied", text)
        self.assertEqual(result.method, (
            "Hourly air temperature from NASA's MERRA-2 reanalysis (T2M) was retrieved over New Jersey for 2026-11-28, "
            "cut to the area's grid cells and converted from K to degC."
        ))

    async def test_a_long_range_is_read_in_parts_and_joined(self):
        result = await self.get(dates={"start": "2026-08-01", "end": "2026-10-31"}, date_role="range")
        self.assertEqual([r["time_range"][:10] for r in self.service.requests], ["2026-08-01", "2026-09-20"])
        data = await self.grid(result)
        self.assertEqual(data.sizes["time"], 92 * 24)
        self.assertTrue(data.indexes["time"].is_monotonic_increasing and data.indexes["time"].is_unique)
        self.assertEqual(result.quality["days_with_data"], 92)

    async def test_missing_days_in_a_range_are_counted(self):
        self.service.days_with_data = {"2026-11-01", "2026-11-03"}
        result = await self.get(dates={"start": "2026-11-01", "end": "2026-11-03"}, date_role="range")
        self.assertIn("2 of 3 days had data; the others are missing and are not filled.", result.disclosures)
        self.assertEqual(result.read("days_without_valid_data"), ["2026-11-02"])

    async def test_comparison_days_without_data_are_dropped_and_listed(self):
        self.service.days_with_data = {"2026-10-01", "2026-10-03"}
        result = await self.get(dates=["2026-10-01", "2026-10-02", "2026-10-03"], date_role="comparison")
        self.assertEqual(result.read("dropped_dates"), ["2026-10-02"])
        self.assertEqual((await self.grid(result)).sizes["time"], 48)

    async def test_a_day_of_an_unpublished_month_is_not_published_yet(self):
        self.service.days_with_data = {"2026-11-30"}
        result = await self.get(dates="2026-12-10")
        self.assertEqual((result.status, result.read("situation")), ("insufficient_evidence", "not_published_yet"))
        self.assertEqual(result.read("newest_published"), "2026-11-30")
        self.assertEqual(self.service.requests, [])

    async def test_an_old_day_without_files_is_a_gap_with_nearest_dates(self):
        self.service.days_with_data = {"2024-05-02"}
        result = await self.get(dates="2024-05-01")
        self.assertEqual((result.read("situation"), result.read("nearest_dates")), ("gap", ["2024-05-02"]))

    async def test_before_the_record_nothing_is_called(self):
        result = await self.get(dates="1979-12-31")
        self.assertEqual(result.read("situation"), "outside_record")
        self.assertEqual(self.earthdata.calls, [])

    async def test_a_role_and_dates_that_disagree_are_refused(self):
        for over in ({"date_role": "range"}, {"dates": [DAY]}, {"variable": "wind_speed"}):
            with self.subTest(over):
                self.assertEqual((await self.failure(**over)).category, FailureCategory.BAD_INPUT)
        failure = await self.failure(dates={"start": "2024-01-01", "end": "2025-06-01"}, date_role="range")
        self.assertEqual(failure.category, FailureCategory.REQUEST_TOO_LARGE)


class SizeTests(Merra2Case):
    async def limited(self, soft: int, hard: int) -> None:
        self.env = await self.make_env(Limits(
            retrieval_soft_bytes=soft, retrieval_hard_bytes=hard, max_point_timeseries_days=31,
            retrieval_timeout_seconds=0.05, poll_min_seconds=0.001, poll_max_seconds=0.002,
        ))
        self.area = await self.resolve("New Jersey")

    async def test_the_size_is_the_subsets_not_the_whole_files(self):
        self.service.estimated_bytes = 400_000_000_000
        self.assertEqual((await self.get()).status, "done")

    async def test_a_large_subset_asks_then_goes_ahead_and_a_huge_one_is_refused(self):
        await self.limited(1000, 1_000_000)
        asked = await self.get()
        self.assertEqual((asked.status, asked.question.options), ("needs_input", ("confirm", "narrow")))
        self.assertEqual(self.service.requests, [])
        self.assertEqual((await self.get(confirmed=True)).status, "done")
        await self.limited(1000, 2000)
        self.assertEqual((await self.failure(confirmed=True)).category, FailureCategory.REQUEST_TOO_LARGE)


class NeverADefaultTests(Merra2Case):
    def test_no_weather_quantity_or_product_reaches_satellite_or_workflow_choices(self):
        keys = {s.product for s in merra2.SOURCES.values()}
        self.assertFalse(set(satellite.QUANTITIES) & set(VARIABLES))
        self.assertFalse(_known_quantities() & set(VARIABLES))
        self.assertFalse(keys & set(satellite._PRODUCT_KEYS))

    async def test_satellite_retrieval_does_not_find_merra2_by_quantity_name_or_key(self):
        base = {"area": self.area, "dates": DAY, "date_role": "subject"}
        result = await invoke(self.env, satellite.get_data, {**base, "quantity": "air_temperature"})
        self.assertEqual(result.status, "insufficient_evidence")
        for named in ("MERRA-2", "MERRA2_SLV", "M2T1NXSLV"):
            with self.subTest(named), self.assertRaises(StepFailure):
                await invoke(self.env, satellite.get_data, {**base, "quantity": "air_temperature", "named": named})
        with self.assertRaises(StepFailure):
            await invoke(self.env, satellite.describe, {"product": "MERRA2_SLV"})
        self.assertEqual(self.service.requests, [])

    def test_the_products_are_cited_from_the_catalogue(self):
        for product in {s.product for s in merra2.SOURCES.values()}:
            config = load_registry()[product]
            self.assertTrue(is_catalogued(product))
            self.assertEqual(product_name(product), f"NASA GES DISC MERRA-2 {config.short_name}")
            self.assertIn(f"{config.description} ({config.short_name}). Version 5.12.4.", reference_text(product, None, ()))

    def test_the_note_arrives_with_each_product(self):
        notes = load_notes(Path(__file__).resolve().parent.parent / "packs", load_registry())
        for product in {s.product for s in merra2.SOURCES.values()}:
            self.assertIn("merra2", [n.id for n in notes.notes_for(datasets=[product])])

    def test_the_source_facts_name_no_preference(self):
        text = f"{merra2.GROUP.notes} {merra2.WEATHER_SOURCE}".lower()
        for word in ("prefer", "recommend", "best", "default", "instead of"):
            self.assertNotIn(word, text)
        self.assertEqual(set(merra2.WEATHER_SOURCE.variables), set(merra2.SOURCES))


if __name__ == "__main__":
    unittest.main()
