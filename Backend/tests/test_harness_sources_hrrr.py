"""sources.hrrr on the framework fakes and a fake archive; no network."""
import datetime
import re
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
from numcodecs.blosc import Blosc

from tta_backend.domain.weather import hrrr as archive
from tta_backend.harness.capabilities import CapabilityRegistry, invoke
from tta_backend.harness.capabilities.render.maps import render_map
from tta_backend.harness.capabilities.sources import hrrr
from tta_backend.harness.handles import Descriptor
from tta_backend.harness.testing import FixedClock, make_run_context, make_run_env
from tta_backend.harness.trace import FailureCategory, StepFailure

FIXTURES = Path(__file__).parent / "fixtures" / "hrrr"
NOW = datetime.datetime(2024, 8, 16, 12, 20, tzinfo=datetime.UTC)
HOUR = "2024-08-15T18:00"
NEWARK = {"lat": 40.69, "lon": -74.17, "name": "Newark"}
# Reaches into chunks 4.9 and 4.10.
TWO_CHUNKS = (-77.5, 40.0, -74.5, 40.6)
CENTRAL_NJ = (-74.81, 40.19, -74.09, 40.81)
_PATH = re.compile(r"/sfc/\d{8}/(\d{8})_(\d\d)z_anl\.zarr/([^/]+/[^/]+)/\3/(.+)")

Content = Callable[[datetime.datetime, str, str], bytes | None]


def packed(value: float, dtype: str = "<f4") -> bytes:
    return bytes(Blosc(cname="lz4").encode(np.full((150, 150), value, dtype=dtype)))


def captured(hour: datetime.datetime, field: str, name: str) -> bytes | None:
    file = FIXTURES / f"{hour:%Y%m%d_%H}z_{field.split('/')[1]}_{name}"
    return file.read_bytes() if file.exists() else None


class FakeArchive:
    def __init__(self, content: Content) -> None:
        self.content = content
        self.requests: list[str] = []
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request.url.path)
        match = _PATH.fullmatch(request.url.path)
        assert match is not None, request.url.path
        hour = datetime.datetime.strptime(match[1] + match[2], "%Y%m%d%H").replace(tzinfo=datetime.UTC)
        content = self.content(hour, match[3], match[4])
        return httpx.Response(404) if content is None else httpx.Response(200, content=content)


class _HrrrCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = await make_run_env(tmp.name, context=make_run_context(clock=FixedClock(NOW)))
        self.serve(captured)

    def serve(self, content: Content) -> None:
        self.archive = FakeArchive(content)
        self.get_map, self.point_series = hrrr.make_capabilities(self.archive.transport)

    async def seed(self, kind: Any, data: Any, region: Any) -> str:
        record = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind=kind, data=data,
            descriptor=Descriptor(summary="Seeded", region=region), operation="test.seed", created_at=NOW,
        )
        return str(record.id)

    async def area(self, bounds: tuple[float, float, float, float], name: str = "Central Jersey") -> str:
        w, s, e, n = bounds
        geometry = {"type": "Polygon", "coordinates": [[[w, s], [w, n], [e, n], [e, s], [w, s]]]}
        collection = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geometry, "properties": {}}]}
        return await self.seed("polygons", collection, {"name": name, "bounds": list(bounds), "wording": name})

    async def map(self, variable: str, bounds: tuple[float, float, float, float] = CENTRAL_NJ, **params: Any) -> Any:
        return await invoke(self.env, self.get_map, {"variable": variable, "area": await self.area(bounds), "start": HOUR, **params})

    async def series(self, variable: str, **params: Any) -> Any:
        if "points" not in params:
            params.setdefault("locations", [NEWARK])
        return await invoke(self.env, self.point_series, {"variable": variable, "start": HOUR, **params})

    async def refused(self, call: Any, category: FailureCategory, text: str) -> None:
        with self.assertRaises(StepFailure) as caught:
            await call
        self.assertEqual(caught.exception.category, category)
        self.assertIn(text, caught.exception.reason)


class GetMapTests(_HrrrCase):
    async def test_an_hour_goes_with_a_date(self):
        self.serve(lambda hour, field, name: packed(280.0))
        result = await self.map("temperature_850hpa", start="2024-08-15", hour=6)
        self.assertEqual((result.summary["hours"], result.summary["first"]), (1, "2024-08-15T06:00Z"))
        for wrong in ({"start": HOUR, "hour": 6}, {"start": "2024-08-15", "end": "2024-08-16", "hour": 6}, {"start": "2024-08-15", "hour": 24}):
            with self.subTest(wrong):
                await self.refused(self.map("temperature_850hpa", **wrong), FailureCategory.BAD_INPUT, "")

    async def test_winds_aloft_are_turned_to_true_north_like_surface_winds(self):
        self.serve(lambda hour, field, name: packed(10.0 if field.endswith("UGRD") else 0.0))
        aloft, surface = await self.map("northward_wind_850hpa"), await self.map("northward_wind")
        self.assertEqual(aloft.summary["mean"], surface.summary["mean"])
        self.assertLess(aloft.summary["mean"], -1.0)
        self.assertIn(hrrr.ROTATED, aloft.disclosures)
        self.assertIn(hrrr.BELOW_GROUND, aloft.disclosures)

    async def test_an_hour_becomes_a_masked_grid_in_the_shared_unit(self):
        result = await self.map("mixing_height")
        self.assertEqual((result.status, result.kind, result.unit, result.product), ("done", "grid", "m", "NOAA HRRR"))
        grid = await self.env.resolver.open("user-a", result.handle, "grid")
        grid = grid.load()
        self.assertEqual(list(grid.data_vars), ["mixing_height"])
        field = grid["mixing_height"]
        self.assertEqual(field.dims, ("time", "lat", "lon"))
        self.assertEqual(field.attrs["units"], "m")
        self.assertEqual(str(field["time"].values[0])[:16], HOUR)
        self.assertTrue((np.diff(field["lat"]) > 0).all() and (np.diff(field["lon"]) > 0).all())
        # Cells centred outside the area hold nothing; those inside all do.
        inside = field.sel(lat=slice(40.19, 40.81), lon=slice(-74.81, -74.09))
        self.assertTrue(np.isfinite(inside).all())
        self.assertEqual(int(np.isfinite(field).sum()), inside.size)
        self.assertEqual(result.summary["cells"], inside.size)

    async def test_each_cell_is_the_nearest_model_cell(self):
        result = await self.map("mixing_height")
        field = (await self.env.resolver.open("user-a", result.handle, "grid"))["mixing_height"]
        chunk, _ = archive.decode((FIXTURES / "20240815_18z_HPBL_4.10").read_bytes())
        for lat, lon in ((40.29, -74.7), (40.71, -74.19), (40.71, -74.7)):
            cell = archive.nearest_cells(np.array([lat]), np.array([lon]))
            self.assertAlmostEqual(
                float(field.isel(time=0).sel(lat=lat, lon=lon, method="nearest")),
                float(chunk[cell.row[0] % 150, cell.col[0] % 150]), places=2,
            )

    async def test_the_descriptor_and_disclosures_say_what_it_is(self):
        result = await self.map("mixing_height")
        record = await self.env.resolver.get("user-a", result.handle)
        d = record.descriptor
        self.assertEqual((d.quantity, d.unit, d.product), ("mixing_height", "m", "NOAA HRRR"))
        self.assertEqual((d.period.start, d.period.end), ("2024-08-15T18:00Z", "2024-08-15T18:00Z"))
        self.assertEqual(d.region["name"], "Central Jersey")
        self.assertTrue(record.parameters["lineage"]["first_url"].endswith("surface/HPBL/surface/HPBL/4.10"))
        text = " ".join(result.disclosures)
        self.assertIn("not measurements", text)
        self.assertIn("nearest neighbour", text)
        self.assertIn("Central Jersey", result.method)

    async def test_the_grid_draws_as_a_map(self):
        result = await self.map("air_temperature")
        drawn = await invoke(self.env, render_map, {"grid": result.handle, "title": "Temperature"})
        self.assertEqual((drawn.status, len(drawn.charts)), ("done", 1))

    async def test_several_hours_play_as_frames(self):
        self.serve(lambda *_: packed(300.0))
        result = await self.map("mixing_height", end="2024-08-15T20:00")
        await invoke(self.env, render_map, {"grid": result.handle, "title": "Mixing height"})
        self.assertTrue(self.env.context.artifacts.frame_stacks)

    async def test_missing_hours_are_skipped_and_counted(self):
        self.serve(lambda hour, field, name: None if hour.hour == 17 else packed(300.0))
        result = await self.map("mixing_height", start="2024-08-15T16", end="2024-08-15T19")
        self.assertEqual((result.summary["hours"], result.summary["hours_requested"]), (3, 4))
        self.assertTrue(any("1 of 4 hours" in line and "2024-08-15 17:00" in line for line in result.disclosures))

    async def test_no_hour_at_all_is_insufficient_evidence(self):
        self.serve(lambda *_: None)
        result = await self.map("mixing_height")
        self.assertEqual((result.status, result.handle), ("insufficient_evidence", None))

    async def test_an_hour_missing_part_of_the_area_is_left_out_and_said(self):
        self.serve(lambda hour, field, name: None if hour.hour == 19 and name == "4.9" else packed(300.0 + 9 * (name == "4.9")))
        result = await self.map("mixing_height", bounds=TWO_CHUNKS, end="2024-08-15T19:00")
        self.assertEqual((result.summary["hours"], result.summary["hours_requested"]), (1, 2))
        grid = await self.env.resolver.open("user-a", result.handle, "grid")
        self.assertEqual([str(t)[:16] for t in grid["time"].values], [HOUR])
        self.assertTrue(any("1 of 2 hours are only partly" in line and "19:00" in line for line in result.disclosures))

    async def test_only_partial_hours_keep_nothing(self):
        self.serve(lambda hour, field, name: None if name == "4.9" else packed(300.0))
        result = await self.map("mixing_height", bounds=TWO_CHUNKS)
        self.assertEqual((result.status, result.handle), ("insufficient_evidence", None))
        self.assertIn("only part of Central Jersey at 1 of the 1 hour", result.reason)

    async def test_an_hour_with_one_wind_component_in_part_is_left_out(self):
        self.serve(lambda hour, field, name: None if (hour.hour, field, name) == (19, "10m_above_ground/VGRD", "4.9") else packed(3.0))
        result = await self.map("wind_speed", bounds=TWO_CHUNKS, end="2024-08-15T19:00")
        self.assertEqual(result.summary["hours"], 1)

    async def test_a_calm_cell_does_not_make_a_direction_map_partial(self):
        def calm_corner(hour: datetime.datetime, field: str, name: str) -> bytes:
            chunk = np.full((150, 150), 3.0, dtype="<f4")
            row, col = (int(a[0]) % 150 for a in (CELL.row, CELL.col))
            chunk[row, col] = 0.0
            return bytes(Blosc(cname="lz4").encode(chunk))

        CELL = archive.nearest_cells(np.array([40.5]), np.array([-74.4]))
        self.serve(calm_corner)
        self.assertEqual((await self.map("wind_direction")).status, "done")

    async def test_a_dark_hour_with_no_chunks_is_whole(self):
        self.serve(lambda hour, field, name: b"{}" if name == ".zarray" else None)
        result = await self.map("solar_radiation", bounds=TWO_CHUNKS, start="2024-08-15T06")
        self.assertEqual((result.status, result.summary["max"]), ("done", 0.0))

    async def test_a_direction_map_is_one_hour(self):
        result = await self.map("wind_direction")
        self.assertNotIn("mean", result.summary)
        await self.refused(self.map("wind_direction", end="2024-08-15T19:00"), FailureCategory.BAD_INPUT, "one hour only")

    async def test_an_area_partly_off_the_domain_is_served_and_said(self):
        self.serve(lambda *_: packed(300.0))
        result = await self.map("mixing_height", bounds=(-66.0, 44.0, -58.0, 46.0))
        self.assertTrue(any("outside the HRRR domain" in line for line in result.disclosures))
        self.assertFalse(any("partly in the archive" in line for line in result.disclosures))
        self.assertLess(result.summary["cells"], 8 / 0.03 * 2 / 0.03)

    async def test_an_area_off_the_domain_is_refused_before_any_request(self):
        for bounds in ((-160.3, 18.9, -154.8, 22.3), (-150.0, 60.0, -145.0, 65.0), (-67.3, 17.9, -65.6, 18.5)):
            await self.refused(self.map("mixing_height", bounds=bounds), FailureCategory.BAD_INPUT, "outside the HRRR domain")
        self.assertEqual(self.archive.requests, [])

    async def test_limits_are_checked_before_any_request(self):
        large = FailureCategory.REQUEST_TOO_LARGE
        await self.refused(self.map("mixing_height", start="2024-08-01", end="2024-08-15"), large, "at most 168 hours")
        await self.refused(
            self.map("eastward_wind", bounds=(-124.8, 24.4, -66.9, 49.4), start="2024-08-15"), large, "at most 7 hours",
        )
        self.assertEqual(self.archive.requests, [])


class PointSeriesTests(_HrrrCase):
    async def test_a_place_gives_one_line_from_its_nearest_cell(self):
        result = await self.series("air_temperature")
        self.assertEqual((result.status, result.kind, result.unit), ("done", "series", "degC"))
        frame = await self.env.resolver.open("user-a", result.handle, "series")
        self.assertEqual(frame["series"].tolist(), ["Newark"])
        self.assertEqual(frame["time"][0], pd.Timestamp(HOUR, tz="UTC"))
        self.assertAlmostEqual(frame["value"][0], 31.8, delta=0.1)
        self.assertTrue(any("1.1 km from the place" in line for line in result.disclosures))

    async def test_a_date_is_the_whole_utc_day(self):
        self.serve(lambda *_: packed(300.0))
        for params in ({"start": "2024-08-15"}, {"start": "2024-08-15", "end": "2024-08-15"}):
            result = await self.series("mixing_height", **params)
            self.assertEqual((result.summary["first"], result.summary["last"]), ("2024-08-15T00:00Z", "2024-08-15T23:00Z"))

    async def test_offsets_become_utc_and_part_hours_are_refused(self):
        result = await self.series("air_temperature", start="2024-08-15T14:00-04:00")
        self.assertEqual(result.summary["first"], "2024-08-15T18:00Z")
        await self.refused(self.series("air_temperature", start="2024-08-15T18:30"), FailureCategory.BAD_INPUT, "start")

    async def test_monitors_keep_their_ids_and_far_ones_are_named(self):
        points = await self.seed("points", pd.DataFrame({
            "id": ["34-013-0003", "15-003-0010"], "name": ["Newark", "Kapolei"], "lat": [40.72, 21.32], "lon": [-74.15, -158.09],
        }), {"name": "Essex County"})
        result = await self.series("air_temperature", points=points)
        frame = await self.env.resolver.open("user-a", result.handle, "series")
        self.assertEqual(frame["series"].tolist(), ["34-013-0003"])
        self.assertTrue(any("15-003-0010" in line and "outside" in line for line in result.disclosures))
        record = await self.env.resolver.get("user-a", result.handle)
        self.assertEqual((record.descriptor.region["name"], record.parents), ("Essex County", (points,)))

    async def test_a_place_missing_hours_is_named_and_the_rest_kept(self):
        self.serve(lambda hour, field, name: None if hour.hour == 19 and name == "4.9" else packed(300.0))
        places = [NEWARK, {"lat": 40.3, "lon": -77.4, "name": "Carlisle"}]
        result = await self.series("mixing_height", locations=places, end="2024-08-15T20:00")
        self.assertEqual((result.summary["hours"], [p["hours"] for p in result.summary["places"]]), (3, [3, 2]))
        self.assertTrue(any("Carlisle (1 hour)" in line and "Newark" not in line for line in result.disclosures))

    async def test_a_dark_hour_the_archive_left_empty_reads_as_zero_sunlight(self):
        self.serve(lambda hour, field, name: b"{}" if name == ".zarray" and hour.hour == 6 else None)
        result = await self.series("solar_radiation", start="2024-08-15T06", end="2024-08-15T07")
        self.assertEqual((result.summary["hours"], result.summary["places"][0]["max"]), (1, 0.0))

    async def test_the_pressure_gap_is_explained(self):
        result = await self.series("sea_level_pressure", start="2019-08-01T18:00")
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIn("2018-07-12 through 2021-08-02", result.reason)

    async def test_reduced_precision_is_disclosed(self):
        result = await self.series("height_500hpa", start="2019-08-01T18:00")
        self.assertTrue(any("steps of about 4 m" in line for line in result.disclosures))

    async def test_hours_to_come_and_hours_still_publishing_are_said(self):
        self.serve(lambda hour, *_: packed(300.0) if hour.hour <= 10 else None)
        result = await self.series("mixing_height", start="2024-08-16")
        self.assertEqual((result.summary["hours"], result.summary["hours_requested"]), (11, 13))
        text = " ".join(result.disclosures)
        self.assertIn("11 requested hours have not happened yet", text)
        self.assertIn("1 hour 45 minutes", text)

    async def test_dates_outside_the_record_are_refused(self):
        await self.refused(self.series("mixing_height", start="2024-08-17"), FailureCategory.BAD_INPUT, "not in the future")
        await self.refused(self.series("mixing_height", start="2016-08-01"), FailureCategory.BAD_INPUT, "2016-08-23")

    async def test_places_off_the_domain_are_refused(self):
        await self.refused(
            self.series("mixing_height", locations=[{"lat": 21.3, "lon": -157.9}]), FailureCategory.BAD_INPUT, "outside the HRRR domain",
        )

    async def test_an_outage_and_a_bad_chunk_are_failures(self):
        with patch.object(archive, "RETRY_DELAY", 0):
            down = hrrr.make_capabilities(httpx.MockTransport(lambda r: httpx.Response(503)))[1]
            await self.refused(
                invoke(self.env, down, {"variable": "mixing_height", "start": HOUR, "locations": [NEWARK]}),
                FailureCategory.SOURCE_UNAVAILABLE, "could not reach the HRRR archive",
            )
        self.serve(lambda *_: b"<html>")
        await self.refused(self.series("mixing_height"), FailureCategory.INTERNAL_ERROR, "could not read")

    async def test_precipitation_is_not_offered(self):
        await self.refused(self.series("precipitation"), FailureCategory.BAD_INPUT, "variable")


class DeclarationTests(unittest.TestCase):
    def test_the_group_registers_and_the_source_describes_itself(self):
        registry = CapabilityRegistry()
        registry.add_group(hrrr.GROUP)
        for capability in hrrr.CAPABILITIES:
            registry.register(capability)
        self.assertEqual(hrrr.WEATHER_SOURCE.variables, tuple(archive.FIELDS))
        self.assertTrue(all(c.connector is None for c in hrrr.CAPABILITIES))


class SeriesLengthTests(unittest.TestCase):
    def test_a_31_day_month_and_a_day_either_side_fits_even_for_wind_direction(self):
        start, hours = datetime.datetime(2023, 12, 31, tzinfo=datetime.UTC), 33 * 24
        self.assertLessEqual(hours, hrrr.MAX_SERIES_HOURS)
        cells = archive.nearest_cells(np.array([40.76]), np.array([-111.89]))
        keys = archive.chunk_keys("wind_direction", [start + datetime.timedelta(hours=h) for h in range(hours)], cells)
        self.assertLessEqual(len(keys), hrrr.MAX_CHUNKS)


if __name__ == "__main__":
    unittest.main()
