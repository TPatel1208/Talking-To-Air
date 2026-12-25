"""render.upper_air_map on the framework fakes, and the upper-air-map workflow on a fake HRRR archive."""
import dataclasses
import datetime
import io
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import xarray as xr
from PIL import Image

from tests.test_harness_render import RenderCase, points
from tests.test_harness_sources_hrrr import FakeArchive, packed
from tests.test_harness_workflow_packs_run import PackRun
from tta_backend.documents.captions import lineage
from tta_backend.documents.print_figures import print_png
from tta_backend.domain.weather import hrrr as archive
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.render import upper_air
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.sources import hrrr
from tta_backend.harness.handles.model import Period
from tta_backend.harness.testing import FixedClock, StaticCredentials
from tta_backend.harness.trace import FailureCategory
from tta_backend.services.payload_figures import figure_png

LATS, LONS = np.arange(25.0, 49.01, 0.5), np.arange(-110.0, -74.99, 0.5)
LAT, LON = np.meshgrid(LATS, LONS, indexing="ij")
REGION = {"name": "Test land", "bounds": [-110.0, 25.0, -75.0, 49.0]}
HOUR = "2023-04-13T12:00Z"
HEIGHT = 1500 - 90 * np.exp(-((LAT - 38) ** 2 + ((LON + 92) * 0.8) ** 2) / 32)
FIELDS = {
    "temperature": 10 + 0 * LAT, "height": HEIGHT, "eastward": 10 + 0 * LAT, "northward": 0 * LAT,
    "surface_pressure": np.where(LON < -105, 800.0, 1000.0),
}
UNITS = {"temperature": "degC", "height": "m", "eastward": "m/s", "northward": "m/s", "surface_pressure": "hPa"}


class UpperAirTests(RenderCase):
    async def grid(self, name: str, values: np.ndarray | None = None, *, hours: int = 1, start: str = HOUR, **descriptor: Any) -> str:
        quantity = upper_air.QUANTITIES[name]
        times = np.datetime64(start.rstrip("Z"), "ns") + np.arange(hours) * np.timedelta64(1, "h")
        data = np.broadcast_to(FIELDS[name] if values is None else values, (hours, *LAT.shape)).astype("float32")
        ds = xr.Dataset({quantity: (("time", "lat", "lon"), data, {"units": UNITS[name], "cadence": "hourly"})},
                        coords={"time": times, "lat": LATS, "lon": LONS})
        given = {"product": "NOAA HRRR", "quantity": quantity, "unit": UNITS[name], "region": REGION,
                 "period": Period(start=start, end=start), "masking": {"variable": quantity, "region_cells": LAT.size}}
        return (await self.seed("grid", ds, **(given | descriptor))).id

    async def grids(self, **changed: str) -> dict[str, Any]:
        return {name: changed.get(name) or await self.grid(name) for name in FIELDS}

    async def draw(self, params: dict[str, Any]) -> CapabilityResult:
        return await invoke(self.env, upper_air.render_upper_air_map, params)

    async def refused(self, params: dict[str, Any], reason: str) -> None:
        failure = await self.failure(upper_air.render_upper_air_map, params)
        self.assertEqual(failure.category, FailureCategory.BAD_INPUT)
        self.assertEqual((await self.entries())[-1].result, {"refusal": reason})

    async def test_the_chart_holds_every_layer_and_blanks_high_ground(self):
        result = await self.draw(await self.grids())
        payload = self.assert_stored_and_emitted(result)
        self.assertEqual((payload["type"], payload["variable"], payload["valid_time"]), ("heatmap", "temperature_850hpa", HOUR))
        self.assertEqual(payload["title"], "850 hPa temperature, height and wind over Test land, April 13, 2023, 12:00 UTC")
        overlays = payload["overlays"]
        self.assertEqual({f["properties"]["level"] for f in overlays["contours"]["geojson"]["features"]}, {1410, 1440, 1470} - {1410})
        self.assertTrue(all(b["direction"] == 270 and b["lon"] > -105.6 for b in overlays["barbs"]["points"]))
        [low] = overlays["marks"]
        self.assertEqual(low["kind"], "low")
        self.assertLess(abs(low["lat"] - 38) + abs(low["lon"] + 92), 1)
        west = [row[i] for row in payload["values"] for i, lon in enumerate(payload["lons"]) if lon < -105]
        self.assertEqual(set(west), {None})
        self.assertRegex(str(result.values["lows"]), r"^14\d\d m near 38\.0°N, 92\.0°W$")
        self.assertEqual(result.values["highs"], "none found")
        self.assertEqual(result.values["valid_time"], "April 13, 2023, 12:00 UTC")
        self.assertIn(upper_air.BLANKED, result.disclosures)
        self.assertEqual(len(payload["provenance"]["sources"]), 5)

    async def test_without_surface_pressure_high_ground_is_drawn_and_said(self):
        params = await self.grids()
        del params["surface_pressure"]
        result = await self.draw(params)
        self.assertIn(upper_air.NOT_BLANKED, result.disclosures)
        self.assertEqual(self.assert_stored_and_emitted(result)["statistics"]["valid_fraction"], 1.0)

    async def test_a_place_is_marked_and_its_weather_given(self):
        box = {"type": "Polygon", "coordinates": [[[-80.1, 40], [-79.9, 40], [-79.9, 40.2], [-80.1, 40.2], [-80.1, 40]]]}
        place = await self.seed(
            "polygons", {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": box, "properties": {}}]},
            region={"name": "Clarksboro, New Jersey", "bounds": [-80.1, 40.0, -79.9, 40.2]},
        )
        result = await self.draw(await self.grids() | {"place": place.id})
        self.assertEqual(result.values["place_wind"], "19 kt from the west (270°)")
        self.assertEqual(result.values["place_temperature"], 10.0)
        mark = self.assert_stored_and_emitted(result)["overlays"]["marks"][-1]
        self.assertEqual(mark, {"kind": "place", "lat": 40.1, "lon": -80.0, "label": "Clarksboro, New Jersey"})

    def test_a_long_address_is_cut_to_its_first_part(self):
        self.assertEqual(upper_air._short("Clarksboro, New Jersey"), "Clarksboro, New Jersey")
        self.assertEqual(upper_air._short("Clarksboro, Mickleton, Gloucester County, New Jersey, 08020"), "Clarksboro")

    async def test_the_greatest_height_at_the_edge_is_said_to_be_there(self):
        slope = await self.grid("height", 1400 + 5 * (LAT - 25))
        result = await self.draw(await self.grids(height=slope))
        self.assertIn(upper_air.HIGH_AT_EDGE, result.disclosures)
        self.assertRegex(str(result.values["greatest_height"]), r"^15\d\d m near 4\d\.\d°N")

    async def test_one_of_several_times_is_drawn_when_asked_for(self):
        params = {name: await self.grid(name, hours=3) for name in FIELDS}
        await self.refused(params, "choose_time")
        await self.refused(params | {"time": "2023-04-13T20:00Z"}, "no_such_time")
        payload = self.assert_stored_and_emitted(await self.draw(params | {"time": "2023-04-13T13:00Z"}))
        self.assertEqual(payload["valid_time"], "2023-04-13T13:00Z")

    async def test_fields_that_do_not_belong_together_are_refused(self):
        good = await self.grids()
        await self.refused(good | {"height": good["temperature"]}, "wrong_quantity")
        await self.refused(good | {"northward": await self.grid("northward", product="MERRA2_SLV")}, "several_sources")
        await self.refused(good | {"height": await self.grid("height", start="2023-04-13T18:00Z")}, "times_differ")
        other = xr.Dataset({"height_850hpa": (("lat", "lon"), np.ones((9, 9)))}, coords={"lat": np.arange(30.1, 39), "lon": np.arange(-90.3, -82)})
        shifted = await self.seed("grid", other.expand_dims(time=[np.datetime64("2023-04-13T12:00", "ns")]), product="NOAA HRRR",
                                  quantity="height_850hpa", unit="m", region=REGION, masking={"variable": "height_850hpa"})
        await self.refused(good | {"height": shifted.id}, "grids_differ")
        self.assertEqual(self.artifacts.stored, {})

    async def test_nothing_above_ground_is_no_chart(self):
        result = await self.draw(await self.grids(surface_pressure=await self.grid("surface_pressure", 700 + 0 * LAT)))
        self.assertEqual((result.status, result.charts), ("insufficient_evidence", ()))

    async def test_the_word_figure_download_and_caption(self):
        payload = self.assert_stored_and_emitted(await self.draw(await self.grids()))
        plain = {**payload, "overlays": {}}
        for width in (6.5, 3.15):
            drawn, bare = await print_png(payload, width_in=width), await print_png(plain, width_in=width)
            assert drawn is not None and bare is not None
            self.assertEqual(Image.open(io.BytesIO(drawn)).size[0], round(width * 300))
            self.assertNotEqual(drawn, bare)
        self.assertNotEqual(await figure_png(payload), await figure_png(plain))
        self.assertEqual(
            lineage([payload], area="Test land"),
            "850 hPa temperature (colour), height contours every 30 m and wind barbs (knots) at 12:00 UTC, Test land, "
            "April 13, 2023. Source: NOAA HRRR.",
        )

    async def test_points_are_carried(self):
        monitors = await self.seed_points(points([1.0, 2.0, 3.0]))
        payload = self.assert_stored_and_emitted(await self.draw(await self.grids() | {"points": monitors.id}))
        self.assertEqual(len(payload["overlays"]["points"]["points"]), 3)


LEVELS = {"850mb/TMP": 283.15, "850mb/HGT": 1500.0, "850mb/UGRD": 10.0, "850mb/VGRD": 0.0, "surface/PRES": 100000.0}


class UpperAirWorkflowRuns(PackRun):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.missing: set[str] = set()
        self.archive = FakeArchive(lambda hour, field, name: None if field in self.missing else packed(LEVELS[field]))
        real = archive.fetch
        patcher = patch.object(hrrr.archive, "fetch", lambda keys, transport=None: real(keys, transport=self.archive.transport))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.f.context = dataclasses.replace(self.f.context, clock=FixedClock(datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)))

    async def test_one_hour_over_the_default_area(self):
        result, entries = await self.run_workflow("upper-air-map", {"date": "2023-04-13", "place": "New Jersey"})
        self.assertEqual([(e[2], e[3]) for e in entries[1:]], [
            ("temperature", "done"), ("height", "done"), ("eastward", "done"), ("northward", "done"), ("ground", "done"),
            ("fires", "skipped"), ("figure", "done"), ("fire_figure", "skipped"),
        ])
        self.assertEqual({path.split("/")[3] for path in self.archive.requests}, {"20230413_12z_anl.zarr"})
        payload = self.f.artifacts.stored[result.charts[0]]
        self.assertEqual(payload["bounds"], list(hrrr.CHART_BOX))
        self.assertIn(hrrr.CHART_AREA, payload["title"])
        self.assertEqual(result.gaps, ())
        self.assertIn("wind_850_hpa_at_place", self.names(result))
        self.assertEqual((result.findings[0].name, result.findings[0].value), ("chart_valid_time", "April 13, 2023, 12:00 UTC"))

    async def test_fires_that_cannot_be_read_leave_a_chart_without_them(self):
        self.f.context = dataclasses.replace(self.f.context, credentials=StaticCredentials({}))
        result = await self.f.start({"date": "2023-04-13", "hour": 18, "fires_in": "New Jersey"}, name="upper-air-map")
        self.assertEqual((result.status, len(result.charts)), ("done", 1), result.reason)
        self.assertEqual([gap.step for gap in result.gaps], ["fires"])
        self.assertIn("18:00 UTC", self.f.artifacts.stored[result.charts[0]]["title"])

    async def test_an_hour_the_archive_lacks_is_no_data(self):
        self.missing = {"850mb/HGT"}
        result = await self.f.start({"date": "2023-04-13"}, name="upper-air-map")
        self.assertEqual((result.status, result.charts), ("insufficient_evidence", ()))


if __name__ == "__main__":
    unittest.main()
