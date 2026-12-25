"""sources.ember on the framework fakes, with made-up or recorded model fields; no network."""
import datetime
import tempfile
import unittest
from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd

from tests.ember_fixture import FakeEmber
from tta_backend.datasets.registry import load_registry
from tta_backend.documents.captions import quantity_text
from tta_backend.documents.references import reference_text
from tta_backend.domain.smoke import ember as archive
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.capabilities.render.maps import render_map
from tta_backend.harness.capabilities.render.tables import render_table
from tta_backend.harness.capabilities.shapes import points_frame
from tta_backend.harness.capabilities.sources import ember
from tta_backend.harness.handles import Descriptor
from tta_backend.harness.knowledge.notes import SOURCE_PRODUCTS
from tta_backend.harness.testing import FixedClock, make_run_context, make_run_env
from tta_backend.harness.trace import FailureCategory, StepFailure

NOW = datetime.datetime(2026, 8, 16, 12, 20, tzinfo=datetime.UTC)
JUNE_7 = datetime.date(2023, 6, 7)
Bounds = tuple[float, float, float, float]
NJ: Bounds = (-75.5, 39.0, -74.0, 41.3)
# Smaller than a map cell and holding no cell centre.
TOWN: Bounds = (-74.17, 40.71, -74.13, 40.74)
NEWARK = ("34-013-0003", "Newark Firehouse", 40.72, -74.15)
SACRAMENTO = ("06-067-0006", "Del Paso Manor", 38.61, -121.37)
HONOLULU = ("15-003-1001", "Honolulu", 21.31, -157.86)

Field = Callable[[datetime.date, str], Any]


def flat(base: float = 70.0, fires: float = 12.0, foreign: float = 11.0) -> Field:
    """Fields with one value everywhere: ``base`` ppb, less each impact in the run without those fires."""
    without = {"base": 0.0, "no_fires": fires, "no_foreign_fires": foreign}
    return lambda day, run: base - without[run]


class _Case(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = await make_run_env(tmp.name, context=make_run_context(clock=FixedClock(NOW)))

    async def seed(self, kind: Any, data: Any, region: Any) -> str:
        record = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind=kind, data=data,
            descriptor=Descriptor(summary="Seeded", region=region), operation="test.seed", created_at=NOW,
        )
        return str(record.id)

    async def area(self, bounds: Bounds, name: str = "New Jersey") -> str:
        w, s, e, n = bounds
        geometry = {"type": "Polygon", "coordinates": [[[w, s], [w, n], [e, n], [e, s], [w, s]]]}
        collection = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geometry, "properties": {}}]}
        return await self.seed("polygons", collection, {"name": name, "bounds": list(bounds), "wording": name})

    async def map(self, bounds: Bounds = NJ, **params: Any) -> Any:
        return await invoke(self.env, ember.fire_ozone_map, {"area": await self.area(bounds), "start": "2023-06-07", **params})

    async def points(self, *places: tuple[str, str, float, float]) -> str:
        frame = points_frame(pd.DataFrame(places, columns=["id", "name", "lat", "lon"]))
        return await self.seed("points", frame, {"monitors": [p[0] for p in places], "name": "New Jersey"})

    async def monitors(self, *places: tuple[str, str, float, float], **params: Any) -> Any:
        points = await self.points(*(places or (NEWARK,)))
        return await invoke(self.env, ember.at_monitors, {"points": points, "start": "2023-06-07", **params})

    async def grid(self, result: Any) -> Any:
        return (await self.env.resolver.open("user-a", result.handle, "grid")).load()

    async def table(self, result: Any) -> pd.DataFrame:
        frame: pd.DataFrame = await self.env.resolver.open("user-a", result.handle, "table")
        return frame

    async def refused(self, call: Any, category: FailureCategory, text: str) -> None:
        with self.assertRaises(StepFailure) as caught:
            await call
        self.assertEqual(caught.exception.category, category)
        self.assertIn(text, caught.exception.reason)


class _MadeUpCase(_Case):
    """Fields given by ``self.field``, a value or a whole grid for each day and run."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.reads: list[tuple[tuple[datetime.date, ...], tuple[str, ...]]] = []
        self.failure: Exception | None = None
        self.field = flat()
        patcher = patch.object(archive, "fetch_days", self._fetch)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def _fetch(self, days: Sequence[datetime.date], runs: Sequence[str], *, transport: Any = None) -> archive.Fields:
        self.reads.append((tuple(days), tuple(runs)))
        if self.failure is not None:
            raise self.failure
        ozone = {
            run: np.stack([np.broadcast_to(np.float32(self.field(day, run)), (archive.ROWS, archive.COLS)) for day in days])
            for run in runs
        }
        return archive.Fields(tuple(days), ozone, ("https://example.test/file.nc",), "ab" * 32)


class FireOzoneMapTests(_MadeUpCase):
    async def test_the_impact_is_base_minus_the_run_without_fires_masked_to_the_area(self):
        result = await self.map()
        self.assertEqual((result.status, result.kind, result.unit, result.product), ("done", "grid", "ppb", "EPA EMBER"))
        self.assertEqual(self.reads, [((JUNE_7,), ("base", "no_fires"))])
        field = (await self.grid(result))["fire_ozone_impact"]
        self.assertEqual((field.dims, field.attrs["units"]), (("time", "lat", "lon"), "ppb"))
        self.assertEqual(str(field["time"].values[0])[:10], "2023-06-07")
        held = field.isel(time=0).stack(cell=("lat", "lon")).dropna("cell")
        np.testing.assert_allclose(held, 12.0)
        self.assertEqual(held.size, result.summary["cells"])
        # Cells may be centred on the edge, and none is centred beyond it.
        self.assertTrue(((held["lat"] >= 38.99) & (held["lat"] <= 41.31)).all() and ((held["lon"] >= -75.51) & (held["lon"] <= -73.99)).all())
        self.assertEqual((result.summary["max"], result.summary["mean"], result.summary["max_day"]), (12.0, 12.0, "2023-06-07"))

    async def test_each_map_cell_takes_the_model_cell_it_lies_in(self):
        rows = np.arange(archive.ROWS)[:, None] * 1000.0 + np.arange(archive.COLS)
        self.field = lambda day, run: rows if run == "base" else 0.0
        field = (await self.grid(await self.map()))["fire_ozone_impact"].isel(time=0)
        for lat, lon in ((40.7, -74.1), (39.5, -75.0), (41.0, -74.8)):
            cell = archive.nearest_cells(np.array([lat]), np.array([lon]))
            self.assertEqual(float(field.sel(lat=lat, lon=lon, method="nearest")), cell.rows[0] * 1000.0 + cell.cols[0])

    async def test_each_quantity_reads_its_own_runs_and_is_named(self):
        for quantity, runs, name, value in (
            ("all_fires", ("base", "no_fires"), "fire_ozone_impact", 12.0),
            ("foreign_fires", ("base", "no_foreign_fires"), "foreign_fire_ozone_impact", 11.0),
            ("modelled_ozone", ("base",), "modelled_ozone", 70.0),
        ):
            with self.subTest(quantity):
                result = await self.map(quantity=quantity)
                self.assertEqual(self.reads[-1][1], runs)
                self.assertEqual(result.summary["max"], value)
                d = (await self.env.resolver.get("user-a", result.handle)).descriptor
                self.assertEqual((d.quantity, d.unit, d.product), (name, "ppb", "EPA EMBER"))
                self.assertEqual((d.period.start, d.period.end), ("2023-06-07", "2023-06-07"))
                self.assertEqual(d.region["name"], "New Jersey")
                self.assertIn(ember.LAYERS[quantity].name, result.method)

    async def test_disclosures_say_it_is_a_model_and_not_proof(self):
        impact = (await self.map()).disclosures
        self.assertIn(ember.MODEL, impact)
        self.assertIn(ember.SCREENING, impact)
        self.assertNotIn(ember.NEGATIVE, impact)
        self.assertNotIn(ember.SCREENING, (await self.map(quantity="modelled_ozone")).disclosures)

    async def test_the_foreign_part_says_whose_fires_it_counts(self):
        for start, line in (("2023-06-07", ember.FOREIGN_2023), ("2025-06-05", ember.FOREIGN)):
            self.assertIn(line, (await self.map(quantity="foreign_fires", start=start)).disclosures)

    async def test_negative_impacts_are_kept_and_explained(self):
        self.field = flat(fires=-0.5)
        result = await self.map()
        self.assertEqual(result.summary["min"], -0.5)
        self.assertIn(ember.NEGATIVE, result.disclosures)
        self.field = flat(fires=-0.01)
        self.assertNotIn(ember.NEGATIVE, (await self.map()).disclosures)

    async def test_days_without_data_are_left_out_and_said(self):
        result = await self.map(start="2023-09-28", end="2023-10-02")
        self.assertEqual(result.values["uncovered_days"], ["2023-09-30", "2023-10-01", "2023-10-02"])
        self.assertEqual((result.summary["days"], result.values["period_text"]), (2, "2023-09-28 to 2023-09-29"))
        self.assertTrue(any("no data for 2023-09-30 to 2023-10-02" in line for line in result.disclosures))

    async def test_no_covered_day_is_unknown_not_no_effect(self):
        result = await self.map(start="2023-01-07")
        self.assertEqual((result.status, result.handle, self.reads), ("insufficient_evidence", None, []))
        self.assertIn("not a finding of no fire effect", result.reason)
        self.assertIn("April 11 to September 30", result.reason)

    async def test_a_day_with_missing_cells_in_the_area_is_left_out(self):
        cell = archive.nearest_cells(np.array([40.7]), np.array([-74.1]))
        holed = np.full((archive.ROWS, archive.COLS), 58.0)
        holed[cell.rows[0], cell.cols[0]] = np.nan
        self.field = lambda day, run: 70.0 if run == "base" else (holed if day.day == 8 else 58.0)
        result = await self.map(end="2023-06-09")
        self.assertEqual((result.summary["days"], result.summary["max"]), (2, 12.0))
        self.assertIn(ember.PARTIAL.format(days="2023-06-08"), result.disclosures)
        self.assertEqual(result.values["period_text"], "2023-06-07, 2023-06-09")
        self.assertEqual((await self.map(start="2023-06-08")).status, "insufficient_evidence")

    async def test_missing_cells_elsewhere_do_not_matter(self):
        holed = np.full((archive.ROWS, archive.COLS), 58.0)
        holed[0, 0] = np.nan
        self.field = lambda day, run: 70.0 if run == "base" else holed
        self.assertEqual((await self.map()).status, "done")

    async def test_an_area_smaller_than_a_map_cell_still_has_values(self):
        result = await self.map(bounds=TOWN)
        self.assertGreater(result.summary["cells"], 0)
        self.assertIn(ember.SMALL_AREA, result.disclosures)
        drawn = await invoke(self.env, render_map, {"grid": result.handle, "title": "Fire ozone"})
        self.assertEqual((drawn.status, len(drawn.charts)), ("done", 1))

    async def test_with_monitors_the_map_reaches_out_to_them(self):
        far = ("34-007-0002", "Camden", 39.93, -75.12)
        result = await self.map(bounds=TOWN, monitors=await self.points(NEWARK, far))
        region = (await self.env.resolver.get("user-a", result.handle)).descriptor.region
        self.assertEqual(region["bounds"], [-75.42, 39.63, -73.83, 41.04])
        self.assertIn("the area around New Jersey and its nearby monitors", result.method)
        self.assertNotIn(ember.SMALL_AREA, result.disclosures)
        field = (await self.grid(result))["fire_ozone_impact"].isel(time=0)
        for _, _, lat, lon in (NEWARK, far):
            self.assertEqual(float(field.sel(lat=lat, lon=lon, method="nearest")), 12.0)

    async def test_an_area_off_the_grid_is_refused_before_any_read(self):
        # The last is inside the box around the grid but off the grid itself.
        for bounds in ((-160.3, 18.9, -154.8, 22.3), (10.0, 45.0, 12.0, 47.0), (-144.3, 12.0, -143.0, 13.0)):
            await self.refused(self.map(bounds=bounds), FailureCategory.BAD_INPUT, "outside the EMBER grid")
        self.assertEqual(self.reads, [])

    async def test_an_area_partly_off_the_grid_is_served_and_said(self):
        result = await self.map(bounds=(-70.0, 50.0, -40.0, 60.0))
        self.assertEqual(result.status, "done")
        self.assertTrue(any("outside the EMBER grid" in line for line in result.disclosures))
        field = (await self.grid(result))["fire_ozone_impact"]
        self.assertLess(int(np.isfinite(field).sum()), result.summary["cells"])

    async def test_the_domain_box_holds_the_whole_grid(self):
        lats, lons = np.meshgrid(np.arange(5, 70, 0.25), np.arange(-160, -30, 0.25), indexing="ij")
        inside = archive.nearest_cells(lats.ravel(), lons.ravel()).inside
        west, south, east, north = ember.DOMAIN_BOX
        lat, lon = lats.ravel()[inside], lons.ravel()[inside]
        self.assertTrue(((lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)).all())

    async def test_limits_are_checked_before_any_read(self):
        large = FailureCategory.REQUEST_TOO_LARGE
        await self.refused(self.map(start="2023-06-01", end="2023-07-02"), large, "at most 31 days")
        with patch.object(ember, "MAX_MAP_VALUES", 3000):
            await self.refused(self.map(start="2023-06-01", end="2023-06-10"), large, "too large for 10 days")
        self.assertEqual(self.reads, [])
        self.assertEqual((await self.map(start="2023-06-01", end="2023-07-01")).summary["days"], 31)

    async def test_failures_are_classified(self):
        for failure, category in (
            (archive.EmberUnavailable(), FailureCategory.SOURCE_UNAVAILABLE), (archive.EmberUnreadable(), FailureCategory.INTERNAL_ERROR),
        ):
            self.failure = failure
            await self.refused(self.map(), category, "EMBER archive")
            await self.refused(self.monitors(), category, "EMBER archive")

    async def test_it_draws_with_its_own_palette_and_name(self):
        result = await self.map(end="2023-06-09")
        drawn = await invoke(self.env, render_map, {"grid": result.handle, "by_day": True})
        self.assertEqual(len(drawn.charts), 3)
        whole = await invoke(self.env, render_map, {"grid": result.handle})
        self.assertTrue(whole.summary["title"].startswith("Modelled fire impact on ozone"), whole.summary["title"])
        self.assertTrue(self.env.context.artifacts.frame_stacks)


class AtMonitorsTests(_MadeUpCase):
    async def test_a_row_per_place_and_day_in_the_agreed_columns(self):
        result = await self.monitors(NEWARK, SACRAMENTO, end="2023-06-08")
        self.assertEqual((result.status, result.kind, result.unit, result.product), ("done", "table", "ppb", "EPA EMBER"))
        self.assertEqual(self.reads[0][1], archive.RUNS)
        frame = await self.table(result)
        self.assertEqual(tuple(frame.columns), ember.COLUMNS)
        self.assertEqual(frame["date"].tolist(), ["2023-06-07", "2023-06-07", "2023-06-08", "2023-06-08"])
        self.assertEqual(frame["site_id"].tolist(), [NEWARK[0], SACRAMENTO[0]] * 2)
        first = frame.iloc[0]
        self.assertEqual((first["name"], first["lat"], first["lon"]), NEWARK[1:])
        self.assertEqual((first["modelled_ozone"], first["fire_ozone"], first["foreign_fire_ozone"], first["band"]), (70.0, 12.0, 11.0, "large"))
        for column in ("modelled_ozone", "fire_ozone", "foreign_fire_ozone"):
            self.assertEqual(frame[column].dtype, "float64")
        self.assertEqual(result.summary, {"places": 2, "days": 2, "max_fire_ozone": 12.0, "days_large": 2})
        self.assertEqual(result.values, {"uncovered_days": [], "area_name": "New Jersey", "period_text": "2023-06-07 to 2023-06-08"})
        self.assertIn("2 place(s)", result.method)

    async def test_each_place_and_day_takes_its_own_value(self):
        cells = archive.nearest_cells(np.array([NEWARK[2], SACRAMENTO[2]]), np.array([NEWARK[3], SACRAMENTO[3]]))
        lower = np.full((archive.ROWS, archive.COLS), 70.0)
        lower[cells.rows, cells.cols] = (40.0, 65.0)
        self.field = lambda day, run: lower if run == "no_fires" and day.day == 7 else 70.0
        result = await self.monitors(NEWARK, SACRAMENTO, end="2023-06-08")
        frame = await self.table(result)
        self.assertEqual(frame["fire_ozone"].tolist(), [30.0, 5.0, 0.0, 0.0])
        self.assertEqual(frame["band"].tolist(), ["large", "moderate", "minimal", "minimal"])
        self.assertEqual(result.summary["days_large"], 1)

    async def test_missing_values_keep_their_row_without_a_band(self):
        cell = archive.nearest_cells(np.array([NEWARK[2]]), np.array([NEWARK[3]]))
        holed = np.full((archive.ROWS, archive.COLS), 60.0)
        holed[cell.rows[0], cell.cols[0]] = np.nan
        self.field = lambda day, run: holed if run == "no_fires" else 70.0
        result = await self.monitors(NEWARK, SACRAMENTO)
        frame = await self.table(result)
        self.assertTrue(np.isnan(frame["fire_ozone"][0]) and pd.isna(frame["band"][0]))
        self.assertEqual((frame["modelled_ozone"][0], frame["band"][1]), (70.0, "large"))
        self.assertIn(ember.MISSING.format(n=1, total=2), result.disclosures)
        alone = await self.monitors(NEWARK)
        self.assertEqual((alone.status, alone.handle), ("insufficient_evidence", None))
        self.assertIn("unknown", alone.reason)

    async def test_places_in_one_cell_are_named(self):
        bayonne = ("34-017-0006", "Bayonne", 40.6702, -74.1261)
        self.assertIn(ember.CELL_SHARED.format(groups="Newark Firehouse, Bayonne"),
                      (await self.monitors(NEWARK, SACRAMENTO, bayonne)).disclosures)

    async def test_places_off_the_grid_are_left_out_and_named(self):
        result = await self.monitors(HONOLULU, NEWARK)
        self.assertEqual((await self.table(result))["site_id"].tolist(), [NEWARK[0]])
        self.assertIn(ember.PLACES_OUTSIDE.format(names="Honolulu"), result.disclosures)
        self.reads.clear()
        nowhere = await self.monitors(HONOLULU)
        self.assertEqual((nowhere.status, self.reads), ("insufficient_evidence", []))
        self.assertIn("unknown", nowhere.reason)

    async def test_uncovered_days_are_left_out_and_none_covered_is_unknown(self):
        result = await self.monitors(start="2025-04-09", end="2025-04-12")
        self.assertEqual(result.values["uncovered_days"], ["2025-04-09", "2025-04-10"])
        self.assertEqual((await self.table(result))["date"].tolist(), ["2025-04-11", "2025-04-12"])
        self.assertTrue(any("no data for 2025-04-09 to 2025-04-10" in line for line in result.disclosures))
        self.reads.clear()
        for start in ("2020-08-01", "2023-09-30", "2026-07-01"):
            none = await self.monitors(start=start)
            self.assertEqual((none.status, self.reads), ("insufficient_evidence", []))
            self.assertIn("not a finding of no fire effect", none.reason)

    async def test_disclosures_and_the_table_figure(self):
        self.field = flat(fires=-1.0)
        result = await self.monitors()
        self.assertEqual((await self.table(result))["band"].tolist(), ["minimal"])
        for line in (ember.MODEL, ember.SCREENING, ember.BANDS, ember.FOREIGN_2023, ember.CELL, ember.NEGATIVE):
            self.assertIn(line, result.disclosures)
        self.assertEqual((await invoke(self.env, render_table, {"table": result.handle})).status, "done")

    async def test_limits_are_checked_before_any_read(self):
        large = FailureCategory.REQUEST_TOO_LARGE
        await self.refused(self.monitors(start="2023-06-01", end="2023-07-02"), large, "at most 31 days")
        many = [(f"s{n}", f"Site {n}", 40.0, -100.0) for n in range(ember.MAX_PLACES + 1)]
        await self.refused(self.monitors(*many), large, "at most 200 places")
        self.assertEqual(self.reads, [])

    async def test_dates_out_of_order_are_refused(self):
        await self.refused(self.monitors(end="2023-06-01"), FailureCategory.BAD_INPUT, "not valid")


class RecordedTests(_Case):
    async def test_june_7_2023_at_newark(self):
        with FakeEmber().patched():
            [row] = (await self.table(await self.monitors())).to_dict("records")
            mapped = await self.map()
        self.assertAlmostEqual(row["modelled_ozone"], 70.31, places=1)
        self.assertAlmostEqual(row["fire_ozone"], 30.85, places=1)
        self.assertAlmostEqual(row["foreign_fire_ozone"], 30.85, places=1)
        self.assertEqual(row["band"], "large")
        self.assertGreaterEqual(mapped.summary["max"], round(row["fire_ozone"], 2))

    async def test_an_unreachable_archive_is_a_source_failure(self):
        down = FakeEmber(lambda request: httpx.Response(503))
        with down.patched(), patch.object(archive, "RETRY_DELAY", 0), patch.dict(archive._layouts, clear=True):
            await self.refused(self.monitors(), FailureCategory.SOURCE_UNAVAILABLE, "try again later")


class WordingTests(unittest.TestCase):
    def test_band_edges(self):
        for ppb, expected in (
            (-5.0, "minimal"), (0.0, "minimal"), (1.94, "minimal"), (1.96, "between"), (2.94, "between"), (2.96, "moderate"),
            (9.94, "moderate"), (9.96, "large"), (40.0, "large"), (None, None), (float("nan"), None),
        ):
            with self.subTest(ppb=ppb):
                self.assertEqual(ember.band(ppb), expected)

    def test_the_coverage_sentence_matches_the_archive(self):
        for year in range(2021, 2026):
            self.assertEqual(archive.season(year), (datetime.date(year, 4, 11), datetime.date(year, 9, 29 if year == 2023 else 30)))
        self.assertIsNone(archive.season(2020))
        self.assertIsNone(archive.season(2026))

    def test_the_foreign_line_across_years(self):
        self.assertEqual(ember._foreign_line([JUNE_7, datetime.date(2024, 6, 7)]), ember.FOREIGN_WITH_2023)

    def test_the_product_is_known_to_notes_references_and_captions(self):
        self.assertIn(ember.PRODUCT, SOURCE_PRODUCTS)
        self.assertIn("epa.gov", reference_text(ember.PRODUCT, None, []))
        self.assertNotIn(ember.PRODUCT, load_registry())
        for layer in ember.LAYERS.values():
            self.assertEqual(quantity_text(layer.quantity).lower(), layer.name)

    def test_both_need_no_connector(self):
        registry = build_registry()
        for name in ("sources.ember.fire_ozone_map", "sources.ember.at_monitors"):
            self.assertIsNone(registry.get(name).connector)


if __name__ == "__main__":
    unittest.main()
