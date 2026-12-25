import io
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cartopy.crs as ccrs
import shapefile
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from PIL import Image

from tta_backend.documents import basemap, print_figures
from tta_backend.domain.charts.monitor_map import BEYOND_LABEL, legend
from tta_backend.domain.charts.monitor_map import classify as aqi_classify


def _row(index: int, lat: float, lon: float, value: float | None) -> dict[str, Any]:
    return {
        "site_id": f"34-001-{index:04d}", "local_site_name": f"Site {index}", "latitude": lat, "longitude": lon,
        "value": value, "units": "ppm", "averaging_period": "8-hour", **aqi_classify("o3", value, "8-hour"),
    }


def _monitor_map(count: int, values: list[float | None] | None = None) -> dict[str, Any]:
    values = values or [0.04 + 0.005 * (i % 8) for i in range(count)]
    rows = [_row(i, 39.4 + 0.1 * i, -75.2 + 0.08 * i, values[i % len(values)]) for i in range(count)]
    return {
        "title": "Ozone", "columns": list(rows[0]), "rows": rows,
        "metadata": {
            "has_coordinates": True,
            "colouring": {
                "method": "aqi_category", "pollutant": "o3", "averaging_period": "8-hour", "unit": "ppm",
                "legend": legend("o3", "8-hour"),
            },
        },
    }


def _polygon(west: float, south: float, east: float, north: float, density: str = "medium") -> dict[str, Any]:
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {"density": density}}


def _polygon_map(features: list[dict[str, Any]], bounds: list[float] | None, points: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "polygon_map", "title": "Smoke", "bounds": bounds, "feature_count": len(features),
        "polygons": [{"handle": "smoke-1", "geojson": {"type": "FeatureCollection", "features": features}}],
    }
    if points is not None:
        payload["overlays"] = {"points": {"handle": "points-1", "points": points}}
    return payload


def _heatmap() -> dict[str, Any]:
    lats = [39.0 + 0.25 * i for i in range(9)]
    lons = [-76.0 + 0.25 * j for j in range(11)]
    return {
        "type": "heatmap", "title": "NO2", "variable": "no2", "units": "molecules/cm^2",
        "lats": lats, "lons": lons, "values": [[float(i + j) if (i + j) % 7 else None for j in range(11)] for i in range(9)],
        "vmin": 0.0, "vmax": 18.0, "bounds": [-76.0, 39.0, -73.5, 41.0],
        "overlays": {"points": {"points": [{"id": "a", "lat": 40.0, "lon": -75.0}]}},
    }


def _timeseries() -> dict[str, Any]:
    times = [f"2026-07-15T{h:02d}:00:00Z" for h in range(24)]
    return {"type": "timeseries", "title": "Ozone", "series": [{"label": "A", "units": "ppm", "times": times, "values": [0.03] * 24}]}


def _profile() -> dict[str, Any]:
    return {
        "type": "profile", "title": "Ozone profile",
        "export": {
            "type": "profile", "variable": "o3", "units": "ppb", "default_axis": "pressure",
            "values": [30.0, 45.0, 60.0], "vertical": {"pressure": {"values": [900.0, 500.0, 100.0], "units": "hPa"}},
        },
    }


def _ranked() -> dict[str, Any]:
    return {
        "type": "ranked", "title": "Ozone", "variable": "ozone", "units": "ug/m3", "values": [90.0, 60.0, 50.0],
        "dates": ["2023-06-07", "2023-06-01", "2023-06-02"],
        "highlighted": [{"date": "2023-06-07", "value": 90.0, "position": 1}], "reference": {"label": "99th percentile", "value": 80.0},
    }


def _image(png: bytes) -> Image.Image:
    return Image.open(io.BytesIO(png))


def _annotations(fig: Figure) -> list[Annotation]:
    return [child for ax in fig.axes for child in ax.get_children() if isinstance(child, Annotation)]


class _EmptyBasemap:
    """Points the basemap at an empty directory, so no test reads real Natural Earth data."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self._env = patch.dict(os.environ, {basemap.NATURAL_EARTH_ENV: self._dir.name})
        self._env.start()
        basemap.reset_cache()

    def tearDown(self) -> None:
        self._env.stop()
        basemap.reset_cache()
        self._dir.cleanup()


class SizeTests(_EmptyBasemap, unittest.IsolatedAsyncioTestCase):
    def test_panel_width(self):
        self.assertEqual(print_figures.panel_width_in(1), print_figures.TEXT_WIDTH_IN)
        self.assertAlmostEqual(print_figures.panel_width_in(2), (6.5 - 0.2) / 2)
        self.assertAlmostEqual(print_figures.panel_width_in(5), (6.5 - 0.2) / 2)

    async def test_every_kind_is_drawn_to_the_pixel_width_at_300_dpi(self):
        payloads = {
            "monitor_map": _monitor_map(5), "polygon_map": _polygon_map([_polygon(-76, 40, -74, 41)], [-76, 40, -74, 41]),
            "heatmap": _heatmap(), "timeseries": _timeseries(), "profile": _profile(), "ranked": _ranked(),
        }
        for kind, payload in payloads.items():
            for width in (print_figures.TEXT_WIDTH_IN, print_figures.panel_width_in(2)):
                with self.subTest(kind=kind, width=width):
                    png = await print_figures.print_png(payload, width_in=width)
                    self.assertIsNotNone(png)
                    assert png is not None
                    image = _image(png)
                    self.assertEqual(image.size[0], round(width * print_figures.PRINT_DPI))
                    self.assertEqual(tuple(round(d) for d in image.info["dpi"]), (300, 300))

    async def test_map_height_stays_within_the_clamp(self):
        tall = _monitor_map(2)
        tall["rows"][0].update(latitude=30.0, longitude=-80.0)
        tall["rows"][1].update(latitude=45.0, longitude=-80.1)
        wide = _polygon_map([_polygon(-120, 40, -70, 41)], [-120, 40, -70, 41])
        for payload in (tall, wide, _monitor_map(8)):
            png = await print_figures.print_png(payload)
            assert png is not None
            width, height = _image(png).size
            self.assertGreaterEqual(height, round(width * print_figures.MIN_HEIGHT_RATIO) - 1)
            self.assertLessEqual(height, round(width * print_figures.MAX_HEIGHT_RATIO) + 1)

    async def test_a_payload_it_cannot_draw_gives_none(self):
        self.assertIsNone(await print_figures.print_png({"title": "Plain", "columns": ["a"], "rows": [{"a": 1}], "metadata": {}}))
        self.assertIsNone(await print_figures.print_png({"type": "scatter"}))
        self.assertIsNone(await print_figures.print_png({"type": "heatmap", "lats": [], "lons": [], "values": []}))


class KindTests(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(print_figures.figure_kind(_heatmap()), "heatmap")
        self.assertEqual(print_figures.figure_kind(_timeseries()), "timeseries")
        self.assertEqual(print_figures.figure_kind(_profile()), "profile")
        self.assertIsNone(print_figures.figure_kind({"type": "profile"}))
        self.assertEqual(print_figures.figure_kind(_ranked()), "ranked")
        self.assertEqual(print_figures.figure_kind(_polygon_map([], None)), "polygon_map")
        self.assertEqual(print_figures.figure_kind(_monitor_map(3)), "monitor_map")
        self.assertIsNone(print_figures.figure_kind({"title": "Summary", "columns": ["a"], "rows": [], "metadata": {"has_coordinates": True}}))
        self.assertIsNone(print_figures.figure_kind({"type": "scatter"}))


class RankedPrintTests(unittest.TestCase):
    def test_the_caption_carries_the_title_and_units_are_printed(self):
        fig = print_figures.draw_figure(_ranked())
        self.assertEqual(fig.axes[0].get_title(), "")
        self.assertEqual(fig.axes[0].get_ylabel(), "ozone (µg/m³)")

    def test_a_panel_dates_several_close_days(self):
        values = [90.0 - i * 0.05 for i in range(1000)]
        payload = {**_ranked(), "values": values, "dates": ["2023-06-07"] * 1000}
        payload["highlighted"] = [{"date": "2023-06-07", "value": values[p - 1], "position": p} for p in (1, 3, 4, 5, 12, 18)]
        fig = print_figures.draw_figure(payload, print_figures.panel_width_in(2))
        self.assertEqual(sum("2023" in a.get_text() for a in _annotations(fig)), 6)


class ExtentTests(unittest.TestCase):
    def test_monitor_map_extent_covers_its_sites_with_a_margin(self):
        payload = _monitor_map(6)
        west, east, south, north = print_figures.map_extent(payload) or (0, 0, 0, 0)
        lats = [r["latitude"] for r in payload["rows"]]
        lons = [r["longitude"] for r in payload["rows"]]
        self.assertLess(west, min(lons))
        self.assertGreater(east, max(lons))
        self.assertLess(south, min(lats))
        self.assertGreater(north, max(lats))

    def test_one_site_still_gets_an_extent(self):
        west, east, south, north = print_figures.map_extent(_monitor_map(1)) or (0, 0, 0, 0)
        self.assertGreaterEqual(east - west, print_figures.MIN_SPAN_DEG)
        self.assertGreaterEqual(north - south, print_figures.MIN_SPAN_DEG)

    def test_a_fire_map_draws_each_colour_and_its_legend(self):
        fires = [{"lat": 40.0 + i / 10, "lon": -75.0, "value": 5.0, "color": c} for i, c in enumerate(["#7f0000", "#e60000"])]
        legend = {"title": "Fires by time", "entries": [{"label": "Under 1 hour", "color": "#7f0000"}]}
        for features in ([], [_polygon(-76, 40, -74, 41)]):
            with self.subTest(smoke=bool(features)):
                payload = _polygon_map(features, [-76, 39, -74, 41], fires)
                payload["overlays"]["points"].update(style="fires", legend=legend)
                fig = print_figures.draw_figure(payload)
                [drawn] = [c for c in fig.axes[0].collections if isinstance(c, PathCollection) and len(c.get_offsets()) == 2]
                self.assertEqual([to_hex(c) for c in drawn.get_facecolors()], ["#7f0000", "#e60000"])
                [key] = fig.legends
                labels = [t.get_text() for t in key.get_texts()]
                self.assertEqual((key.get_title().get_text(), labels[-1]), ("Fires by time", "Under 1 hour"))
                self.assertEqual(len(labels), 1 + bool(features))
                self.assertEqual(print_figures.draw_figure(payload, legend=False).legends, [])
                # Panels of fires keep their own legends.
                self.assertIsNone(print_figures.map_key([payload, payload]))

    def test_polygon_map_uses_bounds_then_points(self):
        framed = print_figures.map_extent(_polygon_map([_polygon(-80, 40, -72, 43)], [-80, 40, -72, 43]))
        assert framed is not None
        self.assertLess(framed[0], -80)
        self.assertGreater(framed[1], -72)
        points = _polygon_map([], None, [{"id": "a", "lat": 35.0, "lon": -100.0}, {"id": "b", "lat": 36.0, "lon": -98.0}])
        framed = print_figures.map_extent(points)
        assert framed is not None
        self.assertTrue(framed[0] < -100 and framed[1] > -98 and framed[2] < 35 and framed[3] > 36)
        self.assertIsNone(print_figures.map_extent(_polygon_map([], None)))

    def test_polygon_map_frames_overlay_points_outside_its_features(self):
        smoke = [-80, 40, -72, 43]
        beside = _polygon_map([_polygon(*smoke)], smoke, [{"id": "a", "lat": 39.0, "lon": -74.5}])
        framed = print_figures.map_extent(beside)
        assert framed is not None
        self.assertLess(framed[2], 39.0)
        self.assertLess(framed[0], -80)

    def test_heatmap_uses_its_bounds(self):
        framed = print_figures.map_extent(_heatmap())
        assert framed is not None
        self.assertTrue(framed[0] < -76 and framed[1] > -73.5 and framed[2] < 39 and framed[3] > 41)

    def test_non_maps_have_no_extent(self):
        self.assertIsNone(print_figures.map_extent(_timeseries()))
        self.assertIsNone(print_figures.map_extent(_profile()))

    def test_map_bounds_are_what_a_map_shows_with_no_margin(self):
        payload = _monitor_map(3)
        lats = [r["latitude"] for r in payload["rows"]]
        lons = [r["longitude"] for r in payload["rows"]]
        self.assertEqual(print_figures.map_bounds(payload), (min(lons), max(lons), min(lats), max(lats)))
        beside = _polygon_map([_polygon(-80, 40, -72, 43)], [-80, 40, -72, 43], [{"id": "a", "lat": 39.0, "lon": -74.5}])
        self.assertEqual(print_figures.map_bounds(beside), (-80, -72, 39.0, 43))
        self.assertIsNone(print_figures.map_bounds(_timeseries()))

    def test_with_an_area_the_extent_covers_the_area_and_every_site(self):
        # New Jersey, as the area handle records it, and one site in its north.
        area = (-75.56, -73.89, 38.93, 41.36)
        one = _monitor_map(1)
        one["rows"][0].update(latitude=40.9, longitude=-74.0)
        outside = _monitor_map(1)
        outside["rows"][0].update(latitude=41.6, longitude=-73.7)
        for payloads in ([one], [one, outside]):
            west, east, south, north = print_figures.shared_extent(payloads, area) or (0, 0, 0, 0)
            self.assertTrue(west < -75.56 and east > -73.89 and south < 38.93 and north > 41.36)
            self.assertLess(south, 39.0)  # South Jersey is not cut off
        west, east, south, north = print_figures.shared_extent([one, outside], area) or (0, 0, 0, 0)
        self.assertTrue(north > 41.6 and east > -73.7)
        # The margin is small: no more than a few tenths of a degree past the area north and south.
        self.assertLess(38.93 - print_figures.shared_extent([one], area)[2], 0.5)  # type: ignore[index]

    def test_shared_extent_is_the_union(self):
        first = _polygon_map([_polygon(-80, 40, -78, 41)], [-80, 40, -78, 41])
        second = _polygon_map([_polygon(-74, 42, -72, 43)], [-74, 42, -72, 43])
        shared = print_figures.shared_extent([first, second, _timeseries()])
        assert shared is not None
        for one in (print_figures.map_extent(first), print_figures.map_extent(second)):
            assert one is not None
            self.assertLessEqual(shared[0], one[0])
            self.assertGreaterEqual(shared[1], one[1])
            self.assertLessEqual(shared[2], one[2])
            self.assertGreaterEqual(shared[3], one[3])
        self.assertIsNone(print_figures.shared_extent([_timeseries()]))


class MonitorMapTests(_EmptyBasemap, unittest.TestCase):
    def test_few_sites_are_labelled_by_name(self):
        fig = print_figures.draw_figure(_monitor_map(print_figures.MAX_LABELLED_SITES))
        assert fig is not None
        labels = sorted(a.get_text() for a in _annotations(fig))
        self.assertEqual(labels, sorted(f"Site {i}" for i in range(print_figures.MAX_LABELLED_SITES)))

    def test_a_site_without_a_name_is_labelled_by_its_id(self):
        payload = _monitor_map(2)
        payload["rows"][1]["local_site_name"] = None
        fig = print_figures.draw_figure(payload)
        assert fig is not None
        self.assertEqual(sorted(a.get_text() for a in _annotations(fig)), ["34-001-0001", "Site 0"])

    def test_labels_of_close_sites_do_not_overlap(self):
        payload = _monitor_map(4)
        # Four sites a few kilometres apart, so labels all to the upper right would collide.
        for index, row in enumerate(payload["rows"]):
            row.update(latitude=40.0 + 0.03 * (index % 2), longitude=-74.5 + 0.03 * (index // 2), local_site_name=f"Station {index}")
        fig = print_figures.draw_figure(payload, extent=(-75.5, -73.5, 39.2, 40.8))
        assert fig is not None
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        boxes = [a.get_window_extent(renderer) for a in _annotations(fig)]
        self.assertEqual(len(boxes), 4)
        for i, first in enumerate(boxes):
            for second in boxes[i + 1:]:
                self.assertFalse(first.overlaps(second), (first, second))

    def test_many_sites_are_not_labelled(self):
        fig = print_figures.draw_figure(_monitor_map(print_figures.MAX_LABELLED_SITES + 1))
        assert fig is not None
        self.assertEqual(_annotations(fig), [])

    def test_a_panel_labels_fewer_sites(self):
        width = print_figures.panel_width_in(2)
        few = print_figures.draw_figure(_monitor_map(print_figures.MAX_PANEL_LABELLED_SITES), width)
        many = print_figures.draw_figure(_monitor_map(print_figures.MAX_PANEL_LABELLED_SITES + 1), width)
        assert few is not None and many is not None
        self.assertEqual(len(_annotations(few)), print_figures.MAX_PANEL_LABELLED_SITES)
        self.assertEqual(_annotations(many), [])

    def test_legend_lists_only_the_categories_shown_with_its_title(self):
        # 0.040 to 0.055 ppm: Good and Moderate.
        fig = print_figures.draw_figure(_monitor_map(4))
        assert fig is not None
        (key,) = fig.legends
        labels = [t.get_text() for t in key.get_texts()]
        self.assertEqual([label.split(" (")[0] for label in labels], ["Good", "Moderate"])
        self.assertEqual(labels[0], "Good (0.000–0.054)")
        self.assertEqual(key.get_title().get_text(), "Ozone 8-hour AQI category (ppm)")

    def test_beyond_and_no_value_are_shown_only_when_used(self):
        fig = print_figures.draw_figure(_monitor_map(3, [0.05, 0.25, None]))
        assert fig is not None
        labels = [t.get_text().split(" (")[0] for t in fig.legends[0].get_texts()]
        self.assertEqual(labels, ["Good", BEYOND_LABEL, "No value"])

    def test_panel_legend_names_categories_without_ranges(self):
        fig = print_figures.draw_figure(_monitor_map(4), print_figures.panel_width_in(2))
        assert fig is not None
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()], ["Good", "Moderate"])

    def test_without_its_legend_a_map_draws_none(self):
        for payload in (_monitor_map(4), _polygon_map([_polygon(-80, 40, -76, 42, "light")], [-80, 40, -76, 42])):
            fig = print_figures.draw_figure(payload, print_figures.panel_width_in(2), legend=False)
            assert fig is not None
            self.assertEqual(fig.legends, [])

    def test_given_extent_replaces_its_own(self):
        extent = (-90.0, -70.0, 30.0, 45.0)
        fig = print_figures.draw_figure(_monitor_map(3), extent=extent)
        assert fig is not None
        west, east, south, north = fig.axes[0].get_extent(crs=ccrs.PlateCarree())
        self.assertLessEqual(west, -89.9)
        self.assertGreaterEqual(east, -70.1)


class MapKeyTests(_EmptyBasemap, unittest.IsolatedAsyncioTestCase):
    def test_a_key_lists_the_categories_any_panel_shows_with_ranges(self):
        good = _monitor_map(2, [0.04])
        unhealthy = _monitor_map(2, [0.09, None])
        key = print_figures.map_key([good, unhealthy])
        assert key is not None
        self.assertEqual(key["type"], print_figures.KEY_TYPE)
        self.assertEqual(key["title"], "Ozone 8-hour AQI category (ppm)")
        labels = [e["label"].split(" (")[0] for e in key["entries"]]
        self.assertEqual(labels, ["Good", "Unhealthy", "No value"])
        self.assertEqual(key["entries"][0]["label"], "Good (0.000–0.054)")

    def test_no_key_for_other_figures(self):
        pm = _monitor_map(2)
        pm["metadata"]["colouring"] = {**pm["metadata"]["colouring"], "pollutant": "pm25", "averaging_period": "24-hour"}
        self.assertIsNone(print_figures.map_key([_monitor_map(2), pm]))
        self.assertIsNone(print_figures.map_key([_heatmap(), _heatmap()]))
        self.assertIsNone(print_figures.map_key([_monitor_map(2), _heatmap()]))
        empty = _monitor_map(1)
        empty["rows"] = []
        self.assertIsNone(print_figures.map_key([empty, empty]))

    def test_a_smoke_key_lists_the_densities_any_panel_shows(self):
        light = _polygon_map([_polygon(-80, 40, -76, 42, "light")], [-80, 40, -76, 42])
        heavy = _polygon_map([_polygon(-80, 40, -76, 42, "heavy")], [-80, 40, -76, 42])
        key = print_figures.map_key([light, heavy])
        assert key is not None
        self.assertEqual([e["label"] for e in key["entries"]], ["Light smoke", "Heavy smoke"])

    def test_a_smoke_key_lists_smoke_of_no_given_density_in_a_panel_of_its_own(self):
        unknown = _polygon_map([_polygon(-80, 40, -76, 42, "unknown")], [-80, 40, -76, 42])
        heavy = _polygon_map([_polygon(-80, 40, -76, 42, "heavy")], [-80, 40, -76, 42])
        key = print_figures.map_key([unknown, heavy])
        assert key is not None
        self.assertEqual({e["density"] for e in key["entries"]}, {"unknown", "heavy"})
        self.assertIsNone(print_figures.map_key([unknown, unknown]))

    async def test_a_key_is_drawn_as_a_legend_alone_at_the_text_width(self):
        key = print_figures.map_key([_monitor_map(2, [0.04]), _monitor_map(2, [0.09])])
        assert key is not None
        fig = print_figures.draw_figure(key)
        assert fig is not None
        self.assertEqual(fig.axes, [])
        self.assertEqual([t.get_text().split(" (")[0] for t in fig.legends[0].get_texts()], ["Good", "Unhealthy"])
        png = await print_figures.print_png(key)
        assert png is not None
        width, height = _image(png).size
        self.assertEqual(width, round(print_figures.TEXT_WIDTH_IN * print_figures.PRINT_DPI))
        self.assertLess(height, width / 4)


class PolygonMapTests(_EmptyBasemap, unittest.TestCase):
    def test_features_and_points_are_drawn_with_a_density_key(self):
        payload = _polygon_map(
            [_polygon(-80, 40, -76, 42, "light"), _polygon(-79, 40.5, -77, 41.5, "heavy")], [-80, 40, -76, 42],
            [{"id": "a", "lat": 41.0, "lon": -78.0}],
        )
        fig = print_figures.draw_figure(payload)
        assert fig is not None
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()], ["Light smoke", "Heavy smoke"])
        scatters = [c for c in fig.axes[0].collections if isinstance(c, PathCollection)]
        self.assertEqual(len(scatters), 1)  # the overlay points

    def test_overlapping_smoke_is_merged_by_density_and_heavier_smoke_hides_lighter(self):
        features = [
            _polygon(-80, 40, -76, 42, "light"), _polygon(-80, 40, -76, 42, "light"),
            _polygon(-80, 40, -76, 42, "heavy"), _polygon(-79, 40.5, -77, 41.5, "medium"),
        ]
        payload = _polygon_map(features, [-80, 40, -76, 42])

        geometries = [g for g, _ in print_figures._features(payload["polygons"])]
        layers = print_figures._smoke_layers(print_figures._features(payload["polygons"]))
        fig = print_figures.draw_figure(payload)

        self.assertEqual([d for d, _ in layers], ["heavy"])
        self.assertAlmostEqual(layers[0][1].area, geometries[0].area)
        assert fig is not None
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()], ["Heavy smoke"])

    def test_lighter_smoke_outside_heavier_smoke_keeps_only_its_own_part(self):
        features = [_polygon(-80, 40, -76, 42, "light"), _polygon(-80, 40, -78, 42, "heavy")]

        layers = dict(print_figures._smoke_layers(print_figures._features(_polygon_map(features, None)["polygons"])))

        self.assertEqual(list(layers), ["light", "heavy"])
        self.assertAlmostEqual(layers["light"].area, layers["heavy"].area)
        self.assertFalse(layers["light"].intersects(layers["heavy"].buffer(-0.01)))

    def test_points_alone_are_framed_and_drawn(self):
        fig = print_figures.draw_figure(_polygon_map([], None, [{"id": "a", "lat": 41.0, "lon": -78.0}]))
        assert fig is not None
        self.assertEqual(fig.legends, [])

    def test_empty_map_is_none_unless_given_an_extent(self):
        self.assertIsNone(print_figures.draw_figure(_polygon_map([], None)))
        self.assertIsNotNone(print_figures.draw_figure(_polygon_map([], None), extent=(-80.0, -70.0, 38.0, 44.0)))


class HeatmapTests(_EmptyBasemap, unittest.TestCase):
    def test_heatmap_draws_a_mesh_and_a_colorbar_labelled_with_units(self):
        fig = print_figures.draw_figure(_heatmap())
        assert fig is not None
        self.assertEqual(len(fig.axes), 2)
        colorbar_axes = fig.axes[1]
        self.assertEqual(colorbar_axes.get_xlabel(), "molecules/cm²")

    def test_a_ragged_grid_is_not_drawn(self):
        payload = _heatmap()
        payload["values"] = payload["values"][:-1]
        self.assertIsNone(print_figures.draw_figure(payload))


class TimeseriesTests(unittest.TestCase):
    @staticmethod
    def daily(lines: int, days: int = 3) -> dict[str, Any]:
        times = [f"2023-06-{6 + d:02d}T00:00:00Z" for d in range(days)]
        series = [{"label": f"34-001-{i:04d}", "units": "ug/m3", "times": times, "values": [30.0 + i] * days}
                  for i in range(lines)]
        return {"type": "timeseries", "title": "PM2.5", "series": series}

    def test_daily_values_get_day_ticks_and_the_year_in_the_axis_label(self):
        fig = print_figures.draw_figure(self.daily(2))
        assert fig is not None
        ax = fig.axes[0]
        FigureCanvasAgg(fig).draw()

        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["Jun 6", "Jun 7", "Jun 8"])
        self.assertEqual(ax.get_xlabel(), "Date, 2023")
        self.assertEqual(ax.get_ylabel(), "µg/m³")
        self.assertIsNotNone(ax.get_legend())

    def test_hourly_values_keep_their_time_axis(self):
        fig = print_figures.draw_figure(_timeseries())
        assert fig is not None
        self.assertEqual(fig.axes[0].get_xlabel(), "Time (UTC)")

    def test_many_lines_put_the_key_below_the_plot(self):
        few, many = print_figures.draw_figure(self.daily(4)), print_figures.draw_figure(self.daily(10))
        assert few is not None and many is not None

        self.assertIsNotNone(few.axes[0].get_legend())
        self.assertEqual(few.legends, [])
        self.assertIsNone(many.axes[0].get_legend())
        self.assertEqual(len(many.legends[0].get_texts()), 10)
        self.assertGreater(many.get_size_inches()[1], few.get_size_inches()[1])


class BasemapTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self._env = patch.dict(os.environ, {basemap.NATURAL_EARTH_ENV: self._dir.name})
        self._env.start()
        basemap.reset_cache()

    def tearDown(self) -> None:
        self._env.stop()
        basemap.reset_cache()
        self._dir.cleanup()

    def _write_states(self) -> None:
        folder = Path(self._dir.name) / "cultural"
        folder.mkdir()
        with shapefile.Writer(str(folder / "ne_10m_admin_1_states_provinces_lakes"), shapeType=shapefile.POLYGON) as writer:
            writer.field("name", "C")
            writer.poly([[[-76.0, 39.0], [-76.0, 41.0], [-74.0, 41.0], [-74.0, 39.0], [-76.0, 39.0]]])
            writer.record("Somewhere")

    def _axes(self) -> Any:
        fig = Figure(figsize=(4, 3))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent((-78.0, -72.0, 38.0, 42.0), crs=ccrs.PlateCarree())
        return ax

    def test_a_layer_on_disk_is_drawn(self):
        self._write_states()
        self.assertEqual(basemap.basemap_layers(), ("states",))
        ax = self._axes()
        before = len(ax.get_children())
        self.assertTrue(basemap.draw_basemap(ax, (-78.0, -72.0, 38.0, 42.0)))
        self.assertGreater(len(ax.get_children()), before)

    def test_a_layer_far_from_the_extent_draws_nothing(self):
        self._write_states()
        self.assertFalse(basemap.draw_basemap(self._axes(), (10.0, 12.0, 50.0, 52.0)))

    def test_an_empty_directory_draws_nothing_and_maps_still_draw(self):
        self.assertEqual(basemap.basemap_layers(), ())
        self.assertFalse(basemap.draw_basemap(self._axes(), (-78.0, -72.0, 38.0, 42.0)))
        self.assertIsNotNone(print_figures.draw_figure(_monitor_map(3)))


if __name__ == "__main__":
    unittest.main()
