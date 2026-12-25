"""render.polygon_map on the framework fakes: payload, storage, empty maps and refusals."""
import datetime
import unittest
from typing import Any
from unittest.mock import patch

import pandas as pd

from tests.test_harness_render import NJ, RenderCase, points
from tta_backend.domain.charts import fires
from tta_backend.harness.capabilities.render import polygon_map
from tta_backend.harness.handles.model import Period
from tta_backend.harness.trace import FailureCategory


def plume(*corners: tuple[float, float], density: str = "light") -> dict[str, Any]:
    ring = [list(c) for c in corners] + [list(corners[0])]
    return {"type": "Feature", "properties": {"density": density}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def collection(*features: dict[str, Any]) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": list(features)}


class PolygonMapTests(RenderCase):
    async def test_a_chart_is_stored_and_emitted_with_its_sources(self):
        smoke = await self.seed(
            "polygons", collection(plume((-75, 39), (-74, 39), (-74, 40)), plume((-73, 41), (-72, 41), (-72, 42))),
            product="NOAA HMS",
        )
        result = await invoke_map(self, {"polygons": [smoke.id], "title": "Smoke"})

        self.assertEqual(result.status, "done")
        payload = self.assert_stored_and_emitted(result)
        self.assertEqual(payload["type"], "polygon_map")
        self.assertEqual(payload["title"], "Smoke")
        self.assertEqual(payload["bounds"], [-75.0, 39.0, -72.0, 42.0])
        self.assertEqual(payload["polygons"][0]["handle"], smoke.id)
        self.assertEqual(len(payload["polygons"][0]["geojson"]["features"]), 2)
        self.assertEqual(payload["metadata"]["source_handles"], [smoke.id])
        self.assertEqual(payload["provenance"]["source_handles"], [smoke.id])
        self.assertEqual(payload["export"]["source_handles"], [smoke.id])
        self.assertEqual(result.values["features"], 2)
        self.assertEqual(result.summary["render_type"], "polygon_map")
        self.assertIn("2 feature", result.method or "")

    async def test_several_polygons_handles_share_one_map(self):
        a = await self.seed("polygons", collection(plume((-75, 39), (-74, 39), (-74, 40))))
        b = await self.seed("polygons", collection(plume((-80, 35), (-79, 35), (-79, 36), density="heavy")))
        result = await invoke_map(self, {"polygons": [a.id, b.id]})
        payload = self.assert_stored_and_emitted(result)
        self.assertEqual([p["handle"] for p in payload["polygons"]], [a.id, b.id])
        self.assertEqual(payload["bounds"], [-80.0, 35.0, -74.0, 40.0])
        self.assertEqual(payload["metadata"]["source_handles"], [a.id, b.id])
        self.assertEqual(result.values["features"], 2)
        self.assertEqual(result.values["handles"], 2)

    async def test_an_untitled_map_is_named_for_what_where_and_when(self):
        smoke = await self.seed(
            "polygons", collection(plume((-75, 39), (-74, 39), (-74, 40))), product="NOAA HMS smoke",
            region="North America (whole HMS product)", period=Period(start="2023-06-07", end="2023-06-07"),
        )
        payload = self.assert_stored_and_emitted(await invoke_map(self, {"polygons": [smoke.id]}))
        self.assertEqual(payload["title"], "NOAA HMS smoke over North America (whole HMS product), 2023-06-07")
        bare = await self.seed("polygons", collection())
        untitled = await invoke_map(self, {"polygons": [bare.id]})
        self.assertEqual(self.artifacts.stored[untitled.charts[0]]["title"], "Polygon map")

    async def test_no_polygons_is_an_empty_map_with_a_disclosure(self):
        empty = await self.seed("polygons", collection())
        result = await invoke_map(self, {"polygons": [empty.id]})
        self.assertEqual(result.status, "done")
        payload = self.assert_stored_and_emitted(result)
        self.assertIsNone(payload["bounds"])
        self.assertEqual(result.values["features"], 0)
        self.assertIn(polygon_map.NO_POLYGONS, result.disclosures)

    async def test_wrong_handle_kinds_are_refused(self):
        monitors = await self.seed_points(points([0.05, 0.06, 0.07]))
        failure = await self.failure(polygon_map.render_polygon_map, {"polygons": [monitors.id]})
        self.assertEqual(failure.category, FailureCategory.BAD_INPUT)
        smoke = await self.seed("polygons", collection())
        failure = await self.failure(polygon_map.render_polygon_map, {"polygons": [smoke.id], "points": smoke.id})
        self.assertEqual(failure.category, FailureCategory.BAD_INPUT)
        self.assertEqual(self.artifacts.stored, {})

    async def test_points_are_carried_as_an_overlay(self):
        smoke = await self.seed("polygons", collection(plume((-75, 39), (-74, 39), (-74, 40))))
        monitors = await self.seed_points(points([0.05, None, 0.07]))
        result = await invoke_map(self, {"polygons": [smoke.id], "points": monitors.id})
        payload = self.assert_stored_and_emitted(result)
        overlay = payload["overlays"]["points"]
        self.assertEqual(overlay["handle"], monitors.id)
        self.assertEqual([p["id"] for p in overlay["points"]], ["34-001-0000", "34-001-0001", "34-001-0002"])
        self.assertEqual(overlay["points"][0]["value"], 0.05)
        self.assertEqual(payload["metadata"]["source_handles"], [smoke.id, monitors.id])
        self.assertEqual(result.values["overlay_points"], 3)

    async def test_the_step_is_traced(self):
        smoke = await self.seed("polygons", collection())
        result = await invoke_map(self, {"polygons": [smoke.id]})
        [entry] = await self.entries()
        self.assertEqual((entry.capability, entry.status), ("render.polygon_map", "done"))
        self.assertEqual(entry.result["charts"], list(result.charts))


class FireLayerTests(RenderCase):
    """Fire detections, coloured by time before the end of their period or by radiative power."""

    HOURS = {0.5: 0, 1: 1, 2.9: 1, 3: 2, 6: 3, 12: 4, 24: 5, 30: 5}

    async def fires(self, hours: list[float], values: list[float | None] | None = None, end: str = "2024-06-30", start: str | None = None) -> Any:
        # The records are made at the run's clock, after the period's end, so its last midnight is the reference.
        reference = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        return await self.seed(
            "points",
            pd.DataFrame({
                "id": [f"f{i}" for i in range(len(hours))], "name": "Detection", "lat": 40.0,
                "lon": [-75 + i / 1000 for i in range(len(hours))], "value": values or [5.0] * len(hours),
                "time": [reference - pd.Timedelta(hours=h) for h in hours], "confidence": "nominal",
            }),
            quantity="fire_radiative_power", unit="MW", product="NASA FIRMS active fires", region=NJ,
            period=Period(start=start or end, end=end),
        )

    async def test_time_bins_count_back_from_the_end_of_the_period(self):
        handle = await self.fires(list(self.HOURS))
        result = await invoke_map(self, {"points": handle.id})
        payload = self.assert_stored_and_emitted(result)
        layer = payload["overlays"]["points"]
        by_age = {hours: self.HOURS[hours] for hours in sorted(self.HOURS, reverse=True)}
        # The newest are last, so they are drawn on top.
        self.assertEqual([p["color"] for p in layer["points"]], [fires.TIME_BINS[i][2] for i in by_age.values()])
        self.assertEqual((layer["style"], layer["legend"]["title"]), ("fires", "Fires by time before 2024-07-01 00:00 UTC"))
        self.assertEqual(len(layer["legend"]["entries"]), 6)
        self.assertEqual(payload["bounds"], NJ["bounds"])
        self.assertEqual(payload["title"], "NASA FIRMS active fires over New Jersey, 2024-06-30")
        self.assertTrue(any("2024-07-01 00:00 UTC" in d for d in result.disclosures))

    async def test_a_period_of_days_is_coloured_by_date(self):
        # 744 hours is 31 days, so the first is on 2024-05-31 and the last on 2024-06-30.
        handle = await self.fires([1, 744], start="2024-05-31")
        result = await invoke_map(self, {"points": handle.id})
        layer = self.assert_stored_and_emitted(result)["overlays"]["points"]
        self.assertEqual([p["color"] for p in layer["points"]], [fires.TIME_BINS[-1][2], fires.TIME_BINS[0][2]])
        self.assertEqual(layer["legend"]["title"], "Fires by date (UTC)")
        self.assertEqual([e["label"] for e in layer["legend"]["entries"]],
                         ["May 31 to Jun 4", "Jun 5 to 9", "Jun 10 to 15", "Jun 16 to 20", "Jun 21 to 25", "Jun 26 to 30"])
        self.assertFalse(any("count back" in d for d in result.disclosures))

    def test_date_spans_cover_every_day_once(self):
        self.assertEqual(fires.date_spans("2024-06-30", "2024-06-30"), ())
        self.assertEqual([s.label for s in fires.date_spans("2024-06-29", "2024-07-01")], ["Jun 29", "Jun 30", "Jul 1"])
        for days in range(2, 32):
            end = datetime.date(2024, 1, 1) + datetime.timedelta(days=days - 1)
            spans = fires.date_spans("2024-01-01", end.isoformat())
            self.assertEqual((spans[0].first, spans[-1].last), (datetime.date(2024, 1, 1), end))
            self.assertEqual(sum((s.last - s.first).days + 1 for s in spans), days)
            self.assertEqual(len({s.color for s in spans}), len(spans))

    def test_the_reference_is_never_after_the_detections_were_retrieved(self):
        made = datetime.datetime(2024, 6, 30, 9, tzinfo=datetime.UTC)
        self.assertEqual(fires.reference_time("2024-06-30", made), made)
        self.assertEqual(fires.reference_time("2024-06-29", made), datetime.datetime(2024, 6, 30, tzinfo=datetime.UTC))
        self.assertEqual(fires.reference_time(None, made), made)

    async def test_by_radiative_power_the_strongest_are_on_top_and_missing_is_grey(self):
        handle = await self.fires([1] * 4, [600.0, None, 10.0, 9.9])
        payload = self.assert_stored_and_emitted(await invoke_map(self, {"points": handle.id, "fire_color": "frp"}))
        layer = payload["overlays"]["points"]
        self.assertEqual([p["value"] for p in layer["points"]], [None, 9.9, 10.0, 600.0])
        self.assertEqual([p["color"] for p in layer["points"]],
                         [fires.NO_FRP[1], fires.FRP_BINS[0][2], fires.FRP_BINS[1][2], fires.FRP_BINS[4][2]])
        self.assertEqual(layer["legend"]["entries"][-1]["label"], "FRP not given")

    async def test_too_many_to_draw_keeps_the_strongest_and_says_so(self):
        handle = await self.fires([1] * 5, [1.0, 5.0, 3.0, 4.0, 2.0])
        with patch.object(fires, "MAX_DRAWN", 2):
            result = await invoke_map(self, {"points": handle.id})
        drawn = self.artifacts.stored[result.charts[0]]["overlays"]["points"]["points"]
        self.assertEqual(sorted(p["value"] for p in drawn), [4.0, 5.0])
        self.assertIn("Of 5 fire detections, the map draws the 2 with the highest radiative power.", result.disclosures)

    async def test_smoke_and_fires_share_a_map_named_for_both(self):
        smoke = await self.seed("polygons", collection(plume((-75, 39), (-74, 39), (-74, 40))), product="NOAA HMS smoke", region=NJ)
        handle = await self.fires([2.0])
        payload = self.assert_stored_and_emitted(await invoke_map(self, {"polygons": [smoke.id], "points": handle.id}))
        self.assertEqual(payload["title"], "NOAA HMS smoke and NASA FIRMS active fires over New Jersey")
        self.assertEqual([s["kind"] for s in payload["provenance"]["sources"]], ["polygons", "points"])

    async def test_a_small_plume_does_not_push_the_fires_out_of_frame(self):
        smoke = await self.seed("polygons", collection(plume((-74.6, 40.9), (-74.5, 40.9), (-74.5, 41))), region=NJ)
        handle = await self.fires([2.0])
        payload = self.assert_stored_and_emitted(await invoke_map(self, {"polygons": [smoke.id], "points": handle.id}))
        west, south, east, north = payload["bounds"]
        self.assertTrue(west <= NJ["bounds"][0] and south <= NJ["bounds"][1])
        self.assertTrue(east >= NJ["bounds"][2] and north >= NJ["bounds"][3])

    async def test_points_alone_with_no_recorded_box_are_framed_and_named(self):
        handle = await self.seed(
            "points", points(), quantity=None, product="EPA AQS", region={"point": [40.0, -75.0]},
        )
        payload = self.assert_stored_and_emitted(await invoke_map(self, {"points": handle.id}))
        west, south, east, north = payload["bounds"]
        for point in payload["overlays"]["points"]["points"]:
            self.assertTrue(west < point["lon"] < east and south < point["lat"] < north)
        self.assertEqual(payload["title"], "EPA AQS")

    async def test_a_map_of_nothing_is_refused(self):
        failure = await self.failure(polygon_map.render_polygon_map, {})
        self.assertEqual(failure.result, {"refusal": "no_layers"})


async def invoke_map(case: RenderCase, params: dict[str, Any]) -> Any:
    from tta_backend.harness.capabilities import invoke

    return await invoke(case.env, polygon_map.render_polygon_map, params)


if __name__ == "__main__":
    unittest.main()
