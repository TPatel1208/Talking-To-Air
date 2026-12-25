"""The fire detections capability on the FIRMS fake: clipping, filters, disclosures, failures and token limits."""
import dataclasses
import datetime
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pandas as pd

from tests.firms_fixture import FILES, KEY, NOW, FakeFirms, text
from tests.test_harness_sources_monitors import daily_row
from tests.test_harness_workflow_packs_run import AQS_SECRET, SITE_A, PackRun, step
from tta_backend.datasets.registry import load_registry
from tta_backend.domain.fires import firms
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.capabilities.render import polygon_map
from tta_backend.harness.capabilities.sources import fires
from tta_backend.harness.handles import Descriptor, HandleRecord
from tta_backend.harness.knowledge import load_notes
from tta_backend.harness.run_context import RunEnv
from tta_backend.harness.specialists.tools import result_view, tool_schema
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.testing import FixedClock, MemoryArtifacts, StaticCredentials, make_run_context, make_run_env
from tta_backend.harness.trace import FailureCategory, StepFailure
from tta_backend.harness.workflows.loader import load_packs

PACKS = Path(__file__).resolve().parent.parent / "packs"
DAY = {"start": "2026-11-26", "end": "2026-11-26"}
PA = (-80.6, 39.7, -74.6, 42.3)


def tokens(value: Any) -> float:
    return len(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))) / 4


class FiresCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        firms.reset_request_state()
        self.addCleanup(firms.reset_request_state)
        self.api = FakeFirms()
        self.capability = fires.make_detections(self.api.transport, retry_delays=(0.0, 0.0))
        self.stores = memory_stores()
        self.artifacts = MemoryArtifacts()
        self.env = await self.make_env({"firms": KEY})

    async def make_env(self, secrets: dict[str, str]) -> RunEnv:
        context = make_run_context(
            stores=self.stores, credentials=StaticCredentials(secrets), clock=FixedClock(NOW), artifacts=self.artifacts,
        )
        return await make_run_env(self._tmp.name, context=context)

    async def area(self, corners: list[tuple[float, float]] | None = None, bounds: tuple[float, ...] = PA) -> HandleRecord:
        west, south, east, north = bounds
        ring = [list(c) for c in corners or [(west, south), (east, south), (east, north), (west, north)]]
        geometry = {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}
        return await self.env.resolver.mint(
            user_id=self.env.context.identity.user_id, conversation_id="conv-1", kind="polygons",
            data={"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geometry, "properties": {}}]},
            descriptor=Descriptor(summary="Pennsylvania", region={"name": "Pennsylvania", "bounds": list(bounds)}),
            operation="sources.areas.resolve", created_at=NOW,
        )

    async def call(self, **params: Any) -> Any:
        if "area" not in params and "lat" not in params:
            params["area"] = (await self.area()).id
        return await invoke(self.env, self.capability, {**DAY, **params})

    async def failure(self, **params: Any) -> StepFailure:
        with self.assertRaises(StepFailure) as caught:
            await self.call(**params)
        return caught.exception

    async def frame(self, result: Any) -> pd.DataFrame:
        return await self.env.resolver.open("user-a", result.handle, "points")


class DetectionTests(FiresCase):
    async def test_detections_are_points_with_the_documented_columns(self):
        result = await self.call()
        frame = await self.frame(result)
        self.assertEqual(list(frame.columns), list(firms.COLUMNS))
        self.assertEqual(str(frame["time"].dtype.tz), "UTC")
        self.assertTrue(frame["id"].is_unique)
        record = await self.env.resolver.get("user-a", result.handle)
        d = record.descriptor
        self.assertEqual((record.kind, d.quantity, d.unit, d.product),
                         ("points", "fire_radiative_power", "MW", "NASA FIRMS active fires"))
        self.assertEqual((d.period.start, d.period.end, d.region["name"]), ("2026-11-26", "2026-11-26", "Pennsylvania"))
        self.assertIn("(VIIRS_NOAA20_NRT, VIIRS_NOAA21_NRT, MODIS_NRT), giving 10 detection(s)", result.method)

    async def test_the_summary_keeps_satellites_apart(self):
        summary = (await self.call()).summary
        self.assertEqual((summary["detections"], summary["max_frp"]), (10, 25.3))
        self.assertEqual(summary["by_confidence"], {"low": 3, "nominal": 4, "high": 3})
        self.assertEqual(summary["by_satellite"]["NOAA-20"], {"detections": 4, "frp_sum": 33.1})
        self.assertNotIn("frp_sum", summary)
        self.assertEqual((summary["first"], summary["last"]), ("2026-11-26T06:42Z", "2026-11-26T18:24Z"))
        self.assertEqual([c["detections"] for c in summary["top_clusters"]], [8, 2])

    async def test_only_detections_inside_the_boundary_are_kept(self):
        # A triangle whose box holds every detection and whose shape leaves out the one in the south-west.
        area = await self.area([(-74.6, 39.7), (-74.6, 42.3), (-80.6, 42.3)])
        self.assertEqual((await self.call(area=area.id)).summary["detections"], 8)

    async def test_around_a_point(self):
        result = await self.call(lat=41.2, lon=-77.5, radius_km=5)
        self.assertEqual(result.summary["detections"], 8)
        [_, box, *_] = self.api.paths[-1]
        west, south, east, north = (float(v) for v in box.split(","))
        self.assertTrue(west < -77.55 and east > -77.45 and south < 41.16 and north > 41.24)
        failure = await self.failure(lat=10, lon=179.9, radius_km=50)
        self.assertEqual(failure.category, FailureCategory.BAD_INPUT)

    async def test_an_area_can_be_searched_around(self):
        # The box ends about 17 km west of the cluster at 41.2, -77.5.
        area = await self.area(bounds=(-78.5, 41.0, -77.7, 41.4))
        self.assertEqual((await self.call(area=area.id)).summary["detections"], 0)
        near = await self.call(area=area.id, nearby_km=30)
        self.assertEqual(near.summary["detections"], 8)
        self.assertEqual(near.values["area_name"], "the area within 30 km of Pennsylvania")
        self.assertEqual((await self.call(area=area.id, nearby_km=5)).summary["detections"], 0)

    async def test_days_past_the_data_are_not_read(self):
        self.assertEqual((await self.call()).values["unread_days"], [])
        late = await self.call(start="2026-11-26", end="2026-11-30")
        self.assertIn("2026-11-30", late.values["unread_days"])

    async def test_an_area_that_is_a_point_is_searched_around(self):
        one = (await self.frame(await self.call())).iloc[0]
        lat, lon = float(one["lat"]) + 0.1, float(one["lon"])
        half = 0.01
        area = await self.env.resolver.mint(
            user_id=self.env.context.identity.user_id, conversation_id="conv-1", kind="polygons",
            data={"type": "FeatureCollection", "features": []},
            descriptor=Descriptor(summary="A point", region={
                "name": "Camp", "bounds": [lon - half, lat - half, lon + half, lat + half], "region_type": "point",
            }),
            operation="sources.areas.resolve", created_at=NOW,
        )
        result = await self.call(area=area.id)
        self.assertIn(one["id"], set((await self.frame(result))["id"]))
        self.assertEqual(result.values["area_name"], "the area within 50 km of Camp")
        near = await self.call(area=area.id, radius_km=1)
        self.assertEqual(near.summary["detections"], 0)

    async def test_sensors_and_confidence_narrow_it(self):
        result = await self.call(sensors=["modis"], min_confidence="high")
        self.assertEqual((result.summary["detections"], result.values["sources"]), (1, ["MODIS_NRT"]))
        self.assertEqual((await self.call(min_confidence="nominal")).summary["by_confidence"], {"nominal": 4, "high": 3})

    async def test_static_sources_are_left_out_unless_asked_for(self):
        past = {"start": "2024-07-10", "end": "2024-07-10", "sensors": ["viirs"]}
        self.api.answers["VIIRS_NOAA20_SP"] = (200, text("viirs_sp.csv").splitlines()[0])
        left_out = await self.call(**past)
        self.assertEqual(left_out.summary["detections"], 1)
        self.assertIn(fires.STATIC_OUT.format(static=1, offshore=0), left_out.disclosures)
        kept = await self.call(**past, include_static=True)
        self.assertEqual(sorted((await self.frame(kept))["type"]), [0, 2])
        self.assertIn(fires.STATIC_IN.format(static=1, offshore=0), kept.disclosures)

    async def test_offshore_detections_are_kept_only_beside_a_fire_on_land(self):
        header = text("viirs_sp.csv").splitlines()[0]
        rows = [
            f"{lat},{lon},331,0.41,0.37,2024-07-10,0642,N,VIIRS,n,2,281,{frp},N,{kind}"
            for lat, lon, frp, kind in (
                (41.0, -77.0, 1, 0), (41.0, -77.02, 2, 3),  # 1.7 km away on land's side
                (41.0, -77.03, 3, 3),  # 2.5 km from land, beside only another offshore one
                (40.0, -76.0, 4, 2), (40.0, -76.01, 5, 3),  # beside a static source, not a fire
            )
        ]
        self.api.answers["VIIRS_SNPP_SP"] = (200, "\n".join([header, *rows]))
        self.api.answers["VIIRS_NOAA20_SP"] = (200, header)
        result = await self.call(start="2024-07-10", end="2024-07-10", sensors=["viirs"])
        self.assertEqual(sorted((await self.frame(result))["value"]), [1.0, 2.0])
        self.assertIn(fires.OFFSHORE_KEPT.format(n=1), result.disclosures)
        self.assertIn(fires.STATIC_OUT.format(static=1, offshore=2), result.disclosures)

    async def test_near_real_time_data_is_called_preliminary_and_standard_data_is_not(self):
        self.assertIn(fires.PRELIMINARY, (await self.call()).disclosures)
        self.assertNotIn(fires.PRELIMINARY, (await self.call(start="2024-07-10", end="2024-07-10", sensors=["modis"])).disclosures)

    async def test_no_detections_is_a_result_that_does_not_say_no_fires(self):
        result = await self.call(start="2026-11-20", end="2026-11-20")
        self.assertEqual((result.status, result.summary), ("done", {"detections": 0}))
        self.assertIn(fires.NOT_ABSENCE, result.disclosures)
        self.assertEqual(len(await self.frame(result)), 0)
        chart = await invoke(self.env, polygon_map.render_polygon_map, {"points": result.handle})
        self.assertIn(polygon_map.NO_FIRES, chart.disclosures)

    async def test_days_without_data_are_stated(self):
        result = await self.call(start="2026-11-01", end="2026-11-04")
        self.assertIn("FIRMS has no Suomi NPP data for 2026-11-03 to 2026-11-04.", result.disclosures)
        old = await self.call(start="1999-01-01", end="1999-01-01")
        self.assertEqual((old.status, old.reason), ("insufficient_evidence", fires.UNCOVERED_ALL))
        edge = await self.call(start="2000-10-31", end="2000-11-01")
        self.assertIn(fires.NO_DATA_DAYS.format(what="satellite", days="2000-10-31"), edge.disclosures)

    async def test_the_end_is_capped_at_today(self):
        await self.call(start="2026-11-26", end="2026-12-05", sensors=["modis"])
        self.assertEqual(self.api.paths[-1][2:], ["2", "2026-11-26"])


class FailureTests(FiresCase):
    async def test_a_source_that_fails_is_named_and_the_rest_kept(self):
        self.api.answers["MODIS_NRT"] = (500, "")
        result = await self.call()
        self.assertEqual((result.status, result.summary["detections"]), ("done", 8))
        self.assertIn(fires.FAILED.format(what="Terra and Aqua on 2026-11-26"), result.disclosures)
        self.assertEqual(result.quality["failed_requests"], 1)
        self.assertNotIn("MODIS_NRT", result.values["sources"])

    async def test_a_partial_failure_with_nothing_found_is_not_no_fires(self):
        self.api.answers["MODIS_NRT"] = (500, "")
        result = await self.call(start="2026-11-20", end="2026-11-20")
        self.assertEqual((result.status, result.reason), ("insufficient_evidence", fires.FAILED_EMPTY))

    async def test_when_nothing_could_be_read_the_step_fails(self):
        for answer, category in {
            (500, ""): FailureCategory.SOURCE_UNAVAILABLE,
            (200, "Exceeding allowed transaction limit."): FailureCategory.SOURCE_UNAVAILABLE,
            (200, ""): FailureCategory.INTERNAL_ERROR,
            (200, "Invalid MAP_KEY."): FailureCategory.CREDENTIAL_INVALID,
        }.items():
            with self.subTest(answer=answer):
                self.api.answers = {source: answer for source in FILES}
                self.assertEqual((await self.failure()).category, category)

    async def test_a_bad_key_asks_to_reconnect_and_is_nowhere_in_the_failure(self):
        self.env = await self.make_env({"firms": "wrong-key-123"})
        failure = await self.failure()
        self.assertEqual(failure.category, FailureCategory.CREDENTIAL_INVALID)
        self.assertIn("Reconnect NASA FIRMS", failure.reason)
        self.assertNotIn("wrong-key-123", repr(failure) + failure.reason)

    async def test_without_the_connector_nothing_is_sent(self):
        self.env = await self.make_env({})
        self.assertEqual((await self.failure()).category, FailureCategory.CREDENTIAL_INVALID)
        self.assertEqual(self.api.requests, [])

    async def test_limits_and_bad_input(self):
        big = await self.area(bounds=(-120.0, 0.0, -60.0, 50.0))
        for params, category in (
            ({"start": "2026-10-01", "end": "2026-11-20"}, FailureCategory.REQUEST_TOO_LARGE),
            ({"area": big.id}, FailureCategory.REQUEST_TOO_LARGE),
            ({"start": "2026-11-28", "end": "2026-11-29"}, FailureCategory.BAD_INPUT),
            ({"start": "2026-11-26", "end": "2026-11-20"}, FailureCategory.BAD_INPUT),
            ({"lat": 41}, FailureCategory.BAD_INPUT),
        ):
            with self.subTest(params=params):
                self.assertEqual((await self.failure(**params)).category, category)
        with patch.object(fires, "MAX_DETECTIONS", 3):
            self.assertEqual((await self.failure()).category, FailureCategory.REQUEST_TOO_LARGE)

    async def test_the_key_is_in_no_record_of_the_call(self):
        def unreachable(request: httpx.Request) -> Exception:
            return httpx.ConnectError(f"failed on {request.url}", request=request)

        self.api.answers["MODIS_NRT"] = unreachable
        result = await self.call()
        record = await self.env.resolver.get("user-a", result.handle)
        entries = await self.stores.traces.entries("user-a", self.env.run_id)
        self.assertEqual(len(entries), 1)
        self.assertNotIn(KEY, record.model_dump_json() + result.model_dump_json() + repr(entries))


class ClusterTests(unittest.TestCase):
    def test_touching_cells_join_and_the_largest_come_first(self):
        places = [(10.05, 20.05), (10.15, 20.15), (10.25, 20.05), (-5.0, -5.0)] + [(40.0 + i, 0.0) for i in range(6)]
        frame = pd.DataFrame({
            "lat": [a for a, _ in places], "lon": [b for _, b in places], "value": [float(i) for i in range(len(places))],
            "time": pd.Timestamp("2026-11-26", tz="UTC"),
        })
        clusters, count = fires.top_clusters(frame)
        self.assertEqual((len(clusters), count), (3, 8))
        self.assertEqual((clusters[0]["detections"], clusters[0]["max_frp"]), (3, 2.0))


class DailyCountTests(FiresCase):
    async def test_each_day_read_is_counted_and_an_unread_day_is_absent(self):
        day = datetime.date
        frame = pd.DataFrame({"time": pd.to_datetime(["2025-01-30T23:59Z", "2025-01-30T01:00Z", "2025-02-02T00:00Z"])})
        read = [day(2025, 1, n) for n in (26, 27, 28, 30, 31)] + [day(2025, 2, 1), day(2025, 2, 2)]
        self.assertEqual(fires.by_utc_day(frame, read), "2025-01: 26=0 27=0 28=0 30=2 31=0; 2025-02: 1=0 2=1")

    async def test_only_a_period_of_days_has_them(self):
        self.assertNotIn("by_utc_day", (await self.call()).summary)
        several = await self.call(start="2026-11-25", end="2026-11-27")
        counted = several.summary["by_utc_day"]
        self.assertTrue(counted.startswith("2026-11: 25="), counted)
        self.assertEqual(sum(int(p.split("=")[1]) for p in counted.split()[1:]), several.summary["detections"])
        frame = await self.frame(several)
        strongest = frame.loc[frame["value"].idxmax(), "time"]
        self.assertEqual(several.summary["max_frp_utc_day"], f"{strongest:%Y-%m-%d}")
        none = await self.call(start="2026-11-19", end="2026-11-20")
        self.assertEqual(none.summary, {"detections": 0, "by_utc_day": "2026-11: 19=0 20=0"})


class TokenTests(FiresCase):
    def test_the_group_stays_within_600_tokens(self):
        c = self.capability
        shown = tokens(tool_schema(c)) + tokens(c.name + c.description) + tokens(fires.GROUP.name + fires.GROUP.description + fires.GROUP.notes)
        self.assertLessEqual(shown, 600)

    async def test_a_large_result_with_every_disclosure_and_its_note_stays_within_500_tokens(self):
        lines = text("viirs_nrt.csv").splitlines()
        rows = [
            f"{40 + (i % 9) * 0.25:.4f},{-79 + (i % 9) * 0.4:.4f},1,1,1,2026-11-{i % 26 + 1:02d},{i % 1440 // 60:02d}{i % 60:02d},N,VIIRS,"
            f"{'lnhx'[i % 4]},2,1,{100 + i / 7:.2f},N" for i in range(4000)
        ]
        self.api.answers = {s: (200, "\n".join([lines[0], *rows, "cut,off"])) for s in ("VIIRS_NOAA20_NRT", "VIIRS_SNPP_NRT")}
        self.api.answers["VIIRS_NOAA21_NRT"] = (500, "")
        result = await self.call(start="2026-10-28", end="2026-11-27", min_confidence="nominal")
        self.assertEqual(len(result.summary["top_clusters"]), 3)
        self.assertGreaterEqual(len(result.disclosures), 8, result.disclosures)
        notes = [n for n in load_notes(PACKS, load_registry()) if n.id == "firms-fires"]
        self.assertEqual(len(notes), 1)
        self.assertLessEqual(tokens(result_view(result, notes)), 500)


class FireMapWorkflowRuns(PackRun):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        firms.reset_request_state()
        self.addCleanup(firms.reset_request_state)
        self.api = FakeFirms()
        real = firms._get

        async def fetched(service: str, segments: Any, key: str, weight: int, transport: Any) -> str:
            return await real(service, segments, key, weight, self.api.transport)

        patcher = patch.object(firms, "_get", fetched)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.f.context = dataclasses.replace(
            self.f.context, clock=FixedClock(NOW), credentials=StaticCredentials({"firms": KEY}),
        )

    async def test_the_fires_are_found_then_drawn(self):
        result, entries = await self.run_workflow("fire-map", {"area": "New Jersey", "dates": DAY})
        self.assertEqual(entries[1:], [step("sources.fires.detections", "fires"), step("render.polygon_map", "figure")])
        self.assert_charts_stored(result)
        self.assertEqual(self.names(result)[0], "fire_detections_utc")
        self.assertNotIn("fire_detections_by_utc_day", self.names(result))

    async def test_a_period_reports_its_daily_counts_as_a_finding(self):
        dates = {"start": "2026-11-24", "end": "2026-11-26"}
        result, _ = await self.run_workflow("fire-map", {"area": "New Jersey", "dates": dates})
        found = next(f for f in result.findings if f.name == "fire_detections_by_utc_day")
        self.assertTrue(str(found.value).startswith("2026-11: 24"), found.value)

    async def test_fires_are_matched_with_monitor_days(self):
        self.f.context = dataclasses.replace(
            self.f.context, credentials=StaticCredentials({"firms": KEY, "epa_aqs": AQS_SECRET}),
        )
        self.aqs.rows["dailyData"] = [
            daily_row(SITE_A, "2026-11-25", 0.075), daily_row(SITE_A, "2026-11-26", 0.060),
        ]
        dates = {"start": "2026-11-25", "end": "2026-11-26"}
        result, _ = await self.run_workflow("fires-vs-monitors", {"area": "New Jersey", "dates": dates, "pollutant": "o3"})
        found = {f.name: f.value for f in result.findings}
        self.assertEqual(found["days_above_standard"], 1)
        self.assertEqual(
            {found["days_above_standard_with_fires"], found["days_above_standard_without_fires"]},
            {"none", "November 25, 2026"},
        )
        self.assertEqual(len(result.charts), 2)

    async def test_smoke_and_fires_are_drawn_on_one_map(self):
        result, entries = await self.run_workflow(
            "smoke-fire-map", {"area": "New Jersey", "date": "2026-11-26"},
        )
        self.assertEqual(entries[1:], [
            step("sources.smoke.get_extent", "extent"), step("sources.fires.detections", "fires"),
            step("render.polygon_map", "figure"),
        ])
        self.assert_charts_stored(result)
        chart = self.f.artifacts.stored[result.charts[0]]
        payload = chart if isinstance(chart, dict) else chart.payload
        self.assertTrue(payload["polygons"] and payload["overlays"]["points"]["style"] == "fires")
        self.assertLessEqual({"plumes", "fire_detections_utc"}, set(self.names(result)))

    def test_the_workflow_loads_with_its_connector(self):
        spec = load_packs(PACKS, build_registry(), load_registry()).latest("fire-map")
        self.assertEqual((spec.version, [s.id for s in spec.steps]), (1, ["fires", "figure"]))


if __name__ == "__main__":
    unittest.main()
