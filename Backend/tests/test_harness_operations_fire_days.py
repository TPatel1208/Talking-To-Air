"""operations.match_fire_days: local days, unread days, and which days match."""
import unittest
from typing import Any

import pandas as pd

from tests.test_harness_operations import NOW, REGION, OperationsCase
from tta_backend.documents.report_tables import report_table
from tta_backend.domain.charts.table import table_rows
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.operations.fire_days import _counted_fires
from tta_backend.harness.capabilities.operations import fire_days
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.handles import Descriptor

LA = -118.2


class FireDaysCase(OperationsCase):
    async def mint(self, kind: str, data: Any, **fields: Any) -> str:
        record = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind=kind, data=data,
            descriptor=Descriptor(summary="made", region=REGION, **fields), operation="made", created_at=NOW,
        )
        return record.id

    async def match(self, fires: list[tuple[str, float]], readings: dict[str, dict[str, float]], high: list[str], **params: Any) -> Any:
        detections = pd.DataFrame({
            "id": [f"f{i}" for i in range(len(fires))], "name": "Detection", "lat": 34.0, "lon": LA,
            "value": pd.Series([frp for _, frp in fires], dtype=float),
            "time": pd.to_datetime([t for t, _ in fires], utc=True),
        })
        lines = pd.DataFrame([
            {"time": f"{day}T00:00:00Z", "value": value, "series": site}
            for site, days in readings.items() for day, value in days.items()
        ], columns=["time", "value", "series"])
        sites = pd.DataFrame([{"id": "06-037-0001", "name": "Azusa", "lat": 34.1, "lon": LA}])
        return await invoke(self.env, fire_days.match_fire_days, {
            "fires": await self.mint("points", points_frame(detections), quantity="fire_radiative_power", product="NASA FIRMS active fires"),
            "readings": await self.mint("series", series_frame(lines), quantity="PM2.5 concentration", unit="ug/m3", product="EPA AQS"),
            "exceedances": await self.mint("table", pd.DataFrame({"date": high}, dtype=object)),
            "monitors": await self.mint("points", points_frame(sites)),
            "start": "2025-01-06", "end": "2025-01-10", **params,
        })


class MatchTests(FireDaysCase):
    READINGS = {
        "06-037-0001": {"2025-01-06": 12.0, "2025-01-07": 64.1, "2025-01-08": 99.6, "2025-01-09": 20.0},
        "06-037-0002": {"2025-01-06": 14.0, "2025-01-07": 50.0},
    }

    async def test_matching_and_mismatched_days_are_named(self):
        # 05:00 UTC on 8 January is still 7 January in Los Angeles.
        fires = [("2025-01-08T05:00Z", 30.0), ("2025-01-07T20:00Z", 90.0), ("2025-01-09T20:00Z", 5.0)]
        result = await self.match(fires, self.READINGS, ["2025-01-07", "2025-01-07", "2025-01-08"])
        self.assertEqual(result.status, "done", result.reason)
        frame = await self.opened(result.handle)
        self.assertEqual(list(frame["fire detections (local day)"]), [0, 2, 0, 1, 0])
        self.assertEqual(list(frame["strongest fire (MW)"].fillna(-1)), [-1, 90.0, -1, 5.0, -1])
        self.assertEqual(list(frame["monitor"].fillna("")), ["06-037-0002", "Azusa", "Azusa", "Azusa", ""])
        self.assertEqual(list(frame["above standard"].fillna("")), ["no", "yes", "yes", "no", ""])
        self.assertEqual(result.summary, {
            "days_with_readings": 4, "days_above_standard": 2, "above_with_fires": "January 7, 2025",
            "above_without_fires": "January 8, 2025", "fires_not_above": "January 9, 2025",
            "busiest_fire_day": "January 7, 2025 (2 detections, by local day)",
            "busiest_fires_not_above": "January 9, 2025 (1 detection, by local day)",
        })
        record = await self.record(result.handle)
        self.assertEqual(record.descriptor.quantity, "PM2.5 concentration and fire detections")
        self.assertEqual(record.parameters["products"], ["NASA FIRMS active fires", "EPA AQS"])
        self.assertIn("No fires were detected on January 8, 2025, though PM2.5 was above the standard.", result.disclosures)
        self.assertIn(fire_days.COINCIDE, result.disclosures)

    async def test_a_day_firms_did_not_give_is_not_a_day_without_fires(self):
        result = await self.match([], self.READINGS, ["2025-01-08"], unread_days=["2025-01-08"])
        frame = await self.opened(result.handle)
        self.assertTrue(pd.isna(frame["fire detections (local day)"].iloc[2]))
        self.assertEqual((result.summary["above_with_fires"], result.summary["above_without_fires"]), ("none", "none"))
        self.assertTrue(any("fires then are unknown" in d for d in result.disclosures))

    def test_a_count_names_how_far_around_the_area_it_reaches(self):
        self.assertEqual(_counted_fires(3331, 50.0), "3331 detections within 50 km, by local day")
        self.assertEqual(_counted_fires(1, 0), "1 detection, by local day")

    async def test_the_busiest_day_may_have_no_reading(self):
        fires = [("2025-01-10T20:00Z", 5.0), ("2025-01-10T21:00Z", 5.0), ("2025-01-09T20:00Z", 5.0)]
        result = await self.match(fires, self.READINGS, [])
        self.assertEqual(result.summary["busiest_fire_day"], "January 10, 2025 (2 detections, by local day)")
        self.assertEqual(result.summary["busiest_fires_not_above"], "January 9, 2025 (1 detection, by local day)")

    async def test_no_day_above_the_standard(self):
        result = await self.match([("2025-01-07T20:00Z", 9.0)], self.READINGS, [])
        self.assertEqual(result.summary["days_above_standard"], 0)
        self.assertIn("PM2.5 was not above the standard on any of the 4 days with readings.", result.disclosures)

    async def test_no_readings_is_insufficient(self):
        self.assertEqual((await self.match([], {}, [])).status, "insufficient_evidence")

    async def test_the_table_prints_in_a_report(self):
        result = await self.match([("2025-01-07T20:00Z", 90.0)], self.READINGS, ["2025-01-07"])
        columns, rows = table_rows(await self.opened(result.handle), 50)
        table = report_table(columns, rows, pollutant="pm25", unit="ug/m3")
        self.assertEqual(table.headers, (
            "date", "fire detections (local day)", "strongest fire (MW)", "value (µg/m³)", "monitor", "above standard",
        ))
        self.assertEqual([c.text for c in table.rows[1]], ["Jan 7, 2025", "1", "90", "64.1", "Azusa", "yes"])


if __name__ == "__main__":
    unittest.main()
