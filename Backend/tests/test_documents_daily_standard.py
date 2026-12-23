"""Whether a table of daily values is compared with a standard, decided from the records the real capabilities
mint: AQS and AirNow readings are fetched from the source tests' fakes, summarised line by line, and resolved."""
from __future__ import annotations

import unittest
from typing import Any

from tests.test_harness_sources_airnow import BAYONNE, NEWARK, _AirNowCase
from tests.test_harness_sources_monitors import SITE_A, SITE_B, _MonitorCase, daily_row, ids, sample_row
from tta_backend.documents.nodes import TableAttrs, TableRef
from tta_backend.documents.report_tables import ReportTable
from tta_backend.documents.resolve import Lineage, StoresReader, resolve_table
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.operations import reduce
from tta_backend.harness.capabilities.sources import monitors
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.run_context import RunEnv
from tta_backend.harness.storage import Stores

TABLE = "tbl_000000000001"


class NoCharts:
    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict[str, Any]]:
        return {}


async def summarised(env: RunEnv, stores: Stores, series: str, source: HandleRecord | None = None) -> ReportTable:
    """The report table of a line summary of ``series``; with ``source``, as if the series' record were it."""
    user = env.context.identity.user_id
    made = await invoke(env, reduce.line_summary, {"data": series})
    frame = await env.resolver.open(user, made.handle, "table")
    known = Lineage(StoresReader(stores, NoCharts()), user)
    if source is not None:
        known.records[series] = source
    shown = await resolve_table(TableRef(attrs=TableAttrs(table=TABLE)), {TABLE: {
        "title": "Each monitor", "columns": list(frame.columns), "rows": frame.to_dict("records"),
        "metadata": {"unit": made.unit, "source_handles": [made.handle]},
    }}, known)
    assert shown.report is not None
    return shown.report


def compared(table: ReportTable) -> bool:
    """Whether the table shows any sign of a standard; all of them, when it shows one."""
    signs = {
        bool(table.notes), "Days above standard" in table.headers, any(c.emphasis for row in table.rows for c in row),
    }
    assert len(signs) == 1, (table.notes, table.headers)
    return signs.pop()


class AqsTests(_MonitorCase):
    async def readings(self, **params: Any) -> HandleRecord:
        result = await invoke(self.env, monitors.readings, {
            "pollutant": "o3", "monitors": ids(SITE_A, SITE_B), "start": "2024-06-01", "end": "2024-06-02", **params,
        })
        return await self.stores.handles.get(self.env.context.identity.user_id, result.handle)

    async def test_daily_readings_are_compared_with_their_standard(self):
        table = await summarised(self.env, self.stores, (await self.readings()).id)
        self.assertEqual(table.notes, ("Standard: 0.070 ppm (8-hour).",))
        above = table.headers.index("Days above standard")
        self.assertEqual([row[above].text for row in table.rows], ["1", "1"])
        self.assertTrue(compared(table))

    async def test_readings_every_twelfth_day_are_compared(self):
        self.aqs.rows["dailyData"] = [daily_row(SITE_A, day, 0.075) for day in ("2024-06-01", "2024-06-13", "2024-06-25")]
        table = await summarised(self.env, self.stores, (await self.readings(end="2024-06-30")).id)
        self.assertIn("Days with data", table.headers)
        self.assertTrue(compared(table))

    async def test_an_hourly_series_with_one_reading_a_day_is_not_compared(self):
        self.aqs.rows["sampleData"] = [sample_row(SITE_A, day, 12, 0.090) for day in ("2024-06-01", "2024-06-02")]
        table = await summarised(self.env, self.stores, (await self.readings(frequency="hourly")).id)
        self.assertIn("Jun 1, 2024 (ppm)", table.headers)
        self.assertFalse(compared(table))

    async def test_no2_readings_are_compared_with_the_one_hour_level_unless_read_for_the_annual_standard(self):
        self.aqs.rows["dailyData"] = [
            daily_row(SITE_A, day, 120.0, standard="NO2 1-hour 2010", units_of_measure="Parts per billion")
            for day in ("2024-06-01", "2024-06-02")
        ]
        record = await self.readings(pollutant="no2")
        hourly = await summarised(self.env, self.stores, record.id)
        self.assertEqual(hourly.notes, ("Standard: 100 ppb (1-hour).",))
        annual = record.model_copy(update={"parameters": {**record.parameters, "averaging": "annual"}})
        self.assertFalse(compared(await summarised(self.env, self.stores, record.id, annual)))

    async def test_a_record_that_does_not_say_is_not_compared(self):
        record = await self.readings()
        for dropped in ("frequency", "pollutant"):
            with self.subTest(dropped=dropped):
                kept = {k: v for k, v in record.parameters.items() if k != dropped}
                silent = record.model_copy(update={"parameters": kept})
                self.assertFalse(compared(await summarised(self.env, self.stores, record.id, silent)))


class AirNowTests(_AirNowCase):
    async def readings(self, capability: Any, pollutant: str) -> str:
        result = await invoke(self.env, capability, {
            "pollutant": pollutant, "monitors": [NEWARK, BAYONNE], "start": "2026-11-25", "end": "2026-11-25",
        })
        assert result.handle is not None
        return result.handle

    async def test_daily_values_are_compared_with_their_standard(self):
        for pollutant, note in (("o3", "Standard: 0.070 ppm (8-hour)."), ("pm25", "Standard: 35.0 µg/m³ (24-hour).")):
            with self.subTest(pollutant=pollutant):
                table = await summarised(self.env, self.stores, await self.readings(self.daily, pollutant))
                self.assertEqual(table.notes, (note,))
                self.assertEqual(table.headers[-2:], ("Days with data", "Days above standard"))

    async def test_hourly_readings_are_not_compared(self):
        self.api.rows = [row for row in self.api.rows if row["UTC"].endswith("T15:00")]
        table = await summarised(self.env, self.stores, await self.readings(self.hourly, "pm25"))
        self.assertIn("Nov 25, 2026 (µg/m³)", table.headers)
        self.assertNotIn("Days above standard", table.headers)
        self.assertEqual(table.notes, ())


if __name__ == "__main__":
    unittest.main()
