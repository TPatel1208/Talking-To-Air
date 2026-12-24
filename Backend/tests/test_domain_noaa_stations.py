"""GHCNh parsing and fetching, on small captures of NCEI's replies and hand-made station-year rows."""
import datetime
import io
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tta_backend.domain.weather import noaa_stations as noaa

FIXTURES = Path(__file__).parent / "fixtures" / "noaa_stations"
NEWARK = "USW00014734"


def captured(name: str, variable: str) -> noaa.Extracted:
    return noaa.extract(noaa.read_year((FIXTURES / name).read_bytes(), [variable]), variable)


def report(time: str, *, kind: str = "FM15", source: str = "343", **values: Any) -> dict[str, Any]:
    """One row; ``temperature=20.0`` or ``temperature=(20.0, {"Quality_Code": "3"})``."""
    row: dict[str, Any] = {"DATE": time}
    for column, given in values.items():
        value, extra = given if isinstance(given, tuple) else (given, {})
        row.update({
            column: value, f"{column}_Report_Type": kind, f"{column}_Source_Code": source,
            f"{column}_Quality_Code": "5", f"{column}_Measurement_Code": "",
            **{f"{column}_{k}": v for k, v in extra.items()},
        })
    return row


def extract(variable: str, *rows: dict[str, Any]) -> noaa.Extracted:
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(list(rows)), preserve_index=False), buffer)
    return noaa.extract(noaa.read_year(buffer.getvalue(), [variable]), variable)


def values(result: noaa.Extracted) -> list[tuple[str, float]]:
    return [(f"{t:%H:%M}", v) for t, v in zip(result.frame["time"], result.frame["value"], strict=True)]


class CapturedFileTests(unittest.TestCase):
    def test_a_day_gives_one_value_per_hour_from_the_routine_reports(self):
        result = captured("USW00014734_2024-08-15.parquet", "air_temperature")

        self.assertEqual(len(result.frame), 24)
        # The 00:00 synoptic report gives 28.3; the 00:51 METAR is the one used.
        self.assertEqual(values(result)[:3], [("00:51", 27.2), ("01:51", 26.1), ("02:51", 24.4)])

    def test_recent_data_has_one_value_per_hour_despite_extra_reports(self):
        result = captured("USW00014734_2026-12-15.parquet", "wind_speed")

        self.assertEqual(len(result.frame), result.frame["time"].nunique())
        self.assertGreater(result.unchecked, 0)
        self.assertGreater(result.calm, 0)

    def test_relative_humidity_comes_from_temperature_and_dew_point(self):
        result = captured("USW00014734_2024-08-15.parquet", "relative_humidity")

        # 27.2 and 13.9 degC.
        self.assertAlmostEqual(values(result)[0][1], 44.0, delta=0.5)

    def test_a_station_reporting_every_half_hour_gives_one_value_per_hour(self):
        result = captured("UKI0000EGLL_2024-01-01.parquet", "wind_speed")

        self.assertEqual(len(result.frame), 24)

    def test_hourly_precipitation_network_amounts_are_read(self):
        result = captured("USC00363018_2024-08.parquet", "precipitation")

        self.assertEqual(len(result.frame), 144)
        self.assertGreaterEqual(result.frame["value"].min(), 0.0)


class SelectionTests(unittest.TestCase):
    def test_special_reports_are_never_used(self):
        result = extract(
            "air_temperature",
            report("2024-01-01T00:20:00", kind="FM16", temperature=9.0),
            report("2024-01-01T01:51:00", temperature=5.0),
        )

        self.assertEqual(values(result), [("01:51", 5.0)])

    def test_an_hour_without_a_routine_report_takes_a_synoptic_one(self):
        result = extract(
            "air_temperature",
            report("2024-01-01T00:00:00", kind="FM12", temperature=1.0),
            report("2024-01-01T01:00:00", kind="FM12", temperature=2.0),
            report("2024-01-01T01:51:00", temperature=3.0),
        )

        self.assertEqual(values(result), [("00:00", 1.0), ("01:51", 3.0)])
        self.assertEqual(result.not_routine, 1)

    def test_the_usual_routine_minute_wins_over_an_extra_report_in_the_hour(self):
        result = extract(
            "air_temperature",
            report("2024-01-01T00:51:00", temperature=1.0),
            report("2024-01-01T01:51:00", temperature=2.0),
            report("2024-01-01T01:57:00", temperature=49.0),
        )

        self.assertEqual(values(result), [("00:51", 1.0), ("01:51", 2.0)])


class ValueTests(unittest.TestCase):
    def test_suspect_and_erroneous_values_are_dropped_by_their_sources_codes(self):
        def coded(hour: int, source: str, code: str) -> dict[str, Any]:
            return report(f"2024-01-01T{hour:02d}:51:00", source=source,
                          temperature=(float(hour), {"Quality_Code": code}))

        result = extract(
            "air_temperature",
            coded(0, "343", "5"), coded(1, "343", "2"), coded(2, "343", "7"), coded(3, "223", "1"),
            coded(4, "223", "5"), coded(5, "413", ""), coded(6, "413", "s"), coded(7, "343", "A"),
        )

        self.assertEqual([v for _, v in values(result)], [0.0, 3.0, 5.0, 7.0])
        self.assertEqual(result.flagged, 4)
        self.assertEqual(result.unchecked, 1)

    def test_fill_values_are_left_out(self):
        result = extract("sea_level_pressure", report("2024-01-01T00:51:00", sea_level_pressure=9999.9))

        self.assertTrue(result.frame.empty)

    def winds(self) -> list[dict[str, Any]]:
        return [
            report("2024-01-01T00:51:00", wind_speed=(0.0, {"Measurement_Code": "C"}), wind_direction="999"),
            report("2024-01-01T01:51:00", wind_speed=(2.0, {"Measurement_Code": "V"}), wind_direction="999"),
            report("2024-01-01T02:51:00", wind_speed=(3.0, {"Measurement_Code": "N"}), wind_direction="270"),
        ]

    def test_a_calm_wind_has_speed_zero(self):
        result = extract("wind_speed", *self.winds())

        self.assertEqual([v for _, v in values(result)], [0.0, 2.0, 3.0])
        self.assertEqual(result.calm, 1)

    def test_calm_and_variable_winds_have_no_direction(self):
        result = extract("wind_direction", *self.winds())

        self.assertEqual(values(result), [("02:51", 270.0)])
        self.assertEqual((result.calm, result.variable_wind), (1, 1))

    def test_speed_and_direction_share_their_times_when_a_direction_is_missing(self):
        rows = [
            report("2024-01-01T00:00:00", kind="FM12", wind_speed=1.0, wind_direction="90"),
            report("2024-01-01T00:51:00", wind_speed=2.0),
            report("2024-01-01T01:51:00", wind_speed=3.0, wind_direction="270"),
        ]

        speed, direction = extract("wind_speed", *rows), extract("wind_direction", *rows)

        self.assertEqual(values(speed), [("00:51", 2.0), ("01:51", 3.0)])
        self.assertEqual(values(direction), [("01:51", 270.0)])

    def test_precipitation_takes_only_one_hour_amounts(self):
        result = extract(
            "precipitation",
            report("2024-01-01T00:51:00", precipitation=1.5),
            report("2024-01-01T01:00:00", kind="FM12", source="223", precipitation=12.0),
            report("2024-01-01T02:51:00", precipitation=(0.0, {"Measurement_Code": "T"})),
            report("2024-01-01T03:51:00", source="223", precipitation=(8.0, {"Measurement_Code": "4", "Quality_Code": "1"})),
            report("2024-01-01T04:00:00", kind="4", source="382", precipitation=(6.0, {"Measurement_Code": "6", "Quality_Code": ""})),
        )

        self.assertEqual(values(result), [("00:51", 1.5), ("02:51", 0.0)])
        self.assertEqual(result.trace, 1)


def metar(time: str, remarks: str, amount: float | None = None, station: str = "KEWR") -> dict[str, Any]:
    """A routine report with its raw text; a row without an amount says nothing else about precipitation."""
    row = report(time, temperature=10.0)
    if amount is not None:
        row.update(report(time, precipitation=amount))
    stamp = time[8:10] + time[11:13] + time[14:16]
    return {**row, "REM": f"MET100METAR {station} {stamp}Z 21010KT 10SM 10/05 A3000 RMK {remarks} $="}


class DryHourTests(unittest.TestCase):
    WET = metar("2026-07-01T00:51:00", "AO2 SLP077 P0005 T01000050", 1.3)

    def test_an_automated_metar_without_the_amount_group_is_a_dry_hour(self):
        result = extract("precipitation", self.WET, metar("2026-07-01T01:51:00", "AO2 SLP077 T01000050"))

        self.assertEqual(values(result), [("00:51", 1.3), ("01:51", 0.0)])
        self.assertEqual((result.filled, result.unchecked), (1, 0))

    def test_another_feeds_zero_on_the_metar_row_does_not_stop_the_fill(self):
        def with_other(amount: float) -> dict[str, Any]:
            row = metar("2026-07-01T01:51:00", "AO2 SLP077")
            return {**row, **report(row["DATE"], kind="FM94_1", source="412", precipitation=(amount, {"Quality_Code": ""}))}

        self.assertEqual(values(extract("precipitation", self.WET, with_other(0.0)))[1], ("01:51", 0.0))
        self.assertEqual(len(extract("precipitation", self.WET, with_other(2.0)).frame), 1)

    def test_an_hour_is_not_filled_without_that_evidence(self):
        for why, remarks, station in (
            ("gauge not working", "AO2 SLP077 PNO", "KEWR"),
            ("no precipitation discriminator", "AO1 SLP077", "KEWR"),
            ("no station type", "SLP077", "KEWR"),
            ("not a US report", "AO2 SLP077", "EGLL"),
            ("an amount that was not recorded", "AO2 SLP077 P0002", "KEWR"),
            ("an unknown amount", "AO2 SLP077 P////", "KEWR"),
            ("a run-together amount group", "AO2 SLP124 P00080100670028", "KEWR"),
        ):
            with self.subTest(why):
                result = extract(
                    "precipitation", self.WET, metar("2026-07-01T01:51:00", remarks, station=station),
                )

                self.assertEqual((values(result), result.filled), ([("00:51", 1.3)], 0))

    def test_a_station_that_never_codes_an_amount_is_not_filled(self):
        result = extract("precipitation", metar("2026-07-01T01:51:00", "AO2 SLP077"))

        self.assertTrue(result.frame.empty)

    def test_the_rule_agrees_with_recorded_amounts_in_real_reports(self):
        result = captured("USW00014734_2024-08-15.parquet", "precipitation")

        self.assertEqual(result.filled, 0)


class WindWithoutDirectionTests(unittest.TestCase):
    def test_a_blank_or_999_direction_counts_whatever_the_code_but_not_a_flagged_one(self):
        result = extract(
            "wind_direction",
            report("2026-07-01T00:51:00", wind_speed=2.0),
            report("2026-07-01T01:51:00", wind_speed=2.0, wind_direction="999"),
            report("2026-07-01T02:51:00", wind_speed=2.0, wind_direction=("90", {"Quality_Code": "3"})),
            report("2026-07-01T03:51:00", wind_speed=(0.0, {"Measurement_Code": "C"})),
        )

        self.assertTrue(result.frame.empty)
        self.assertEqual((result.variable_wind, result.calm, result.flagged), (2, 1, 1))


class ReplyTests(unittest.TestCase):
    def test_the_station_list_is_read_by_column(self):
        stations = noaa.parse_station_list((FIXTURES / "station-list.txt").read_text(encoding="utf-8"))

        newark = stations[NEWARK]
        self.assertEqual((newark.name, newark.state), ("NEWARK LIBERTY INTL AP", "NJ"))
        self.assertEqual((newark.lat, newark.lon, newark.elevation_m), (40.6828, -74.1692, 1.8))
        self.assertIn("ACU55-00189", stations)

    def test_the_search_reply_gives_each_station_its_years_and_variables(self):
        records = noaa.parse_search((FIXTURES / "search.json").read_bytes())

        self.assertEqual(max(r.end for r in records[NEWARK]), datetime.date(2026, 12, 16))
        self.assertIn("relative_humidity", records[NEWARK][-1].variables | records[NEWARK][0].variables)

    def test_an_unreadable_reply_is_refused(self):
        with self.assertRaises(noaa.NoaaRequestFailed):
            noaa.parse_search(b"<html>")
        with self.assertRaises(noaa.NoaaRequestFailed):
            noaa.read_year(b"not parquet", ["air_temperature"])


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def client(self, *statuses: int, **options: Any) -> tuple[noaa.NoaaStationClient, list[httpx.Request]]:
        requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(statuses[min(len(requests), len(statuses)) - 1], content=b"data")

        return noaa.NoaaStationClient(httpx.MockTransport(answer), retry_delays=(0.0, 0.0), **options), requests

    async def test_a_server_error_is_retried(self):
        client, requests = self.client(503, 200)

        with patch.object(noaa.asyncio, "sleep", AsyncMock()):
            reply = await client.year_file(NEWARK, 2024, current=False)

        assert reply is not None
        self.assertEqual((reply.content, len(requests)), (b"data", 2))
        self.assertEqual(requests[0].headers["User-Agent"], noaa.USER_AGENT)

    async def test_a_service_that_stays_down_is_unavailable(self):
        client, requests = self.client(500)

        with patch.object(noaa.asyncio, "sleep", AsyncMock()), self.assertRaises(noaa.NoaaUnavailable):
            await client.year_file(NEWARK, 2024, current=False)
        self.assertEqual(len(requests), 3)

    async def test_a_missing_file_is_none_and_is_remembered_for_a_while(self):
        now = [0.0]
        client, requests = self.client(404, clock=lambda: now[0])

        self.assertIsNone(await client.year_file(NEWARK, 2026, current=True))
        self.assertIsNone(await client.year_file(NEWARK, 2026, current=True))
        self.assertEqual(len(requests), 1)
        now[0] = 3601.0
        await client.year_file(NEWARK, 2026, current=True)
        self.assertEqual(len(requests), 2)

    async def test_the_cache_stays_within_its_size(self):
        client, requests = self.client(200, max_bytes=6)

        await client.year_file(NEWARK, 2023, current=False)
        await client.year_file(NEWARK, 2024, current=False)
        await client.year_file(NEWARK, 2023, current=False)
        self.assertEqual(len(requests), 3)


if __name__ == "__main__":
    unittest.main()
