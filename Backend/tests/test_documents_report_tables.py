import unittest

from tta_backend.documents.report_tables import MAX_REPORT_ROWS, report_table, table_layout

EXCEEDANCE_COLUMNS = ["date", "site_id", "name", "lat", "lon", "value", "unit", "measured", "level", "aqi"]
SUMMARY_COLUMNS = [
    "site_id", "period", "date", "local_site_name", "longitude", "latitude", "monitor_name", "units",
    "pollutant_standard", "sample_duration", "n_periods", "mean", "min", "max", "observation_count",
    "observation_percent", "peak_value", "peak_date", "name", "lat", "lon", "value", "unit",
]
MAP_COLUMNS = [
    "site_id", "local_site_name", "latitude", "longitude", "value", "units", "averaging_period",
    "aqi_category", "aqi_low", "aqi_high", "color", "standard_level", "above_standard_level",
]


def exceedance_row(**over):
    row = {
        "date": "2026-07-16", "site_id": "34-003-0010", "name": "Leonia", "lat": 40.87, "lon": -73.99,
        "value": 0.075, "unit": "ppm", "measured": 0.0759, "level": 0.07, "aqi": 133.0,
    }
    return {**row, **over}


def summary_row(**over):
    row = {
        "site_id": "34-003-0010", "period": "2026-07-16", "date": "2026-07-16", "local_site_name": "Leonia",
        "longitude": -73.99, "latitude": 40.87, "monitor_name": "Leonia", "units": "Parts per million",
        "pollutant_standard": "Ozone 8-hour 2015", "sample_duration": "8-HR RUN AVG BEGIN HOUR", "n_periods": 1,
        "mean": 0.0512, "min": 0.0301, "max": 0.0759, "observation_count": 24, "observation_percent": 100.0,
        "peak_value": 0.0759, "peak_date": "2026-07-16", "name": "Leonia", "lat": 40.87, "lon": -73.99,
        "value": 0.0759, "unit": "ppm",
    }
    return {**row, **over}


def map_row(**over):
    row = {
        "site_id": "34-003-0010", "local_site_name": "Leonia", "latitude": 40.87, "longitude": -73.99,
        "value": 0.0759, "units": "ppm", "averaging_period": "8hr", "aqi_category": "Unhealthy for Sensitive Groups",
        "aqi_low": 101, "aqi_high": 150, "color": "#ff7e00", "standard_level": 0.07, "above_standard_level": True,
    }
    return {**row, **over}


class TableLayoutTests(unittest.TestCase):
    def test_detects_known_layouts(self):
        self.assertEqual(table_layout(EXCEEDANCE_COLUMNS), "exceedance_days")
        self.assertEqual(table_layout(SUMMARY_COLUMNS), "monitor_summary")
        self.assertEqual(table_layout(MAP_COLUMNS), "monitor_map")
        self.assertEqual(table_layout(["a", "b"]), "generic")

    def test_site_table_without_statistics_is_generic(self):
        self.assertEqual(table_layout(["site_id", "name", "lat", "lon", "value", "unit"]), "generic")


class LineSummaryTests(unittest.TestCase):
    COLUMNS = ["series", "2023-06-06", "2023-06-07", "min", "mean", "max", "count"]

    def test_values_carry_the_table_unit_and_the_line_and_count_none(self):
        row = {"series": "34-001-0001", "2023-06-06": 40.27, "2023-06-07": None, "min": 40.27, "mean": 40.27,
               "max": 40.27, "count": 1}
        table = report_table(self.COLUMNS, [row], pollutant="pm25", unit="ug/m3")

        self.assertEqual(table.layout, "line_summary")
        self.assertEqual(table.headers, ("Series", "2023-06-06", "2023-06-07", "Min", "Mean", "Max", "Values"))
        self.assertEqual(table.units, ("", "ug/m3", "ug/m3", "ug/m3", "ug/m3", "ug/m3", ""))
        self.assertEqual([c.text for c in table.rows[0]], ["34-001-0001", "40.2", "—", "40.2", "40.2", "40.2", "1"])


class ExceedanceDaysTests(unittest.TestCase):
    def test_headers_units_and_values(self):
        table = report_table(EXCEEDANCE_COLUMNS, [exceedance_row()], pollutant="o3")
        self.assertEqual(table.headers, ("Date", "Site ID", "Site name", "Value", "NAAQS level", "Measured", "AQI"))
        self.assertEqual(table.units, ("", "", "", "ppm", "ppm", "ppm", ""))
        self.assertEqual([c.text for c in table.rows[0]], ["2026-07-16", "34-003-0010", "Leonia", "0.075", "0.070", "0.0759", "133"])

    def test_value_is_emphasised_when_above_level_only(self):
        table = report_table(EXCEEDANCE_COLUMNS, [exceedance_row(), exceedance_row(value=0.07)], pollutant="o3")
        self.assertTrue(table.rows[0][3].emphasis)
        self.assertFalse(table.rows[1][3].emphasis)
        self.assertFalse(any(c.emphasis for i, c in enumerate(table.rows[0]) if i != 3))

    def test_truncates_rather_than_rounds(self):
        table = report_table(EXCEEDANCE_COLUMNS, [exceedance_row(value=0.0759)], pollutant="o3")
        self.assertEqual(table.rows[0][3].text, "0.075")

    def test_unit_falls_back_to_the_table_unit(self):
        columns = [c for c in EXCEEDANCE_COLUMNS if c != "unit"]
        row = {k: v for k, v in exceedance_row().items() if k != "unit"}
        table = report_table(columns, [row], pollutant="o3", unit="ppm")
        self.assertEqual(table.units, ("", "", "", "ppm", "ppm", "ppm", ""))
        self.assertEqual(table.rows[0][3].text, "0.075")

    def test_other_unit_is_not_truncated(self):
        table = report_table(EXCEEDANCE_COLUMNS, [exceedance_row(unit="ppb", value=75.99)], pollutant="o3")
        self.assertEqual(table.rows[0][3].text, "75.99")
        self.assertEqual(table.units[3], "ppb")

    def test_missing_aqi_prints_a_dash(self):
        table = report_table(EXCEEDANCE_COLUMNS, [exceedance_row(aqi=float("nan"))], pollutant="o3")
        self.assertEqual(table.rows[0][6].text, "—")
        self.assertFalse(table.rows[0][6].numeric)

    def test_numbers_are_right_aligned(self):
        row = report_table(EXCEEDANCE_COLUMNS, [exceedance_row()], pollutant="o3").rows[0]
        self.assertEqual([c.numeric for c in row], [False, False, False, True, True, True, True])


class MonitorSummaryTests(unittest.TestCase):
    def test_daily_columns_and_values(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row()], pollutant="o3")
        self.assertEqual(
            table.headers,
            ("Site ID", "Site name", "Date", "Value", "Mean", "Min", "Max", "Observations", "% observed"),
        )
        self.assertEqual(
            [c.text for c in table.rows[0]],
            ["34-003-0010", "Leonia", "2026-07-16", "0.075", "0.051", "0.030", "0.075", "24", "100"],
        )
        self.assertEqual(table.units, ("", "", "", "ppm", "ppm", "ppm", "ppm", "", ""))

    def test_annual_period_columns(self):
        columns = [c for c in SUMMARY_COLUMNS if c not in ("date", "peak_date")] + ["year"]
        table = report_table(columns, [summary_row(year=2025)], pollutant="o3")
        self.assertIn("Year", table.headers)
        self.assertNotIn("Date", table.headers)
        self.assertEqual(table.rows[0][table.headers.index("Year")].text, "2025")

    def test_quarter_is_labelled(self):
        columns = SUMMARY_COLUMNS + ["year", "quarter"]
        table = report_table(columns, [summary_row(year=2026, quarter=3)], pollutant="o3")
        self.assertEqual(table.rows[0][table.headers.index("Quarter")].text, "3")

    def test_stats_in_another_unit_print_plain_with_their_own_unit(self):
        row = summary_row(units="Parts per billion", mean=51.2345, min=30.1, max=75.987)
        table = report_table(SUMMARY_COLUMNS, [row], pollutant="o3")
        texts = {h: c.text for h, c in zip(table.headers, table.rows[0], strict=True)}
        self.assertEqual((texts["Mean"], texts["Min"], texts["Max"]), ("51.23", "30.1", "75.99"))
        self.assertEqual(texts["Value"], "0.075")
        units = dict(zip(table.headers, table.units or (), strict=True))
        self.assertEqual((units["Value"], units["Mean"], units["Max"]), ("ppm", "ppb", "ppb"))

    def test_pm25_truncates_to_one_decimal(self):
        row = summary_row(units="Micrograms/cubic meter (LC)", unit="ug/m3", value=9.87, mean=9.87, min=3.99, max=15.0)
        table = report_table(SUMMARY_COLUMNS, [row], pollutant="pm25")
        texts = {h: c.text for h, c in zip(table.headers, table.rows[0], strict=True)}
        self.assertEqual((texts["Value"], texts["Mean"], texts["Min"], texts["Max"]), ("9.8", "9.8", "3.9", "15.0"))

    def test_no_emphasis_without_a_flag(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row()], pollutant="o3")
        self.assertFalse(any(c.emphasis for c in table.rows[0]))

    def test_flag_emphasises_the_value(self):
        table = report_table(SUMMARY_COLUMNS + ["above_standard_level"], [summary_row(above_standard_level=True)], pollutant="o3")
        self.assertEqual([c.emphasis for c in table.rows[0]].count(True), 1)
        self.assertTrue(table.rows[0][table.headers.index("Value")].emphasis)

    def test_missing_statistics_print_a_dash(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row(min=None, observation_percent=float("nan"))], pollutant="o3")
        texts = {h: c.text for h, c in zip(table.headers, table.rows[0], strict=True)}
        self.assertEqual((texts["Min"], texts["% observed"]), ("—", "—"))

    def test_site_name_falls_back_to_aqs_name(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row(name=None)], pollutant="o3")
        self.assertEqual(table.rows[0][1].text, "Leonia")

    def test_unknown_pollutant_prints_plain(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row()])
        self.assertEqual(table.rows[0][3].text, "0.0759")


class MonitorMapTests(unittest.TestCase):
    def test_layout(self):
        table = report_table(MAP_COLUMNS, [map_row()], pollutant="o3")
        self.assertEqual(table.layout, "monitor_map")
        self.assertEqual(table.headers, ("Site ID", "Site name", "Value", "AQI category", "NAAQS level"))
        self.assertEqual(table.units, ("", "", "ppm", "", "ppm"))
        self.assertEqual(
            [c.text for c in table.rows[0]],
            ["34-003-0010", "Leonia", "0.075", "Unhealthy for Sensitive Groups", "0.070"],
        )
        self.assertTrue(table.rows[0][2].emphasis)

    def test_level_column_is_left_out_without_a_standard(self):
        columns = [c for c in MAP_COLUMNS if c not in ("standard_level", "above_standard_level")]
        table = report_table(columns, [map_row()], pollutant="o3")
        self.assertEqual(table.headers, ("Site ID", "Site name", "Value", "AQI category"))

    def test_not_above_is_not_emphasised(self):
        table = report_table(MAP_COLUMNS, [map_row(value=0.06, above_standard_level=False)], pollutant="o3")
        self.assertFalse(table.rows[0][2].emphasis)

    def test_missing_value(self):
        table = report_table(MAP_COLUMNS, [map_row(value=None, above_standard_level=None)], pollutant="o3")
        self.assertEqual(table.rows[0][2].text, "—")


class GenericTests(unittest.TestCase):
    def test_columns_pass_through_in_order(self):
        rows = [{"city": "Newark", "count": 3, "share": 0.4567, "big": 1234567.0, "ok": True, "note": None}]
        table = report_table(["city", "count", "share", "big", "ok", "note"], rows)
        self.assertEqual(table.layout, "generic")
        self.assertEqual(table.headers, ("city", "count", "share", "big", "ok", "note"))
        self.assertEqual([c.text for c in table.rows[0]], ["Newark", "3", "0.457", "1,234,567", "Yes", "—"])
        self.assertIsNone(table.units)
        self.assertEqual([c.numeric for c in table.rows[0]], [False, True, True, True, False, False])

    def test_nan_and_empty_string_print_a_dash(self):
        table = report_table(["a", "b"], [{"a": float("nan"), "b": ""}])
        self.assertEqual([c.text for c in table.rows[0]], ["—", "—"])

    def test_long_text_is_not_cut(self):
        text = "x" * 500
        self.assertEqual(report_table(["a"], [{"a": text}]).rows[0][0].text, text)

    def test_single_unit_column_moves_to_the_units_row(self):
        columns = ["site_id", "name", "lat", "lon", "value", "unit"]
        rows = [
            {"site_id": "a", "name": "A", "lat": 1.0, "lon": 2.0, "value": 0.0759, "unit": "ppm"},
            {"site_id": "b", "name": "B", "lat": 1.5, "lon": 2.5, "value": 0.05, "unit": "ppm"},
        ]
        table = report_table(columns, rows, pollutant="o3")
        self.assertEqual(table.headers, ("site_id", "name", "lat", "lon", "value"))
        self.assertEqual(table.units, ("", "", "", "", "ppm"))
        self.assertEqual(table.rows[0][4].text, "0.075")

    def test_mixed_units_stay_a_column(self):
        rows = [{"value": 1.0, "unit": "ppm"}, {"value": 2.0, "unit": "ppb"}]
        table = report_table(["value", "unit"], rows)
        self.assertEqual(table.headers, ("value", "unit"))
        self.assertIsNone(table.units)

    def test_table_unit_goes_under_value(self):
        table = report_table(["id", "value"], [{"id": "a", "value": 3.0}], unit="ug/m3")
        self.assertEqual(table.units, ("", "ug/m3"))

    def test_flag_emphasises_value(self):
        rows = [{"value": 1.0, "above_standard_level": True}, {"value": 2.0, "above_standard_level": False}]
        table = report_table(["value", "above_standard_level"], rows)
        self.assertTrue(table.rows[0][0].emphasis)
        self.assertFalse(table.rows[1][0].emphasis)

    def test_empty_table(self):
        table = report_table(["a", "b"], [])
        self.assertEqual(table.rows, ())
        self.assertEqual(table.total_rows, 0)
        self.assertFalse(table.truncated)


class MixedUnitTests(unittest.TestCase):
    def test_each_value_is_truncated_only_in_the_standards_unit(self):
        rows = [{"value": 0.07592, "unit": "ppm"}, {"value": 75.92, "unit": "ppb"}]
        table = report_table(["value", "unit"], rows, pollutant="o3", unit="ppm")
        self.assertEqual([r[0].text for r in table.rows], ["0.075", "75.92"])
        self.assertEqual([r[1].text for r in table.rows], ["ppm", "ppb"])
        self.assertIsNone(table.units)


class CapTests(unittest.TestCase):
    def test_rows_over_the_cap_are_cut_with_a_notice(self):
        rows = [{"n": i} for i in range(5312)]
        table = report_table(["n"], rows)
        self.assertEqual(len(table.rows), MAX_REPORT_ROWS)
        self.assertEqual(table.rows[0][0].text, "0")
        self.assertEqual(table.rows[-1][0].text, "1999")
        self.assertEqual(table.total_rows, 5312)
        self.assertTrue(table.truncated)
        self.assertEqual(table.notice, "The table shows the first 2,000 of 5,312 rows.")

    def test_exactly_the_cap_has_no_notice(self):
        table = report_table(["n"], [{"n": i} for i in range(MAX_REPORT_ROWS)])
        self.assertFalse(table.truncated)
        self.assertIsNone(table.notice)


if __name__ == "__main__":
    unittest.main()
