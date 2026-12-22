import unittest

from tta_backend.documents.report_tables import (
    MAX_APPENDIX_VALUE_COLUMNS,
    MAX_PORTRAIT_COLUMNS,
    MAX_REPORT_ROWS,
    report_table,
    table_layout,
)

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


def days(count: int) -> list[str]:
    return [f"2024-06-{day:02d}" for day in range(1, count + 1)]


def line_rows(sites: int, dates: list[str]) -> list[dict]:
    """One row per site of a daily ozone series: site i reads 0.060 + i/1000 on every day but its last, which is
    missing, and 0.080 on the first day."""
    rows = []
    for i in range(sites):
        row = {"series": f"34-021-{i:04d}"}
        values = [0.080] + [0.060 + i / 1000] * (len(dates) - 2) + [None] if len(dates) > 1 else [0.080]
        row.update(dict(zip(dates, values, strict=True)))
        present = [v for v in values if v is not None]
        row.update(min=min(present), mean=sum(present) / len(present), max=max(present), count=len(present))
        rows.append(row)
    return rows


def texts(table):
    return [[c.text for c in row] for row in table.rows]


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

    def test_a_narrow_table_keeps_its_days_with_units_in_the_headers(self):
        row = {"series": "34-001-0001", "2023-06-06": 40.27, "2023-06-07": None, "min": 40.27, "mean": 40.27,
               "max": 40.27, "count": 1}
        table = report_table(self.COLUMNS, [row], pollutant="pm25", unit="ug/m3")

        self.assertEqual(table.layout, "line_summary")
        self.assertEqual(table.headers, (
            "Site ID", "Jun 6, 2023 (µg/m³)", "Jun 7, 2023 (µg/m³)", "Min (µg/m³)", "Mean (µg/m³)", "Max (µg/m³)",
            "Days with data", "Days above standard",
        ))
        self.assertEqual(texts(table), [["34-001-0001", "40.2", "—", "40.2", "40.2", "40.2", "1", "1"]])
        self.assertTrue(table.rows[0][1].emphasis)
        self.assertEqual(table.notes, ("Standard: 35.0 µg/m³ (24-hour).",))
        self.assertIsNone(table.daily)

    def test_a_wide_table_prints_a_summary_and_moves_its_days_to_daily(self):
        dates = days(30)
        rows = line_rows(12, dates)
        table = report_table(["series", *dates, "min", "mean", "max", "count"], rows, pollutant="o3", unit="ppm")

        self.assertEqual(table.headers, (
            "Site ID", "Min (ppm)", "Mean (ppm)", "Max (ppm)", "Days with data", "Days above standard",
        ))
        self.assertLessEqual(len(table.headers), MAX_PORTRAIT_COLUMNS)
        self.assertEqual(texts(table)[1], ["34-021-0001", "0.061", "0.061", "0.080", "29", "1"])
        self.assertEqual(table.notes, ("Standard: 0.070 ppm (8-hour).",))
        assert table.daily is not None
        self.assertEqual((table.daily.unit, table.daily.standard), ("ppm", "0.070 ppm (8-hour)"))

    def test_daily_values_are_turned_and_split_evenly_into_parts(self):
        dates = days(30)
        rows = line_rows(12, dates)
        table = report_table(["series", *dates, "min", "mean", "max", "count"], rows, pollutant="o3", unit="ppm")
        assert table.daily is not None
        first, second = table.daily.parts

        # 12 lines over at most 10 a part: two parts of 6, each led by the Date column.
        self.assertEqual(first.headers, ("Date", *(f"34-021-{i:04d}" for i in range(6))))
        self.assertEqual(second.headers, ("Date", *(f"34-021-{i:04d}" for i in range(6, 12))))
        self.assertTrue(all(len(p.headers) - 1 <= MAX_APPENDIX_VALUE_COLUMNS for p in table.daily.parts))
        self.assertEqual(len(first.rows), 30)
        self.assertEqual([c.text for c in first.rows[0]], ["Jun 1, 2024", *["0.080"] * 6])
        self.assertTrue(all(c.emphasis for c in first.rows[0][1:]))
        self.assertFalse(first.rows[1][1].emphasis)
        self.assertEqual(first.rows[-1][1].text, "—")
        self.assertEqual(second.rows[1][1].text, "0.066")

    def test_exactly_the_portrait_limit_stays_whole(self):
        # Site ID, the days, min, mean, max, days with data and days above: 9 columns with 3 days.
        dates = days(3)
        table = report_table(["series", *dates, "min", "mean", "max", "count"], line_rows(2, dates), pollutant="o3", unit="ppm")
        self.assertEqual(len(table.headers), MAX_PORTRAIT_COLUMNS)
        self.assertIsNone(table.daily)
        dates = days(4)
        table = report_table(["series", *dates, "min", "mean", "max", "count"], line_rows(2, dates), pollutant="o3", unit="ppm")
        self.assertIsNotNone(table.daily)

    def test_site_names_are_printed_when_known(self):
        dates = days(30)
        table = report_table(
            ["series", *dates, "min", "mean", "max", "count"], line_rows(2, dates), pollutant="o3", unit="ppm",
            site_names={"34-021-0000": "Camden"},
        )
        self.assertEqual(table.headers[:2], ("Site ID", "Site name"))
        self.assertEqual([row[1] for row in texts(table)], ["Camden", "—"])

    def test_appendix_columns_are_headed_by_site_name_over_id_when_known(self):
        dates = days(30)
        table = report_table(
            ["series", *dates, "min", "mean", "max", "count"], line_rows(2, dates), pollutant="o3", unit="ppm",
            site_names={"34-021-0000": "Camden"},
        )
        assert table.daily is not None
        (part,) = table.daily.parts
        self.assertEqual(part.headers, ("Date", "Camden\n34-021-0000", "34-021-0001"))

    def test_no_standard_without_days_or_in_another_unit(self):
        hourly = report_table(["series", "min", "mean", "max", "count"], [
            {"series": "a", "min": 1.0, "mean": 2.0, "max": 3.0, "count": 24},
        ], pollutant="o3", unit="ppm")
        self.assertEqual(hourly.headers, ("Site ID", "Min (ppm)", "Mean (ppm)", "Max (ppm)", "Values"))
        self.assertEqual(hourly.notes, ())
        dates = days(2)
        other = report_table(["series", *dates, "min", "mean", "max", "count"], line_rows(1, dates), pollutant="o3", unit="ppb")
        self.assertNotIn("Days above standard", other.headers)

    def test_monthly_columns_are_not_days(self):
        months = ["2024-01-01", "2024-02-01", "2024-03-01"]
        rows = [{"series": "a", **dict.fromkeys(months, 0.08), "min": 0.08, "mean": 0.08, "max": 0.08, "count": 3}]
        table = report_table(["series", *months, "min", "mean", "max", "count"], rows, pollutant="o3", unit="ppm")
        self.assertEqual(table.headers, (
            "Site ID", "Jan 1, 2024 (ppm)", "Feb 1, 2024 (ppm)", "Mar 1, 2024 (ppm)", "Min (ppm)", "Mean (ppm)",
            "Max (ppm)", "Values",
        ))
        self.assertFalse(any(c.emphasis for c in table.rows[0]))


class ExceedanceDaysTests(unittest.TestCase):
    def test_headers_carry_units_and_the_constant_level_becomes_a_note(self):
        table = report_table(EXCEEDANCE_COLUMNS, [exceedance_row()], pollutant="o3")
        # Measured prints as the value does at the reporting decimals, so it is left out.
        self.assertEqual(table.headers, ("Date", "Site ID", "Site name", "Value (ppm)", "AQI"))
        self.assertEqual(texts(table), [["Jul 16, 2026", "34-003-0010", "Leonia", "0.075", "133"]])
        self.assertEqual(table.notes, ("Standard: 0.070 ppm (8-hour).",))

    def test_measured_stays_when_it_differs_from_the_value(self):
        rows = [exceedance_row(), exceedance_row(value=0.071, measured=0.0789)]
        table = report_table(EXCEEDANCE_COLUMNS, rows, pollutant="o3")
        self.assertEqual(table.headers, ("Date", "Site ID", "Site name", "Value (ppm)", "Measured (ppm)", "AQI"))
        self.assertEqual([row[4] for row in texts(table)], ["0.075", "0.078"])

    def test_one_number_of_decimals_per_column(self):
        rows = [exceedance_row(value=0.08, measured=0.08), exceedance_row(value=0.0805, measured=0.0805)]
        table = report_table(EXCEEDANCE_COLUMNS, rows, pollutant="o3")
        self.assertEqual([row[3] for row in texts(table)], ["0.080", "0.080"])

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
        self.assertEqual(table.headers[3], "Value (ppm)")
        self.assertEqual(table.rows[0][3].text, "0.075")

    def test_other_unit_is_not_truncated(self):
        rows = [exceedance_row(unit="ppb", value=75.99, measured=75.9, level=70)]
        table = report_table(EXCEEDANCE_COLUMNS, rows, pollutant="o3")
        self.assertEqual(table.rows[0][3].text, "75.99")
        self.assertEqual(table.headers[3], "Value (ppb)")
        # No ozone NAAQS is set in ppb, so the note names no averaging period.
        self.assertEqual(table.notes, ("Standard: 70 ppb.",))

    def test_missing_aqi_prints_a_dash(self):
        table = report_table(EXCEEDANCE_COLUMNS, [exceedance_row(aqi=float("nan"))], pollutant="o3")
        self.assertEqual(table.rows[0][-1].text, "—")
        self.assertFalse(table.rows[0][-1].numeric)

    def test_numbers_are_right_aligned(self):
        row = report_table(EXCEEDANCE_COLUMNS, [exceedance_row()], pollutant="o3").rows[0]
        self.assertEqual([c.numeric for c in row], [False, False, False, True, True])

    def test_a_level_that_varies_stays_a_column(self):
        rows = [exceedance_row(), exceedance_row(level=0.075, value=0.08)]
        table = report_table(EXCEEDANCE_COLUMNS, rows, pollutant="o3")
        self.assertIn("NAAQS level (ppm)", table.headers)
        self.assertEqual(table.notes, ())


class MonitorSummaryTests(unittest.TestCase):
    def test_daily_columns_and_values(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row()], pollutant="o3")
        self.assertEqual(table.headers, (
            "Site ID", "Site name", "Date", "Value (ppm)", "Mean (ppm)", "Min (ppm)", "Max (ppm)", "Observations",
            "% observed",
        ))
        self.assertEqual(texts(table), [["34-003-0010", "Leonia", "Jul 16, 2026", "0.075", "0.051", "0.030", "0.075", "24", "100"]])

    def test_a_constant_data_column_stays(self):
        rows = [summary_row(), summary_row(site_id="34-003-0011", value=0.06)]
        table = report_table(SUMMARY_COLUMNS, rows, pollutant="o3")
        self.assertIn("Date", table.headers)
        self.assertEqual(table.notes, ())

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
        cells = dict(zip(table.headers, texts(table)[0], strict=True))
        self.assertEqual((cells["Mean (ppb)"], cells["Min (ppb)"], cells["Max (ppb)"]), ("51.23", "30.1", "75.99"))
        self.assertEqual(cells["Value (ppm)"], "0.075")

    def test_pm25_truncates_to_one_decimal(self):
        row = summary_row(units="Micrograms/cubic meter (LC)", unit="ug/m3", value=9.87, mean=9.87, min=3.99, max=15.0)
        table = report_table(SUMMARY_COLUMNS, [row], pollutant="pm25")
        cells = dict(zip(table.headers, texts(table)[0], strict=True))
        self.assertEqual(
            (cells["Value (µg/m³)"], cells["Mean (µg/m³)"], cells["Min (µg/m³)"], cells["Max (µg/m³)"]),
            ("9.8", "9.8", "3.9", "15.0"),
        )

    def test_no_emphasis_without_a_flag(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row()], pollutant="o3")
        self.assertFalse(any(c.emphasis for c in table.rows[0]))

    def test_flag_emphasises_the_value(self):
        table = report_table(SUMMARY_COLUMNS + ["above_standard_level"], [summary_row(above_standard_level=True)], pollutant="o3")
        self.assertEqual([c.emphasis for c in table.rows[0]].count(True), 1)
        self.assertTrue(table.rows[0][table.headers.index("Value (ppm)")].emphasis)

    def test_missing_statistics_print_a_dash(self):
        rows = [summary_row(min=None, observation_percent=float("nan")), summary_row(site_id="34-003-0011")]
        table = report_table(SUMMARY_COLUMNS, rows, pollutant="o3")
        cells = dict(zip(table.headers, texts(table)[0], strict=True))
        self.assertEqual((cells["Min (ppm)"], cells["% observed"]), ("—", "—"))

    def test_a_column_missing_in_every_row_is_left_out(self):
        rows = [summary_row(min=None), summary_row(site_id="34-003-0011", min=float("nan"))]
        table = report_table(SUMMARY_COLUMNS, rows, pollutant="o3")
        self.assertNotIn("Min (ppm)", table.headers)
        self.assertIn("Max (ppm)", table.headers)
        self.assertTrue(all(len(row) == len(table.headers) for row in table.rows))

    def test_site_name_falls_back_to_aqs_name(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row(name=None)], pollutant="o3")
        self.assertEqual(table.rows[0][1].text, "Leonia")

    def test_unknown_pollutant_prints_plain_at_three_decimals_at_most(self):
        table = report_table(SUMMARY_COLUMNS, [summary_row()])
        self.assertEqual(table.rows[0][3].text, "0.076")


class MonitorMapTests(unittest.TestCase):
    def test_layout(self):
        table = report_table(MAP_COLUMNS, [map_row()], pollutant="o3")
        self.assertEqual(table.layout, "monitor_map")
        self.assertEqual(table.headers, ("Site ID", "Site name", "Value (ppm)", "AQI category"))
        self.assertEqual(texts(table), [["34-003-0010", "Leonia", "0.075", "Unhealthy for Sensitive Groups"]])
        self.assertEqual(table.notes, ("Standard: 0.070 ppm (8-hour).",))
        self.assertTrue(table.rows[0][2].emphasis)

    def test_level_column_is_left_out_without_a_standard(self):
        columns = [c for c in MAP_COLUMNS if c not in ("standard_level", "above_standard_level")]
        table = report_table(columns, [map_row()], pollutant="o3")
        self.assertEqual(table.headers, ("Site ID", "Site name", "Value (ppm)", "AQI category"))
        self.assertEqual(table.notes, ())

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
        self.assertEqual(texts(table), [["Newark", "3", "0.457", "1,234,567", "Yes", "—"]])
        self.assertEqual([c.numeric for c in table.rows[0]], [False, True, True, True, False, False])

    def test_a_column_prints_one_number_of_decimals(self):
        rows = [{"lat": 40.87}, {"lat": 40.5}, {"lat": 41.0}]
        self.assertEqual([r[0] for r in texts(report_table(["lat"], rows))], ["40.87", "40.50", "41.00"])

    def test_decimals_stop_at_three(self):
        rows = [{"x": 0.04567}, {"x": 0.5}]
        self.assertEqual([r[0] for r in texts(report_table(["x"], rows))], ["0.046", "0.500"])

    def test_thousands_are_grouped_but_not_in_years(self):
        rows = [{"year": 2024, "people": 12345, "area": 1234.5}, {"year": 2025, "people": 9, "area": 2.0}]
        table = report_table(["year", "people", "area"], rows)
        self.assertEqual(texts(table), [["2024", "12,345", "1,234.5"], ["2025", "9", "2.0"]])

    def test_dates_print_short(self):
        rows = [{"day": "2024-06-03", "time": "2024-06-03 14:00", "text": "2024-06-03 and later"}]
        self.assertEqual(texts(report_table(["day", "time", "text"], rows)), [["Jun 3, 2024", "Jun 3, 2024 14:00", "2024-06-03 and later"]])

    def test_a_column_restating_another_is_left_out(self):
        rows = [{"site": "a", "value": 1.5, "copy": 1.5}, {"site": "b", "value": 2.5, "copy": 2.5}]
        self.assertEqual(report_table(["site", "value", "copy"], rows).headers, ("site", "value"))

    def test_equal_columns_stay_with_one_row_or_one_value(self):
        one_row = report_table(["a", "b"], [{"a": 1.5, "b": 1.5}])
        self.assertEqual(one_row.headers, ("a", "b"))
        same = report_table(["a", "b"], [{"a": 1, "b": 1}, {"a": 1, "b": 1}])
        self.assertEqual(same.headers, ("a", "b"))

    def test_equal_statistics_stay(self):
        rows = [{"min": 1.0, "max": 1.0}, {"min": 2.0, "max": 2.0}]
        self.assertEqual(report_table(["min", "max"], rows).headers, ("min", "max"))

    def test_a_constant_threshold_becomes_a_note(self):
        rows = [{"site": "a", "threshold": 35.0}, {"site": "b", "threshold": 35.0}]
        table = report_table(["site", "threshold"], rows)
        self.assertEqual(table.headers, ("site",))
        self.assertEqual(table.notes, ("Standard: 35.",))

    def test_nan_and_empty_string_print_a_dash(self):
        table = report_table(["a", "b"], [{"a": float("nan"), "b": ""}])
        self.assertEqual(texts(table), [["—", "—"]])
        # Every column is missing, so none is left out.
        table = report_table(["a", "b"], [{"a": None, "b": ""}] * 2)
        self.assertEqual(texts(table), [["—", "—"]] * 2)
        table = report_table(["a", "b", "c"], [{"a": 1, "b": None, "c": ""}, {"a": 2, "b": None, "c": "x"}])
        self.assertEqual((table.headers, texts(table)), (("a", "c"), [["1", "—"], ["2", "x"]]))

    def test_long_text_is_not_cut(self):
        text = "x" * 500
        self.assertEqual(report_table(["a"], [{"a": text}]).rows[0][0].text, text)

    def test_single_unit_column_moves_to_the_value_header(self):
        columns = ["site_id", "name", "lat", "lon", "value", "unit"]
        rows = [
            {"site_id": "a", "name": "A", "lat": 1.0, "lon": 2.0, "value": 0.0759, "unit": "ppm"},
            {"site_id": "b", "name": "B", "lat": 1.5, "lon": 2.5, "value": 0.05, "unit": "ppm"},
        ]
        table = report_table(columns, rows, pollutant="o3")
        self.assertEqual(table.headers, ("site_id", "name", "lat", "lon", "value (ppm)"))
        self.assertEqual(texts(table)[0], ["a", "A", "1.0", "2.0", "0.075"])

    def test_mixed_units_stay_a_column(self):
        rows = [{"value": 1.0, "unit": "ppm"}, {"value": 2.0, "unit": "ppb"}]
        table = report_table(["value", "unit"], rows)
        self.assertEqual(table.headers, ("value", "unit"))

    def test_table_unit_goes_in_the_value_header(self):
        table = report_table(["id", "value"], [{"id": "a", "value": 3.0}], unit="ug/m3")
        self.assertEqual(table.headers, ("id", "value (µg/m³)"))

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
        self.assertEqual(table.notes, ())


class MixedUnitTests(unittest.TestCase):
    def test_each_value_is_truncated_only_in_the_standards_unit(self):
        rows = [{"value": 0.07592, "unit": "ppm"}, {"value": 75.92, "unit": "ppb"}]
        table = report_table(["value", "unit"], rows, pollutant="o3", unit="ppm")
        self.assertEqual([r[0].text for r in table.rows], ["0.075", "75.92"])
        self.assertEqual([r[1].text for r in table.rows], ["ppm", "ppb"])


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
