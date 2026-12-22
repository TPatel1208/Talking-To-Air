"""How a finding prints: count and date units, dates as prose, superscripts, grouping and pollutant decimals."""
from __future__ import annotations

import datetime
import unittest

from tta_backend.datasets.printing import (
    finding_number,
    format_value,
    parse_dates,
    printed_finding,
    printed_unit,
    prose_dates,
    short_date,
    shown_unit,
    table_date,
    unit_key,
)


class CountUnitTests(unittest.TestCase):
    def test_a_unit_that_only_says_count_prints_nothing(self):
        for unit in ("count", "Count", "COUNTS", "number", "#", "n", "N", " count "):
            with self.subTest(unit=unit):
                self.assertEqual(printed_finding(11, unit), "11")

    def test_a_unit_naming_what_was_counted_prints(self):
        self.assertEqual(printed_finding(5, "days"), "5 days")
        self.assertEqual(printed_finding(10, "monitors"), "10 monitors")
        self.assertEqual(printed_finding(0, "days"), "0 days")


class DateTests(unittest.TestCase):
    def test_a_date_prints_as_prose_without_a_date_or_day_unit(self):
        for unit in (None, "date", "dates", "Date", "day", "days"):
            with self.subTest(unit=unit):
                self.assertEqual(printed_finding("2024-06-03", unit), "June 3, 2024")

    def test_dates_in_one_month_name_it_once(self):
        value = "2024-06-03, 2024-06-04, 2024-06-20, 2024-06-21, 2024-06-26"
        self.assertEqual(printed_finding(value, "date"), "June 3, 4, 20, 21 and 26, 2024")

    def test_dates_across_months_name_each_month(self):
        self.assertEqual(printed_finding("2024-06-30, 2024-07-02", "dates"), "June 30 and July 2, 2024")
        self.assertEqual(printed_finding("2024-06-29,2024-06-30,2024-07-01", None), "June 29, 30 and July 1, 2024")

    def test_dates_across_years_each_carry_their_year(self):
        self.assertEqual(
            printed_finding("2023-12-31, 2024-01-02, 2024-01-03", "date"),
            "December 31, 2023, January 2, 2024 and January 3, 2024",
        )

    def test_dates_print_in_order_each_once(self):
        days = [datetime.date(2024, 6, 4), datetime.date(2024, 6, 3), datetime.date(2024, 6, 4)]
        self.assertEqual(prose_dates(days), "June 3 and 4, 2024")

    def test_a_date_unit_after_text_that_is_not_a_date_prints(self):
        self.assertEqual(printed_finding("unknown", "date"), "unknown date")
        self.assertIsNone(parse_dates("2024-06-03, soon"))
        self.assertIsNone(parse_dates("2024-02-30"))
        self.assertEqual(printed_finding("smoke", None), "smoke")

    def test_a_day_unit_after_a_number_prints(self):
        self.assertEqual(printed_finding(3, "day"), "3 day")


class TableDateTests(unittest.TestCase):
    def test_a_table_cell_prints_a_short_date(self):
        self.assertEqual(short_date(datetime.date(2024, 6, 3)), "Jun 3, 2024")
        self.assertEqual(table_date("2024-06-03"), "Jun 3, 2024")
        self.assertEqual(table_date("2024-12-30 14:00"), "Dec 30, 2024 14:00")
        self.assertEqual(table_date("2024-06-03T07:05"), "Jun 3, 2024 07:05")

    def test_other_text_is_not_a_date(self):
        for text in ("2024-13-01", "June 3", "2024-06-03 and later", "34-021-0005", ""):
            self.assertIsNone(table_date(text), text)


class SuperscriptTests(unittest.TestCase):
    def test_squares_and_cubes_print_as_superscripts(self):
        cases = {
            "km2": "km²", "m2": "m²", "m3": "m³", "ug/m3": "µg/m³", "µg/m3": "µg/m³", "μg/m3": "µg/m³",
            "µg/m³": "µg/m³", "molecules/cm2": "molecules/cm²", "ppb": "ppb", "monitor-days": "monitor-days",
        }
        for unit, printed in cases.items():
            with self.subTest(unit=unit):
                self.assertEqual(printed_unit(unit), printed)

    def test_the_superscript_is_only_in_the_printed_unit(self):
        self.assertEqual(printed_finding(138940.5, "km2"), "138,941 km²")
        self.assertEqual(shown_unit(1.5, "ug/m3"), "µg/m³")
        self.assertEqual(unit_key("km²"), unit_key("km2"))


class NumberTests(unittest.TestCase):
    def test_floats_from_a_thousand_print_whole_and_grouped(self):
        self.assertEqual(finding_number(138940.5, None), "138,941")
        self.assertEqual(finding_number(1000.0, None), "1,000")
        self.assertEqual(finding_number(-2500.4, None), "-2,500")
        self.assertEqual(finding_number(1234567.8, None), "1,234,568")

    def test_integers_from_ten_thousand_are_grouped(self):
        self.assertEqual(finding_number(12345, None), "12,345")
        self.assertEqual(finding_number(9999, None), "9999")
        self.assertEqual(finding_number(11, None), "11")

    def test_smaller_values_keep_the_plain_rules(self):
        self.assertEqual(finding_number(999.456, None), "999.46")
        self.assertEqual(finding_number(12.345, None), "12.35")
        self.assertEqual(finding_number(0.012345, None), "0.0123")
        self.assertEqual(finding_number(5.0, None), "5")

    def test_pollutant_decimals_are_unchanged(self):
        self.assertEqual(printed_finding(0.0709, "ppm", "o3"), "0.070 ppm")
        self.assertEqual(printed_finding(35.49, "ug/m3", "pm25"), "35.4 µg/m³")
        self.assertEqual(finding_number(1234.56, "pm25"), format_value(1234.56, "pm25"))
        self.assertEqual(format_value(0.0709, "o3"), "0.070")


if __name__ == "__main__":
    unittest.main()
