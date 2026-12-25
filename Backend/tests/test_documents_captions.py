"""The lineage part of figure and table captions, built from what a chart or table recorded."""
from __future__ import annotations

import unittest

from tta_backend.documents.captions import (
    LineageText,
    date_span,
    lineage,
    lineage_text,
    panel_dates,
    product_name,
    quantity_text,
    recorded_sources,
    source_handles,
)
from tta_backend.documents.resolve import Panel, ResolvedFigure, ResolvedTable, caption_tail, figure_caption, table_caption

MAP_METADATA = {"has_coordinates": True, "colouring": {"method": "aqi_category", "pollutant": "pm25"}}


def source(product: str = "EPA AQS", quantity: str = "PM2.5 daily mean", start: str = "2026-07-15", end: str = "2026-07-17", handle: str = "h1") -> dict:
    return {"handle": handle, "kind": "table", "product": product, "quantity": quantity, "unit": "ug/m3",
            "period": {"start": start, "end": end}}


def monitor_map(sites: int, **kwargs: str) -> dict:
    return {
        "title": "PM2.5 by AQI category",
        "rows": [{"site_id": f"34-001-{i:04d}"} for i in range(sites)],
        "metadata": {**MAP_METADATA, "sources": [source(**kwargs)], "source_handles": [kwargs.get("handle", "h1")]},
    }


class DateSpanTests(unittest.TestCase):
    def test_one_day(self):
        self.assertEqual(date_span([{"start": "2026-07-15", "end": "2026-07-15"}]), "July 15, 2026")

    def test_days_of_one_month(self):
        self.assertEqual(date_span([{"start": "2026-07-15", "end": "2026-07-17"}]), "July 15–17, 2026")

    def test_across_months_and_years(self):
        self.assertEqual(date_span([{"start": "2026-06-30", "end": "2026-07-02"}]), "June 30 – July 2, 2026")
        self.assertEqual(
            date_span([{"start": "2025-12-30", "end": "2026-01-02"}]), "December 30, 2025 – January 2, 2026",
        )

    def test_periods_are_joined_and_datetimes_read_as_days(self):
        spans = [{"start": "2026-07-16T00:00:00Z", "end": "2026-07-16T23:00:00Z"}, {"start": "2026-07-15", "end": "2026-07-15"}]
        self.assertEqual(date_span(spans), "July 15–16, 2026")

    def test_unreadable_periods_are_left_out(self):
        self.assertIsNone(date_span([{"start": "soon", "end": "later"}]))
        self.assertIsNone(date_span([]))


class PanelDatesTests(unittest.TestCase):
    @staticmethod
    def dated(start: str, end: str | None = None) -> dict:
        return {"metadata": {"sources": [source(start=start, end=end or start)]}}

    def test_days_in_one_year_drop_the_year(self):
        self.assertEqual(panel_dates([self.dated("2023-06-06"), self.dated("2023-06-07")]), ["June 6", "June 7"])
        self.assertEqual(panel_dates([self.dated("2023-06-30", "2023-07-02"), self.dated("2023-07-03")]),
                         ["June 30 – July 2", "July 3"])

    def test_days_across_years_keep_them(self):
        self.assertEqual(panel_dates([self.dated("2025-12-31"), self.dated("2026-01-01")]),
                         ["December 31, 2025", "January 1, 2026"])

    def test_repeated_or_missing_days_give_none(self):
        self.assertIsNone(panel_dates([self.dated("2023-06-06"), self.dated("2023-06-06")]))
        self.assertIsNone(panel_dates([self.dated("2023-06-06"), {"title": "no sources"}]))


class LineageTests(unittest.TestCase):
    def test_a_monitor_map_names_quantity_monitors_area_dates_and_source(self):
        self.assertEqual(
            lineage([monitor_map(10)], area="New Jersey", preliminary=True),
            "PM2.5 daily mean at 10 monitors, New Jersey, July 15–17, 2026. Source: EPA AQS (preliminary).",
        )

    def test_airnow_is_always_preliminary(self):
        text = lineage([monitor_map(1, product="AirNow")])
        self.assertTrue(text.endswith("Source: AirNow (preliminary)."), text)
        self.assertIn("at 1 monitor,", text)

    def test_a_time_series_counts_its_lines_as_monitors(self):
        chart = {
            "type": "timeseries",
            "series": [{"label": "Camden"}, {"label": "Newark"}],
            "provenance": {"sources": [source(quantity="Ozone concentration", start="2026-11-25", end="2026-11-25")]},
        }
        self.assertEqual(
            lineage([chart], area="New Jersey"),
            "Ozone concentration at 2 monitors, New Jersey, November 25, 2026. Source: EPA AQS.",
        )

    def test_panels_count_distinct_monitors_and_join_their_dates(self):
        first = monitor_map(3, start="2026-07-15", end="2026-07-15")
        second = monitor_map(4, start="2026-07-16", end="2026-07-16")
        self.assertIn("at 4 monitors, July 15–16, 2026.", lineage([first, second]))

    def test_a_polygon_map_counts_polygons(self):
        chart = {"type": "polygon_map", "feature_count": 3,
                 "provenance": {"sources": [source(product="NOAA HMS smoke", quantity="Smoke extent")]}}
        self.assertEqual(lineage([chart]), "Smoke extent, 3 polygons, July 15–17, 2026. Source: NOAA HMS smoke.")

    def test_a_fire_map_counts_no_polygons_and_smoke_with_fires_does(self):
        fires = source(product="NASA FIRMS active fires", quantity="fire_radiative_power")
        chart = {"type": "polygon_map", "feature_count": 0, "polygons": [], "overlays": {"points": {}},
                 "provenance": {"sources": [fires]}}
        self.assertEqual(lineage([chart]), "Active fire detections, July 15–17, 2026. Source: NASA FIRMS active fires.")
        both = {**chart, "feature_count": 3, "polygons": [{}],
                "provenance": {"sources": [source(product="NOAA HMS smoke", quantity="smoke_extent"), fires]}}
        self.assertIn("Smoke extent and active fire detections, 3 polygons", lineage([both]))

    def test_nothing_recorded_gives_nothing(self):
        self.assertEqual(lineage([{"type": "heatmap"}]), "")

    def test_more_quantities_than_fit_are_left_out(self):
        chart = {"type": "heatmap", "provenance": {"sources": [
            source(quantity="A", handle="h1"), source(quantity="B", handle="h2"), source(quantity="C", handle="h3"),
        ]}}
        self.assertEqual(lineage([chart]), "July 15–17, 2026. Source: EPA AQS.")


class QuantityTextTests(unittest.TestCase):
    def test_qualifiers_snake_case_and_names_are_tidied(self):
        self.assertEqual(
            quantity_text("Ozone the daily maximum 8-hour average (highest across a site's instruments)"),
            "Ozone daily maximum 8-hour average",
        )
        self.assertEqual(quantity_text("no2_tropospheric_column"), "NO2 tropospheric column")
        self.assertEqual(quantity_text("Ozone daily maximum 8-hour average, truncated to 3 decimals in ppm"),
                         "Ozone daily maximum 8-hour average")
        self.assertEqual(quantity_text("PM2.5 daily mean"), "PM2.5 daily mean")
        self.assertEqual(quantity_text("temperature_850hpa"), "Temperature at 850 hPa")

    def test_a_snake_case_quantity_starts_its_sentence_in_capitals(self):
        chart = {"type": "heatmap", "provenance": {"sources": [source(quantity="smoke_extent")]}}
        self.assertTrue(lineage([chart]).startswith("Smoke extent, July 15–17, 2026."))


class CaptionTests(unittest.TestCase):
    """A caption: lineage's what, where and when, a panel key, the writer's sentence, then the source."""

    LINEAGE = LineageText(what="Ozone concentration, New Jersey, June 1–30, 2024.", source="Source: EPA AQS.")

    def test_lineage_splits_into_what_and_source(self):
        text = lineage_text([monitor_map(10)], area="New Jersey")
        self.assertEqual(text, LineageText(
            what="PM2.5 daily mean at 10 monitors, New Jersey, July 15–17, 2026.", source="Source: EPA AQS.",
        ))
        self.assertEqual(str(text), lineage([monitor_map(10)], area="New Jersey"))

    def test_lineage_dates_are_prose(self):
        text = lineage_text([monitor_map(2, start="2024-06-01", end="2024-06-30")])
        self.assertIn("June 1–30, 2024", text.what)
        self.assertNotIn("2024-06", text.what)

    def test_the_writer_sentence_sits_between_the_lineage_and_the_source(self):
        self.assertEqual(
            caption_tail(self.LINEAGE, "each line is one monitor"),
            ". Ozone concentration, New Jersey, June 1–30, 2024. each line is one monitor. Source: EPA AQS.",
        )

    def test_an_empty_or_missing_sentence_adds_nothing(self):
        for sentence in (None, "", "  "):
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    caption_tail(self.LINEAGE, sentence), ". Ozone concentration, New Jersey, June 1–30, 2024. Source: EPA AQS.",
                )
        self.assertEqual(caption_tail(LineageText(), None), ".")

    def test_a_sentence_repeating_the_lineage_or_a_title_is_left_out(self):
        titles = ["Each line of EPA AQS daily Ozone at 10 monitors, 2024-06-01 to 2024-06-30: minimum, mean and maximum"]
        for sentence in (
            "ozone concentration new jersey june 1 30 2024",
            "Ozone concentration, New Jersey, June 1-30, 2024",
            "EACH LINE OF EPA AQS DAILY OZONE AT 10 MONITORS, 2024-06-01 TO 2024-06-30: MINIMUM, MEAN AND MAXIMUM.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    caption_tail(self.LINEAGE, sentence, titles=titles),
                    ". Ozone concentration, New Jersey, June 1–30, 2024. Source: EPA AQS.",
                )

    def test_a_table_caption_drops_its_title(self):
        title = "Each line of EPA AQS daily Ozone at 10 monitors, 2024-06-01 to 2024-06-30: minimum, mean and maximum."
        table = ResolvedTable("tbl_000000000001", title, None, self.LINEAGE)
        self.assertEqual(
            table_caption(table, "Each line of EPA AQS daily ozone readings: minimum, mean and maximum."),
            ". Ozone concentration, New Jersey, June 1–30, 2024. Each line of EPA AQS daily ozone readings: minimum, "
            "mean and maximum. Source: EPA AQS.",
        )
        self.assertEqual(table_caption(table, title), ". Ozone concentration, New Jersey, June 1–30, 2024. Source: EPA AQS.")

    def test_a_figure_caption_drops_its_title_and_keys_panels_by_their_days(self):
        def dated(day: str) -> dict:
            return {**monitor_map(3, start=day, end=day), "title": f"PM2.5 by AQI category, {day}"}

        one = ResolvedFigure((Panel("tbl_000000000001", dated("2026-07-15"), "monitor_map", None),), self.LINEAGE)
        self.assertEqual(figure_caption(one, None), ". Ozone concentration, New Jersey, June 1–30, 2024. Source: EPA AQS.")
        panels = ResolvedFigure(tuple(
            Panel(f"tbl_00000000000{i}", dated(day), "monitor_map", None)
            for i, day in enumerate(("2026-07-15", "2026-07-16"), start=1)
        ), self.LINEAGE)
        self.assertEqual(
            figure_caption(panels, "Colours are AQI categories."),
            ". Ozone concentration, New Jersey, June 1–30, 2024. (a) July 15; (b) July 16. Colours are AQI categories. "
            "Source: EPA AQS.",
        )


class SourcesTests(unittest.TestCase):
    def test_chart_and_table_sources_and_handles(self):
        chart = {"provenance": {"sources": [source(handle="h1")], "source_handles": ["h1", "h2"]}}
        self.assertEqual([s["handle"] for s in recorded_sources(chart)], ["h1"])
        self.assertEqual(source_handles(chart), ["h1", "h2"])
        table = {"metadata": {"sources": [source(handle="h3")], "source_handles": ["h3"]}}
        self.assertEqual(source_handles(table), ["h3"])

    def test_a_product_not_in_the_registry_is_credited_by_name(self):
        self.assertEqual(product_name("EPA AQS"), "EPA AQS")


if __name__ == "__main__":
    unittest.main()
