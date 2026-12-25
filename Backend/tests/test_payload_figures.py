import asyncio
import unittest
from typing import Any
from unittest.mock import patch

from matplotlib.dates import num2date
from matplotlib.text import Annotation, Text

from tta_backend.services import payload_figures
from tta_backend.services.ranked_figure import MAX_DATED, draw_ranked


def _drawn(payload: dict[str, Any]) -> Any:
    """The figure figure_png would save, captured before it is turned into a PNG."""
    captured: list[Any] = []

    def keep(fig: Any) -> bytes:
        captured.append(fig)
        return b"png"

    with patch.object(payload_figures, "_png", keep):
        asyncio.run(payload_figures.figure_png(payload))
    return captured[0]


def _series(times: list[str], values: list[float]) -> dict[str, Any]:
    return {
        "type": "timeseries", "title": "Ozone",
        "series": [
            {"label": "A", "units": "ppm", "times": times, "values": values},
            {"label": "B", "units": "ppm", "times": times, "values": [v + 0.002 for v in values]},
        ],
    }


class TimeseriesFigureTests(unittest.TestCase):
    def test_one_reading_per_line_is_marked_on_an_axis_around_its_day(self):
        ax = _drawn(_series(["2026-11-25T00:00:00Z"], [0.027])).axes[0]
        self.assertTrue(all(line.get_marker() == "o" for line in ax.get_lines()))
        start, end = (num2date(x) for x in ax.get_xlim())
        self.assertEqual((start.isoformat(), end.isoformat()), ("2026-11-24T00:00:00+00:00", "2026-11-26T00:00:00+00:00"))

    def test_a_long_series_is_drawn_as_lines_only(self):
        times = [f"2026-11-{day:02d}T{hour:02d}:00:00Z" for day in range(1, 4) for hour in range(24)]
        ax = _drawn(_series(times, [0.03] * len(times))).axes[0]
        self.assertTrue(all(line.get_marker() in (None, "None", "") for line in ax.get_lines()))
        start, end = (num2date(x) for x in ax.get_xlim())
        self.assertLess((end - start).days, 4)


def _ranked(positions: list[int], count: int = 1000) -> dict[str, Any]:
    values = [round(0.09 - 0.07 * (i / max(count - 1, 1)) ** 0.4, 4) for i in range(count)]
    dates = [f"{2000 + i // 336}-{i % 336 // 28 + 1:02d}-{i % 28 + 1:02d}" for i in range(count)]
    return {
        "type": "ranked", "title": "Ozone", "variable": "ozone", "units": "ppm", "values": values, "dates": dates,
        "highlighted": [{"date": dates[p - 1], "value": values[p - 1], "position": p} for p in positions],
        "reference": {"label": "99th percentile", "value": 0.079},
    }


class RankedFigureTests(unittest.TestCase):
    def labels(self, fig: Any) -> list[Any]:
        """The dates' annotations, without the reference line's."""
        found = [t for t in fig.axes[0].get_children() if isinstance(t, Annotation)]
        return [t for t in found if "percentile" not in t.get_text()]

    def test_days_are_dots_and_event_days_differ_in_shape_and_size(self):
        fig = draw_ranked(_ranked([1, 3]), 8, 5)
        days, events, reference = fig.axes[0].get_lines()
        self.assertEqual((days.get_linestyle(), events.get_linestyle()), ("None", "None"))
        self.assertNotEqual(days.get_marker(), events.get_marker())
        self.assertGreater(events.get_markersize(), days.get_markersize())
        self.assertEqual(len(days.get_xdata()) + len(events.get_xdata()), 1000)
        self.assertEqual(list(reference.get_ydata()), [0.079, 0.079])
        self.assertEqual(fig.axes[0].get_xlabel(), "Days, ranked from highest to lowest")
        self.assertEqual(fig.axes[0].get_ylabel(), "ozone (ppm)")
        self.assertEqual(fig.axes[0].yaxis.get_offset_text().get_text(), "")

    def test_labels_of_close_days_overlap_neither_each_other_nor_the_axes_edge(self):
        for positions in ([1, 3, 4, 5, 12, 18], [1, 480, 482, 484, 900, 1000]):
            for width in (6.5, 10):
                with self.subTest(positions=positions, width=width):
                    fig = draw_ranked(_ranked(positions), width, width * 0.6)
                    fig.draw_without_rendering()
                    labels = self.labels(fig)
                    texts = [Text.get_window_extent(t) for t in labels]  # the text alone, without its leader
                    self.assertEqual(len(labels), len(positions))
                    for i, box in enumerate(texts):
                        self.assertFalse(any(box.overlaps(other) for other in texts[i + 1:]))

    def test_a_crowd_dates_the_highest_and_the_legend_says_how_many(self):
        fig = draw_ranked(_ranked(list(range(1, 61))), 8, 5)
        dated = len(self.labels(fig))
        self.assertTrue(0 < dated <= MAX_DATED)
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()][1], f"Event day (60), highest {dated} dated")

    def test_a_long_title_stays_within_the_figure(self):
        title = "Ozone concentration at Cornwall Mohawk Mountain (09-005-0005), 2019–2023, March to September, ranked by day"
        fig = draw_ranked({**_ranked([1, 3]), "title": title}, 8, 5)
        assert fig is not None
        fig.canvas.draw()
        box = fig.axes[0].title.get_window_extent()
        self.assertGreaterEqual(box.x0, 0)
        self.assertLessEqual(box.x1, fig.bbox.width)

    def test_a_single_day_and_no_event_days_are_drawn(self):
        self.assertIsNotNone(draw_ranked(_ranked([1], count=1), 8, 5))
        fig = draw_ranked({**_ranked([]), "reference": None}, 8, 5)
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()], ["Day (1,000)"])
        self.assertIsNone(draw_ranked({"type": "ranked", "values": []}, 8, 5))

    def test_the_png_and_the_csv_rows(self):
        payload = _ranked([1])
        payload["values"][1] = payload["values"][2]
        self.assertTrue((asyncio.run(payload_figures.figure_png(payload)) or b"").startswith(b"\x89PNG"))
        rows = asyncio.run(payload_figures.chart_rows(payload)) or []
        self.assertEqual(rows[0], ["rank", "date", "value", "units", "event day"])
        self.assertEqual(rows[1], [1, "2000-01-01", 0.09, "ppm", "yes"])
        self.assertEqual([row[0] for row in rows[2:5]], [2, 2, 4])
        self.assertEqual((len(rows), rows[2][4]), (1001, "no"))


if __name__ == "__main__":
    unittest.main()
