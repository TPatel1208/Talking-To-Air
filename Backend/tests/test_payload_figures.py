import asyncio
import unittest
from typing import Any
from unittest.mock import patch

from matplotlib.dates import num2date

from tta_backend.services import payload_figures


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


if __name__ == "__main__":
    unittest.main()
