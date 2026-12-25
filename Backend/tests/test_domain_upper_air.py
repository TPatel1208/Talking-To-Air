"""Contours, barbs, highs and lows on fields whose answers are known."""
import unittest

import numpy as np

from tta_backend.domain.charts import upper_air as chart

LATS, LONS = np.arange(25.0, 49.01, 0.2), np.arange(-110.0, -74.99, 0.2)
LAT, LON = np.meshgrid(LATS, LONS, indexing="ij")


def bump(lat: float, lon: float, height: float, width: float = 4.0) -> np.ndarray:
    return height * np.exp(-(((LAT - lat) ** 2 + ((LON - lon) * np.cos(np.radians(lat))) ** 2) / (2 * width**2)))


def field(values: np.ndarray) -> chart.Field:
    return chart.Field(LATS, LONS, values)


class CentreTests(unittest.TestCase):
    def test_a_high_and_a_low_are_placed_with_their_heights(self):
        found = chart.centres(field(1500 + bump(40, -85, 60) - bump(32, -100, 90)))
        self.assertEqual([c["kind"] for c in found], ["low", "high"])
        low, high = found
        self.assertLess(abs(low["lat"] - 32) + abs(low["lon"] + 100), 0.6)
        self.assertLess(abs(high["lat"] - 40) + abs(high["lon"] + 85), 0.6)
        self.assertEqual((low["value"], high["value"]), (1410, 1560))

    def test_slight_bumps_and_a_plain_slope_have_no_centres(self):
        self.assertEqual(chart.centres(field(1500 + bump(40, -90, 3))), [])
        self.assertEqual(chart.centres(field(1500 + 10 * (LAT - 25))), [])

    def test_a_flat_high_counts_where_an_equal_low_does_not(self):
        gentle = bump(38, -92, 22)  # about 7 m above its surroundings 400 km away
        self.assertEqual([c["kind"] for c in chart.centres(field(1500 + gentle))], ["high"])
        self.assertEqual(chart.centres(field(1500 - gentle)), [])

    def test_a_centre_beside_missing_data_is_left_out(self):
        values = 1500 + bump(38, -92, 80)
        values[LON > -91.6] = np.nan
        self.assertEqual(chart.centres(field(values)), [])

    def test_no_values_and_tiny_grids_give_none(self):
        self.assertEqual(chart.centres(field(np.full(LAT.shape, np.nan))), [])
        self.assertEqual(chart.centres(chart.Field(LATS[:2], LONS[:2], np.zeros((2, 2)))), [])


class ContourTests(unittest.TestCase):
    def test_lines_are_at_multiples_of_the_interval_where_the_field_has_that_height(self):
        lines = chart.contour_lines(field(1400 + 10 * (LAT - 25)))["features"]
        self.assertEqual([f["properties"]["level"] for f in lines], [1410, 1440, 1470, 1500, 1530, 1560, 1590, 1620])
        for line in lines:
            lats = [lat for _, lat in line["geometry"]["coordinates"]]
            self.assertTrue(np.allclose(lats, 25 + (line["properties"]["level"] - 1400) / 10, atol=0.01))

    def test_nothing_is_drawn_through_missing_cells(self):
        values = 1400 + 10 * (LAT - 25)
        values[(LON > -100) & (LON < -90)] = np.nan
        for line in chart.contour_lines(field(values))["features"]:
            lons = [lon for lon, _ in line["geometry"]["coordinates"]]
            self.assertTrue(max(lons) <= -100 + 0.21 or min(lons) >= -90 - 0.21)

    def test_an_empty_field_has_no_lines(self):
        self.assertEqual(chart.contour_lines(field(np.full(LAT.shape, np.nan)))["features"], [])


class SmoothingTests(unittest.TestCase):
    def test_a_slope_is_kept_and_noise_is_removed(self):
        noise = np.random.default_rng(3).normal(0, 20, LAT.shape)
        smooth = chart.smoothed(field(1400 + 10 * (LAT - 25) + noise))
        inner = smooth.values[10:-10, 10:-10] - (1400 + 10 * (smooth.lats[10:-10, None] - 25))
        self.assertLess(float(np.abs(inner).max()), 12)
        self.assertLess(float(inner.std()), 4)

    def test_missing_cells_stay_missing_and_do_not_pull_their_neighbours(self):
        values = np.full(LAT.shape, 1500.0)
        values[LON < -100] = np.nan
        smooth = chart.smoothed(field(values))
        self.assertTrue(np.isnan(smooth.values[:, smooth.lons < -100.2]).all())
        self.assertTrue(np.allclose(smooth.values[:, smooth.lons > -99.8], 1500.0))

    def test_a_fine_grid_is_averaged_and_a_coarse_one_kept(self):
        fine = chart.Field(np.arange(30, 40, 0.03), np.arange(-90, -80, 0.03), np.ones((334, 334)))
        self.assertLess(chart.smoothed(fine).values.size, fine.values.size / 30)
        coarse = chart.Field(np.arange(30, 40, 0.5), np.arange(-90, -80, 0.625), np.ones((20, 16)))
        self.assertEqual(chart.smoothed(coarse).values.shape, (20, 16))


class BarbTests(unittest.TestCase):
    def test_the_direction_is_where_the_wind_comes_from_and_the_speed_is_in_knots(self):
        for (u, v), direction in {(10, 0): 270, (0, 10): 180, (-10, 0): 90, (0, -10): 0, (10, 10): 225}.items():
            barbs = chart.wind_barbs(field(np.full(LAT.shape, float(u))), field(np.full(LAT.shape, float(v))))
            self.assertEqual({b["direction"] % 360 for b in barbs}, {direction})
            self.assertAlmostEqual(barbs[0]["speed"], float(np.hypot(u, v)) * 1.943844, places=1)
            self.assertLessEqual(len({b["lon"] for b in barbs}), chart.BARBS_ACROSS)

    def test_no_barb_stands_where_there_is_no_wind(self):
        u = np.full(LAT.shape, 5.0)
        u[LON < -95] = np.nan
        barbs = chart.wind_barbs(field(u), field(np.zeros(LAT.shape)))
        self.assertTrue(barbs and all(b["lon"] > -95.5 for b in barbs))


if __name__ == "__main__":
    unittest.main()
