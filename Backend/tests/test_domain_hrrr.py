"""The HRRR archive's geometry, decoding, winds and fetching; no network."""
import asyncio
import datetime
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
from numcodecs.blosc import Blosc

from tta_backend.domain.weather import hrrr
from tta_backend.domain.weather.variables import VARIABLES

FIXTURES = Path(__file__).parent / "fixtures" / "hrrr"
HOUR = datetime.datetime(2024, 8, 15, 18, tzinfo=datetime.UTC)
OLD_HOUR = datetime.datetime(2019, 8, 1, 18, tzinfo=datetime.UTC)
NEWARK = (40.69, -74.17)


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def packed(chunk: np.ndarray, dtype: str = "<f4") -> bytes:
    return bytes(Blosc(cname="lz4", clevel=5).encode(np.ascontiguousarray(chunk.astype(dtype))))


def cells(*places: tuple[float, float]) -> hrrr.Cells:
    return hrrr.nearest_cells(np.array([p[0] for p in places]), np.array([p[1] for p in places]))


def served(variable: str, hour: datetime.datetime, where: hrrr.Cells, *contents: bytes) -> dict[hrrr.Key, bytes]:
    return dict(zip(hrrr.chunk_keys(variable, [hour], where), contents, strict=True))


class GeometryTests(unittest.TestCase):
    def test_the_corners_noaa_publishes_are_the_grid_corners(self):
        # HRRR's first point and the archive's own latitude and longitude of the others.
        where = cells(
            (21.138123, -122.719528), (21.140547, -72.289718), (47.838623, -134.095480), (47.842195, -60.917193),
        )
        self.assertEqual(where.row.tolist(), [0, 0, 1058, 1058])
        self.assertEqual(where.col.tolist(), [0, 1798, 0, 1798])
        self.assertLess(where.distances_km().max(), 0.01)

    def test_newark_is_in_the_chunk_the_fixtures_hold(self):
        where = cells(NEWARK)
        self.assertEqual((where.row[0], where.col[0]), (693, 1548))
        self.assertEqual(where.chunks(), [(4, 10)])
        self.assertLess(where.distances_km()[0], 2.2)

    def test_places_off_the_domain_have_no_cell(self):
        where = cells((21.3, -157.9), (64.8, -147.7), (18.4, -66.1), (-90.0, 0.0), NEWARK)
        self.assertEqual(where.inside.tolist(), [False, False, False, False, True])
        self.assertEqual(where.chunks(), [(4, 10)])


class WindTests(unittest.TestCase):
    def test_grid_north_wind_turns_with_the_side_of_the_central_longitude(self):
        zero, one = np.zeros(3), np.ones(3)
        east, north = hrrr.to_true_north(zero, one, np.array([-70.0, -97.5, -124.0]))
        # The grid's north leans east of true north in the east, and west of it in the west.
        self.assertGreater(east[0], 0.25)
        self.assertAlmostEqual(east[1], 0.0)
        self.assertLess(east[2], -0.25)
        np.testing.assert_allclose(np.hypot(east, north), 1.0)

    def test_the_rotation_matches_the_projection_itself(self):
        lat, lon = np.array([44.8, 47.0, 32.0]), np.array([-68.8, -123.9, -97.0])
        x, y = hrrr._PROJ(lon, lat)
        # One metre along grid north, measured as true east and north.
        lon2, lat2 = hrrr._PROJ(x, y + 1.0, inverse=True)
        true_east, true_north = (lon2 - lon) * np.cos(np.radians(lat)), lat2 - lat
        east, north = hrrr.to_true_north(np.zeros(3), np.ones(3), lon)
        np.testing.assert_allclose(np.arctan2(east, north), np.arctan2(true_east, true_north), atol=1e-4)

    def test_direction_is_where_the_wind_comes_from(self):
        # On the central longitude the grid and true axes agree.
        where = cells((38.5, -97.5))
        for u, v, expected in ((0, -5, 0), (-5, 0, 90), (0, 5, 180), (5, 0, 270)):
            found = served(
                "wind_direction", HOUR, where, packed(np.full((150, 150), u)), packed(np.full((150, 150), v)),
            )
            self.assertAlmostEqual(float(hrrr.values("wind_direction", [HOUR], where, found).data[0, 0]) % 360, expected, places=3)

    def test_a_calm_has_no_direction(self):
        where = cells((38.5, -97.5))
        still = packed(np.zeros((150, 150)))
        read = hrrr.values("wind_direction", [HOUR], where, served("wind_direction", HOUR, where, still, still))
        self.assertTrue(np.isnan(read.data[0, 0]))
        self.assertTrue(read.present[0, 0])

    def test_a_wind_needs_both_components(self):
        where = cells(NEWARK)
        found = {hrrr.chunk_keys("wind_speed", [HOUR], where)[0]: fixture("20240815_18z_UGRD_4.10")}
        for variable in sorted(hrrr.WINDS):
            read = hrrr.values(variable, [HOUR], where, found)
            self.assertFalse(read.present.any() or np.isfinite(read.data).any())

    def test_the_captured_newark_wind_is_north_westerly_as_its_airport_reported(self):
        where = cells(NEWARK)
        winds = [fixture("20240815_18z_UGRD_4.10"), fixture("20240815_18z_VGRD_4.10")]
        read = {
            v: float(hrrr.values(v, [HOUR], where, served(v, HOUR, where, *winds)).data[0, 0])
            for v in ("wind_direction", "wind_speed", "eastward_wind", "northward_wind")
        }
        # The station gave 340 degrees and 3.1 m/s.
        self.assertAlmostEqual(read["wind_direction"], 331, delta=1)
        self.assertAlmostEqual(read["wind_speed"], 3.3, delta=0.1)
        self.assertGreater(read["eastward_wind"], 0)
        self.assertLess(read["northward_wind"], 0)


class DecodeTests(unittest.TestCase):
    def test_captured_values_are_in_the_shared_units(self):
        where = cells(NEWARK)
        height = hrrr.values("mixing_height", [HOUR], where, served("mixing_height", HOUR, where, fixture("20240815_18z_HPBL_4.10")))
        self.assertAlmostEqual(float(height.data[0, 0]), 2491.6, delta=0.1)
        self.assertEqual(height.half_precision, 0)
        warm = hrrr.values("air_temperature", [HOUR], where, served("air_temperature", HOUR, where, fixture("20240815_18z_TMP_4.10")))
        self.assertAlmostEqual(float(warm.data[0, 0]), 31.8, delta=0.1)

    def test_half_precision_hours_are_read_and_counted(self):
        where = cells(NEWARK)
        read = hrrr.values("height_500hpa", [OLD_HOUR], where, served("height_500hpa", OLD_HOUR, where, fixture("20190801_18z_HGT_4.10")))
        self.assertEqual(float(read.data[0, 0]), 5848.0)
        self.assertEqual(read.half_precision, 1)

    def test_overflowed_pressure_is_missing(self):
        chunk, _ = hrrr.decode(fixture("20190801_18z_MSLMA_4.10"))
        self.assertTrue(np.isnan(chunk).all())

    def test_fill_is_missing_in_either_precision(self):
        for dtype, fill in (("<f4", -9999.0), ("<f2", -10000.0)):
            values = np.full((150, 150), 5.0)
            values[0, 1] = fill
            chunk, half = hrrr.decode(packed(values, dtype))
            self.assertTrue(np.isnan(chunk[0, 1]))
            self.assertEqual((chunk[0, 0], half), (5.0, dtype == "<f2"))

    def test_other_content_is_refused(self):
        broken = bytearray(fixture("20240815_18z_TMP_4.10"))
        for content in (b"", b"<html>not a chunk</html>", packed(np.zeros((10, 10))), bytes(broken[:200])):
            with self.assertRaises(hrrr.HRRRUnreadable):
                hrrr.decode(content)

    def test_every_offered_variable_is_a_shared_one(self):
        self.assertLessEqual(set(hrrr.FIELDS), set(VARIABLES))
        self.assertNotIn("precipitation", hrrr.FIELDS)


class DarkHourTests(unittest.TestCase):
    NIGHT = datetime.datetime(2024, 8, 15, 6, tzinfo=datetime.UTC)

    def test_a_dark_field_with_no_chunks_is_zero_only_when_the_hour_was_archived(self):
        where = cells(NEWARK)
        [header] = hrrr.silent_dark_headers("solar_radiation", [self.NIGHT], where, {})
        self.assertTrue(header.url.endswith("/20240815_06z_anl.zarr/surface/DSWRF/surface/DSWRF/.zarray"))
        read = hrrr.values("solar_radiation", [self.NIGHT], where, {}, {header: fixture("20240815_06z_DSWRF.zarray")})
        self.assertEqual(float(read.data[0, 0]), 0.0)
        self.assertTrue(np.isnan(hrrr.values("solar_radiation", [self.NIGHT], where, {}, {}).data[0, 0]))

    def test_daylight_and_other_variables_are_never_filled(self):
        where = cells(NEWARK)
        self.assertEqual(hrrr.silent_dark_headers("solar_radiation", [HOUR], where, {}), [])
        self.assertEqual(hrrr.silent_dark_headers("mixing_height", [self.NIGHT], where, {}), [])


class FetchTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch.object(hrrr, "RETRY_DELAY", 0)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.keys = [hrrr.Key(HOUR, "surface/HPBL", f"{row}.0") for row in range(8)]

    def fetch(self, handler) -> dict[hrrr.Key, bytes]:
        return asyncio.run(hrrr.fetch(self.keys, transport=httpx.MockTransport(handler)))

    def test_the_url_names_the_hour_level_and_chunk(self):
        self.assertEqual(
            self.keys[1].url,
            "https://hrrrzarr.s3.amazonaws.com/sfc/20240815/20240815_18z_anl.zarr/surface/HPBL/surface/HPBL/1.0",
        )

    def test_absent_objects_are_left_out(self):
        found = self.fetch(lambda r: httpx.Response(404 if r.url.path.endswith("3.0") else 200, content=b"x"))
        self.assertEqual(set(found), set(self.keys) - {self.keys[3]})

    def test_a_passing_error_is_retried(self):
        seen: dict[str, int] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen[request.url.path] = seen.get(request.url.path, 0) + 1
            return httpx.Response(503 if seen[request.url.path] == 1 else 200, content=b"x")

        self.assertEqual(len(self.fetch(handler)), 8)
        self.assertEqual(set(seen.values()), {2})

    def test_a_lasting_error_or_a_refusal_is_unavailable(self):
        def unreachable(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        for handler in (unreachable, lambda r: httpx.Response(500), lambda r: httpx.Response(403)):
            with self.assertRaises(hrrr.HRRRUnavailable):
                self.fetch(handler)

    def test_the_whole_read_has_a_deadline(self):
        async def slow(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(5)
            return httpx.Response(200)

        with patch.object(hrrr, "DEADLINE_SECONDS", 0.05), self.assertRaises(hrrr.HRRRUnavailable):
            self.fetch(slow)


if __name__ == "__main__":
    unittest.main()
