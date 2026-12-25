"""EMBER's coverage, grid, file headers and range requests; no network."""
import asyncio
import hashlib
import struct
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import httpx
import numpy as np

from tests import ember_fixture
from tests.ember_fixture import DAYS, NEWARK, FakeEmber
from tta_backend.domain.smoke import ember

SMOKE_DAY = date(2023, 6, 7)


class EmberCase(unittest.TestCase):
    def setUp(self):
        for patcher in (patch.dict(ember._layouts, clear=True), patch.object(ember, "RETRY_DELAY", 0)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fetch(self, bucket: FakeEmber, days=(SMOKE_DAY,), runs=("base",)) -> ember.Fields:
        return asyncio.run(ember.fetch_days(days, runs, transport=bucket.transport))


class CoverageTests(unittest.TestCase):
    def test_the_season_starts_in_mid_april_and_ends_a_day_early_in_2023(self):
        for year in (2021, 2022, 2024, 2025):
            self.assertEqual(ember.season(year), (date(year, 4, 11), date(year, 9, 30)))
        self.assertEqual(ember.season(2023), (date(2023, 4, 11), date(2023, 9, 29)))
        self.assertIsNone(ember.season(2020))
        self.assertIsNone(ember.season(2026))

    def test_only_days_in_a_season_are_covered(self):
        for day in (date(2023, 4, 11), date(2023, 9, 29), date(2024, 9, 30)):
            self.assertTrue(ember.covered(day), day)
        for day in (date(2023, 4, 10), date(2023, 9, 30), date(2024, 1, 1), date(2020, 6, 1), date(2026, 6, 1)):
            self.assertFalse(ember.covered(day), day)


class GridTests(unittest.TestCase):
    def test_newark_is_in_its_cell(self):
        cells = ember.nearest_cells(np.array([NEWARK[0]]), np.array([NEWARK[1]]))
        self.assertEqual((cells.rows[0], cells.cols[0]), (85, 134))
        self.assertTrue(cells.inside[0])
        self.assertLess(abs(cells.lat[0] - NEWARK[0]), 0.25)
        self.assertLess(abs(cells.lon[0] - NEWARK[1]), 0.3)

    def test_every_centre_falls_in_its_own_cell(self):
        rows, cols = np.meshgrid(np.arange(ember.ROWS), np.arange(ember.COLS), indexing="ij")
        lon, lat = ember._PROJ(ember._X0 + (cols + 0.5) * 36000, ember._Y0 + (rows + 0.5) * 36000, inverse=True)
        cells = ember.nearest_cells(lat, lon)
        self.assertTrue(cells.inside.all())
        np.testing.assert_array_equal(cells.rows, rows)
        np.testing.assert_array_equal(cells.cols, cols)
        np.testing.assert_allclose(cells.lat, lat)
        np.testing.assert_allclose(cells.lon, lon)

    def test_the_edge_of_the_grid_is_the_edge_of_its_outer_cells(self):
        x = ember._X0 + np.array([1.0, -1.0, ember.COLS * 36000 - 1.0, ember.COLS * 36000 + 1.0])
        lon, lat = ember._PROJ(x, np.zeros(4), inverse=True)
        cells = ember.nearest_cells(lat, lon)
        self.assertEqual(cells.inside.tolist(), [True, False, True, False])
        self.assertEqual(cells.cols.tolist(), [0, 0, ember.COLS - 1, 0])

    def test_places_off_the_grid_have_no_cell(self):
        # Honolulu, Fairbanks, London, the south pole, and no place at all.
        cells = ember.nearest_cells(np.array([21.3, 64.8, 51.5, -90.0, np.nan]), np.array([-157.9, -147.7, -0.1, 0.0, np.nan]))
        self.assertFalse(cells.inside.any())
        self.assertEqual((cells.rows.tolist(), cells.cols.tolist()), ([0] * 5, [0] * 5))
        self.assertTrue(np.isnan(cells.lat).all() and np.isnan(cells.lon).all())


class HeaderTests(unittest.TestCase):
    def test_every_year_is_read_from_its_own_header(self):
        # Sizes are the ones the bucket reports for the whole files.
        expected = {
            2021: (date(2021, 4, 1), 183, 167730512), 2022: (date(2022, 4, 1), 183, 167730512),
            2023: (date(2023, 4, 11), 172, 35041656),
            2024: (date(2024, 4, 1), 183, 167730488), 2025: (date(2025, 4, 1), 183, 167730488),
        }
        for year, facts in expected.items():
            layout = ember_fixture.layout(year)
            self.assertEqual((layout.first_day, layout.records, layout.size), facts)
            first, last = ember.season(year)
            self.assertGreaterEqual(layout.offset(first), layout.begin)
            self.assertLess(layout.offset(last), layout.size)

    def test_a_day_the_file_does_not_hold_is_unreadable(self):
        layout = ember_fixture.layout(2023)
        for day in (date(2023, 4, 10), date(2023, 9, 30)):
            with self.assertRaises(ember.EmberUnreadable):
                layout.offset(day)


class MalformedHeaderTests(EmberCase):
    def refuse(self, content: bytes):
        size = ember_fixture.layout(2023).size
        bucket = FakeEmber(lambda request: ember_fixture.partial(content[:16384].ljust(16384, b"\0"), 0, size))
        with self.assertRaises(ember.EmberUnreadable):
            self.fetch(bucket)
        self.assertEqual(len(bucket.requests), 1)
        self.assertEqual(ember._layouts, {})

    def changed(self, old: bytes, new: bytes) -> bytes:
        content = ember_fixture.header(2023)
        self.assertIn(old, content)
        return content.replace(old, new)

    def test_something_other_than_netcdf_classic(self):
        for content in (b"", b"<?xml version='1.0'?><Error/>", b"\x89HDF\r\n\x1a\n", b"CDF\5" + ember_fixture.header(2023)[4:]):
            with self.subTest(content[:8]):
                self.refuse(content)

    def test_a_header_cut_anywhere(self):
        content = ember_fixture.header(2023)
        for cut in (4, 40, 400, 4000, len(content) - 200):
            with self.subTest(cut):
                self.refuse(content[:cut])

    def test_counts_that_are_negative_or_huge(self):
        content = ember_fixture.header(2023)
        for count in (-1, -(2**31), 2**31 - 1):
            for at in (4, 12, 16):  # records, dimensions, and the length of the first name
                with self.subTest(count=count, at=at):
                    self.refuse(content[:at] + struct.pack(">i", count) + content[at + 4:])

    def test_another_grid_or_variable(self):
        self.refuse(self.changed(struct.pack(">d", 36000.0), struct.pack(">d", 12000.0)))
        self.refuse(self.changed(b"XORIG", b"XORIH"))
        self.refuse(self.changed(b"O3_MDA8\0", b"O3_MDA9\0"))
        self.refuse(self.changed(b"ppbV", b"ppmV"))

    def test_a_header_that_does_not_add_up_to_the_file(self):
        whole = ember_fixture.header(2023).ljust(16384, b"\0")
        with self.assertRaises(ember.EmberUnreadable):
            self.fetch(FakeEmber(lambda request: ember_fixture.partial(whole, 0, 35041655)))


class FetchTests(EmberCase):
    def test_newark_under_the_june_2023_smoke(self):
        bucket = FakeEmber()
        fields = self.fetch(bucket, DAYS[2023], ember.RUNS)
        self.assertEqual(fields.days, DAYS[2023])
        self.assertEqual(list(fields.ozone), list(ember.RUNS))
        self.assertEqual({(f.shape, f.dtype.str) for f in fields.ozone.values()}, {((3, 148, 172), "<f4")})
        at = [[round(float(fields.ozone[run][d, 85, 134]), 2) for run in ember.RUNS] for d in range(3)]
        self.assertEqual(at, [[56.85, 42.93, 42.93], [70.31, 39.45, 39.46], [63.73, 42.29, 42.29]])
        self.assertEqual(len(bucket.requests), 3 + 9)
        digest = hashlib.sha256()
        for run in ember.RUNS:
            for day in DAYS[2023]:
                digest.update(ember_fixture.day_bytes(day, run))
        self.assertEqual(fields.sha256, digest.hexdigest())

    def test_days_in_two_years_come_from_both_files_in_order(self):
        fields = self.fetch(FakeEmber(), [DAYS[2025][1], SMOKE_DAY, DAYS[2025][1]], ["base"])
        self.assertEqual(fields.days, (SMOKE_DAY, DAYS[2025][1]))
        self.assertEqual([round(float(v), 2) for v in fields.ozone["base"][:, 85, 134]], [70.31, 65.97])
        self.assertEqual(fields.urls, (ember.file_url(2023, "base"), ember.file_url(2025, "base")))

    def test_the_last_day_of_one_season_and_the_first_of_the_next(self):
        days = (date(2021, 9, 30), date(2022, 4, 11))
        starts = []

        def answer(request):
            start = int(request.headers["range"].removeprefix("bytes=").split("-")[0])
            if start == 0:
                return None
            starts.append(start)
            year = 2021 if "/2021/" in str(request.url) else 2022
            return ember_fixture.partial(np.full((148, 172), year, ">f4").tobytes(), start, ember_fixture.layout(year).size)

        fields = self.fetch(FakeEmber(answer), days)
        self.assertEqual(fields.ozone["base"][:, 0, 0].tolist(), [2021, 2022])
        self.assertEqual(sorted(starts), sorted(ember_fixture.layout(d.year).offset(d) for d in days))

    def test_missing_values_are_nan(self):
        raw = np.full((148, 172), 40.0, ">f4")
        raw[0, :6] = [np.nan, np.inf, -9.999e36, 9.969e36, -1.0, 0.0]

        def answer(request):
            start = int(request.headers["range"].removeprefix("bytes=").split("-")[0])
            return ember_fixture.partial(raw.tobytes(), start, 35041656) if start else None

        field = self.fetch(FakeEmber(answer)).ozone["base"][0]
        self.assertEqual(np.isnan(field[0, :6]).tolist(), [True] * 5 + [False])
        self.assertEqual(int(np.isnan(field).sum()), 5)

    def test_uncovered_days_and_unknown_runs_are_refused_before_any_request(self):
        bucket = FakeEmber()
        for days, runs in (
            ([date(2023, 9, 30)], ["base"]), ([SMOKE_DAY, date(2020, 6, 1)], ["base"]), ([], ["base"]),
            ([SMOKE_DAY], []), ([SMOKE_DAY], ["no_smoke"]),
        ):
            with self.subTest(days=days, runs=runs), self.assertRaises(ValueError):
                self.fetch(bucket, days, runs)
        self.assertEqual(bucket.requests, [])

    def test_a_header_is_read_once(self):
        bucket = FakeEmber()
        self.fetch(bucket)
        self.fetch(bucket, [SMOKE_DAY + timedelta(days=1)])
        self.assertEqual(sum(r.headers["range"].startswith("bytes=0-") for r in bucket.requests), 1)


class RefusalTests(EmberCase):
    def day_answer(self, reply):
        """A bucket whose headers are real and whose days are ``reply``."""
        return FakeEmber(lambda request: None if request.headers["range"].startswith("bytes=0-") else reply(request))

    def test_a_passing_failure_is_tried_again(self):
        for failure in (429, 500, 503, httpx.ConnectError("no"), httpx.ReadTimeout("slow")):
            with self.subTest(failure):
                ember._layouts.clear()
                left = [failure, failure]

                def answer(request, left=left):
                    if not left:
                        return None
                    failed = left.pop()
                    if isinstance(failed, Exception):
                        raise failed
                    return httpx.Response(failed)

                self.assertEqual(self.fetch(FakeEmber(answer)).days, (SMOKE_DAY,))

    def test_a_lasting_failure_is_unavailable_and_not_remembered(self):
        bucket = FakeEmber(lambda request: httpx.Response(503))
        with self.assertRaises(ember.EmberUnavailable):
            self.fetch(bucket)
        self.assertEqual(len(bucket.requests), ember.ATTEMPTS)
        bucket.answer = None
        self.assertEqual(self.fetch(bucket).days, (SMOKE_DAY,))

    def test_the_whole_file_is_never_read_when_the_range_is_ignored(self):
        class Endless(httpx.AsyncByteStream):
            async def __aiter__(self):
                raise AssertionError("the body was read")
                yield b""

        bucket = FakeEmber(lambda request: httpx.Response(200, stream=Endless()))
        with self.assertRaises(ember.EmberUnreadable):
            self.fetch(bucket)
        self.assertEqual(len(bucket.requests), 1)

    def test_other_statuses_and_redirects_are_unreadable(self):
        for status in (302, 403, 404, 416):
            with self.subTest(status), self.assertRaises(ember.EmberUnreadable):
                bucket = FakeEmber(lambda request, s=status: httpx.Response(s, headers={"location": "https://example.com/"}))
                self.fetch(bucket)
            self.assertEqual(len(bucket.requests), 1)

    def test_a_day_of_the_wrong_length_or_place_is_unreadable(self):
        layout = ember_fixture.layout(2023)
        start, day = layout.offset(SMOKE_DAY), ember_fixture.day_bytes(SMOKE_DAY, "base")
        right = {"content-range": f"bytes {start}-{start + len(day) - 1}/{layout.size}"}
        replies = {
            "short": httpx.Response(206, content=day[:-4], headers=right),
            "long": httpx.Response(206, content=day + b"\0", headers=right),
            "short range": ember_fixture.partial(day[:-4], start, layout.size),
            "moved": ember_fixture.partial(day, start + 4, layout.size),
            "no range": httpx.Response(206, content=day),
        }
        for name, reply in replies.items():
            with self.subTest(name), self.assertRaises(ember.EmberUnreadable):
                self.fetch(self.day_answer(lambda request, r=reply: r))

    def test_a_replaced_file_has_its_header_read_again(self):
        layout = ember_fixture.layout(2023)
        start, day = layout.offset(SMOKE_DAY), ember_fixture.day_bytes(SMOKE_DAY, "base")
        with self.assertRaises(ember.EmberUnreadable):
            self.fetch(self.day_answer(lambda request: ember_fixture.partial(day, start, layout.size + 4)))
        self.assertEqual(ember._layouts, {})

    def test_the_whole_fetch_has_a_deadline(self):
        class Stalled(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                await asyncio.sleep(30)
                raise AssertionError

        with patch.object(ember, "DEADLINE_SECONDS", 0.05), self.assertRaises(ember.EmberUnavailable):
            asyncio.run(ember.fetch_days([SMOKE_DAY], ["base"], transport=Stalled()))


if __name__ == "__main__":
    unittest.main()
