"""The FIRMS client: parsing, source choice, limits, caching and keeping the key out of everything."""
import asyncio
import datetime
import io
import logging
import unittest
from unittest.mock import patch

import httpx

from tests.firms_fixture import KEY, FakeFirms, text
from tests.test_log_redaction import _LoggingSandbox
from tta_backend.domain.fires import firms
from tta_backend.domain.fires.firms import (
    FirmsKeyRejected,
    FirmsRateLimited,
    FirmsTooLarge,
    FirmsUnavailable,
    FirmsUnexpectedReply,
    Piece,
    parse_availability,
    parse_detections,
    plan,
)

DAY = datetime.date(2026, 11, 26)
NOAA20 = Piece("VIIRS_NOAA20_NRT", DAY, 1)
BOX = (-80.6, 39.7, -74.6, 42.3)
VIIRS_HEADER = text("viirs_nrt.csv").splitlines()[0]


def d(value: str) -> datetime.date:
    return datetime.date.fromisoformat(value)


class ParsingTests(unittest.TestCase):
    def test_a_viirs_reply_is_one_row_per_detection_in_utc(self):
        frame = parse_detections(text("viirs_nrt.csv"), NOAA20).frame
        self.assertEqual(list(frame.columns), list(firms.COLUMNS))
        self.assertEqual(len(frame), 4)
        first = frame.iloc[0]
        self.assertEqual(first["time"].isoformat(), "2026-11-26T06:42:00+00:00")
        self.assertEqual((first["value"], first["satellite"], first["instrument"]), (4.21, "NOAA-20", "VIIRS"))
        self.assertEqual(list(frame["confidence"]), ["nominal", "high", "nominal", "low"])
        self.assertEqual(list(frame["confidence_raw"]), ["n", "h", "nominal", "l"])
        self.assertTrue(frame["type"].isna().all())

    def test_modis_confidence_is_classed_and_the_satellite_named(self):
        frame = parse_detections(text("modis_nrt.csv"), Piece("MODIS_NRT", DAY, 1)).frame
        self.assertEqual(list(frame["satellite"]), ["Terra", "Aqua"])
        self.assertEqual(list(frame["confidence"]), ["high", "low"])
        classes = {"0": "low", "29": "low", "30": "nominal", "79": "nominal", "80": "high", "100": "high", "101": None, "n": None}
        for raw, expected in classes.items():
            with self.subTest(raw=raw):
                self.assertEqual(firms.confidence_class(raw, "MODIS"), expected)
        self.assertIsNone(firms.confidence_class("55", "VIIRS"))

    def test_columns_are_found_by_name_in_any_order(self):
        reply = "frp,CONFIDENCE,acq_time,acq_date,longitude,latitude,extra\n7,h,5,2026-11-26,-77,41,x\n"
        row = parse_detections(reply, NOAA20).frame.iloc[0]
        self.assertEqual((row["lat"], row["lon"], row["value"], row["time"].minute), (41.0, -77.0, 7.0, 5))

    def test_a_header_alone_is_no_detections(self):
        found = parse_detections(VIIRS_HEADER + "\n", NOAA20)
        self.assertEqual((len(found.frame), found.skipped_rows), (0, 0))
        self.assertEqual(str(found.frame["time"].dtype.tz), "UTC")

    def test_a_reply_that_is_not_the_csv_is_an_error_never_no_fires(self):
        cases = {
            "": FirmsUnexpectedReply,
            "\n": FirmsUnexpectedReply,
            "No data": FirmsUnexpectedReply,
            "<html><body>Maintenance</body></html>": FirmsUnexpectedReply,
            "latitude,longitude\n1,2\n": FirmsUnexpectedReply,
            "Invalid MAP_KEY.": FirmsKeyRejected,
            "Invalid API call. MAP_KEY is not valid": FirmsKeyRejected,
            "Exceeding allowed transaction limit.": FirmsRateLimited,
            VIIRS_HEADER + "\nx,y,z\n": FirmsUnexpectedReply,
        }
        for reply, error in cases.items():
            with self.subTest(reply=reply), self.assertRaises(error):
                parse_detections(reply, NOAA20)

    def test_unreadable_rows_and_other_days_are_counted_and_repeats_dropped(self):
        rows = text("viirs_nrt.csv").splitlines()
        cut = rows[1].rsplit(",", 6)[0]
        other_day = rows[1].replace("2026-11-26", "2026-11-25")
        bad_place = rows[1].replace("41.20010", "941.2")
        found = parse_detections("\n".join([rows[0], rows[1], rows[1], cut, other_day, bad_place]), NOAA20)
        self.assertEqual((len(found.frame), found.skipped_rows), (1, 3))

    def test_a_missing_frp_is_missing_not_zero(self):
        row = parse_detections(VIIRS_HEADER + "\n41,-77,1,1,1,2026-11-26,642,N20,VIIRS,n,2,1,,N\n", NOAA20).frame.iloc[0]
        self.assertNotEqual(row["value"], row["value"])

    def test_availability(self):
        found = parse_availability(text("availability.csv"))
        self.assertIn(d("2026-11-02"), found["VIIRS_SNPP_NRT"])
        self.assertNotIn(d("2026-11-03"), found["VIIRS_SNPP_NRT"])
        for reply, error in {"Invalid MAP_KEY.": FirmsKeyRejected, "data_id,min_date,max_date\n": FirmsUnexpectedReply}.items():
            with self.subTest(reply=reply), self.assertRaises(error):
                parse_availability(reply)


class PlanTests(unittest.TestCase):
    AVAILABLE = parse_availability(text("availability.csv"))

    def test_standard_processing_is_used_where_listed_and_near_real_time_after_it(self):
        pieces, uncovered = plan(self.AVAILABLE, d("2026-08-30"), d("2026-09-02"), ("MODIS",))
        self.assertEqual(pieces, [Piece("MODIS_SP", d("2026-08-30"), 2), Piece("MODIS_NRT", d("2026-09-01"), 2)])
        self.assertEqual(uncovered, {})

    def test_a_long_period_is_asked_for_five_days_at_a_time(self):
        pieces, _ = plan(self.AVAILABLE, d("2024-07-01"), d("2024-07-12"), ("MODIS",))
        self.assertEqual([(p.start.day, p.days) for p in pieces], [(1, 5), (6, 5), (11, 2)])

    def test_a_satellite_that_ended_has_uncovered_days(self):
        pieces, uncovered = plan(self.AVAILABLE, d("2026-11-01"), d("2026-11-04"), ("VIIRS",))
        self.assertEqual({p.source for p in pieces}, {"VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"})
        self.assertEqual(uncovered, {"VIIRS_SNPP": [d("2026-11-03"), d("2026-11-04")]})

    def test_nothing_is_asked_for_before_the_records_start(self):
        self.assertEqual(plan(self.AVAILABLE, d("1999-01-01"), d("1999-01-01"), ("VIIRS", "MODIS"))[0], [])


class _ClientCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        firms.reset_request_state()
        self.addCleanup(firms.reset_request_state)
        self.api = FakeFirms()
        self.now = 1000.0
        clock = patch.object(firms, "_now", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    async def piece(self, piece: Piece = NOAA20, key: str = KEY):
        return await firms.fetch_piece(key, piece, BOX, transport=self.api.transport)

    async def pieces(self, *pieces: Piece):
        return await firms.fetch_pieces(KEY, list(pieces), BOX, transport=self.api.transport, retry_delays=(0.0, 0.0))


class RequestTests(_ClientCase):
    async def test_the_path_is_source_box_days_and_date(self):
        await self.piece(Piece("VIIRS_NOAA20_NRT", d("2026-11-22"), 5))
        self.assertEqual(self.api.requests[0].url.path,
                         f"/api/area/csv/{KEY}/VIIRS_NOAA20_NRT/-80.60,39.70,-74.60,42.30/5/2026-11-22")

    async def test_a_repeat_is_served_from_a_cache_every_key_shares_until_it_expires(self):
        await self.piece()
        await self.piece(key="f" * 32)
        self.assertEqual(len(self.api.requests), 1)
        self.assertNotIn(KEY, repr(firms._replies) + repr(firms._limiters))
        self.now += firms._RECENT_TTL_SECONDS
        await self.piece()
        self.assertEqual(len(self.api.requests), 2)

    async def test_the_cache_is_bounded_by_its_rows(self):
        with patch.object(firms, "_MAX_CACHED_ROWS", 5):
            await self.piece()
            await self.piece(Piece("VIIRS_NOAA21_NRT", DAY, 1))
        self.assertEqual(len(firms._replies), 1)

    async def test_a_request_counts_its_days_and_the_window_frees_them(self):
        with patch.object(firms, "get_settings") as settings:
            settings.return_value.firms_transactions_per_10_minutes = 7
            await self.piece(Piece("MODIS_SP", d("2024-07-01"), 5))
            with self.assertRaises(FirmsRateLimited) as caught:
                await self.piece(Piece("MODIS_SP", d("2024-07-06"), 5))
            self.assertEqual((len(self.api.requests), caught.exception.retry_after_seconds), (1, 600.0))
            await self.piece(Piece("MODIS_SP", d("2024-07-06"), 2))
            self.now += 600
            await self.piece(Piece("MODIS_SP", d("2024-07-11"), 5))

    async def test_statuses(self):
        cases = {
            (400, "Invalid MAP_KEY."): FirmsKeyRejected, (403, "Invalid MAP_KEY."): FirmsKeyRejected,
            (403, "Forbidden"): FirmsUnavailable, (302, ""): FirmsUnavailable, (500, "Invalid key"): FirmsUnavailable,
            (429, ""): FirmsRateLimited, (400, "Invalid area"): FirmsUnexpectedReply,
        }
        for answer, error in cases.items():
            with self.subTest(answer=answer):
                self.api.answers["VIIRS_NOAA20_NRT"] = answer
                with self.assertRaises(error) as caught:
                    await self.piece()
                self.assertIs(type(caught.exception), error)

    async def test_an_oversized_reply_is_stopped(self):
        with patch.object(firms, "MAX_REPLY_BYTES", 100), self.assertRaises(FirmsTooLarge):
            await self.piece()

    async def test_an_unreachable_source_is_asked_three_times_and_the_others_are_kept(self):
        self.api.answers["MODIS_NRT"] = lambda request: httpx.ConnectTimeout("no", request=request)
        good, bad = await self.pieces(NOAA20, Piece("MODIS_NRT", DAY, 1))
        self.assertEqual(len(good.frame), 4)
        self.assertIsInstance(bad, FirmsUnavailable)
        self.assertEqual([p[0] for p in self.api.paths].count("MODIS_NRT"), 3)

    async def test_a_rejected_key_stops_everything(self):
        with self.assertRaises(FirmsKeyRejected):
            await firms.fetch_pieces("bad", [NOAA20], BOX, transport=self.api.transport)

    async def test_the_key_check_is_one_live_request(self):
        await firms.validate_key(KEY, transport=self.api.transport)
        await firms.validate_key(KEY, transport=self.api.transport)
        self.assertEqual(self.api.paths, [["MODIS_NRT"], ["MODIS_NRT"]])
        with self.assertRaises(FirmsKeyRejected):
            await firms.validate_key("wrong", transport=self.api.transport)
        self.api.answers["MODIS_NRT"] = (200, "something else")
        with self.assertRaises(FirmsUnavailable):
            await firms.validate_key(KEY, transport=self.api.transport)


class KeyFormatTests(_ClientCase):
    async def test_a_key_that_could_change_the_path_is_refused_unsent(self):
        for key in ("", "..", "a/b", "a?b", "a#b", "%2e%2e", "a b"):
            with self.subTest(key=key), self.assertRaises(FirmsKeyRejected):
                await firms.validate_key(key, transport=self.api.transport)
        self.assertEqual(self.api.requests, [])


class KeySecrecyTests(_ClientCase):
    async def test_no_error_or_url_holds_the_key(self):
        failures = [
            lambda request: httpx.ConnectError(f"failed on {request.url}", request=request),
            (500, f"error for {KEY}"), (400, f"bad call {KEY}"), (200, f"oops {KEY}"), (200, f"Invalid MAP_KEY {KEY}"),
        ]
        for answer in failures:
            with self.subTest(answer=answer):
                self.api.answers["VIIRS_NOAA20_NRT"] = answer
                with self.assertRaises(firms.FirmsError) as caught:
                    await self.piece()
                error = caught.exception
                self.assertNotIn(KEY, str(error))
                self.assertIsNone(error.__cause__)
                self.assertTrue(error.__context__ is None or error.__suppress_context__)
        url = firms.source_url(NOAA20, BOX)
        self.assertIn("/csv/[MAP_KEY]/VIIRS_NOAA20_NRT/", url)


class LogRedactionTests(_LoggingSandbox):
    def test_the_key_in_the_path_never_reaches_a_log_line(self):
        for log_format in ("text", "json"):
            with self.subTest(log_format=log_format):
                stream: io.StringIO = self._configure_capturing(log_format)
                firms.reset_request_state()
                api = FakeFirms()
                asyncio.run(firms.fetch_piece(KEY, NOAA20, BOX, transport=api.transport))
                url = str(api.requests[0].url)
                logging.getLogger("app").warning("fetching %s", url)
                try:
                    raise RuntimeError(f"failed on {url}")
                except RuntimeError:
                    logging.getLogger("app").exception("request failed")
                logging.getLogger("app").warning("GET /mapserver/mapkey_status/?MAP_KEY=%s", KEY)
                logged = stream.getvalue()
                self.assertIn("HTTP Request: GET https://firms.modaps.eosdis.nasa.gov/api/area/csv/REDACTED/VIIRS_NOAA20_NRT/", logged)
                self.assertNotIn(KEY, logged)
                firms.reset_request_state()
                self._restore()
                logging.getLogger().handlers.clear()


if __name__ == "__main__":
    unittest.main()


class AvailabilityCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_list_from_an_earlier_utc_day_is_not_reused(self):
        firms.reset_request_state()
        self.addCleanup(firms.reset_request_state)
        api = FakeFirms()
        with patch.object(firms, "_today", return_value=datetime.date(2026, 11, 27)):
            await firms.fetch_availability(KEY, transport=api.transport)
            await firms.fetch_availability(KEY, transport=api.transport)
        self.assertEqual(len(api.requests), 1)
        with patch.object(firms, "_today", return_value=datetime.date(2026, 11, 28)):
            await firms.fetch_availability(KEY, transport=api.transport)
        self.assertEqual(len(api.requests), 2)
