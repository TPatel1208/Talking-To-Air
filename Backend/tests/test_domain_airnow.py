"""The AirNow hourly client, on replies captured from /aq/data/ and a fake HTTP transport."""
import collections
import json
import re
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from tta_backend.domain.monitors import airnow

FIXTURES = Path(__file__).parent / "fixtures" / "airnow"
KEY = "s3cr3t-AirNow+key/1"
NYC = (-74.3, 40.5, -73.7, 40.95)
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


def _fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


HOURLY = _fixture("data_hourly_nyc_2026112515-17.json")
WEEK = _fixture("data_week_nyc_2026111800-2026112423.json")


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class FakeAirNow:
    """An httpx MockTransport answering /aq/data/ with a fixed reply or an error."""

    def __init__(self, rows=None, *, status=200, body=None, error=None):
        self.rows = rows if rows is not None else []
        self.status = status
        self.body = body
        self.error = error
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request):
        self.requests.append(request)
        if self.error is not None:
            raise self.error(f"failed on {request.url}", request=request)
        if self.status != 200 or self.body is not None:
            content = self.body if isinstance(self.body, (bytes, str)) else json.dumps(self.body)
            return httpx.Response(self.status, content=content)
        return httpx.Response(200, json=self.rows)


class _Reset(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        airnow.reset_request_state()
        self.addCleanup(airnow.reset_request_state)
        self.sleep = AsyncMock()
        for target in (patch.object(airnow.asyncio, "sleep", self.sleep), patch.object(airnow, "_utcnow", lambda: NOW)):
            target.start()
            self.addCleanup(target.stop)


class ParseRowsTests(unittest.TestCase):
    def setUp(self):
        self.readings = airnow.parse_rows(HOURLY)

    def _one(self, name, pollutant, hour):
        return next(r for r in self.readings if r.name == name and r.pollutant == pollutant and r.time.hour == hour)

    def test_every_captured_row_is_read(self):
        self.assertEqual(len(self.readings), len(HOURLY))
        self.assertEqual(collections.Counter(r.pollutant for r in self.readings), {"pm25": 51, "o3": 15, "no2": 9})

    def test_the_measured_value_is_read_rather_than_the_nowcast(self):
        reading = self._one("Elizabeth Trailer", "pm25", 15)
        self.assertEqual((reading.raw, reading.nowcast), (10.0, 5.8))

    def test_negative_measured_values_are_kept(self):
        reading = self._one("Newark Chestnut", "pm25", 16)
        self.assertEqual((reading.raw, reading.nowcast), (-2.0, 1.1))

    def test_minus_999_is_missing_in_every_field(self):
        no_nowcast = self._one("Newark Chestnut", "o3", 15)
        self.assertEqual((no_nowcast.raw, no_nowcast.nowcast, no_nowcast.aqi, no_nowcast.category), (21.0, None, None, None))
        no_raw = self._one("Bayonne", "o3", 16)
        self.assertEqual((no_raw.raw, no_raw.nowcast, no_raw.aqi, no_raw.category), (None, 15.0, 14, 1))

    def test_times_are_utc_and_the_record_carries_the_site(self):
        reading = self._one("Rahway PM", "pm25", 15)
        self.assertEqual(reading.time, _utc(2026, 11, 25, 15))
        self.assertEqual(reading.time.tzinfo, timezone.utc)
        self.assertEqual(reading.aqs_code, "340392003")
        self.assertEqual(reading.agency, "New Jersey Dept. of Environmental Protection")
        self.assertEqual((reading.lat, reading.lon), (40.603943, -74.276176))

    def test_ids_take_the_aqs_form_from_either_code_length(self):
        self.assertEqual(self._one("Rahway PM", "pm25", 15).site_id, "34-039-2003")
        self.assertEqual(self._one("Newark Chestnut", "o3", 15).site_id, "34-013-0017")
        self.assertTrue(all(re.fullmatch(r"\d{2}-\d{3}-\d{4}", r.site_id) for r in self.readings))

    def test_units_are_kept_as_given_and_convert_to_the_aqs_unit(self):
        week = airnow.parse_rows(WEEK)
        units = {r.pollutant: r.unit for r in week}
        self.assertEqual(units, {"pm25": "UG/M3", "no2": "PPB", "o3": "PPB", "so2": "PPB", "co": "PPM"})
        ozone = self._one("Newark Chestnut", "o3", 15)
        self.assertAlmostEqual(ozone.raw_in("ppm"), 0.021)
        self.assertEqual(ozone.raw_in("ppb"), 21.0)
        co = next(r for r in week if r.pollutant == "co" and r.raw is not None)
        self.assertEqual(co.raw_in("ppm"), co.raw)
        self.assertEqual(self._one("Rahway PM", "pm25", 15).raw_in("ug/m3"), 1.8)
        self.assertIsNone(self._one("Rahway PM", "pm25", 15).raw_in("ppm"))
        self.assertIsNone(self._one("Bayonne", "o3", 16).raw_in("ppm"))

    def test_rows_without_a_known_parameter_or_time_are_skipped(self):
        row = dict(HOURLY[0])
        rows = [dict(row, Parameter="TEMP"), dict(row, UTC="not a time"), row]
        self.assertEqual(len(airnow.parse_rows(rows)), 1)

    def test_a_reply_that_is_not_a_list_is_unavailable(self):
        with self.assertRaises(airnow.AirNowUnavailable):
            airnow.parse_rows({"rows": []})


class SiteIdTests(unittest.TestCase):
    def test_us_codes_take_the_aqs_form(self):
        self.assertEqual(airnow.site_id("340392003"), "34-039-2003")
        self.assertEqual(airnow.site_id("840340130017"), "34-013-0017")

    def test_other_codes_are_the_airnow_id(self):
        self.assertEqual(airnow.site_id("MMAIR1003"), "MMAIR1003")
        self.assertEqual(airnow.site_id("840MMAIR1003", "MMAIR1003"), "MMAIR1003")
        self.assertEqual(airnow.site_id("124CC0010102", "000010102"), "000010102")


class SplitRangeTests(unittest.TestCase):
    def test_a_week_is_one_request(self):
        pieces = airnow.split_range(_utc(2026, 11, 18, 0), _utc(2026, 11, 24, 23))
        self.assertEqual(pieces, [(_utc(2026, 11, 18, 0), _utc(2026, 11, 24, 23))])

    def test_a_month_is_split_into_contiguous_pieces_of_at_most_seven_days(self):
        start, end = _utc(2026, 10, 1, 0), _utc(2026, 10, 31, 23)
        pieces = airnow.split_range(start, end)
        self.assertEqual(len(pieces), 5)
        self.assertEqual((pieces[0][0], pieces[-1][1]), (start, end))
        for (_first, last), (next_first, _) in zip(pieces, pieces[1:], strict=False):
            self.assertEqual(next_first, last + timedelta(hours=1))
        for first, last in pieces:
            self.assertLessEqual(last - first, timedelta(days=7) - timedelta(hours=1))

    def test_one_hour_past_a_week_is_two_requests(self):
        pieces = airnow.split_range(_utc(2026, 11, 1, 0), _utc(2026, 11, 8, 0))
        self.assertEqual(pieces, [(_utc(2026, 11, 1, 0), _utc(2026, 11, 7, 23)), (_utc(2026, 11, 8, 0), _utc(2026, 11, 8, 0))])

    def test_a_backwards_range_is_refused(self):
        with self.assertRaises(ValueError):
            airnow.split_range(_utc(2026, 11, 2), _utc(2026, 11, 1))


class FetchHourlyTests(_Reset):
    async def test_a_request_asks_for_one_pollutant_in_the_box_with_raw_values(self):
        fake = FakeAirNow(HOURLY)

        readings = await airnow.fetch_hourly(KEY, "o3", NYC, _utc(2026, 11, 25, 15), _utc(2026, 11, 25, 17), transport=fake.transport)

        params = fake.requests[0].url.params
        self.assertEqual(fake.requests[0].url.path, "/aq/data/")
        self.assertEqual(params["startDate"], "2026-11-25T15")
        self.assertEqual(params["endDate"], "2026-11-25T17")
        self.assertEqual(params["parameters"], "OZONE")
        self.assertEqual(params["BBOX"], "-74.300000,40.500000,-73.700000,40.950000")
        self.assertEqual((params["dataType"], params["verbose"], params["monitorType"]), ("B", "1", "0"))
        self.assertEqual((params["includerawconcentrations"], params["format"]), ("1", "application/json"))
        self.assertEqual(params["API_KEY"], KEY)
        self.assertEqual({r.pollutant for r in readings}, {"o3"})
        self.assertEqual(len(readings), 15)

    async def test_a_month_is_fetched_in_seven_day_requests(self):
        fake = FakeAirNow([])

        await airnow.fetch_hourly(KEY, "pm25", NYC, _utc(2026, 10, 1, 0), _utc(2026, 10, 31, 23), transport=fake.transport)

        sent = [(r.url.params["startDate"], r.url.params["endDate"]) for r in fake.requests]
        self.assertEqual(sent[0], ("2026-10-01T00", "2026-10-07T23"))
        self.assertEqual(sent[-1], ("2026-10-29T00", "2026-10-31T23"))
        self.assertEqual(len(sent), 5)

    async def test_a_repeated_request_is_served_from_the_cache_whatever_the_key(self):
        fake = FakeAirNow(HOURLY)
        args = ("o3", NYC, _utc(2026, 11, 25, 15), _utc(2026, 11, 25, 17))

        first = await airnow.fetch_hourly(KEY, *args, transport=fake.transport)
        again = await airnow.fetch_hourly("another-key", *args, transport=fake.transport)

        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(first, again)
        self.assertFalse(any(KEY in repr(key) for key in airnow._response_cache))

    async def test_an_empty_reply_is_never_cached(self):
        # AirNow answers a key over its limit with no data; another key must still ask.
        fake = FakeAirNow([])
        args = ("o3", NYC, _utc(2026, 11, 25, 15), _utc(2026, 11, 25, 17))

        await airnow.fetch_hourly(KEY, *args, transport=fake.transport)
        await airnow.fetch_hourly("another-key", *args, transport=fake.transport)

        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(fake.requests[1].url.params["API_KEY"], "another-key")
        self.assertEqual(airnow._response_cache, {})

    async def _expires_after(self, end):
        clock = [1000.0]
        fake = FakeAirNow(HOURLY)
        with patch.object(airnow, "_now", lambda: clock[0]):
            await airnow.fetch_hourly(KEY, "o3", NYC, end - timedelta(hours=1), end, transport=fake.transport)
            for elapsed in (3599, 3601, 7 * 86400 - 1, 7 * 86400 + 1):
                clock[0] = 1000.0 + elapsed
                before = len(fake.requests)
                await airnow.fetch_hourly(KEY, "o3", NYC, end - timedelta(hours=1), end, transport=fake.transport)
                if len(fake.requests) > before:
                    return elapsed
        return None

    async def test_recent_hours_are_cached_for_an_hour(self):
        self.assertEqual(await self._expires_after(NOW - timedelta(days=1)), 3601)

    async def test_hours_over_three_days_old_are_cached_for_a_week(self):
        self.assertEqual(await self._expires_after(NOW - timedelta(days=3, hours=2)), 7 * 86400 + 1)

    async def test_an_unknown_pollutant_is_refused_before_any_request(self):
        fake = FakeAirNow([])
        with self.assertRaises(ValueError):
            await airnow.fetch_hourly(KEY, "pb", NYC, _utc(2026, 11, 25), _utc(2026, 11, 25, 3), transport=fake.transport)
        self.assertEqual(fake.requests, [])


class ErrorTests(_Reset):
    async def _request(self, fake):
        params = airnow.request_params("o3", NYC, _utc(2026, 11, 25, 15), _utc(2026, 11, 25, 15))
        return await airnow.request(params, KEY, transport=fake.transport)

    async def test_http_401_is_a_rejected_key(self):
        fake = FakeAirNow(status=401, body=_fixture("error_invalid_key.json"))
        with self.assertRaises(airnow.AirNowKeyRejected) as caught:
            await self._request(fake)
        self.assertEqual(caught.exception.category, "token_invalid")
        self.assertIn("Invalid API key", str(caught.exception))

    async def test_http_410_is_a_contract_failure_naming_the_retirement(self):
        fake = FakeAirNow(status=410, body=_fixture("error_retired_service.json"))
        with self.assertRaises(airnow.AirNowServiceRetired) as caught:
            await self._request(fake)
        self.assertEqual(caught.exception.category, "contract")
        self.assertIn("AirNow retired this service", str(caught.exception))
        self.assertIsInstance(caught.exception, airnow.AirNowRequestFailed)

    async def test_other_client_errors_are_contract_failures(self):
        fake = FakeAirNow(status=400, body={"WebServiceError": [{"Message": "Invalid BBOX"}]})
        with self.assertRaises(airnow.AirNowRequestFailed) as caught:
            await self._request(fake)
        self.assertEqual((caught.exception.category, caught.exception.status_code), ("contract", 400))

    async def test_server_errors_timeouts_network_errors_and_unreadable_json_are_unavailable(self):
        cases = [
            FakeAirNow(status=503, body="down"),
            FakeAirNow(error=httpx.ReadTimeout),
            FakeAirNow(error=httpx.ConnectError),
            FakeAirNow(status=200, body="<html>not json</html>"),
        ]
        for fake in cases:
            with self.subTest(status=fake.status, error=fake.error), self.assertRaises(airnow.AirNowUnavailable) as caught:
                await self._request(fake)
            self.assertEqual(caught.exception.category, "provider_unavailable")

    async def test_no_message_carries_the_key(self):
        echoed = {"WebServiceError": [{"Message": f"Bad request for API_KEY={KEY} and {httpx.URL(params={'k': KEY}).query.decode()}"}]}
        cases = [
            FakeAirNow(status=400, body=echoed),
            FakeAirNow(status=500, body=echoed),
            FakeAirNow(status=401, body=echoed),
            FakeAirNow(status=200, body=echoed),
            FakeAirNow(error=httpx.ConnectError),
        ]
        for fake in cases:
            with self.subTest(status=fake.status, error=fake.error):
                with self.assertRaises(RuntimeError) as caught:
                    await self._request(fake)
                text = str(caught.exception)
                self.assertNotIn(KEY, text)
                self.assertNotIn("s3cr3t", text)
                self.assertIsNone(caught.exception.__cause__)
                self.assertIn("REDACTED", text)

    async def test_a_key_straddling_the_message_cut_is_scrubbed(self):
        for cut_at in range(290, 301):
            with self.subTest(cut_at=cut_at), self.assertRaises(airnow.AirNowUnavailable) as caught:
                await self._request(FakeAirNow(status=500, body="x" * cut_at + KEY))
            self.assertNotIn("s3cr3", str(caught.exception))

    def test_scrub_removes_plain_and_url_encoded_keys(self):
        self.assertEqual(airnow.scrub(f"a {KEY} b s3cr3t-AirNow%2Bkey%2F1 c", KEY), "a REDACTED b REDACTED c")


class LimiterTests(_Reset):
    def setUp(self):
        super().setUp()
        self.clock = [5000.0]
        for target in (
            patch.object(airnow, "_now", lambda: self.clock[0]),
            patch.object(airnow, "get_settings", lambda: SimpleNamespace(airnow_requests_per_hour=3)),
        ):
            target.start()
            self.addCleanup(target.stop)

    async def _hour(self, key, fake, hour):
        params = airnow.request_params("o3", NYC, _utc(2026, 11, 25, hour), _utc(2026, 11, 25, hour))
        await airnow.request(params, key, transport=fake.transport)

    async def test_requests_are_held_to_the_configured_rate_per_key(self):
        fake = FakeAirNow([])
        for hour in range(3):
            await self._hour(KEY, fake, hour)

        with self.assertRaises(airnow.AirNowRateLimited) as caught:
            await self._hour(KEY, fake, 3)

        self.assertEqual(len(fake.requests), 3)
        self.assertEqual(caught.exception.category, "provider_unavailable")
        self.assertGreater(caught.exception.retry_after_seconds, 3500)
        self.assertNotIn(KEY, str(caught.exception))

        await self._hour("another-key", fake, 3)
        self.assertEqual(len(fake.requests), 4)

        self.clock[0] += 3601
        await self._hour(KEY, fake, 3)
        self.assertEqual(len(fake.requests), 5)

    async def test_requests_are_spaced_rather_than_sent_together(self):
        fake = FakeAirNow([])
        for hour in range(3):
            await self._hour(KEY, fake, hour)
        waits = [call.args[0] for call in self.sleep.await_args_list]
        self.assertEqual(len(waits), 2)
        self.assertTrue(all(wait > 0 for wait in waits))

    async def test_too_many_requests_at_once_have_their_own_wording(self):
        fake = FakeAirNow([])
        with patch.object(airnow, "get_settings", lambda: SimpleNamespace(airnow_requests_per_hour=200)):
            # 0.5 s apart, the eleventh queued request waits 5 s; the twelfth would wait 5.5 s.
            for hour in range(11):
                await self._hour("busy-key", fake, hour)
            with self.assertRaises(airnow.AirNowBusy) as caught:
                await self._hour("busy-key", fake, 11)

        self.assertEqual(len(fake.requests), 11)
        self.assertNotIsInstance(caught.exception, airnow.AirNowRateLimited)
        self.assertIsInstance(caught.exception, airnow.AirNowUnavailable)
        self.assertEqual(str(caught.exception), airnow.AirNowBusy.message)
        self.assertNotIn("hour", str(caught.exception))
        self.assertAlmostEqual(caught.exception.retry_after_seconds, 5.5)

    def test_the_limiter_map_holds_no_key(self):
        airnow._limiter_for(KEY)
        self.assertNotIn(KEY, airnow._rate_limiters)
        self.assertIn(airnow.key_digest(KEY), airnow._rate_limiters)


class ValidateKeyTests(_Reset):
    async def test_an_accepted_key_passes_with_one_uncached_one_hour_request(self):
        fake = FakeAirNow([])

        await airnow.validate_key(KEY, transport=fake.transport)
        await airnow.validate_key(KEY, transport=fake.transport)

        self.assertEqual(len(fake.requests), 2)
        params = fake.requests[0].url.params
        self.assertEqual(params["startDate"], params["endDate"])
        west, south, east, north = (float(v) for v in params["BBOX"].split(","))
        self.assertLess((east - west) * (north - south), 0.1)
        self.assertEqual(params["API_KEY"], KEY)

    async def test_a_401_is_a_rejected_key(self):
        fake = FakeAirNow(status=401, body=_fixture("error_invalid_key.json"))
        with self.assertRaises(airnow.AirNowKeyRejected):
            await airnow.validate_key(KEY, transport=fake.transport)

    async def test_anything_without_a_verdict_is_unavailable(self):
        cases = [
            FakeAirNow(status=500, body="down"),
            FakeAirNow(status=410, body=_fixture("error_retired_service.json")),
            FakeAirNow(status=400, body={"WebServiceError": [{"Message": "bad"}]}),
            FakeAirNow(error=httpx.ConnectError),
            FakeAirNow(status=200, body="not json"),
        ]
        for fake in cases:
            with self.subTest(status=fake.status, error=fake.error), self.assertRaises(airnow.AirNowUnavailable):
                await airnow.validate_key(KEY, transport=fake.transport)


if __name__ == "__main__":
    unittest.main()
