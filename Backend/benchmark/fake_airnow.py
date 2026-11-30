"""The AirNow fake the benchmark runs on: the replies and files recorded from the real service.

``FakeAirNow.transport`` is an httpx transport that answers what the AirNow
source asks for:

- ``GET https://www.airnowapi.org/aq/data/``: the recorded rows of the
  pollutant asked for, inside the box and hours asked for, exactly as AirNow
  sent them. A key other than the benchmark's gets AirNow's recorded HTTP 401
  body.
- The site list, the reporting-area file and the daily file of each recorded
  day, as captured. A daily file not recorded is answered HTTP 404, as AirNow
  answers a day it has not published.

Every request is recorded, without the key. Nothing here reaches AirNow.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "airnow"

# The airnow connector secret the benchmark user holds; it never leaves the process.
AIRNOW_KEY = "benchmark-airnow-key"

# The days whose daily file was recorded.
DAILY_DAYS: tuple[date, ...] = (date(2026, 11, 25),)

# The recorded /aq/data/ replies over New York City: every pollutant 2026-11-18 to 2026-11-25 17:00 UTC,
# ozone to 2026-11-27 05:00 and NO2 through 2026-11-26.
_HOURLY_REPLIES = (
    "data_hourly_nyc_2026112515-17.json",
    "data_ozone_nyc_2026112420-2026112705.json",
    "data_week_nyc_2026111800-2026112423.json",
    "data_no2_nyc_2026112600-23.json",
)
_DAILY_FILES = {date(2026, 11, 25): "daily_data_v2_20261125_nyc.dat"}

# The ``parameters`` value asked for -> the ``Parameter`` labels of its reply rows.
_ROW_PARAMETERS = {
    "OZONE": {"OZONE"}, "PM25": {"PM2.5"}, "PM10": {"PM10"}, "NO2": {"NO2"}, "SO2": {"SO2"}, "CO": {"CO"},
}
# AirNow's files carry a Last-Modified header; the capture did not keep it, so one in its format stands in.
LAST_MODIFIED = "Fri, 27 Nov 2026 09:15:00 GMT"


@dataclass(frozen=True)
class AirNowCall:
    """One request that reached the fake: the URL without its query, the query without the key, and the status sent."""

    url: str
    params: dict[str, str]
    status: int


def recorded_rows() -> list[dict[str, Any]]:
    """Every recorded /aq/data/ row once, by site, parameter and hour."""
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for name in _HOURLY_REPLIES:
        for row in json.loads((FIXTURES / name).read_text(encoding="utf-8")):
            rows.setdefault((str(row["IntlAQSCode"]), str(row["Parameter"]), str(row["UTC"])), row)
    return list(rows.values())


def _hour(text: str) -> datetime:
    return datetime.strptime(text[:13], "%Y-%m-%dT%H")


class FakeAirNow:
    """Serves the recorded AirNow replies and files and records each request in ``calls``."""

    def __init__(self, calls: list[AirNowCall] | None = None, *, key: str = AIRNOW_KEY) -> None:
        # The application is imported only when a fake is built, so the benchmark's core stays apart from it.
        from tta_backend.domain.monitors.airnow import AIRNOW_DATA_URL
        from tta_backend.domain.monitors.airnow_files import REPORTING_AREA_URL, SITE_LIST_URL, daily_url

        self._data_url = AIRNOW_DATA_URL
        self.calls: list[AirNowCall] = [] if calls is None else calls
        self._key = key
        self._rows = recorded_rows()
        self._files: dict[str, bytes] = {
            SITE_LIST_URL: (FIXTURES / "Monitoring_Site_Locations_V2_nyc.dat").read_bytes(),
            REPORTING_AREA_URL: (FIXTURES / "reportingarea_nyc.dat").read_bytes(),
            **{daily_url(day): (FIXTURES / name).read_bytes() for day, name in _DAILY_FILES.items()},
        }
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url.copy_with(query=None))
        params = {k: v for k, v in request.url.params.items() if k != "API_KEY"}
        response = self._data(request) if url == self._data_url else self._file(request, url)
        self.calls.append(AirNowCall(url=url, params=params, status=response.status_code))
        return response

    def _data(self, request: httpx.Request) -> httpx.Response:
        if request.url.params.get("API_KEY") != self._key:
            return httpx.Response(401, content=(FIXTURES / "error_invalid_key.json").read_bytes())
        params = request.url.params
        labels = _ROW_PARAMETERS.get(params.get("parameters", ""), set())
        west, south, east, north = (float(v) for v in params["BBOX"].split(","))
        first, last = _hour(params["startDate"]), _hour(params["endDate"])
        rows = [
            row for row in self._rows
            if row["Parameter"] in labels
            and south <= float(row["Latitude"]) <= north and west <= float(row["Longitude"]) <= east
            and first <= _hour(str(row["UTC"])) <= last
        ]
        return httpx.Response(200, json=rows)

    def _file(self, request: httpx.Request, url: str) -> httpx.Response:
        content = self._files.get(url)
        if content is None:
            return httpx.Response(404, text="Not Found")
        if request.headers.get("If-Modified-Since") == LAST_MODIFIED:
            return httpx.Response(304)
        return httpx.Response(200, content=content, headers={"Last-Modified": LAST_MODIFIED})
