"""AirNow's public file products: the site list, the daily values, the
reporting-area forecasts and the hourly values, kept in a shared on-disk store,
and their parsers.

The files are public and fetched without a key, so the store is shared by every
user. Each file is kept as AirNow served it, with a ``.json`` record beside it.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generic, NamedTuple, TypeVar

import httpx

from tta_backend.domain.monitors.airnow import AirNowUnavailable, site_id
from tta_backend.infrastructure.access_clock import stamp_access
from tta_backend.infrastructure.settings import get_settings

logger = logging.getLogger(__name__)

FILES_BASE_URL = "https://files.airnowtech.org/airnow"
SITE_LIST_URL = f"{FILES_BASE_URL}/today/Monitoring_Site_Locations_V2.dat"
REPORTING_AREA_URL = f"{FILES_BASE_URL}/today/reportingarea.dat"

MAX_FILE_BYTES = 50 * 1024 * 1024

SITE_LIST_HEADER = (
    "StationID", "AQSID", "FullAQSID", "Parameter", "MonitorType", "SiteCode", "SiteName", "Status",
    "AgencyID", "AgencyName", "EPARegion", "Latitude", "Longitude", "Elevation", "GMTOffset",
    "CountryFIPS", "CBSA_ID", "CBSA_Name", "StateAQSCode", "StateAbbreviation", "CountyAQSCode", "CountyName",
)
DAILY_COLUMNS = 13
REPORTING_AREA_COLUMNS = 17
HOURLY_COLUMNS = 9

# The weather parameters read from the hourly files; other rows are not kept.
WEATHER_PARAMETERS = frozenset({"TEMP", "DEWPOINT", "RHUM", "WS", "WD", "RWS", "RWD", "PRECIP", "SRAD"})

# The daily statistic each pollutant's standard uses, upper-cased; the file's
# labels are mixed case. The file has no NO2 value, and its SO2 value is a
# 24-hour mean while the standard uses the daily maximum 1-hour value.
DAILY_STATISTICS: dict[str, str] = {
    "o3": "OZONE-8HR",
    "pm25": "PM2.5-24HR",
    "pm10": "PM10-24HR",
    # The label's averaging-hours column says 1, but the value is the daily
    # maximum 8-hour mean truncated to 0.1 ppm, as checked against hourly CO.
    "co": "CO-8HR",
}

# Parameter names in the files -> our pollutant ids.
_FILE_PARAMETERS: dict[str, str] = {
    "O3": "o3",
    "OZONE": "o3",
    "PM2.5": "pm25",
    "PM10": "pm10",
    "NO2": "no2",
    "SO2": "so2",
    "CO": "co",
}

_MISSING = -999.0

# A daily file checked at least this many days after its day is final.
_DAILY_FINAL_AFTER_DAYS = 2
_DAILY_RECHECK = timedelta(hours=1)
_NOT_PUBLISHED_FOR = timedelta(minutes=15)
_FORECAST_REFRESH = timedelta(minutes=30)
_FORECAST_STALE_LIMIT = timedelta(hours=6)
_PARSED_DAILY_KEPT = 8

# AirNow rewrites an hour's file for the following 48 hours; a copy checked
# this long after its hour is final.
_HOURLY_FINAL_AFTER = timedelta(days=3)
_HOURLY_RECHECK = timedelta(minutes=30)
_HOURLY_NOT_PUBLISHED_FOR = timedelta(minutes=5)
# Enough for the longest period one weather request reads.
_PARSED_HOURLY_KEPT = 72

# A file with more lines of the wrong column count than this share, and more
# than one, is refused; fewer are skipped and counted.
_MAX_MALFORMED_SHARE = 0.01
# Staging files older than this are left by downloads that never finished.
_STALE_STAGING_SECONDS = 600

_TIMEOUT_SECONDS = 45
_DEFAULT_RETRY_DELAYS = (0.5, 1.0)
_RECORD_SUFFIX = ".json"
_STAGING_DIR = "staging"


def daily_url(day: date) -> str:
    return f"{FILES_BASE_URL}/{day:%Y}/{day:%Y%m%d}/daily_data_v2.dat"


def hourly_url(hour: datetime) -> str:
    """The file of the hour beginning at ``hour``, which is in UTC."""
    return f"{FILES_BASE_URL}/{hour:%Y}/{hour:%Y%m%d}/HourlyData_{hour:%Y%m%d%H}.dat"


def pollutant_for(parameter: str) -> str | None:
    """Our pollutant id for a file's parameter name or daily label, or None."""
    return _FILE_PARAMETERS.get(parameter.strip().upper().split("-")[0])


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class AirNowFileInvalid(ValueError):
    """A file's content does not have the expected shape."""


class AirNowFileUnavailable(AirNowUnavailable):
    """An AirNow file could not be fetched and no usable copy is kept."""


class AirNowDailyNotPublished(RuntimeError):
    """AirNow has not published the daily file for this day (HTTP 404)."""

    category = "no_data"

    def __init__(self, day: date) -> None:
        super().__init__(f"AirNow has not published daily values for {day.isoformat()} yet")
        self.day = day


class AirNowHourlyNotPublished(RuntimeError):
    """AirNow has no hourly file for this hour (HTTP 404)."""

    category = "no_data"

    def __init__(self, hour: datetime) -> None:
        super().__init__(f"AirNow has no hourly file for {hour:%Y-%m-%d %H:00} UTC")
        self.hour = hour


# ---------------------------------------------------------------------------
# Rows and parsers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiteRow:
    """One station and parameter from ``Monitoring_Site_Locations_V2.dat``."""

    station_id: str
    aqsid: str
    full_aqsid: str
    site_id: str
    parameter: str
    pollutant: str | None
    monitor_type: str
    site_code: str
    name: str
    status: str
    agency_id: str
    agency: str
    epa_region: str
    lat: float
    lon: float
    elevation: float | None
    gmt_offset: float | None
    country: str
    cbsa_id: str
    cbsa_name: str
    state_code: str
    state: str
    county_code: str
    county: str

    @property
    def temporary(self) -> bool:
        return self.monitor_type.lower() == "temporary"

    @property
    def active(self) -> bool:
        return self.status.lower() == "active"


@dataclass(frozen=True)
class DailyRow:
    """One daily statistic from ``daily_data_v2.dat``; ``day`` is the site's local standard day."""

    day: date
    aqsid: str
    site_id: str
    name: str
    parameter: str
    pollutant: str | None
    unit: str
    value: float | None
    averaging_hours: int | None
    agency: str
    aqi: int | None
    lat: float
    lon: float
    full_aqsid: str

    @property
    def statistic(self) -> str:
        """The label upper-cased, as ``DAILY_STATISTICS`` gives it."""
        return self.parameter.upper()


@dataclass(frozen=True)
class ReportingAreaRow:
    """One row of ``reportingarea.dat``: record type ``Y`` is yesterday's
    observed value, ``O`` the current hourly observation, ``F`` a forecast."""

    issue_date: date
    valid_date: date
    valid_time: str | None
    time_zone: str
    day_offset: int
    record_type: str
    primary: bool
    area: str
    state: str
    lat: float
    lon: float
    parameter: str
    pollutant: str | None
    aqi: int | None
    category: str
    action_day: bool | None
    discussion: str
    agency: str


class HourlyRow(NamedTuple):
    """One weather value from an hourly file. ``time`` is UTC and marks the
    beginning of the measured hour; ``unit`` is the file's own label."""

    time: datetime
    aqsid: str
    parameter: str
    unit: str
    value: float


def _float(value: str) -> float | None:
    """A number, or None when empty, unreadable or -999."""
    try:
        number = float(value)
    except ValueError:
        return None
    return None if number == _MISSING else number


def _int(value: str) -> int | None:
    number = _float(value)
    return None if number is None else int(number)


def _date(value: str) -> date:
    return datetime.strptime(value, "%m/%d/%y").date()


def _yes_no(value: str) -> bool | None:
    return {"yes": True, "y": True, "no": False, "n": False}.get(value.lower())


RowT = TypeVar("RowT")


@dataclass(frozen=True)
class Parsed(Generic[RowT]):
    """A file's rows, and how many non-blank lines were not read: lines with
    the wrong column count, and rows without a value they need."""

    rows: list[RowT]
    skipped: int


def _lines(text: str) -> list[str]:
    """Non-blank lines, split on newlines only: other separators such as
    U+0085 can appear inside a field."""
    return [line.removesuffix("\r") for line in text.split("\n") if line.strip()]


def _fields(lines: list[str], columns: int) -> tuple[list[list[str]], int]:
    """Stripped fields of the lines with ``columns`` columns, and how many
    lines had another count. Raises AirNowFileInvalid when those are more than
    one and more than a small share of the lines."""
    good: list[list[str]] = []
    malformed = 0
    for line in lines:
        fields = [field.strip() for field in line.split("|")]
        if len(fields) == columns:
            good.append(fields)
        else:
            malformed += 1
    if malformed > max(1, int(len(lines) * _MAX_MALFORMED_SHARE)):
        raise AirNowFileInvalid(f"{malformed} of {len(lines)} lines do not have {columns} columns")
    return good, malformed


def parse_site_list(text: str) -> Parsed[SiteRow]:
    """Rows of the site list. Raises AirNowFileInvalid when the header is
    wrong or too many lines have the wrong column count. Rows without
    coordinates are skipped."""
    lines = _lines(text)
    if not lines or tuple(field.strip() for field in lines[0].split("|")) != SITE_LIST_HEADER:
        raise AirNowFileInvalid("the site list header is not the expected one")
    fields, skipped = _fields(lines[1:], len(SITE_LIST_HEADER))
    rows: list[SiteRow] = []
    for f in fields:
        lat, lon = _float(f[11]), _float(f[12])
        if lat is None or lon is None:
            skipped += 1
            continue
        rows.append(SiteRow(
            station_id=f[0], aqsid=f[1], full_aqsid=f[2], site_id=site_id(f[2], f[1]),
            parameter=f[3], pollutant=pollutant_for(f[3]), monitor_type=f[4], site_code=f[5],
            name=f[6], status=f[7], agency_id=f[8], agency=f[9], epa_region=f[10],
            lat=lat, lon=lon, elevation=_float(f[13]), gmt_offset=_float(f[14]), country=f[15],
            cbsa_id=f[16], cbsa_name=f[17], state_code=f[18], state=f[19], county_code=f[20], county=f[21],
        ))
    return Parsed(rows, skipped)


def parse_daily(text: str) -> Parsed[DailyRow]:
    """Rows of one day's ``daily_data_v2.dat``, which has no header. Raises
    AirNowFileInvalid when too many lines have the wrong column count. Rows
    without a readable date or coordinates are skipped. The tenth column's
    meaning is unknown and it is not read."""
    fields, skipped = _fields(_lines(text), DAILY_COLUMNS)
    rows: list[DailyRow] = []
    for f in fields:
        lat, lon = _float(f[10]), _float(f[11])
        try:
            day = _date(f[0])
        except ValueError:
            skipped += 1
            continue
        if lat is None or lon is None:
            skipped += 1
            continue
        rows.append(DailyRow(
            day=day, aqsid=f[1], site_id=site_id(f[12], f[1]), name=f[2], parameter=f[3],
            pollutant=pollutant_for(f[3]), unit=f[4], value=_float(f[5]), averaging_hours=_int(f[6]),
            agency=f[7], aqi=_int(f[8]), lat=lat, lon=lon, full_aqsid=f[12],
        ))
    return Parsed(rows, skipped)


def parse_reporting_areas(text: str) -> Parsed[ReportingAreaRow]:
    """Rows of ``reportingarea.dat``, which has no header. Raises
    AirNowFileInvalid when too many lines have the wrong column count. Rows
    without readable dates, offset or coordinates are skipped."""
    fields, skipped = _fields(_lines(text), REPORTING_AREA_COLUMNS)
    rows: list[ReportingAreaRow] = []
    for f in fields:
        lat, lon, offset = _float(f[9]), _float(f[10]), _int(f[4])
        try:
            issue_date, valid_date = _date(f[0]), _date(f[1])
        except ValueError:
            skipped += 1
            continue
        if lat is None or lon is None or offset is None:
            skipped += 1
            continue
        rows.append(ReportingAreaRow(
            issue_date=issue_date, valid_date=valid_date, valid_time=f[2] or None, time_zone=f[3],
            day_offset=offset, record_type=f[5].upper(), primary=f[6].upper() == "Y", area=f[7],
            state=f[8], lat=lat, lon=lon, parameter=f[11], pollutant=pollutant_for(f[11]),
            aqi=_int(f[12]), category=f[13], action_day=_yes_no(f[14]), discussion=f[15], agency=f[16],
        ))
    return Parsed(rows, skipped)


def parse_hourly(text: str) -> Parsed[HourlyRow]:
    """The weather rows of one hourly file, which has no header. Raises
    AirNowFileInvalid when too many lines have the wrong column count. Rows of
    other parameters and missing (-999) values are left out; rows without a
    readable time or value are skipped."""
    fields, skipped = _fields(_lines(text), HOURLY_COLUMNS)
    rows: list[HourlyRow] = []
    times: dict[tuple[str, str], datetime] = {}
    for f in fields:
        if f[5] not in WEATHER_PARAMETERS:
            continue
        try:
            when = times.get((f[0], f[1]))
            if when is None:
                when = datetime.strptime(f"{f[0]} {f[1]}", "%m/%d/%y %H:%M").replace(tzinfo=timezone.utc)
                times[(f[0], f[1])] = when
            value = float(f[7])
        except ValueError:
            skipped += 1
            continue
        if value != _MISSING:
            rows.append(HourlyRow(when, f[2], f[5], f[6], value))
    return Parsed(rows, skipped)


def decode(content: bytes) -> str:
    """The file as text: UTF-8, with any line that is not valid UTF-8 read as
    Latin-1, so one odd line does not change how the others read."""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        pass
    lines = []
    for raw in content.split(b"\n"):
        try:
            lines.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            lines.append(raw.decode("latin-1"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    """Where a kept file came from. ``checked_at`` is when AirNow last
    confirmed it, by sending it or by answering 304."""

    source_url: str
    fetched_at: datetime
    checked_at: datetime
    last_modified: str | None
    size: int
    sha256: str

    def lineage(self) -> dict[str, Any]:
        return {
            "source_url": self.source_url,
            "last_modified": self.last_modified,
            "sha256": self.sha256,
            "fetched_at": self.fetched_at.isoformat(),
        }

    def to_json(self) -> dict[str, Any]:
        return {**self.lineage(), "checked_at": self.checked_at.isoformat(), "size": self.size}

    @classmethod
    def from_json(cls, data: Any) -> Provenance | None:
        try:
            return cls(
                source_url=str(data["source_url"]),
                fetched_at=datetime.fromisoformat(data["fetched_at"]),
                checked_at=datetime.fromisoformat(data["checked_at"]),
                last_modified=data.get("last_modified"),
                size=int(data["size"]),
                sha256=str(data["sha256"]),
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            return None


@dataclass(frozen=True)
class FileResult(Generic[RowT]):
    """Parsed rows of one file. ``stale`` is set when a refresh failed and a
    kept copy was used; ``stale_age`` is then the time since AirNow last
    confirmed it. ``skipped_rows`` counts lines that could not be read.
    ``kept`` is False when the rows come from a download the store could not
    write to disk; they are then held in memory only."""

    rows: tuple[RowT, ...]
    provenance: Provenance
    stale: bool = False
    stale_age: timedelta | None = None
    skipped_rows: int = 0
    kept: bool = True


@dataclass(frozen=True)
class _FileSpec:
    relpath: str
    url: str
    parse: Callable[[str], Parsed[Any]]


class _RefreshFailed(Exception):
    """A download that produced no new copy; ``reason`` is safe to show."""

    def __init__(self, reason: str, *, retryable: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable


class _NotFound(_RefreshFailed):
    pass


class _CopyGone(Exception):
    """The kept copy was removed, or no longer matches its record, after it was found."""


@dataclass(frozen=True)
class _Rows:
    sha256: str
    rows: tuple[Any, ...]
    skipped: int


@dataclass(frozen=True)
class _Fetched:
    provenance: Provenance
    rows: _Rows
    # Kept files removed to make room, whose parsed rows are then forgotten.
    removed: tuple[str, ...] = ()
    # False when the download could not be written to the store.
    kept: bool = True


@dataclass(frozen=True)
class _Held:
    """Rows held in memory with a provenance newer than any record on disk:
    a download that could not be written (``kept`` False), or a 304 whose
    new check time could not be written (``kept`` True)."""

    provenance: Provenance
    rows: _Rows
    kept: bool

    def result(self, stale_since: datetime | None = None) -> FileResult[Any]:
        stale_age = None if stale_since is None else stale_since - self.provenance.checked_at
        return FileResult(
            rows=self.rows.rows, provenance=self.provenance, stale=stale_since is not None, stale_age=stale_age,
            skipped_rows=self.rows.skipped, kept=self.kept,
        )


_NOT_MODIFIED = object()

_SITE_LIST = _FileSpec("sites/Monitoring_Site_Locations_V2.dat", SITE_LIST_URL, parse_site_list)
_REPORTING = _FileSpec("reporting/reportingarea.dat", REPORTING_AREA_URL, parse_reporting_areas)


def _daily_spec(day: date) -> _FileSpec:
    return _FileSpec(f"daily/{day:%Y}/{day:%Y%m%d}.dat", daily_url(day), parse_daily)


def _hourly_spec(hour: datetime) -> _FileSpec:
    return _FileSpec(f"hourly/{hour:%Y}/{hour:%Y%m%d%H}.dat", hourly_url(hour), parse_hourly)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse(spec: _FileSpec, content: bytes) -> _Rows:
    parsed = spec.parse(decode(content))
    return _Rows(hashlib.sha256(content).hexdigest(), tuple(parsed.rows), parsed.skipped)


class AirNowFileStore:
    """The AirNow files under ``root``, capped at ``max_bytes``.

    One download per file runs at a time, under a per-file lock; requests that
    waited then find the fresh copy. Nothing is fetched on a schedule.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        max_bytes: int,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], datetime] = _utcnow,
        retry_delays: Sequence[float] = _DEFAULT_RETRY_DELAYS,
    ) -> None:
        self._root = Path(root)
        self._max_bytes = max_bytes
        self._transport = transport
        self._clock = clock
        self._retry_delays = tuple(retry_delays)
        self._locks: dict[str, asyncio.Lock] = {}
        # Parsed rows by relpath, for the site list and the forecasts.
        self._parsed: dict[str, _Rows] = {}
        self._parsed_daily: OrderedDict[str, _Rows] = OrderedDict()
        self._not_published_until: dict[date, datetime] = {}
        self._parsed_hourly: OrderedDict[str, _Rows] = OrderedDict()
        self._hour_not_published_until: dict[datetime, datetime] = {}
        # Rows the disk does not have, by relpath; at most _PARSED_DAILY_KEPT daily files.
        self._held: OrderedDict[str, _Held] = OrderedDict()
        self._layout_ready = False
        # Held by every write to the store and by eviction, which run in
        # worker threads, and by the first-use clearing of staging.
        self._disk_lock = threading.RLock()

    # -- public -------------------------------------------------------------

    async def site_list(self) -> FileResult[SiteRow]:
        """The site list, checked with AirNow once a UTC day. When the check
        fails, the kept copy of any age is used and marked stale."""
        spec = _SITE_LIST
        async with self._lock(spec.relpath):
            now = self._now()
            current = self._current(spec)
            if current is not None and current.checked_at.date() >= now.date():
                served = await self._serve_current(spec, current)
                if served is not None:
                    return served
                current = None
            try:
                return await self._refresh(spec, self._copy(spec), now)
            except _RefreshFailed as exc:
                stale = None if current is None else await self._serve_current(spec, current, stale_since=now)
                if stale is None:
                    raise AirNowFileUnavailable(f"the AirNow site list could not be fetched: {exc.reason}") from None
                logger.warning("airnow_site_list_stale reason=%s", exc.reason)
                return stale

    async def daily(self, day: date) -> FileResult[DailyRow]:
        """One day's daily values. A copy checked two or more days after its
        day is final; a newer one is checked again after an hour. A failed
        refresh of a newer copy is reported unavailable rather than served."""
        spec = _daily_spec(day)
        now = self._now()
        if day > now.date():
            raise AirNowDailyNotPublished(day)
        async with self._lock(spec.relpath):
            now = self._now()
            current = self._current(spec)
            if current is not None and (self._is_final(day, current) or now - current.checked_at < _DAILY_RECHECK):
                served = await self._serve_current(spec, current)
                if served is not None:
                    return served
                current = None
            until = self._not_published_until.get(day)
            if current is None and until is not None and now < until:
                raise AirNowDailyNotPublished(day)
            try:
                result = await self._refresh(spec, self._copy(spec), now)
            except _NotFound:
                if current is None:
                    self._not_published_until[day] = now + _NOT_PUBLISHED_FOR
                    raise AirNowDailyNotPublished(day) from None
                raise AirNowFileUnavailable(f"AirNow no longer serves daily values for {day.isoformat()}") from None
            except _RefreshFailed as exc:
                raise AirNowFileUnavailable(
                    f"AirNow daily values for {day.isoformat()} could not be fetched: {exc.reason}"
                ) from None
            self._not_published_until.pop(day, None)
            return result

    async def hourly(self, hour: datetime) -> FileResult[HourlyRow]:
        """The weather rows of the hour beginning at ``hour`` (UTC). A copy
        checked three or more days after its hour is final; a newer one is
        checked again after 30 minutes. A failed refresh of a newer copy is
        reported unavailable rather than served."""
        hour = hour.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        spec = _hourly_spec(hour)
        now = self._now()
        if hour > now:
            raise AirNowHourlyNotPublished(hour)
        async with self._lock(spec.relpath):
            now = self._now()
            current = self._current(spec)
            if current is not None and (
                current.checked_at - hour >= _HOURLY_FINAL_AFTER or now - current.checked_at < _HOURLY_RECHECK
            ):
                served = await self._serve_current(spec, current)
                if served is not None:
                    return served
                current = None
            until = self._hour_not_published_until.get(hour)
            if current is None and until is not None and now < until:
                raise AirNowHourlyNotPublished(hour)
            try:
                result = await self._refresh(spec, self._copy(spec), now)
            except _NotFound:
                if current is None:
                    self._hour_not_published_until[hour] = now + _HOURLY_NOT_PUBLISHED_FOR
                    raise AirNowHourlyNotPublished(hour) from None
                raise AirNowFileUnavailable(f"AirNow no longer serves the hourly file for {hour:%Y-%m-%d %H:00}") from None
            except _RefreshFailed as exc:
                raise AirNowFileUnavailable(
                    f"AirNow's hourly file for {hour:%Y-%m-%d %H:00} could not be fetched: {exc.reason}"
                ) from None
            self._hour_not_published_until.pop(hour, None)
            return result

    async def reporting_areas(self) -> FileResult[ReportingAreaRow]:
        """The reporting-area file, refreshed once the copy is 30 minutes old.
        When the refresh fails, a copy under 6 hours old is used and marked stale."""
        spec = _REPORTING
        async with self._lock(spec.relpath):
            now = self._now()
            current = self._current(spec)
            if current is not None and now - current.checked_at < _FORECAST_REFRESH:
                served = await self._serve_current(spec, current)
                if served is not None:
                    return served
                current = None
            try:
                return await self._refresh(spec, self._copy(spec), now)
            except _RefreshFailed as exc:
                stale = None
                if current is not None and now - current.checked_at < _FORECAST_STALE_LIMIT:
                    stale = await self._serve_current(spec, current, stale_since=now)
                if stale is None:
                    raise AirNowFileUnavailable(f"AirNow forecasts could not be fetched: {exc.reason}") from None
                logger.warning("airnow_forecasts_stale reason=%s", exc.reason)
                return stale

    def store_size_bytes(self) -> int:
        """Bytes of every kept file and record, staging excluded."""
        return sum(size for _path, size in self._kept_files())

    # -- freshness -----------------------------------------------------------

    def _now(self) -> datetime:
        now = self._clock()
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)

    @staticmethod
    def _is_final(day: date, record: Provenance) -> bool:
        return (record.checked_at.astimezone(timezone.utc).date() - day).days >= _DAILY_FINAL_AFTER_DAYS

    def _lock(self, relpath: str) -> asyncio.Lock:
        lock = self._locks.get(relpath)
        if lock is None:
            lock = self._locks[relpath] = asyncio.Lock()
        return lock

    # -- kept copies -----------------------------------------------------------

    def _path(self, relpath: str) -> Path:
        return self._root / relpath

    def _record_path(self, relpath: str) -> Path:
        return self._root / (relpath + _RECORD_SUFFIX)

    def _copy(self, spec: _FileSpec) -> Provenance | None:
        """The kept copy's record, or None when there is no complete copy."""
        try:
            data = json.loads(self._record_path(spec.relpath).read_text(encoding="utf-8"))
            size = self._path(spec.relpath).stat().st_size
        except (OSError, ValueError):
            return None
        record = Provenance.from_json(data)
        if record is None or record.size != size:
            return None
        return record

    async def _serve(self, spec: _FileSpec, record: Provenance, *, stale_since: datetime | None = None) -> FileResult[Any] | None:
        """The kept copy's rows, or None when the copy is gone or broken, so
        the caller fetches it again."""
        try:
            rows = await self._kept_rows(spec, record)
        except _CopyGone:
            return None
        try:
            stamp_access(str(self._path(spec.relpath)))
        except OSError:
            pass
        if stale_since is None:
            return FileResult(rows=rows.rows, provenance=record, skipped_rows=rows.skipped)
        return FileResult(
            rows=rows.rows, provenance=record, stale=True, stale_age=stale_since - record.checked_at,
            skipped_rows=rows.skipped,
        )

    async def _kept_rows(self, spec: _FileSpec, record: Provenance) -> _Rows:
        """Raises _CopyGone when the file was removed after it was found, as
        by another request's eviction, or no longer matches its record."""
        cached = self._remembered(spec.relpath)
        if cached is not None and cached.sha256 == record.sha256:
            return cached
        try:
            rows = await asyncio.to_thread(self._read_and_parse, spec, record)
        except FileNotFoundError:
            self._forget(spec.relpath)
            raise _CopyGone() from None
        except (OSError, AirNowFileInvalid) as exc:
            logger.warning("airnow_copy_unreadable file=%s error=%s", spec.relpath, exc)
            await asyncio.to_thread(self._remove_copy_files, spec.relpath)
            self._forget(spec.relpath)
            raise _CopyGone() from None
        self._remember(spec.relpath, rows)
        return rows

    def _read_and_parse(self, spec: _FileSpec, record: Provenance) -> _Rows:
        content = self._path(spec.relpath).read_bytes()
        if hashlib.sha256(content).hexdigest() != record.sha256:
            raise AirNowFileInvalid("the kept copy does not match its recorded SHA-256")
        return _parse(spec, content)

    def _series(self, relpath: str) -> tuple[OrderedDict[str, _Rows], int] | None:
        """The bounded memory of a per-period file, or None for the others."""
        if relpath.startswith("daily/"):
            return self._parsed_daily, _PARSED_DAILY_KEPT
        if relpath.startswith("hourly/"):
            return self._parsed_hourly, _PARSED_HOURLY_KEPT
        return None

    def _remembered(self, relpath: str) -> _Rows | None:
        series = self._series(relpath)
        if series is None:
            return self._parsed.get(relpath)
        entry = series[0].get(relpath)
        if entry is not None:
            series[0].move_to_end(relpath)
        return entry

    def _remember(self, relpath: str, rows: _Rows) -> None:
        series = self._series(relpath)
        if series is None:
            self._parsed[relpath] = rows
            return
        kept, limit = series
        kept[relpath] = rows
        kept.move_to_end(relpath)
        while len(kept) > limit:
            kept.popitem(last=False)

    def _forget(self, relpath: str) -> None:
        self._parsed.pop(relpath, None)
        self._parsed_daily.pop(relpath, None)
        self._parsed_hourly.pop(relpath, None)

    def _current(self, spec: _FileSpec) -> Provenance | None:
        """The file's newest provenance: rows held in memory, or the kept copy's record."""
        record = self._copy(spec)
        held = self._held.get(spec.relpath)
        if held is not None and (record is None or held.provenance.checked_at >= record.checked_at):
            self._held.move_to_end(spec.relpath)
            return held.provenance
        return record

    async def _serve_current(
        self, spec: _FileSpec, current: Provenance, *, stale_since: datetime | None = None,
    ) -> FileResult[Any] | None:
        held = self._held.get(spec.relpath)
        if held is not None and held.provenance is current:
            return held.result(stale_since)
        return await self._serve(spec, current, stale_since=stale_since)

    def _hold(self, relpath: str, held: _Held) -> None:
        self._held[relpath] = held
        self._held.move_to_end(relpath)
        for prefix, limit in (("daily/", _PARSED_DAILY_KEPT), ("hourly/", _PARSED_HOURLY_KEPT)):
            same = [key for key in self._held if key.startswith(prefix)]
            for key in same[: max(0, len(same) - limit)]:
                del self._held[key]

    def _remove_copy_files(self, relpath: str) -> None:
        with self._disk_lock:
            self._remove_files(relpath)

    def _remove_files(self, relpath: str) -> int | None:
        """Delete a kept file, then its record. Returns the bytes freed, or
        None when the file could not be deleted, as when it is open on
        Windows; its record is then kept. Leaves the parsed caches alone, so
        it is safe off the event loop."""
        freed = 0
        for index, path in enumerate((self._path(relpath), self._record_path(relpath))):
            try:
                size = path.stat().st_size
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                logger.warning("airnow_remove_failed file=%s", path, exc_info=True)
                if index == 0:
                    return None
                continue
            freed += size
        return freed

    # -- downloading ------------------------------------------------------------

    async def _refresh(self, spec: _FileSpec, record: Provenance | None, now: datetime) -> FileResult[Any]:
        """Fetch ``spec``'s file, conditionally when a copy is kept, retrying
        transient failures. Raises _RefreshFailed when no copy results."""
        delays = self._retry_delays
        for attempt in range(len(delays) + 1):
            try:
                outcome = await self._download(spec, record, now)
                break
            except _RefreshFailed as exc:
                if not exc.retryable or attempt == len(delays):
                    raise
                logger.info("airnow_file_retry file=%s reason=%s", spec.relpath, exc.reason)
                await asyncio.sleep(delays[attempt])
        if outcome is _NOT_MODIFIED:
            assert record is not None
            checked = replace(record, checked_at=now)
            served = await self._serve(spec, checked)
            if served is None:
                # The copy AirNow confirmed is gone; fetch the whole file.
                return await self._refresh(spec, None, now)
            try:
                await asyncio.to_thread(self._write_record_locked, spec.relpath, checked)
            except OSError as exc:
                # Held in memory, so the copy is not checked again on every call.
                logger.warning("airnow_record_write_failed file=%s error=%s", spec.relpath, exc)
                rows = _Rows(checked.sha256, served.rows, served.skipped_rows)
                self._hold(spec.relpath, _Held(checked, rows, kept=True))
            else:
                self._held.pop(spec.relpath, None)
            return served
        assert isinstance(outcome, _Fetched)
        for relpath in outcome.removed:
            self._forget(relpath)
        if outcome.kept:
            self._held.pop(spec.relpath, None)
            self._remember(spec.relpath, outcome.rows)
        else:
            self._hold(spec.relpath, _Held(outcome.provenance, outcome.rows, kept=False))
        return FileResult(
            rows=outcome.rows.rows, provenance=outcome.provenance, skipped_rows=outcome.rows.skipped, kept=outcome.kept,
        )

    async def _download(self, spec: _FileSpec, record: Provenance | None, now: datetime) -> object:
        headers = {}
        if record is not None and record.last_modified:
            headers["If-Modified-Since"] = record.last_modified
        try:
            async with httpx.AsyncClient(
                timeout=_TIMEOUT_SECONDS, transport=self._transport, follow_redirects=True,
            ) as client:
                async with client.stream("GET", spec.url, headers=headers) as response:
                    status = response.status_code
                    if status == 304:
                        if record is None:
                            raise _RefreshFailed("AirNow answered 304 with no copy kept")
                        return _NOT_MODIFIED
                    if status == 404:
                        raise _NotFound("AirNow has no file at this URL (HTTP 404)")
                    if status == 429 or status >= 500:
                        raise _RefreshFailed(f"AirNow answered HTTP {status}", retryable=True)
                    if status != 200:
                        raise _RefreshFailed(f"AirNow answered HTTP {status}")
                    declared = response.headers.get("Content-Length")
                    if declared is not None and declared.isdigit() and int(declared) > MAX_FILE_BYTES:
                        raise _RefreshFailed("the file is over the 50 MB limit")
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        body.extend(chunk)
                        if len(body) > MAX_FILE_BYTES:
                            raise _RefreshFailed("the file is over the 50 MB limit")
                    last_modified = response.headers.get("Last-Modified")
        except httpx.HTTPError as exc:
            raise _RefreshFailed(f"AirNow could not be reached ({type(exc).__name__})", retryable=True) from None
        try:
            return await asyncio.to_thread(self._install, spec, bytes(body), last_modified, now)
        except AirNowFileInvalid as exc:
            logger.warning("airnow_file_refused file=%s reason=%s", spec.relpath, exc)
            raise _RefreshFailed(f"the downloaded file was refused: {exc}") from None

    def _install(self, spec: _FileSpec, content: bytes, last_modified: str | None, now: datetime) -> _Fetched:
        """Validate a download, then move it over the kept copy from staging.
        The old copy stays in place unless the new one is complete and valid.
        A valid download the store cannot write is returned with ``kept``
        False; one log line per download records why."""
        if not content:
            raise AirNowFileInvalid("the file is empty")
        rows = _parse(spec, content)
        if not rows.rows:
            raise AirNowFileInvalid("the file has no rows")
        if rows.skipped:
            logger.warning("airnow_file_rows_skipped file=%s skipped=%s", spec.relpath, rows.skipped)
        record = Provenance(
            source_url=spec.url, fetched_at=now, checked_at=now, last_modified=last_modified,
            size=len(content), sha256=rows.sha256,
        )
        with self._disk_lock:
            try:
                return self._write_copy(spec, content, record, rows)
            except OSError as exc:
                logger.warning("airnow_file_write_failed file=%s error=%s", spec.relpath, exc)
                return _Fetched(provenance=record, rows=rows, kept=False)

    def _write_copy(self, spec: _FileSpec, content: bytes, record: Provenance, rows: _Rows) -> _Fetched:
        """Raises OSError when the store cannot be written."""
        self._ensure_layout()
        incoming = len(content) + len(json.dumps(record.to_json(), indent=1))
        fits, evicted = self._make_room(spec.relpath, incoming)
        if not fits:
            # Served from this download alone; the old copy, if any, stays.
            logger.warning("airnow_store_full file=%s bytes=%s cap=%s", spec.relpath, incoming, self._max_bytes)
            return _Fetched(provenance=record, rows=rows, removed=evicted, kept=False)
        path = self._path(spec.relpath)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = self._staging_path(path.name)
        try:
            with open(staging, "wb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(staging, path)
        except BaseException:
            _unlink_quietly(staging)
            raise
        try:
            self._write_record(spec.relpath, record)
        except BaseException:
            # The old record does not describe the new file: keep neither.
            self._remove_files(spec.relpath)
            raise
        try:
            stamp_access(str(path))
        except OSError:
            pass
        return _Fetched(provenance=record, rows=rows, removed=evicted)

    def _write_record_locked(self, relpath: str, record: Provenance) -> None:
        with self._disk_lock:
            self._write_record(relpath, record)

    def _write_record(self, relpath: str, record: Provenance) -> None:
        """Called with the disk lock held."""
        target = self._record_path(relpath)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_layout()
        staging = self._staging_path(target.name)
        try:
            staging.write_text(json.dumps(record.to_json(), indent=1), encoding="utf-8")
            os.replace(staging, target)
        except BaseException:
            _unlink_quietly(staging)
            raise

    def _staging_path(self, name: str) -> Path:
        return self._root / _STAGING_DIR / f"{uuid.uuid4().hex}-{name}"

    def _ensure_layout(self) -> None:
        """Create the store's directories; on first use, clear staging files
        old enough to be left by downloads that never finished. Called with
        the disk lock held, so no write of this store is mid-staging."""
        staging = self._root / _STAGING_DIR
        staging.mkdir(parents=True, exist_ok=True)
        if self._layout_ready:
            return
        self._layout_ready = True
        cutoff = time.time() - _STALE_STAGING_SECONDS
        for entry in staging.iterdir():
            try:
                if entry.is_file() and entry.stat().st_mtime < cutoff:
                    entry.unlink()
            except OSError:
                continue

    # -- size cap -----------------------------------------------------------------

    def _kept_files(self) -> list[tuple[Path, int]]:
        out: list[tuple[Path, int]] = []
        if not self._root.exists():
            return out
        for dirpath, _dirnames, filenames in os.walk(self._root):
            if Path(dirpath).name == _STAGING_DIR and Path(dirpath).parent == self._root:
                continue
            for name in filenames:
                path = Path(dirpath) / name
                try:
                    out.append((path, path.stat().st_size))
                except OSError:
                    continue
        return out

    def _make_room(self, relpath: str, incoming: int) -> tuple[bool, tuple[str, ...]]:
        """Evict the least recently read daily and hourly files until ``incoming`` bytes
        fit under the cap beside everything else. The file being replaced is
        not counted and not evicted. Nothing is evicted when even evicting
        every one of them would not make room. Returns whether it fits, and
        what was evicted; a file that could not be deleted is not counted."""
        replacing = {self._path(relpath), self._record_path(relpath)}
        kept = self._kept_files()
        total = sum(size for path, size in kept if path not in replacing)
        if total + incoming <= self._max_bytes:
            return True, ()
        evictable = {self._root / "daily", self._root / "hourly"}
        sizes = dict(kept)
        candidates: list[tuple[int, str, int]] = []
        for path, size in kept:
            if path.suffix != ".dat" or evictable.isdisjoint(path.parents) or path in replacing:
                continue
            try:
                accessed = path.stat().st_mtime_ns
            except OSError:
                continue
            size += sizes.get(path.with_name(path.name + _RECORD_SUFFIX), 0)
            candidates.append((accessed, path.relative_to(self._root).as_posix(), size))
        if total - sum(size for _a, _v, size in candidates) + incoming > self._max_bytes:
            return False, ()
        evicted: list[str] = []
        for _accessed, victim, _size in sorted(candidates):
            if total + incoming <= self._max_bytes:
                break
            freed = self._remove_files(victim)
            if freed is None:
                continue
            evicted.append(victim)
            total -= freed
            logger.info("airnow_file_evicted file=%s bytes=%s", victim, freed)
        return total + incoming <= self._max_bytes, tuple(evicted)


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


_default_store: AirNowFileStore | None = None


def default_store() -> AirNowFileStore:
    """The process's store, under ``AIRNOW_STORE_DIR`` and capped at ``AIRNOW_STORE_MAX_BYTES``."""
    global _default_store
    if _default_store is None:
        settings = get_settings()
        _default_store = AirNowFileStore(settings.airnow_store_dir, max_bytes=settings.airnow_store_max_bytes)
    return _default_store


def reset_default_store() -> None:
    """Forget the process's store, so the next call builds it from settings again."""
    global _default_store
    _default_store = None
