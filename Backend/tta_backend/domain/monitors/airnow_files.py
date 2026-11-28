"""AirNow's public file products: the site list, the daily values and the
reporting-area forecasts, kept in a shared on-disk store, and their parsers.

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
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generic, TypeVar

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

# The daily statistic each pollutant's standard uses, upper-cased; the file's
# labels are mixed case. The file has no NO2 value, and its SO2 value is a
# 24-hour mean while the standard uses the daily maximum 1-hour value.
DAILY_STATISTICS: dict[str, str] = {
    "o3": "OZONE-8HR",
    "pm25": "PM2.5-24HR",
    "pm10": "PM10-24HR",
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

_TIMEOUT_SECONDS = 45
_DEFAULT_RETRY_DELAYS = (0.5, 1.0)
_RECORD_SUFFIX = ".json"
_STAGING_DIR = "staging"


def daily_url(day: date) -> str:
    return f"{FILES_BASE_URL}/{day:%Y}/{day:%Y%m%d}/daily_data_v2.dat"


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


def _rows(text: str, columns: int) -> list[tuple[int, list[str]]]:
    """``(line number, stripped fields)`` for every non-blank line. Raises
    AirNowFileInvalid on a line with the wrong column count."""
    out: list[tuple[int, list[str]]] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("|")]
        if len(fields) != columns:
            raise AirNowFileInvalid(f"line {number} has {len(fields)} columns, expected {columns}")
        out.append((number, fields))
    return out


def parse_site_list(text: str) -> list[SiteRow]:
    """Rows of the site list. Raises AirNowFileInvalid when the header or a
    column count is wrong. Rows without coordinates are skipped."""
    lines = _rows(text, len(SITE_LIST_HEADER))
    if not lines or tuple(lines[0][1]) != SITE_LIST_HEADER:
        raise AirNowFileInvalid("the site list header is not the expected one")
    rows: list[SiteRow] = []
    for _number, f in lines[1:]:
        lat, lon = _float(f[11]), _float(f[12])
        if lat is None or lon is None:
            continue
        rows.append(SiteRow(
            station_id=f[0], aqsid=f[1], full_aqsid=f[2], site_id=site_id(f[2], f[1]),
            parameter=f[3], pollutant=pollutant_for(f[3]), monitor_type=f[4], site_code=f[5],
            name=f[6], status=f[7], agency_id=f[8], agency=f[9], epa_region=f[10],
            lat=lat, lon=lon, elevation=_float(f[13]), gmt_offset=_float(f[14]), country=f[15],
            cbsa_id=f[16], cbsa_name=f[17], state_code=f[18], state=f[19], county_code=f[20], county=f[21],
        ))
    return rows


def parse_daily(text: str) -> list[DailyRow]:
    """Rows of one day's ``daily_data_v2.dat``, which has no header. Raises
    AirNowFileInvalid on a wrong column count. Rows without a readable date or
    coordinates are skipped. The tenth column's meaning is unknown and it is not read."""
    rows: list[DailyRow] = []
    for _number, f in _rows(text, DAILY_COLUMNS):
        lat, lon = _float(f[10]), _float(f[11])
        try:
            day = _date(f[0])
        except ValueError:
            continue
        if lat is None or lon is None:
            continue
        rows.append(DailyRow(
            day=day, aqsid=f[1], site_id=site_id(f[12], f[1]), name=f[2], parameter=f[3],
            pollutant=pollutant_for(f[3]), unit=f[4], value=_float(f[5]), averaging_hours=_int(f[6]),
            agency=f[7], aqi=_int(f[8]), lat=lat, lon=lon, full_aqsid=f[12],
        ))
    return rows


def parse_reporting_areas(text: str) -> list[ReportingAreaRow]:
    """Rows of ``reportingarea.dat``, which has no header. Raises
    AirNowFileInvalid on a wrong column count. Rows without readable dates,
    offset or coordinates are skipped."""
    rows: list[ReportingAreaRow] = []
    for _number, f in _rows(text, REPORTING_AREA_COLUMNS):
        lat, lon, offset = _float(f[9]), _float(f[10]), _int(f[4])
        try:
            issue_date, valid_date = _date(f[0]), _date(f[1])
        except ValueError:
            continue
        if lat is None or lon is None or offset is None:
            continue
        rows.append(ReportingAreaRow(
            issue_date=issue_date, valid_date=valid_date, valid_time=f[2] or None, time_zone=f[3],
            day_offset=offset, record_type=f[5].upper(), primary=f[6].upper() == "Y", area=f[7],
            state=f[8], lat=lat, lon=lon, parameter=f[11], pollutant=pollutant_for(f[11]),
            aqi=_int(f[12]), category=f[13], action_day=_yes_no(f[14]), discussion=f[15], agency=f[16],
        ))
    return rows


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1")


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

RowT = TypeVar("RowT")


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
    kept copy was used; ``stale_age`` is then the time since AirNow last confirmed it."""

    rows: tuple[RowT, ...]
    provenance: Provenance
    stale: bool = False
    stale_age: timedelta | None = None


@dataclass(frozen=True)
class _FileSpec:
    relpath: str
    url: str
    parse: Callable[[str], Sequence[Any]]


class _RefreshFailed(Exception):
    """A download that produced no new copy; ``reason`` is safe to show."""

    def __init__(self, reason: str, *, retryable: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable


class _NotFound(_RefreshFailed):
    pass


@dataclass(frozen=True)
class _Fetched:
    provenance: Provenance
    rows: tuple[Any, ...]
    # Kept files removed to make room, whose parsed rows are then forgotten.
    removed: tuple[str, ...] = ()


_NOT_MODIFIED = object()

_SITE_LIST = _FileSpec("sites/Monitoring_Site_Locations_V2.dat", SITE_LIST_URL, parse_site_list)
_REPORTING = _FileSpec("reporting/reportingarea.dat", REPORTING_AREA_URL, parse_reporting_areas)


def _daily_spec(day: date) -> _FileSpec:
    return _FileSpec(f"daily/{day:%Y}/{day:%Y%m%d}.dat", daily_url(day), parse_daily)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AirNowFileStore:
    """The three AirNow files under ``root``, capped at ``max_bytes``.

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
        # relpath -> (sha256, rows) for the site list and the forecasts.
        self._parsed: dict[str, tuple[str, tuple[Any, ...]]] = {}
        self._parsed_daily: OrderedDict[str, tuple[str, tuple[Any, ...]]] = OrderedDict()
        self._not_published_until: dict[date, datetime] = {}
        self._layout_ready = False
        # Serializes writes and eviction, which run in worker threads.
        self._disk_lock = threading.Lock()

    # -- public -------------------------------------------------------------

    async def site_list(self) -> FileResult[SiteRow]:
        """The site list, checked with AirNow once a UTC day. When the check
        fails, the kept copy of any age is used and marked stale."""
        spec = _SITE_LIST
        async with self._lock(spec.relpath):
            now = self._now()
            record = self._copy(spec)
            if record is not None and record.checked_at.date() >= now.date():
                return await self._serve(spec, record)
            try:
                return await self._refresh(spec, record, now)
            except _RefreshFailed as exc:
                if record is None:
                    raise AirNowFileUnavailable(f"the AirNow site list could not be fetched: {exc.reason}") from None
                logger.warning("airnow_site_list_stale reason=%s", exc.reason)
                return await self._serve(spec, record, stale_since=now)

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
            record = self._copy(spec)
            if record is not None and (self._is_final(day, record) or now - record.checked_at < _DAILY_RECHECK):
                return await self._serve(spec, record)
            until = self._not_published_until.get(day)
            if record is None and until is not None and now < until:
                raise AirNowDailyNotPublished(day)
            try:
                result = await self._refresh(spec, record, now)
            except _NotFound:
                if record is None:
                    self._not_published_until[day] = now + _NOT_PUBLISHED_FOR
                    raise AirNowDailyNotPublished(day) from None
                raise AirNowFileUnavailable(f"AirNow no longer serves daily values for {day.isoformat()}") from None
            except _RefreshFailed as exc:
                raise AirNowFileUnavailable(
                    f"AirNow daily values for {day.isoformat()} could not be fetched: {exc.reason}"
                ) from None
            self._not_published_until.pop(day, None)
            return result

    async def reporting_areas(self) -> FileResult[ReportingAreaRow]:
        """The reporting-area file, refreshed once the copy is 30 minutes old.
        When the refresh fails, a copy under 6 hours old is used and marked stale."""
        spec = _REPORTING
        async with self._lock(spec.relpath):
            now = self._now()
            record = self._copy(spec)
            if record is not None and now - record.checked_at < _FORECAST_REFRESH:
                return await self._serve(spec, record)
            try:
                return await self._refresh(spec, record, now)
            except _RefreshFailed as exc:
                if record is not None and now - record.checked_at < _FORECAST_STALE_LIMIT:
                    logger.warning("airnow_forecasts_stale reason=%s", exc.reason)
                    return await self._serve(spec, record, stale_since=now)
                raise AirNowFileUnavailable(f"AirNow forecasts could not be fetched: {exc.reason}") from None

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

    async def _serve(self, spec: _FileSpec, record: Provenance, *, stale_since: datetime | None = None) -> FileResult[Any]:
        rows = await self._kept_rows(spec, record)
        try:
            stamp_access(str(self._path(spec.relpath)))
        except OSError:
            pass
        if stale_since is None:
            return FileResult(rows=rows, provenance=record)
        return FileResult(rows=rows, provenance=record, stale=True, stale_age=stale_since - record.checked_at)

    async def _kept_rows(self, spec: _FileSpec, record: Provenance) -> tuple[Any, ...]:
        cached = self._remembered(spec.relpath)
        if cached is not None and cached[0] == record.sha256:
            return cached[1]
        try:
            rows = await asyncio.to_thread(self._read_and_parse, spec, record)
        except (OSError, AirNowFileInvalid) as exc:
            logger.warning("airnow_copy_unreadable file=%s error=%s", spec.relpath, exc)
            self._remove_copy(spec.relpath)
            raise AirNowFileUnavailable(f"the kept copy of {spec.url} could not be read") from None
        self._remember(spec.relpath, record.sha256, rows)
        return rows

    def _read_and_parse(self, spec: _FileSpec, record: Provenance) -> tuple[Any, ...]:
        content = self._path(spec.relpath).read_bytes()
        if hashlib.sha256(content).hexdigest() != record.sha256:
            raise AirNowFileInvalid("the kept copy does not match its recorded SHA-256")
        return tuple(spec.parse(_decode(content)))

    def _remembered(self, relpath: str) -> tuple[str, tuple[Any, ...]] | None:
        if relpath.startswith("daily/"):
            entry = self._parsed_daily.get(relpath)
            if entry is not None:
                self._parsed_daily.move_to_end(relpath)
            return entry
        return self._parsed.get(relpath)

    def _remember(self, relpath: str, sha256: str, rows: tuple[Any, ...]) -> None:
        if relpath.startswith("daily/"):
            self._parsed_daily[relpath] = (sha256, rows)
            self._parsed_daily.move_to_end(relpath)
            while len(self._parsed_daily) > _PARSED_DAILY_KEPT:
                self._parsed_daily.popitem(last=False)
        else:
            self._parsed[relpath] = (sha256, rows)

    def _forget(self, relpath: str) -> None:
        self._parsed.pop(relpath, None)
        self._parsed_daily.pop(relpath, None)

    def _remove_copy(self, relpath: str) -> None:
        self._remove_files(relpath)
        self._forget(relpath)

    def _remove_files(self, relpath: str) -> None:
        """Delete a kept file and its record. Safe off the event loop: it
        leaves the parsed caches alone."""
        for path in (self._path(relpath), self._record_path(relpath)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("airnow_remove_failed file=%s", path, exc_info=True)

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
            checked = Provenance(
                source_url=record.source_url, fetched_at=record.fetched_at, checked_at=now,
                last_modified=record.last_modified, size=record.size, sha256=record.sha256,
            )
            await asyncio.to_thread(self._write_record, spec.relpath, checked)
            return await self._serve(spec, checked)
        assert isinstance(outcome, _Fetched)
        for relpath in outcome.removed:
            self._forget(relpath)
        self._remember(spec.relpath, outcome.provenance.sha256, outcome.rows)
        return FileResult(rows=outcome.rows, provenance=outcome.provenance)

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
        except OSError as exc:
            logger.warning("airnow_file_write_failed file=%s", spec.relpath, exc_info=True)
            raise _RefreshFailed(f"the downloaded file could not be stored ({type(exc).__name__})") from None

    def _install(self, spec: _FileSpec, content: bytes, last_modified: str | None, now: datetime) -> _Fetched:
        """Validate a download in staging, then move it over the kept copy.
        The old copy stays in place unless the new one is complete and valid."""
        if not content:
            raise AirNowFileInvalid("the file is empty")
        rows = tuple(spec.parse(_decode(content)))
        if not rows:
            raise AirNowFileInvalid("the file has no rows")
        record = Provenance(
            source_url=spec.url, fetched_at=now, checked_at=now, last_modified=last_modified,
            size=len(content), sha256=hashlib.sha256(content).hexdigest(),
        )
        with self._disk_lock:
            return self._write_copy(spec, content, record, rows)

    def _write_copy(self, spec: _FileSpec, content: bytes, record: Provenance, rows: tuple[Any, ...]) -> _Fetched:
        self._ensure_layout()
        incoming = len(content) + len(json.dumps(record.to_json(), indent=1))
        fits, evicted = self._make_room(spec.relpath, incoming)
        if not fits:
            # Served from this download alone; the store keeps nothing for it.
            logger.warning("airnow_store_full file=%s bytes=%s cap=%s", spec.relpath, incoming, self._max_bytes)
            self._remove_files(spec.relpath)
            return _Fetched(provenance=record, rows=rows, removed=(*evicted, spec.relpath))
        path = self._path(spec.relpath)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = self._staging_path(path.name)
        try:
            with open(staging, "wb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            # The record goes first: a copy whose record does not match its
            # size is not used, so a crash between the two leaves no false copy.
            self._write_record(spec.relpath, record)
            os.replace(staging, path)
        except BaseException:
            _unlink_quietly(staging)
            raise
        stamp_access(str(path))
        return _Fetched(provenance=record, rows=rows, removed=evicted)

    def _write_record(self, relpath: str, record: Provenance) -> None:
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
        left by downloads that never finished."""
        staging = self._root / _STAGING_DIR
        staging.mkdir(parents=True, exist_ok=True)
        if self._layout_ready:
            return
        self._layout_ready = True
        for entry in staging.iterdir():
            if entry.is_file():
                _unlink_quietly(entry)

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
        """Evict the least recently read daily files until ``incoming`` bytes
        fit under the cap beside everything else. The file being replaced is
        not counted and not evicted. Returns whether it fits, and what was evicted."""
        replacing = {self._path(relpath), self._record_path(relpath)}
        total = sum(size for path, size in self._kept_files() if path not in replacing)
        if total + incoming <= self._max_bytes:
            return True, ()
        daily_root = self._root / "daily"
        candidates: list[tuple[int, str, int]] = []
        for path, size in self._kept_files():
            if path.suffix != ".dat" or daily_root not in path.parents or path in replacing:
                continue
            record_path = path.with_name(path.name + _RECORD_SUFFIX)
            try:
                accessed = path.stat().st_mtime_ns
                size += record_path.stat().st_size if record_path.exists() else 0
            except OSError:
                continue
            candidates.append((accessed, path.relative_to(self._root).as_posix(), size))
        evicted: list[str] = []
        for _accessed, victim, size in sorted(candidates):
            if total + incoming <= self._max_bytes:
                break
            self._remove_files(victim)
            evicted.append(victim)
            total -= size
            logger.info("airnow_daily_evicted file=%s bytes=%s", victim, size)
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
