"""AirNow hourly observations from the airnowapi.org data service, on the user's own key.

Every request carries the key it is given; nothing here looks one up. Replies are
public data, so the cache leaves the key out and is shared by every user.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote, quote_plus

import httpx

from tta_backend.domain.monitors.pollutants import convert
from tta_backend.infrastructure.settings import get_settings

logger = logging.getLogger(__name__)

AIRNOW_DATA_URL = "https://www.airnowapi.org/aq/data/"

# Our pollutant id -> the name the ``parameters`` query value takes.
REQUEST_PARAMETERS: dict[str, str] = {
    "o3": "OZONE",
    "pm25": "PM25",
    "pm10": "PM10",
    "no2": "NO2",
    "so2": "SO2",
    "co": "CO",
}

# The ``Parameter`` label in a reply row -> our pollutant id.
_REPLY_PARAMETERS: dict[str, str] = {
    "OZONE": "o3",
    "PM2.5": "pm25",
    "PM25": "pm25",
    "PM10": "pm10",
    "NO2": "no2",
    "SO2": "so2",
    "CO": "co",
}

# AirNow's unit labels -> the unit codes in datasets/standards.yaml.
UNITS: dict[str, str] = {"PPB": "ppb", "PPM": "ppm", "UG/M3": "ug/m3"}

MISSING = -999

# One request covers at most this many days; a 7-day reply for one pollutant
# over New York City is about 1,000 rows.
MAX_REQUEST_DAYS = 7

_TIMEOUT_SECONDS = 30
_WINDOW_SECONDS = 3600.0
_MIN_SPACING_SECONDS = 0.5
# A caller waits for a send slot only this long; past it the window is full
# and the request is refused rather than held for most of an hour.
_MAX_PACING_WAIT_SECONDS = 5.0

# Replies for hours more than this old no longer change.
_SETTLED_AFTER = timedelta(days=3)
_SETTLED_TTL_SECONDS = 7 * 24 * 60 * 60
_RECENT_TTL_SECONDS = 60 * 60
_MAX_CACHE_ENTRIES = 256
_MAX_RATE_LIMITERS = 1024

# A small box over Washington, DC, for the key check.
_VALIDATION_BBOX = (-77.12, 38.80, -76.91, 38.99)

Bbox = tuple[float, float, float, float]


def _now() -> float:
    """Monotonic clock for the cache and the rate limiter; tests replace it."""
    return time.monotonic()


def _utcnow() -> datetime:
    """Wall clock for deciding whether hours have settled; tests replace it."""
    return datetime.now(timezone.utc)


class AirNowKeyRejected(RuntimeError):
    """AirNow answered that the API key is not valid (HTTP 401)."""

    category = "token_invalid"


class AirNowUnavailable(RuntimeError):
    """AirNow could not be reached or gave no verdict."""

    category = "provider_unavailable"


class AirNowRateLimited(AirNowUnavailable):
    """Our own count of requests on this key is at the hourly limit; nothing was sent."""

    def __init__(self, message: str, *, retry_after_seconds: float) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class AirNowBusy(AirNowUnavailable):
    """Too many requests on this key are queued at once for the next send
    slot to be near; nothing was sent. The hourly count is not reached."""

    message = "Too many AirNow requests are waiting on this key at once; try again in a few seconds."

    def __init__(self, *, retry_after_seconds: float) -> None:
        super().__init__(self.message)
        self.retry_after_seconds = retry_after_seconds


class AirNowRequestFailed(RuntimeError):
    """AirNow refused the request for a reason other than the key."""

    def __init__(self, message: str, *, status_code: int | None = None, category: str = "contract") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.category = category


class AirNowServiceRetired(AirNowRequestFailed):
    """AirNow answered HTTP 410: the service has been retired."""


@dataclass(frozen=True)
class HourlyReading:
    """One row of an ``/aq/data/`` reply. ``raw`` is the measured hourly
    concentration; ``nowcast`` is AirNow's AQI basis, never a measurement."""

    site_id: str
    aqs_code: str
    intl_code: str
    name: str
    agency: str
    lat: float
    lon: float
    time: datetime
    pollutant: str
    unit: str
    raw: float | None
    nowcast: float | None
    aqi: int | None
    category: int | None

    def raw_in(self, to_unit: str) -> float | None:
        """The measured value in ``to_unit``; None when missing or not convertible."""
        if self.raw is None:
            return None
        return convert(self.raw, UNITS.get(self.unit.upper()), to_unit)


def site_id(code: str, aqsid: str | None = None) -> str:
    """The monitor's id: ``SS-CCC-NNNN`` for a US AQS code, given as 9 digits
    or as ``840`` and 9 digits; otherwise ``aqsid``, or ``code`` when that is None."""
    code = code.strip()
    digits = code[3:] if len(code) == 12 and code.startswith("840") else code
    if len(digits) == 9 and digits.isdigit():
        return f"{digits[0:2]}-{digits[2:5]}-{digits[5:9]}"
    return (aqsid if aqsid is not None else code).strip()


def _missing_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number == MISSING else number


def _missing_int(value: Any) -> int | None:
    number = _missing_float(value)
    return None if number is None else int(number)


def parse_rows(payload: Any) -> list[HourlyReading]:
    """Typed readings from an ``/aq/data/`` reply. Rows for parameters we do not
    read, or without a time, code or location, are skipped. Raises
    AirNowUnavailable when the reply is not a list of rows."""
    if not isinstance(payload, list):
        raise AirNowUnavailable("AirNow sent a reply that is not a list of rows")
    readings: list[HourlyReading] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        pollutant = _REPLY_PARAMETERS.get(str(row.get("Parameter") or "").strip().upper())
        code = str(row.get("FullAQSCode") or "").strip()
        intl = str(row.get("IntlAQSCode") or "").strip()
        lat, lon = _missing_float(row.get("Latitude")), _missing_float(row.get("Longitude"))
        try:
            stamp = datetime.strptime(str(row.get("UTC") or ""), "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if pollutant is None or not (code or intl) or lat is None or lon is None:
            continue
        readings.append(HourlyReading(
            # The international code carries the country prefix, so a Canadian
            # code is never read as a US one.
            site_id=site_id(intl or code, code or intl),
            aqs_code=code,
            intl_code=intl,
            name=str(row.get("SiteName") or "").strip(),
            agency=str(row.get("AgencyName") or "").strip(),
            lat=lat,
            lon=lon,
            time=stamp,
            pollutant=pollutant,
            unit=str(row.get("Unit") or "").strip(),
            raw=_missing_float(row.get("RawConcentration")),
            nowcast=_missing_float(row.get("Value")),
            aqi=_missing_int(row.get("AQI")),
            category=_missing_int(row.get("Category")),
        ))
    return readings


def _hour(value: datetime) -> datetime:
    """``value`` in UTC, floored to the hour; a naive value is taken as UTC."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def split_range(start: datetime, end: datetime, *, max_days: int = MAX_REQUEST_DAYS) -> list[tuple[datetime, datetime]]:
    """``start`` to ``end``, both hours included, in pieces of at most
    ``max_days`` days, each given by its first and last hour."""
    first, last = _hour(start), _hour(end)
    if last < first:
        raise ValueError("the range ends before it starts")
    span = timedelta(days=max_days) - timedelta(hours=1)
    pieces: list[tuple[datetime, datetime]] = []
    while first <= last:
        piece_end = min(first + span, last)
        pieces.append((first, piece_end))
        first = piece_end + timedelta(hours=1)
    return pieces


def _format_hour(value: datetime) -> str:
    return _hour(value).strftime("%Y-%m-%dT%H")


def request_params(pollutant: str, bbox: Bbox, start: datetime, end: datetime) -> dict[str, str]:
    """The query for one request, without the key."""
    if pollutant not in REQUEST_PARAMETERS:
        raise ValueError(f"AirNow does not report {pollutant!r}")
    west, south, east, north = bbox
    return {
        "startDate": _format_hour(start),
        "endDate": _format_hour(end),
        "parameters": REQUEST_PARAMETERS[pollutant],
        "BBOX": ",".join(f"{v:.6f}" for v in (west, south, east, north)),
        "dataType": "B",
        "verbose": "1",
        "monitorType": "0",
        "includerawconcentrations": "1",
        "format": "application/json",
    }


class _SlotRefused(Exception):
    """No send slot within the wait a caller accepts."""

    def __init__(self, *, window_full: bool, wait_seconds: float) -> None:
        super().__init__("no send slot")
        self.window_full = window_full
        self.wait_seconds = wait_seconds


class _SlidingWindowLimiter:
    """Paces requests to at most ``max_requests`` per ``window_seconds``.
    A slot further away than the caller will wait is not claimed."""

    def __init__(self, max_requests: int, window_seconds: float, min_spacing_seconds: float):
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._min_spacing_seconds = min_spacing_seconds
        # Held for arithmetic only; callers wait after release.
        self._lock = threading.Lock()
        self._reserved: deque[float] = deque()

    def reserve(self, max_wait_seconds: float) -> float:
        """Claim the next send slot and return how long to wait for it. Raises
        _SlotRefused, claiming nothing, when that is over ``max_wait_seconds``."""
        with self._lock:
            now = _now()
            horizon = now - self._window_seconds
            while self._reserved and self._reserved[0] <= horizon:
                self._reserved.popleft()

            send_at = now
            if self._reserved:
                send_at = max(send_at, self._reserved[-1] + self._min_spacing_seconds)
            if len(self._reserved) >= self._max_requests:
                send_at = max(send_at, self._reserved[-self._max_requests] + self._window_seconds)

            wait = max(0.0, send_at - now)
            if wait > max_wait_seconds:
                raise _SlotRefused(window_full=len(self._reserved) >= self._max_requests, wait_seconds=wait)
            self._reserved.append(send_at)
            return wait

    def next_slot_in(self) -> float:
        """Seconds until a full window frees a slot."""
        with self._lock:
            if len(self._reserved) < self._max_requests:
                return 0.0
            return max(0.0, self._reserved[-self._max_requests] + self._window_seconds - _now())

    def idle(self) -> bool:
        """Whether every reserved slot has aged out of the window."""
        with self._lock:
            return not self._reserved or self._reserved[-1] <= _now() - self._window_seconds


# One limiter per key, keyed by a digest so the map holds no secret.
_rate_limiters: dict[str, _SlidingWindowLimiter] = {}
_rate_limiter_registry_lock = threading.Lock()

# Cache keyed by the sorted query without the key. Values are (expires_at, readings).
_response_cache: dict[tuple[Any, ...], tuple[float, tuple[HourlyReading, ...]]] = {}


def key_digest(key: str) -> str:
    """The rate-limiter map's identity for an API key."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _prune_limiters() -> None:
    """Make room for one limiter: drop idle limiters, then the least recently used."""
    for digest in [d for d, limiter in _rate_limiters.items() if limiter.idle()]:
        del _rate_limiters[digest]
    while len(_rate_limiters) >= _MAX_RATE_LIMITERS:
        del _rate_limiters[next(iter(_rate_limiters))]


def _limiter_for(key: str) -> _SlidingWindowLimiter:
    """The limiter of this key; most recently used last."""
    digest = key_digest(key)
    with _rate_limiter_registry_lock:
        limiter = _rate_limiters.pop(digest, None)
        if limiter is None:
            if len(_rate_limiters) >= _MAX_RATE_LIMITERS:
                _prune_limiters()
            limiter = _SlidingWindowLimiter(
                get_settings().airnow_requests_per_hour, _WINDOW_SECONDS, _MIN_SPACING_SECONDS,
            )
        _rate_limiters[digest] = limiter
        return limiter


def _cache_key(params: dict[str, str]) -> tuple[Any, ...]:
    return tuple(sorted(params.items()))


def _cache_ttl_seconds(last_hour: datetime) -> float:
    """Long once the request's last hour has settled, short while it may change."""
    if _hour(last_hour) < _utcnow() - _SETTLED_AFTER:
        return _SETTLED_TTL_SECONDS
    return _RECENT_TTL_SECONDS


def _cached(params: dict[str, str]) -> tuple[HourlyReading, ...] | None:
    key = _cache_key(params)
    entry = _response_cache.get(key)
    if entry is None:
        return None
    expires_at, readings = entry
    if _now() < expires_at:
        return readings
    del _response_cache[key]
    return None


def _remember(params: dict[str, str], last_hour: datetime, readings: tuple[HourlyReading, ...]) -> None:
    """Cache readings, dropping expired entries and then the oldest when full."""
    now = _now()
    if len(_response_cache) >= _MAX_CACHE_ENTRIES:
        for key in [k for k, (expires_at, _) in _response_cache.items() if expires_at <= now]:
            del _response_cache[key]
        while len(_response_cache) >= _MAX_CACHE_ENTRIES:
            del _response_cache[next(iter(_response_cache))]
    _response_cache[_cache_key(params)] = (now + _cache_ttl_seconds(last_hour), readings)


def reset_request_state() -> None:
    """Drop cached replies and rate-limit history."""
    _response_cache.clear()
    with _rate_limiter_registry_lock:
        _rate_limiters.clear()


def scrub(text: str, key: str) -> str:
    """``text`` with the key, plain or URL-encoded, replaced by REDACTED."""
    if not key:
        return text
    for form in {key, quote(key, safe=""), quote_plus(key)}:
        text = text.replace(form, "REDACTED")
    return text


def _error_message(resp: httpx.Response, key: str) -> str:
    """The message of a ``{"WebServiceError": [{"Message": ...}]}`` body, or
    the start of the text, scrubbed of the key before it is cut."""
    text = resp.text
    try:
        body = resp.json()
        errors = body.get("WebServiceError") if isinstance(body, dict) else None
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            text = str(errors[0].get("Message") or "")
    except ValueError:
        pass
    return scrub(text, key)[:300]


async def request(
    params: dict[str, str], key: str, *, transport: httpx.AsyncBaseTransport | None = None,
) -> Any:
    """One uncached GET of ``/aq/data/`` with ``key``, paced by that key's limiter.
    Returns the decoded JSON.

    Raises AirNowKeyRejected on HTTP 401, AirNowServiceRetired on 410,
    AirNowRequestFailed for other refusals, AirNowRateLimited when our own
    count is at the hourly limit, AirNowBusy when too many requests are
    queued at once, and AirNowUnavailable when AirNow cannot be reached
    or its reply cannot be read. No message carries the key.
    """
    limiter = _limiter_for(key)
    try:
        wait_seconds = limiter.reserve(_MAX_PACING_WAIT_SECONDS)
    except _SlotRefused as refused:
        if not refused.window_full:
            raise AirNowBusy(retry_after_seconds=refused.wait_seconds) from None
        raise AirNowRateLimited(
            f"the AirNow request limit for this key ({get_settings().airnow_requests_per_hour} an hour) is reached",
            retry_after_seconds=limiter.next_slot_in(),
        ) from None
    if wait_seconds > 0:
        await asyncio.sleep(wait_seconds)
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS, transport=transport) as client:
            resp = await client.get(AIRNOW_DATA_URL, params={**params, "API_KEY": key})
    except httpx.HTTPError as exc:
        # httpx messages can quote the request URL, so the cause is not chained.
        raise AirNowUnavailable(f"AirNow could not be reached ({type(exc).__name__}: {scrub(str(exc), key)})") from None

    status = resp.status_code
    if status >= 400:
        message = _error_message(resp, key).strip()
        logger.info("airnow_error http=%s message=%r", status, message)
        if status == 401:
            raise AirNowKeyRejected(f"AirNow rejected the API key: {message}" if message else "AirNow rejected the API key")
        if status == 410:
            raise AirNowServiceRetired(f"AirNow retired this service: {message}", status_code=status)
        if status == 429 or status >= 500:
            raise AirNowUnavailable(f"AirNow HTTP {status}: {message}")
        raise AirNowRequestFailed(f"AirNow HTTP {status}: {message}", status_code=status)
    try:
        data = resp.json()
    except ValueError:
        raise AirNowUnavailable("AirNow sent a reply that is not JSON") from None
    if isinstance(data, dict) and "WebServiceError" in data:
        message = _error_message(resp, key)
        raise AirNowRequestFailed(f"AirNow refused the request: {message}", status_code=status)
    logger.debug(
        "airnow_response parameters=%s start=%s end=%s rows=%s",
        params.get("parameters"), params.get("startDate"), params.get("endDate"),
        len(data) if isinstance(data, list) else "-",
    )
    return data


async def fetch_hourly(
    key: str,
    pollutant: str,
    bbox: Bbox,
    start: datetime,
    end: datetime,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[HourlyReading]:
    """Hourly readings of ``pollutant`` inside ``bbox`` from ``start`` to ``end``
    (UTC, both hours included), in requests of at most 7 days, each served
    from the shared cache when it can be. Errors are those of ``request``.

    An empty reply is never cached: AirNow answers a key over its limit with
    no data, and the cache is shared by every key."""
    readings: list[HourlyReading] = []
    for first, last in split_range(start, end):
        params = request_params(pollutant, bbox, first, last)
        piece = _cached(params)
        if piece is None:
            piece = tuple(r for r in parse_rows(await request(params, key, transport=transport)) if r.pollutant == pollutant)
            if piece:
                _remember(params, last, piece)
        readings.extend(piece)
    return readings


async def validate_key(key: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
    """Prove AirNow accepts the key with one live call, never from the cache.

    Raises AirNowKeyRejected for a bad key, AirNowUnavailable when AirNow gives no verdict.
    """
    hour = _hour(_utcnow()) - timedelta(hours=3)
    params = request_params("o3", _VALIDATION_BBOX, hour, hour)
    try:
        payload = await request(params, key, transport=transport)
        parse_rows(payload)
    except AirNowKeyRejected:
        raise
    except AirNowUnavailable:
        raise
    except RuntimeError as exc:
        raise AirNowUnavailable(f"AirNow did not answer the key check: {scrub(str(exc), key)}") from None
