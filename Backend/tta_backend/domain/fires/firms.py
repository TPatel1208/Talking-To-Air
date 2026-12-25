"""NASA FIRMS active-fire detections from its area service, on the user's own MAP_KEY.

The key is a segment of the request path, so no URL built here is logged,
raised or returned: errors carry fixed wording and ``source_url`` stands in for
the real one. Replies are public data, so the caches leave the key out and are
shared by every user.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Literal
from urllib.parse import quote

import httpx
import pandas as pd

from tta_backend.infrastructure.settings import get_settings

logger = logging.getLogger(__name__)

FIRMS_API = "https://firms.modaps.eosdis.nasa.gov/api"
KEY_PLACEHOLDER = "[MAP_KEY]"

# One request covers at most this many days.
MAX_REQUEST_DAYS = 5
MAX_REPLY_BYTES = 40 * 1024 ** 2

_TIMEOUT_SECONDS = 60
_WINDOW_SECONDS = 600.0
_MAX_CONCURRENT = 4
_AVAILABILITY_TTL_SECONDS = 60 * 60
_STANDARD_TTL_SECONDS = 24 * 60 * 60
_RECENT_TTL_SECONDS = 10 * 60
_MAX_CACHE_ENTRIES = 128
_MAX_CACHED_ROWS = 300_000
_MAX_RATE_LIMITERS = 1024

Bbox = tuple[float, float, float, float]  # west, south, east, north
Instrument = Literal["VIIRS", "MODIS"]


@dataclass(frozen=True)
class Platform:
    """One FIRMS data family: ``<id>_SP`` is its standard processing, ``<id>_NRT`` its near-real-time data."""

    id: str
    instrument: Instrument
    name: str


PLATFORMS: tuple[Platform, ...] = (
    Platform("VIIRS_SNPP", "VIIRS", "Suomi NPP"),
    Platform("VIIRS_NOAA20", "VIIRS", "NOAA-20"),
    Platform("VIIRS_NOAA21", "VIIRS", "NOAA-21"),
    Platform("MODIS", "MODIS", "Terra and Aqua"),
)
_BY_ID = {platform.id: platform for platform in PLATFORMS}
_MODIS_SATELLITES = {"t": "Terra", "terra": "Terra", "a": "Aqua", "aqua": "Aqua"}

# FIRMS' classes for the 0-100 MODIS confidence: low under 30, high from 80.
_MODIS_NOMINAL, _MODIS_HIGH = 30, 80
_VIIRS_CONFIDENCE = {
    "l": "low", "low": "low", "n": "nominal", "nominal": "nominal", "h": "high", "high": "high",
}
CONFIDENCES = ("low", "nominal", "high")

_REQUIRED = ("latitude", "longitude", "acq_date", "acq_time", "confidence", "frp")
COLUMNS = (
    "id", "name", "lat", "lon", "value", "time", "confidence", "confidence_raw", "satellite", "instrument",
    "daynight", "type", "source",
)


def _now() -> float:
    """Monotonic clock for the caches and the rate limiter; tests replace it."""
    return time.monotonic()


def _today() -> date:
    """The current UTC day; tests replace it."""
    return datetime.now(timezone.utc).date()


class FirmsError(RuntimeError):
    """Anything that stopped a FIRMS request; the message never holds the key or a URL."""

    category = "contract"


class FirmsKeyRejected(FirmsError):
    """FIRMS answered that the MAP_KEY is not valid."""

    category = "token_invalid"


class FirmsUnavailable(FirmsError):
    """FIRMS could not be reached or gave no verdict."""

    category = "provider_unavailable"


class FirmsRateLimited(FirmsUnavailable):
    """The key's transaction limit is reached, by our own count or by FIRMS' answer."""

    def __init__(self, message: str, *, retry_after_seconds: float = _WINDOW_SECONDS) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class FirmsUnexpectedReply(FirmsError):
    """A reply that is not the CSV asked for, so it says nothing about fires."""


class FirmsTooLarge(FirmsError):
    """A reply over the size limit."""

    category = "too_large"


@dataclass(frozen=True)
class DateRange:
    first: date
    last: date

    def __contains__(self, day: object) -> bool:
        return isinstance(day, date) and self.first <= day <= self.last


@dataclass(frozen=True)
class Piece:
    """One area request: ``days`` days of ``source`` from ``start``."""

    source: str
    start: date
    days: int

    @property
    def end(self) -> date:
        return self.start + timedelta(days=self.days - 1)

    @property
    def platform(self) -> Platform:
        return _BY_ID[self.source.rsplit("_", 1)[0]]

    @property
    def near_real_time(self) -> bool:
        return self.source.endswith("_NRT")


@dataclass(frozen=True)
class Detections:
    """The parsed rows of one reply and how many rows could not be read."""

    frame: pd.DataFrame
    skipped_rows: int = 0


# --- Limits and caches -----------------------------------------------------


class _WindowLimiter:
    """At most ``budget`` transactions per window; a request of n days counts as n."""

    def __init__(self, budget: int) -> None:
        self._budget = budget
        self._lock = threading.Lock()
        self._sent: deque[tuple[float, int]] = deque()

    def _expire(self) -> None:
        while self._sent and self._sent[0][0] <= _now() - _WINDOW_SECONDS:
            self._sent.popleft()

    def take(self, weight: int) -> None:
        """Count one request. Raises FirmsRateLimited, counting nothing, when it does not fit."""
        with self._lock:
            self._expire()
            over = sum(w for _, w in self._sent) + weight - self._budget
            if over > 0:
                wait = _WINDOW_SECONDS
                for sent_at, sent_weight in self._sent:
                    over -= sent_weight
                    if over <= 0:
                        wait = sent_at + _WINDOW_SECONDS - _now()
                        break
                raise FirmsRateLimited(
                    "the FIRMS transaction limit for this key is reached", retry_after_seconds=max(0.0, wait),
                )
            self._sent.append((_now(), weight))

    def idle(self) -> bool:
        with self._lock:
            self._expire()
            return not self._sent


# Keyed by a digest of the key, so the map holds no secret; most recently used last.
_limiters: OrderedDict[str, _WindowLimiter] = OrderedDict()
_limiters_lock = threading.Lock()
_availability: tuple[float, date, dict[str, DateRange]] | None = None
_replies: OrderedDict[tuple[str, Bbox, date, int], tuple[float, Detections]] = OrderedDict()


def _limiter_for(key: str) -> _WindowLimiter:
    digest = hashlib.sha256(key.encode()).hexdigest()
    with _limiters_lock:
        limiter = _limiters.get(digest)
        if limiter is None:
            if len(_limiters) >= _MAX_RATE_LIMITERS:
                for idle in [d for d, other in _limiters.items() if other.idle()]:
                    del _limiters[idle]
                while len(_limiters) >= _MAX_RATE_LIMITERS:
                    _limiters.popitem(last=False)
            limiter = _limiters[digest] = _WindowLimiter(get_settings().firms_transactions_per_10_minutes)
        _limiters.move_to_end(digest)
        return limiter


def _cached_reply(key: tuple[str, Bbox, date, int]) -> Detections | None:
    entry = _replies.get(key)
    if entry is None:
        return None
    if _now() >= entry[0]:
        del _replies[key]
        return None
    _replies.move_to_end(key)
    return entry[1]


def _remember(key: tuple[str, Bbox, date, int], found: Detections, ttl: float) -> None:
    _replies[key] = (_now() + ttl, found)
    _replies.move_to_end(key)
    while len(_replies) > 1 and (
        len(_replies) > _MAX_CACHE_ENTRIES or sum(len(d.frame) for _, d in _replies.values()) > _MAX_CACHED_ROWS
    ):
        _replies.popitem(last=False)


def reset_request_state() -> None:
    """Drop cached replies and the transaction counts."""
    global _availability
    _availability = None
    _replies.clear()
    with _limiters_lock:
        _limiters.clear()


# --- Requests --------------------------------------------------------------


def outward(bbox: Bbox) -> Bbox:
    """``bbox`` grown to whole hundredths of a degree, so nearby requests share a reply."""
    west, south, east, north = bbox
    return (
        max(-180.0, math.floor(west * 100) / 100), max(-90.0, math.floor(south * 100) / 100),
        min(180.0, math.ceil(east * 100) / 100), min(90.0, math.ceil(north * 100) / 100),
    )


def area_path(piece: Piece, bbox: Bbox) -> tuple[str, ...]:
    """The path segments after the key."""
    return (piece.source, ",".join(f"{v:.2f}" for v in bbox), str(piece.days), piece.start.isoformat())


def source_url(piece: Piece, bbox: Bbox) -> str:
    """The request's URL with a placeholder where the key goes."""
    return "/".join([FIRMS_API, "area", "csv", KEY_PLACEHOLDER, *area_path(piece, bbox)])


def _refusal(text: str) -> FirmsError:
    """The error a reply that is not CSV stands for. FIRMS can send one with HTTP 200."""
    said = " ".join(text[:2000].lower().split())
    if "limit" in said and ("transaction" in said or "exceed" in said):
        return FirmsRateLimited("FIRMS says the transaction limit for this key is reached")
    if "key" in said and any(word in said for word in ("invalid", "not valid", "unknown", "expired")):
        return FirmsKeyRejected("FIRMS rejected the MAP_KEY")
    return FirmsUnexpectedReply("FIRMS sent a reply that is not the CSV asked for")


async def _get(
    service: str, segments: tuple[str, ...], key: str, weight: int, transport: httpx.AsyncBaseTransport | None,
) -> str:
    """The text of one reply. A redirect is never followed, since its target would be sent the key."""
    # A MAP_KEY is letters and digits; anything else, such as "..", could change the request's path.
    if not key.isalnum():
        raise FirmsKeyRejected("the MAP_KEY is not letters and digits")
    _limiter_for(key).take(weight)
    url = "/".join([FIRMS_API, service, "csv", quote(key, safe=""), *segments])
    body = bytearray()
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS, transport=transport) as client:
            async with client.stream("GET", url) as resp:
                status = resp.status_code
                async for chunk in resp.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_REPLY_BYTES:
                        raise FirmsTooLarge("the FIRMS reply is too large")
    except httpx.HTTPError as exc:
        # httpx messages can quote the URL, so neither the text nor the cause is kept.
        raise FirmsUnavailable(f"FIRMS could not be reached ({type(exc).__name__})") from None
    text = body.decode("utf-8-sig", errors="replace")
    if status == 200:
        return text
    logger.info("firms_error service=%s http=%s", service, status)
    if status == 429:
        raise FirmsRateLimited("FIRMS says the transaction limit for this key is reached")
    refused = _refusal(text)
    if status < 500 and isinstance(refused, FirmsKeyRejected | FirmsRateLimited):
        raise refused
    # A 401 or 403 that does not name the key is no verdict on it.
    if status >= 500 or status < 400 or status in (401, 403):
        raise FirmsUnavailable(f"FIRMS answered HTTP {status}")
    raise FirmsUnexpectedReply(f"FIRMS answered HTTP {status}")


# --- Parsing ---------------------------------------------------------------


def _rows(text: str, required: tuple[str, ...]) -> list[dict[str, str]]:
    """The rows of a CSV reply by lower-case column name. Raises when the first line is not its header."""
    lines = csv.reader(io.StringIO(text))
    header = [name.strip().lower() for name in next(lines, [])]
    if not set(required) <= set(header):
        raise _refusal(text)
    # A row cut short, as at the end of a broken transfer, lacks its last columns.
    return [dict(zip(header, (cell.strip() for cell in row), strict=False)) for row in lines if any(row)]


def parse_availability(text: str) -> dict[str, DateRange]:
    """Each source's first and last day. Raises FirmsError when the reply gives none."""
    found: dict[str, DateRange] = {}
    for row in _rows(text, ("data_id", "min_date", "max_date")):
        try:
            span = DateRange(date.fromisoformat(row["min_date"][:10]), date.fromisoformat(row["max_date"][:10]))
        except (KeyError, ValueError):
            continue
        found[row["data_id"].upper()] = span
    if not found:
        raise FirmsUnexpectedReply("FIRMS listed no dates for its sources")
    return found


def confidence_class(raw: str, instrument: Instrument) -> str | None:
    """low, nominal or high; None when the value is not one FIRMS documents."""
    if instrument == "VIIRS":
        return _VIIRS_CONFIDENCE.get(raw.lower())
    try:
        number = float(raw)
    except ValueError:
        return None
    if not 0 <= number <= 100:
        return None
    return "low" if number < _MODIS_NOMINAL else "nominal" if number < _MODIS_HIGH else "high"


def _satellite(raw: str, platform: Platform) -> str:
    if platform.instrument == "VIIRS":
        return platform.name
    return _MODIS_SATELLITES.get(raw.lower(), "Terra or Aqua")


def _frp(raw: str) -> float | None:
    try:
        number = float(raw)
    except ValueError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _detection(row: dict[str, str], piece: Piece) -> dict[str, object] | None:
    """One detection, or None when its place or time cannot be read or its day was not asked for."""
    try:
        lat, lon = float(row["latitude"]), float(row["longitude"])
        # The time is HHMM, and its leading zeros can be missing.
        clock = row["acq_time"].replace(":", "")
        if not clock:
            return None
        when = datetime.strptime(f"{row['acq_date']} {clock.zfill(4)}", "%Y-%m-%d %H%M")
        raw_confidence, raw_frp = row["confidence"], row["frp"]
    except (KeyError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or not piece.start <= when.date() <= piece.end:
        return None
    platform = piece.platform
    satellite = _satellite(row.get("satellite", ""), platform)
    kind = row.get("type", "")
    return {
        "id": f"{piece.source}:{satellite}:{when:%Y%m%dT%H%M}:{lat:.5f},{lon:.5f}",
        "name": f"{platform.instrument} {satellite} detection, {when:%Y-%m-%d %H:%M} UTC",
        "lat": lat,
        "lon": lon,
        "value": _frp(raw_frp),
        "time": when.replace(tzinfo=timezone.utc),
        "confidence": confidence_class(raw_confidence, platform.instrument),
        "confidence_raw": raw_confidence,
        "satellite": satellite,
        "instrument": platform.instrument,
        "daynight": row.get("daynight") or None,
        "type": int(kind) if kind.isdigit() else None,
        "source": piece.source,
    }


def detections_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    """The detections with one column layout, whether or not there are any."""
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    for name in ("lat", "lon", "value"):
        frame[name] = frame[name].astype("float64")
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame["type"] = frame["type"].astype("Int64")
    for name in ("id", "name", "confidence", "confidence_raw", "satellite", "instrument", "daynight", "source"):
        frame[name] = frame[name].astype("string")
    return frame


def parse_detections(text: str, piece: Piece) -> Detections:
    """The detections in an area reply; a header alone is no detections.

    Raises FirmsError when the reply is not the CSV asked for, or has rows and none can be read.
    """
    rows = _rows(text, _REQUIRED)
    read = [found for row in rows if (found := _detection(row, piece)) is not None]
    if rows and not read:
        raise FirmsUnexpectedReply("FIRMS sent rows that could not be read")
    # The same pixel listed twice for one overpass is one detection.
    return Detections(detections_frame(read).drop_duplicates("id", ignore_index=True), len(rows) - len(read))


# --- What to ask for -------------------------------------------------------


async def fetch_availability(key: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, DateRange]:
    """The days FIRMS holds for each source, from the shared cache when it can be. A list read on an earlier UTC
    day is not reused, since it can lack the new day."""
    global _availability
    day = _today()
    if _availability is not None and _now() < _availability[0] and _availability[1] == day:
        return _availability[2]
    found = parse_availability(await _get("data_availability", ("ALL",), key, 1, transport))
    _availability = (_now() + _AVAILABILITY_TTL_SECONDS, day, found)
    return found


def plan(
    available: dict[str, DateRange], start: date, end: date, instruments: tuple[str, ...],
) -> tuple[list[Piece], dict[str, list[date]]]:
    """The requests covering ``start`` to ``end``, and the days each platform has no data for.

    A day comes from standard processing when FIRMS lists it there, else from near-real-time data,
    so no platform's day is read twice.
    """
    pieces: list[Piece] = []
    uncovered: dict[str, list[date]] = {}
    for platform in PLATFORMS:
        if platform.instrument not in instruments:
            continue
        for offset in range((end - start).days + 1):
            day = start + timedelta(days=offset)
            source = next(
                (s for s in (f"{platform.id}_SP", f"{platform.id}_NRT") if s in available and day in available[s]), None,
            )
            if source is None:
                uncovered.setdefault(platform.id, []).append(day)
                continue
            last = pieces[-1] if pieces else None
            if (
                last is not None and last.source == source and last.days < MAX_REQUEST_DAYS
                and last.end == day - timedelta(days=1)
            ):
                pieces[-1] = Piece(source, last.start, last.days + 1)
            else:
                pieces.append(Piece(source, day, 1))
    return pieces, uncovered


async def fetch_piece(
    key: str, piece: Piece, bbox: Bbox, *, transport: httpx.AsyncBaseTransport | None = None,
) -> Detections:
    """One piece's detections in ``bbox``, from the shared cache when it can be. Treat the frame as read-only."""
    where = (piece.source, bbox, piece.start, piece.days)
    found = _cached_reply(where)
    if found is None:
        text = await _get("area", area_path(piece, bbox), key, piece.days, transport)
        found = await asyncio.to_thread(parse_detections, text, piece)
        _remember(where, found, _RECENT_TTL_SECONDS if piece.near_real_time else _STANDARD_TTL_SECONDS)
    return found


async def fetch_pieces(
    key: str, pieces: list[Piece], bbox: Bbox, *,
    transport: httpx.AsyncBaseTransport | None = None, retry_delays: tuple[float, ...] = (1.0, 2.0),
) -> list[Detections | FirmsError]:
    """Each piece's detections, or the error that stopped it, in order. An unreachable FIRMS is asked again;
    a rejected key raises at once."""
    slots = asyncio.Semaphore(_MAX_CONCURRENT)

    async def one(piece: Piece) -> Detections | FirmsError:
        async with slots:
            for delay in (*retry_delays, None):
                try:
                    return await fetch_piece(key, piece, bbox, transport=transport)
                except FirmsKeyRejected:
                    raise
                except FirmsRateLimited as error:
                    return error
                except FirmsUnavailable as error:
                    if delay is None:
                        return error
                    await asyncio.sleep(delay)
                except FirmsError as error:
                    return error
        raise AssertionError("unreachable")

    tasks = [asyncio.create_task(one(piece)) for piece in pieces]
    try:
        return list(await asyncio.gather(*tasks))
    finally:
        for task in tasks:
            task.cancel()


async def validate_key(key: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
    """Prove FIRMS accepts the key with one small live call, never from the cache.

    Raises FirmsKeyRejected for a bad key, FirmsUnavailable when FIRMS gives no verdict.
    """
    try:
        parse_availability(await _get("data_availability", ("MODIS_NRT",), key, 1, transport))
    except (FirmsKeyRejected, FirmsUnavailable):
        raise
    except FirmsError:
        raise FirmsUnavailable("FIRMS did not answer the key check") from None
