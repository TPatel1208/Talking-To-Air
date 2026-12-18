"""AirNow preliminary monitor data: the site list, hourly readings, daily values and AQI forecasts.

Only ``hourly`` calls the AirNow web service, with the user's own airnow
connector key taken from the call; there is no shared key. The other three
read AirNow's public files from the shared file store and need no connector.
Handles have the same shapes as the EPA AQS ones, so operations and renders
work on them unchanged.
"""
from __future__ import annotations

import asyncio
import datetime
import email.utils
import hashlib
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any, Self

import httpx
import pandas as pd
from pydantic import Field, JsonValue, model_validator
from shapely import make_valid
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points
from shapely.prepared import PreparedGeometry, prep

from tta_backend.datasets.standards import load_standards
from tta_backend.domain.monitors import airnow as airnow_client
from tta_backend.domain.monitors.airnow import (
    REQUEST_PARAMETERS,
    UNITS,
    AirNowBusy,
    AirNowKeyRejected,
    AirNowRateLimited,
    AirNowRequestFailed,
    AirNowServiceRetired,
    AirNowUnavailable,
    HourlyReading,
)
from tta_backend.domain.monitors.airnow_files import (
    DAILY_STATISTICS,
    AirNowDailyNotPublished,
    AirNowFileStore,
    AirNowFileUnavailable,
    DailyRow,
    FileResult,
    Provenance,
    ReportingAreaRow,
    SiteRow,
    default_store,
)
from tta_backend.domain.monitors.parsing import BBOX_EXPANSIONS, MIN_BBOX_HALF, haversine_miles
from tta_backend.domain.monitors.pollutants import POLLUTANTS, convert
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.capabilities.sources.areas import area_facts, area_geometry, monitors_region
from tta_backend.harness.capabilities.sources.monitor_choice import area_choice
from tta_backend.harness.handles.model import Descriptor, HandleRecord, Period
from tta_backend.harness.trace import FailureCategory

_F = FailureCategory

CONNECTOR = "airnow"
PRODUCT = "AirNow"

POLLUTANT_IDS: tuple[str, ...] = tuple(REQUEST_PARAMETERS)

MAX_MONITORS = 10
MAX_DAYS = 31
MAX_AREA_SQUARE_DEGREES = 25.0
FORECAST_RADIUS_KM = 50.0
MAX_FORECAST_DAYS = 6
# find looks this far, in degrees, around the area's box or the point's box.
SEARCH_DEGREES = BBOX_EXPANSIONS[-1]
# Pads the box around the monitors so a single monitor still has an area.
_BOX_PAD_DEGREES = 0.01
_KM_PER_MILE = 1.609344
_DEFAULT_RETRY_DELAYS = (1.0, 2.0)
_MONITOR_ID = r"^[A-Za-z0-9-]{1,20}$"

PRELIMINARY = (
    "AirNow data are preliminary and may change; they are not for regulatory use. Certified data comes from EPA AQS."
)
NOWCAST = "Hourly values are measured 1-hour concentrations, not the NowCast."
TEMPORARY = (
    "{n} temporary monitors are included. They are short-term smoke-response deployments, with short records "
    "and siting that differs from permanent monitors."
)
FORECAST_NOTE = (
    "Forecasts are AQI categories issued by state and local agencies for reporting areas, not monitor readings."
)
OLD_FORECAST = "This forecast was issued on {date}."
STALE_SITES = "AirNow's site list could not be refreshed, so the copy AirNow last confirmed on {date} was used."
STALE_FORECASTS = (
    "AirNow's forecast file could not be refreshed, so the copy AirNow last confirmed at {time} UTC was used."
)
NOT_PUBLISHED = "AirNow has not published daily values for {date} yet."
PARTIAL_DAY = "AirNow's daily values for {date} cover only the hours reported so far and will change."
CHANGING_DAY = "AirNow's daily values for {date} may still change; AirNow updates them through the following day."
FORECAST_FROM = "The forecast days start from {date}, today in the reporting area's local time."
FORECAST_FROM_EACH = "The forecast days start from today in each reporting area's local time: {dates}."
UNKNOWN_TIME_ZONE = (
    "{n} reporting areas give a time zone that is not known, so their days were counted from the UTC date."
)
HOURLY_LIMIT = (
    " AirNow's site list shows {n} active {pollutant} monitors there, so one possible cause is that the hourly "
    "request limit for this AirNow key was reached, since AirNow then returns no data."
)

UNKNOWN_POLLUTANT = (
    _F.BAD_INPUT,
    "{name}: AirNow reports only o3, pm25, pm10, no2, so2 and co; call it again with one of them.",
)
NO_DAILY_NO2 = (
    _F.BAD_INPUT,
    "{name} has no daily NO2 value, because AirNow's daily file holds none; use sources.airnow.hourly for NO2.",
)
NO_DAILY_SO2 = (
    _F.BAD_INPUT,
    "{name} has no daily SO2 value for the standard: AirNow's daily SO2 value is a 24-hour mean, while the SO2 "
    "standard uses the daily maximum 1-hour value; use sources.airnow.hourly for SO2.",
)
FUTURE_DATES = (_F.BAD_INPUT, "{name} needs dates that are not in the future.")
NO_MONITOR_IDS = (_F.BAD_INPUT, "{name}: the points handle lists no monitor ids.")
UNKNOWN_MONITORS = (
    _F.BAD_INPUT,
    "{name}: none of the monitors is in AirNow's site list; find them with sources.airnow.find.",
)
BAD_AREA = (_F.BAD_INPUT, "{name} could not read the footprint of the area handle.")
TOO_MANY_MONITORS = (_F.REQUEST_TOO_LARGE, "{name} takes at most 10 monitors; name fewer monitors.")
TOO_MANY_DAYS = (_F.REQUEST_TOO_LARGE, "{name} covers at most 31 days; narrow the dates.")
AREA_TOO_LARGE = (
    _F.REQUEST_TOO_LARGE,
    "{name}: the monitors span more than 25 square degrees, too large an area for AirNow; name monitors closer together.",
)
KEY_REJECTED = (_F.CREDENTIAL_INVALID, "AirNow rejected the API key. Reconnect AirNow in Settings -> Connectors.")
SERVICE_RETIRED = (_F.INTERNAL_ERROR, "{name} failed: AirNow retired this service.")
REQUEST_REFUSED = (_F.INTERNAL_ERROR, "{name} hit an internal error: AirNow refused the request.")
UNAVAILABLE = (_F.SOURCE_UNAVAILABLE, "{name} could not reach AirNow, which is temporarily unavailable; try again later.")
RATE_LIMITED = (
    _F.SOURCE_UNAVAILABLE,
    "{name} sent no request: the AirNow request limit for this key is reached. Try again in about {minutes}.",
)
BUSY = (
    _F.SOURCE_UNAVAILABLE,
    "{name} sent no request: too many AirNow requests are waiting on this key at once; try again in a few seconds.",
)
SKIPPED_ROWS = "{n} unreadable rows in AirNow's {file} were skipped."
FILE_UNAVAILABLE = (
    _F.SOURCE_UNAVAILABLE,
    "{name} could not fetch AirNow's {file}, which is temporarily unavailable; try again later.",
)

GROUP = Group(
    name="sources.airnow",
    description="AirNow preliminary monitor data for recent days, temporary smoke monitors, and AQI forecasts.",
    notes=(
        "AirNow data is preliminary and not for regulatory use. Use it for recent days EPA AQS (sources.monitors) "
        "has not published yet, or when the user names AirNow; certified data comes from AQS. "
        "Pollutants are o3, pm25, pm10, no2, so2 and co.\n"
        "Only hourly needs the user's AirNow connector (airnow); find, daily and forecast need none.\n"
        "Start with find, for an area handle or near a lat/lon point: it lists active monitors from AirNow's site "
        "list as points, with their ids in values.monitor_ids. Near a point they are nearest first. For an area, "
        "monitors inside it come first, spread across it when more lie inside than the limit; monitors just "
        "outside, marked inside_area false, are listed only when too few lie inside. US monitors use the AQS id "
        "form, so they match sources.monitors. Temporary smoke monitors (monitor_type Temporary) are included "
        "unless include_temporary is false.\n"
        "Pass those ids (up to 10), or the points handle, to hourly or daily; each gives one series line per "
        "monitor, in the unit AQS uses, for up to 31 days. hourly gives measured 1-hour values in UTC, not the "
        "NowCast. daily gives the statistic the pollutant's standard uses, per site's local standard day; it has "
        "none for no2 or so2, so use hourly for those.\n"
        "forecast gives the agencies' AQI forecasts for reporting areas within 50 km of an area or point, as a "
        "table, for today and the following days (days counts today, default 2). Forecasts are AQI categories "
        "for reporting areas, not monitor readings."
    ),
)


PollutantParam = Annotated[
    str,
    Field(description="Pollutant: o3, pm25, pm10, no2, so2 or co.", json_schema_extra={"enum": list(POLLUTANT_IDS)}),
]
MonitorId = Annotated[str, Field(pattern=_MONITOR_ID)]


class _Place(Params):
    area: Annotated[str | None, handle_param("polygons")] = None
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)

    @model_validator(mode="after")
    def _one_place(self) -> Self:
        point = (self.lat is not None, self.lon is not None)
        if point == (True, False) or point == (False, True):
            raise ValueError("give lat and lon together")
        if (self.area is None) == (self.lat is None):
            raise ValueError("give an area or a point, not both")
        return self


class FindParams(_Place):
    pollutant: PollutantParam
    limit: int = Field(default=10, ge=1, le=50)
    include_temporary: bool = Field(default=True, description="Include temporary smoke-response monitors.")


class ReadingsParams(Params):
    pollutant: PollutantParam
    start: datetime.date
    end: datetime.date
    monitors: list[MonitorId] | None = Field(default=None, min_length=1)
    points: Annotated[str | None, handle_param("points")] = None

    @model_validator(mode="after")
    def _checked(self) -> Self:
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        if (self.monitors is None) == (self.points is None):
            raise ValueError("give monitors or points, not both")
        return self


class ForecastParams(_Place):
    days: int = Field(
        default=2, ge=1, le=MAX_FORECAST_DAYS, description="How many days of forecast, counting today.",
    )


# shared


def _name(call: Call[Any]) -> str:
    return call.capability.name


def _pollutant(call: Call[Any]) -> str:
    key = str(call.params.pollutant)
    if key not in POLLUTANT_IDS:
        raise failures.failure(UNKNOWN_POLLUTANT, name=_name(call))
    return key


def _display(key: str) -> str:
    return load_standards()[key].name


def _aqs_unit(key: str) -> str:
    return load_standards()[key].unit


def _period_text(start: datetime.date, end: datetime.date) -> str:
    return start.isoformat() if start == end else f"{start.isoformat()} to {end.isoformat()}"


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return haversine_miles(lat1, lon1, lat2, lon2) * _KM_PER_MILE


def _stats(values: Iterable[float]) -> dict[str, JsonValue]:
    series = pd.Series(list(values), dtype="float64").dropna()
    if series.empty:
        return {"min": None, "max": None, "mean": None}
    return {"min": round(float(series.min()), 6), "max": round(float(series.max()), 6), "mean": round(float(series.mean()), 6)}


def _files(*provenances: Provenance) -> list[JsonValue]:
    """The lineage of each file a result read: its URL, Last-Modified and SHA-256."""
    return [p.lineage() for p in provenances]


def _http_date(value: str | None) -> datetime.datetime | None:
    """An HTTP date as an aware datetime, or None when missing or unreadable."""
    if not value:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=datetime.UTC)


def _daily_files(results: Sequence[FileResult[DailyRow]]) -> JsonValue:
    """The daily files a read used, as one entry so a month's read stays small:
    the first and last URL, the newest Last-Modified, and one SHA-256 over each
    file's URL and SHA-256 in day order."""
    provenances = [r.provenance for r in results]
    digest = hashlib.sha256("\n".join(f"{p.source_url} {p.sha256}" for p in provenances).encode()).hexdigest()
    dated = [(when, p.last_modified) for p in provenances if (when := _http_date(p.last_modified)) is not None]
    return {
        "daily_files": len(provenances),
        "first_url": provenances[0].source_url,
        "last_url": provenances[-1].source_url,
        "newest_last_modified": max(dated)[1] if dated else None,
        "sha256": digest,
    }


def _temporary_line(count: int) -> list[str]:
    return [TEMPORARY.format(n=count)] if count else []


def _stale_sites(result: FileResult[SiteRow]) -> list[str]:
    lines = _skipped(result, "site list")
    if not result.stale:
        return lines
    return [STALE_SITES.format(date=result.provenance.checked_at.astimezone(datetime.UTC).date().isoformat()), *lines]


def _skipped(result: FileResult[Any], file: str) -> list[str]:
    return [SKIPPED_ROWS.format(n=result.skipped_rows, file=file)] if result.skipped_rows else []


StoreSource = Callable[[], AirNowFileStore]


async def _site_list(call: Call[Any], store: StoreSource) -> FileResult[SiteRow]:
    try:
        return await store().site_list()
    except AirNowFileUnavailable:
        raise failures.failure(FILE_UNAVAILABLE, name=_name(call), file="site list") from None


def _check_dates(call: Call[ReadingsParams]) -> None:
    p = call.params
    if p.start > call.today:
        raise failures.failure(FUTURE_DATES, name=_name(call))
    if (p.end - p.start).days + 1 > MAX_DAYS:
        raise failures.failure(TOO_MANY_DAYS, name=_name(call))


@dataclass(frozen=True)
class _Where:
    """The place a request is about: its centre, a test for whether a location
    lies in it, the box find searches around, and the region a handle records."""

    lat: float
    lon: float
    region: JsonValue
    label: str
    box: tuple[float, float, float, float]
    footprint: BaseGeometry | None = None
    prepared: PreparedGeometry | None = None

    def inside(self, lat: float, lon: float) -> bool:
        if self.prepared is not None:
            return bool(self.prepared.covers(Point(lon, lat)))
        west, south, east, north = self.box
        return south <= lat <= north and west <= lon <= east

    def distance_km(self, lat: float, lon: float) -> float:
        """From the footprint (0 inside it), or from the point."""
        if self.footprint is None:
            return _km(self.lat, self.lon, lat, lon)
        here = Point(lon, lat)
        if self.inside(lat, lon):
            return 0.0
        nearest = nearest_points(self.footprint, here)[0]
        return _km(lat, lon, nearest.y, nearest.x)


async def _where(call: Call[Any]) -> _Where:
    p = call.params
    if p.area is not None:
        facts = area_facts(call.handle("area"), call=call)
        try:
            geometry: BaseGeometry = shape(await area_geometry(call, "area"))
            if not geometry.is_valid:
                geometry = make_valid(geometry)
        except (ValueError, TypeError, AttributeError, KeyError):
            raise failures.failure(BAD_AREA, name=_name(call)) from None
        if geometry.is_empty:
            raise failures.failure(BAD_AREA, name=_name(call))
        # The footprint's centroid, not the box's centre, which may lie near a neighbouring area.
        centre = geometry.centroid
        return _Where(
            lat=centre.y, lon=centre.x, region=facts.region(), label=facts.name,
            box=facts.bounds, footprint=geometry, prepared=prep(geometry),
        )
    assert p.lat is not None and p.lon is not None
    lat, lon = float(p.lat), float(p.lon)
    box = (lon - MIN_BBOX_HALF, lat - MIN_BBOX_HALF, lon + MIN_BBOX_HALF, lat + MIN_BBOX_HALF)
    return _Where(lat=lat, lon=lon, region={"point": [lat, lon]}, label="the point", box=box)


# find


async def _find(call: Call[FindParams], *, store: StoreSource) -> CapabilityResult:
    p = call.params
    key = _pollutant(call)
    where = await _where(call)
    sites = await _site_list(call, store)
    west, south, east, north = where.box
    search = (west - SEARCH_DEGREES, south - SEARCH_DEGREES, east + SEARCH_DEGREES, north + SEARCH_DEGREES)

    nearby: dict[str, tuple[float, SiteRow]] = {}
    left_out: set[str] = set()
    for row in sites.rows:
        if row.pollutant != key or not row.active:
            continue
        if not (search[1] <= row.lat <= search[3] and search[0] <= row.lon <= search[2]):
            continue
        if row.temporary and not p.include_temporary:
            left_out.add(row.site_id)
            continue
        distance = _km(where.lat, where.lon, row.lat, row.lon)
        if row.site_id not in nearby or distance < nearby[row.site_id][0]:
            nearby[row.site_id] = (distance, row)
    name = _display(key)
    if not nearby:
        reason = f"AirNow's site list shows no active {name} monitors in {where.label} or within {SEARCH_DEGREES:g} degrees of it."
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    # Nearest the area's centre, or the point, first.
    ranked = sorted(nearby.items(), key=lambda item: (item[1][0], item[0]))
    inside_found = sum(where.inside(row.lat, row.lon) for _, (_, row) in ranked)
    if where.footprint is None:
        chosen = ranked[: p.limit]
    else:
        chosen = area_choice(
            ranked, p.limit, geometry=where.footprint, inside=where.inside,
            coords=lambda item: (item[1][1].lat, item[1][1].lon),
        )
    frame = points_frame(pd.DataFrame([
        {
            "id": sid,
            "name": row.name or sid,
            "lat": row.lat,
            "lon": row.lon,
            "pollutant": key,
            "monitor_type": row.monitor_type,
            "agency": row.agency,
            "gmt_offset": row.gmt_offset,
            "distance_km": round(distance, 3),
            "inside_area": where.inside(row.lat, row.lon),
            "state": row.state or None,
            "county": row.county or None,
        }
        for sid, (distance, row) in chosen
    ]))
    inside = int(frame["inside_area"].sum())
    temporary = sum(row.temporary for _, (_, row) in chosen)
    record = await call.mint(
        "points", frame,
        Descriptor(
            summary=(
                f"{counted(len(frame), 'AirNow ' + name + ' monitor')} near the point, nearest first" if p.area is None
                else f"{counted(len(frame), 'AirNow ' + name + ' monitor')} for {where.label}, those inside it first"
            ),
            quantity=f"{name} monitor locations", product=PRODUCT, region=where.region,
        ),
    )
    disclosures = [PRELIMINARY, f"Monitors are those AirNow's site list shows as active and reporting {name}."]
    if p.area is not None and inside_found > inside:
        disclosures.append(
            f"{inside_found} monitors lie inside the area; the {inside} listed were chosen to spread across it, "
            "starting from the one nearest its centre."
        )
    if inside < len(frame):
        if p.area is not None:
            disclosures.append(
                f"{len(frame) - inside} of the {len(frame)} monitors lie outside the area's boundary; "
                "they are listed as nearby monitors with inside_area false."
            )
        else:
            disclosures.append(f"{len(frame) - inside} of the {len(frame)} monitors lie outside the search box.")
    disclosures.extend(_temporary_line(temporary))
    if left_out:
        disclosures.append(f"{len(left_out)} temporary monitors nearby were left out.")
    disclosures.extend(_stale_sites(sites))
    return call.done(
        record,
        summary={
            "monitors": len(frame),
            "inside": inside,
            "inside_found": inside_found,
            "temporary": temporary,
            "nearest_km": float(frame["distance_km"].min()),
            "farthest_km": float(frame["distance_km"].max()),
        },
        values={"monitor_ids": list(frame["id"].astype(str)), "files": _files(sites.provenance)},
        disclosures=tuple(disclosures),
    )


# the monitors hourly and daily read


@dataclass
class _Monitor:
    id: str
    lat: float | None
    lon: float | None
    temporary: bool
    # Hours from UTC of the site's local standard time, from the site list.
    gmt_offset: float | None = None


@dataclass
class _Target:
    monitors: list[_Monitor]
    disclosures: list[str] = field(default_factory=list)
    # The points handle the monitors were listed from, whose area the readings name.
    source: HandleRecord | None = None

    @property
    def ids(self) -> list[str]:
        return [m.id for m in self.monitors]

    @property
    def region(self) -> JsonValue:
        return monitors_region(self.ids, self.source)

    def temporary(self, with_data: Iterable[str]) -> int:
        shown = set(with_data)
        return sum(m.temporary for m in self.monitors if m.id in shown)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


async def _target(call: Call[ReadingsParams], key: str, sites: FileResult[SiteRow]) -> _Target:
    """The requested monitors, located from the site list or the points handle."""
    p = call.params
    listed: dict[str, SiteRow] = {}
    for row in sites.rows:
        # The pollutant's own row first, so its location and type are the ones used.
        if row.site_id not in listed or (row.pollutant == key and listed[row.site_id].pollutant != key):
            listed[row.site_id] = row
    given: list[tuple[str, float | None, float | None]] = []
    disclosures: list[str] = []
    if p.monitors is not None:
        ids = list(dict.fromkeys(p.monitors))
        if len(ids) > MAX_MONITORS:
            raise failures.failure(TOO_MANY_MONITORS, name=_name(call))
        given = [(i, None, None) for i in ids]
    else:
        frame = await call.open("points")
        seen: dict[str, tuple[str, float | None, float | None]] = {}
        for row in frame.to_dict("records"):
            sid = str(row.get("id") or "").strip()
            if sid and sid not in seen:
                seen[sid] = (sid, _finite(row.get("lat")), _finite(row.get("lon")))
        given = list(seen.values())
        if not given:
            raise failures.failure(NO_MONITOR_IDS, name=_name(call))
        if len(given) > MAX_MONITORS:
            disclosures.append(f"The points handle lists {len(given)} monitors; the first {MAX_MONITORS} were used.")
            given = given[:MAX_MONITORS]
    monitors = []
    for sid, lat, lon in given:
        site = listed.get(sid)
        if site is not None:
            monitors.append(_Monitor(sid, site.lat, site.lon, site.temporary, site.gmt_offset))
        else:
            monitors.append(_Monitor(sid, lat, lon, False))
    return _Target(monitors, disclosures, None if p.monitors is not None else call.handle("points"))


def _readings_summary(frame: pd.DataFrame, with_data: list[str]) -> dict[str, JsonValue]:
    times = frame["time"]
    return {
        "monitors": len(with_data),
        "values": len(frame),
        **_stats(frame["value"]),
        "period": {"start": times.min().isoformat(), "end": times.max().isoformat()},
    }


# hourly


async def _fetch_hourly(
    call: Call[ReadingsParams], key: str, bbox: airnow_client.Bbox, start: datetime.datetime, end: datetime.datetime,
    transport: httpx.AsyncBaseTransport | None, retry_delays: Sequence[float],
) -> list[HourlyReading]:
    """The readings, retrying an unreachable AirNow; every error becomes fixed wording."""
    name = _name(call)
    for attempt in range(len(retry_delays) + 1):
        try:
            return await airnow_client.fetch_hourly(call.secret, key, bbox, start, end, transport=transport)
        except AirNowKeyRejected:
            raise failures.failure(KEY_REJECTED, name=name) from None
        except AirNowRateLimited as error:
            minutes = max(1, math.ceil(error.retry_after_seconds / 60))
            wait = "1 minute" if minutes == 1 else f"{minutes} minutes"
            raise failures.failure(RATE_LIMITED, name=name, minutes=wait) from None
        except AirNowBusy:
            raise failures.failure(BUSY, name=name) from None
        except AirNowUnavailable:
            if attempt == len(retry_delays):
                raise failures.failure(UNAVAILABLE, name=name) from None
        except AirNowServiceRetired:
            raise failures.failure(SERVICE_RETIRED, name=name) from None
        except AirNowRequestFailed:
            raise failures.failure(REQUEST_REFUSED, name=name) from None
        await asyncio.sleep(retry_delays[attempt])
    raise AssertionError("unreachable")


def _box(monitors: Iterable[_Monitor]) -> airnow_client.Bbox:
    lats = [m.lat for m in monitors if m.lat is not None]
    lons = [m.lon for m in monitors if m.lon is not None]
    return (min(lons) - _BOX_PAD_DEGREES, min(lats) - _BOX_PAD_DEGREES,
            max(lons) + _BOX_PAD_DEGREES, max(lats) + _BOX_PAD_DEGREES)


def _active_in_box(sites: FileResult[SiteRow], key: str, bbox: airnow_client.Bbox) -> int:
    west, south, east, north = bbox
    return len({
        r.site_id for r in sites.rows
        if r.pollutant == key and r.active and south <= r.lat <= north and west <= r.lon <= east
    })


async def _hourly(
    call: Call[ReadingsParams], *, store: StoreSource, transport: httpx.AsyncBaseTransport | None,
    retry_delays: Sequence[float],
) -> CapabilityResult:
    p = call.params
    name = _name(call)
    key = _pollutant(call)
    _check_dates(call)
    sites = await _site_list(call, store)
    target = await _target(call, key, sites)
    located = [m for m in target.monitors if m.lat is not None and m.lon is not None]
    if not located:
        raise failures.failure(UNKNOWN_MONITORS, name=name)
    unlocated = [m.id for m in target.monitors if m not in located]
    if unlocated:
        target.disclosures.append(
            f"Monitors not in AirNow's site list were left out: {', '.join(unlocated)}."
        )
    target.monitors = located
    bbox = _box(located)
    west, south, east, north = bbox
    if (east - west) * (north - south) > MAX_AREA_SQUARE_DEGREES:
        raise failures.failure(AREA_TOO_LARGE, name=name)

    start = datetime.datetime.combine(p.start, datetime.time(0), tzinfo=datetime.UTC)
    last = datetime.datetime.combine(p.end, datetime.time(23), tzinfo=datetime.UTC)
    now = call.env.context.clock.now().astimezone(datetime.UTC).replace(minute=0, second=0, microsecond=0)
    end = min(last, now)
    readings = await _fetch_hourly(call, key, bbox, start, end, transport, retry_delays)

    unit = _aqs_unit(key)
    display = _display(key)
    wanted = set(target.ids)
    lines: list[dict[str, Any]] = []
    unconverted = 0
    for reading in readings:
        if reading.site_id not in wanted or reading.raw is None:
            continue
        value = reading.raw_in(unit)
        if value is None:
            unconverted += 1
            continue
        lines.append({"time": reading.time, "value": value, "series": reading.site_id})
    if not lines:
        reason = (
            f"AirNow returned no hourly {display} readings for the requested monitors for "
            f"{_period_text(p.start, p.end)}."
        )
        active = _active_in_box(sites, key, bbox)
        if not readings and active:
            reason += HOURLY_LIMIT.format(n=active, pollutant=display)
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    frame = series_frame(pd.DataFrame(lines))
    with_data = list(dict.fromkeys(frame["series"].astype(str)))
    disclosures = [*target.disclosures, PRELIMINARY, NOWCAST, f"Hourly values are in {unit}, stamped in UTC."]
    missing = [m for m in target.ids if m not in with_data]
    if missing:
        disclosures.append(f"No hourly readings for monitors: {', '.join(missing)}.")
    if unconverted:
        disclosures.append(f"{unconverted} values in a unit other than {unit} were left out.")
    disclosures.extend(_temporary_line(target.temporary(with_data)))
    disclosures.extend(_stale_sites(sites))
    record = await call.mint(
        "series", frame,
        Descriptor(
            summary=f"AirNow hourly {display} at {counted(len(with_data), 'monitor')}, {_period_text(p.start, p.end)}",
            quantity=f"{display} concentration", unit=unit, product=PRODUCT, region=target.region,
            period=Period(start=p.start.isoformat(), end=p.end.isoformat()),
        ),
    )
    return call.done(
        record,
        summary=_readings_summary(frame, with_data),
        values={"monitor_ids": with_data, "files": _files(sites.provenance)},
        disclosures=tuple(disclosures),
    )


# daily


def _unsettled_days(
    call: Call[ReadingsParams], target: _Target, days: Iterable[datetime.date],
) -> tuple[list[datetime.date], list[datetime.date]]:
    """The read days not yet over at some requested monitor, and those that
    ended the day before at one, when AirNow still updates them. A site's day is
    its local standard day, at the run's instant; the UTC day when its offset is unknown."""
    now = call.env.context.clock.now()
    todays = {_local_today(now, m.gmt_offset) for m in target.monitors}
    partial = [day for day in days if any(day >= t for t in todays)]
    changing = [day for day in days if day not in partial and any(day == t - datetime.timedelta(days=1) for t in todays)]
    return partial, changing


async def _daily(call: Call[ReadingsParams], *, store: StoreSource) -> CapabilityResult:
    p = call.params
    name = _name(call)
    key = _pollutant(call)
    if key == "no2":
        raise failures.failure(NO_DAILY_NO2, name=name)
    if key == "so2":
        raise failures.failure(NO_DAILY_SO2, name=name)
    _check_dates(call)
    sites = await _site_list(call, store)
    target = await _target(call, key, sites)
    statistic = DAILY_STATISTICS[key]

    days = [p.start + datetime.timedelta(days=n) for n in range((p.end - p.start).days + 1)]
    read: list[FileResult[DailyRow]] = []
    unpublished: list[datetime.date] = []
    for day in days:
        try:
            read.append(await store().daily(day))
        except AirNowDailyNotPublished:
            unpublished.append(day)
        except AirNowFileUnavailable:
            raise failures.failure(FILE_UNAVAILABLE, name=name, file=f"daily values for {day.isoformat()}") from None
    if not read:
        when = unpublished[0].isoformat() if len(unpublished) == 1 else _period_text(unpublished[0], unpublished[-1])
        return CapabilityResult(status="insufficient_evidence", reason=NOT_PUBLISHED.format(date=when))

    unit = _aqs_unit(key)
    display = _display(key)
    wanted = set(target.ids)
    lines: list[dict[str, Any]] = []
    unconverted = 0
    for result in read:
        for row in result.rows:
            if row.site_id not in wanted or row.statistic != statistic or row.value is None:
                continue
            value = convert(row.value, UNITS.get(row.unit.upper()), unit)
            if value is None:
                unconverted += 1
                continue
            lines.append({"time": row.day.isoformat(), "value": value, "series": row.site_id})
    if not lines:
        reason = (
            f"AirNow's daily files hold no {statistic} values for the requested monitors for "
            f"{_period_text(p.start, p.end)}."
        )
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    frame = series_frame(pd.DataFrame(lines))
    with_data = list(dict.fromkeys(frame["series"].astype(str)))
    standard = POLLUTANTS[key].standard()
    disclosures = [
        *target.disclosures, PRELIMINARY,
        f"Daily values are AirNow's {statistic} values (the {standard.statistic} the {standard.name} standard uses), "
        f"in {unit}, one per site's local standard day, stamped at midnight UTC.",
    ]
    if unpublished:
        disclosures.append(NOT_PUBLISHED.format(date=", ".join(day.isoformat() for day in unpublished)))
    partial, changing = _unsettled_days(call, target, [day for day in days if day not in unpublished])
    disclosures.extend(PARTIAL_DAY.format(date=day.isoformat()) for day in partial)
    disclosures.extend(CHANGING_DAY.format(date=day.isoformat()) for day in changing)
    missing = [m for m in target.ids if m not in with_data]
    if missing:
        disclosures.append(f"No daily values for monitors: {', '.join(missing)}.")
    if unconverted:
        disclosures.append(f"{unconverted} values in a unit other than {unit} were left out.")
    disclosures.extend(_temporary_line(target.temporary(with_data)))
    disclosures.extend(_stale_sites(sites))
    skipped = sum(result.skipped_rows for result in read)
    if skipped:
        disclosures.append(SKIPPED_ROWS.format(n=skipped, file="daily files" if len(read) > 1 else "daily file"))
    record = await call.mint(
        "series", frame,
        Descriptor(
            summary=f"AirNow daily {display} {statistic} at {counted(len(with_data), 'monitor')}, {_period_text(p.start, p.end)}",
            quantity=f"{display} concentration", unit=unit, product=PRODUCT, region=target.region,
            period=Period(start=p.start.isoformat(), end=p.end.isoformat()),
        ),
    )
    return call.done(
        record,
        summary=_readings_summary(frame, with_data),
        values={
            "monitor_ids": with_data,
            "statistic": statistic,
            "files": [*_files(sites.provenance), _daily_files(read)],
        },
        disclosures=tuple(disclosures),
    )


# forecast

# Hours from UTC for the time zone abbreviations in the reporting-area file,
# standard and daylight.
TIME_ZONE_HOURS: dict[str, float] = {
    "UTC": 0, "GMT": 0,
    "NST": -3.5, "NDT": -2.5, "AST": -4, "ADT": -3,
    "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "AZT": -7, "AZST": -7,
    "PST": -8, "PDT": -7, "AKT": -9, "AKST": -9, "AKDT": -8, "HST": -10, "HAST": -10, "HADT": -9,
    "SST": -11, "CHST": 10,
}


def _local_today(now: datetime.datetime, hours: float | None) -> datetime.date:
    """The date at ``hours`` from UTC at the instant ``now``; the UTC date when ``hours`` is None."""
    utc = now.astimezone(datetime.UTC)
    return (utc + datetime.timedelta(hours=hours or 0)).date()


# AirNow's AQI category names, least to most severe.
CATEGORIES = (
    "Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous",
)
_CATEGORY_RANK = {name.lower(): rank for rank, name in enumerate(CATEGORIES)}


def _worst(rows: Sequence[ReportingAreaRow]) -> dict[str, JsonValue]:
    """The highest forecast AQI with its category and day, and the most severe category forecast."""
    rated = [row for row in rows if row.aqi is not None]
    top = max(rated, key=lambda row: (row.aqi or 0, -row.valid_date.toordinal()), default=None)
    ranked = [row for row in rows if row.category.lower() in _CATEGORY_RANK]
    worst = max(ranked, key=lambda row: _CATEGORY_RANK[row.category.lower()], default=None)
    return {
        "highest_aqi": None if top is None else top.aqi,
        "highest_aqi_category": None if top is None else (top.category or None),
        "highest_aqi_date": None if top is None else top.valid_date.isoformat(),
        "worst_category": None if worst is None else worst.category,
    }


_FORECAST_COLUMNS = [
    "area", "state", "date", "pollutant", "aqi", "category", "action_day", "primary", "issue_date", "agency",
    "lat", "lon", "distance_km",
]


async def _forecast(call: Call[ForecastParams], *, store: StoreSource) -> CapabilityResult:
    p = call.params
    name = _name(call)
    where = await _where(call)
    try:
        areas = await store().reporting_areas()
    except AirNowFileUnavailable:
        raise failures.failure(FILE_UNAVAILABLE, name=name, file="forecast file") from None

    distances: dict[tuple[str, str], float] = {}
    for row in areas.rows:
        place = (row.area, row.state)
        if place not in distances:
            distances[place] = where.distance_km(row.lat, row.lon)
    near = {place: km for place, km in distances.items() if km <= FORECAST_RADIUS_KM}
    if not near:
        reason = f"AirNow has no reporting area within {FORECAST_RADIUS_KM:g} km of {where.label}."
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    # Each reporting area's days are counted in its own local date, at the run's instant.
    now = call.env.context.clock.now()
    today: dict[tuple[str, str], datetime.date] = {}
    unknown_zone: set[tuple[str, str]] = set()
    for row in areas.rows:
        place = (row.area, row.state)
        if place not in near or place in today:
            continue
        hours = TIME_ZONE_HOURS.get(row.time_zone.strip().upper())
        if hours is None:
            unknown_zone.add(place)
        today[place] = _local_today(now, hours)
    span = datetime.timedelta(days=p.days - 1)
    kept: list[ReportingAreaRow] = [
        row for row in areas.rows
        if row.record_type == "F" and (row.area, row.state) in near
        and today[(row.area, row.state)] <= row.valid_date <= today[(row.area, row.state)] + span
    ]
    first = min(today.values())
    last = max(today.values()) + span
    if not kept:
        reason = (
            f"AirNow's reporting areas within {FORECAST_RADIUS_KM:g} km of {where.label} have no forecast for "
            f"{_period_text(first, last)}."
        )
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    rows = [
        {
            "area": row.area, "state": row.state, "date": row.valid_date.isoformat(),
            "pollutant": row.pollutant or row.parameter, "aqi": row.aqi, "category": row.category or None,
            "action_day": row.action_day, "primary": row.primary, "issue_date": row.issue_date.isoformat(),
            "agency": row.agency, "lat": row.lat, "lon": row.lon,
            "distance_km": round(near[(row.area, row.state)], 3),
        }
        for row in kept
    ]
    frame = pd.DataFrame(rows, columns=_FORECAST_COLUMNS)
    frame["aqi"] = frame["aqi"].astype("Int64")
    frame = frame.sort_values(["distance_km", "area", "date", "pollutant"], kind="stable").reset_index(drop=True)
    shown = list(dict.fromkeys(frame["area"].astype(str)))
    dates = sorted(set(frame["date"].astype(str)))

    disclosures = [PRELIMINARY, FORECAST_NOTE]
    starts = {(row.area, row.state): today[(row.area, row.state)] for row in kept}
    if len(set(starts.values())) == 1:
        disclosures.append(FORECAST_FROM.format(date=next(iter(starts.values())).isoformat()))
    else:
        listed = ", ".join(f"{area} {day.isoformat()}" for (area, _), day in sorted(starts.items()))
        disclosures.append(FORECAST_FROM_EACH.format(dates=listed))
    unknown = [place for place in starts if place in unknown_zone]
    if unknown:
        disclosures.append(UNKNOWN_TIME_ZONE.format(n=len(unknown)))
    old = sorted({
        row.issue_date for row in kept if (today[(row.area, row.state)] - row.issue_date).days > 1
    })
    disclosures.extend(OLD_FORECAST.format(date=day.isoformat()) for day in old)
    disclosures.extend(_skipped(areas, "forecast file"))
    if areas.stale:
        checked = areas.provenance.checked_at.astimezone(datetime.UTC)
        disclosures.append(STALE_FORECASTS.format(time=checked.strftime("%Y-%m-%d %H:%M")))
    record = await call.mint(
        "table", frame,
        Descriptor(
            summary=f"AirNow AQI forecasts for {len(shown)} reporting areas near {where.label}, {_period_text(first, last)}",
            quantity="AQI forecast", product=PRODUCT, region=where.region,
            period=Period(start=first.isoformat(), end=last.isoformat()),
        ),
    )
    return call.done(
        record,
        summary={
            "areas": len(shown),
            "rows": len(frame),
            "dates": list(dates),
            "nearest_km": float(frame["distance_km"].min()),
            **_worst(kept),
        },
        values={"reporting_areas": list(shown), "files": _files(areas.provenance)},
        disclosures=tuple(disclosures),
    )


def make_capabilities(
    store: AirNowFileStore | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    retry_delays: Sequence[float] = _DEFAULT_RETRY_DELAYS,
) -> tuple[Capability[Any], ...]:
    """find, hourly, daily and forecast, reading files from ``store`` (the
    process's default store when None) and the web service through
    ``transport``; tests pass fakes for both."""

    def files() -> AirNowFileStore:
        return store if store is not None else default_store()

    delays = tuple(retry_delays)
    return (
        Capability(
            name="sources.airnow.find",
            description=(
                "Find active AirNow monitors for a pollutant in an area handle, those inside it first and spread "
                "across it, or near a lat/lon point, nearest first; temporary smoke monitors included."
            ),
            params=FindParams,
            output_kind="points",
            label="Finding AirNow monitors",
            method="AirNow's site list was searched for active {pollutant} monitors; {summary.monitors} were found.",
            # A listing of monitors from a public file, so the find-data bundle has it.
            retrieves=False,
            retry_safe=True,
            run=partial(_find, store=files),
        ),
        Capability(
            name="sources.airnow.hourly",
            description="Hourly AirNow preliminary readings (measured 1-hour values, UTC) for up to 10 monitors over up to 31 days, one series line per monitor.",
            params=ReadingsParams,
            output_kind="series",
            label="Fetching AirNow hourly readings",
            method="AirNow hourly {pollutant} readings from {start} to {end} were fetched for {summary.monitors} monitors.",
            retrieves=True,
            retry_safe=True,
            connector=CONNECTOR,
            run=partial(_hourly, store=files, transport=transport, retry_delays=delays),
        ),
        Capability(
            name="sources.airnow.daily",
            description="AirNow preliminary daily values of the statistic the pollutant's standard uses, for up to 10 monitors over up to 31 days; not for no2 or so2.",
            params=ReadingsParams,
            output_kind="series",
            label="Reading AirNow daily values",
            method="AirNow daily {statistic} values of {pollutant} from {start} to {end} were read for {summary.monitors} monitors.",
            retrieves=True,
            retry_safe=True,
            run=partial(_daily, store=files),
        ),
        Capability(
            name="sources.airnow.forecast",
            description="AQI forecasts issued by agencies for AirNow reporting areas within 50 km of an area handle or a lat/lon point, as a table.",
            params=ForecastParams,
            output_kind="table",
            label="Reading AirNow AQI forecasts",
            method="AirNow AQI forecasts for {summary.areas} reporting areas within 50 km were read for {days} days from today.",
            retrieves=True,
            retry_safe=True,
            run=partial(_forecast, store=files),
        ),
    )


CAPABILITIES: tuple[Capability[Any], ...] = make_capabilities()
find, hourly, daily, forecast = CAPABILITIES
