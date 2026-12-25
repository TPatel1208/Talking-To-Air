"""NASA FIRMS active-fire detections over an area and period, as points.

One point is one detection: a satellite pixel with a fire in it. The user's own
firms connector key is taken from the call; there is no shared key.
"""
from __future__ import annotations

import datetime
import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Literal, Self

import httpx
import numpy as np
import pandas as pd
import shapely
from pydantic import Field, JsonValue, model_validator
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from tta_backend.domain.charts.fires import QUANTITY
from tta_backend.domain.fires import firms
from tta_backend.domain.fires.firms import (
    CONFIDENCES,
    PLATFORMS,
    Bbox,
    Detections,
    FirmsError,
    FirmsKeyRejected,
    FirmsRateLimited,
    FirmsTooLarge,
    FirmsUnavailable,
    Piece,
)
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import points_frame
from tta_backend.harness.capabilities.sources.areas import area_facts, area_geometry
from tta_backend.harness.handles.model import Descriptor, Period
from tta_backend.harness.trace import FailureCategory, StepFailure

_F = FailureCategory

NAME = "sources.fires.detections"
CONNECTOR = "firms"
PRODUCT = "NASA FIRMS active fires"

MAX_DAYS = 31
MAX_AREA_SQUARE_DEGREES = 2_500.0
MAX_DETECTIONS = 100_000
TOP_CLUSTERS = 3
# Detections in touching cells of this size, in degrees, are one cluster.
CLUSTER_DEGREES = 0.1
# FIRMS marks a detection over water as offshore by its position alone, so a coastal fire can have some.
# One this close to a detection on land is taken as part of that fire.
OFFSHORE_KM = 2.0
_STATIC_TYPES = (1, 2)
_OFFSHORE_TYPE = 3
_EARTH_RADIUS_KM = 6371.0
_KM_PER_DEGREE = 111.195

NOT_ABSENCE = "Cloud, thick smoke and gaps between passes can hide fires: no detections does not mean no fires."
NOT_FIRES = (
    "A detection is one satellite pixel (375 m VIIRS, 1 km MODIS) with a fire in it, not one fire."
)
SUMS = "FRP sums cover all passes of one satellite; do not add them across satellites."
PRELIMINARY = "Near-real-time detections are preliminary and may include gas flares or static sources."
STATIC_OUT = "Left out: {static} detections FIRMS marks as volcanoes or static land sources, {offshore} as offshore."
STATIC_IN = (
    "FIRMS marks {static} detections as volcanoes or other static land sources and {offshore} as offshore, not vegetation fires."
)
OFFSHORE_KEPT = "{n} detections FIRMS marks as offshore were kept: within 2 km of a fire on land."
NO_DATA_DAYS = "FIRMS has no {what} data for {days}, so fires then are unknown."
FAILED = "FIRMS could not be read for {what}, so detections are missing there."
SKIPPED = "{n} unreadable rows were skipped."
UNCLASSED = "{n} detections with unknown confidence were left out."
UNCOVERED_ALL = "FIRMS has no data for these dates from the satellites asked for, so whether there were fires is unknown."
FAILED_EMPTY = "FIRMS could not be read for part of this request and the rest holds no detections, so whether there were fires is unknown."

FUTURE_DATES = (_F.BAD_INPUT, "{name} needs dates that are not in the future.")
BAD_AREA = (_F.BAD_INPUT, "{name} could not read the footprint of the area handle.")
CROSSES_DATELINE = (_F.BAD_INPUT, "{name}: the circle crosses the 180th meridian; use a smaller radius.")
TOO_MANY_DAYS = (_F.REQUEST_TOO_LARGE, "{name} covers at most 31 days; narrow the dates.")
AREA_TOO_LARGE = (_F.REQUEST_TOO_LARGE, "{name}: the area spans more than 2,500 square degrees; name a smaller area.")
TOO_MANY = (_F.REQUEST_TOO_LARGE, "{name} found too many detections to use at once; narrow the area or the dates.")
KEY_REJECTED = (_F.CREDENTIAL_INVALID, "NASA FIRMS rejected the MAP_KEY. Reconnect NASA FIRMS in Settings -> Connectors.")
UNAVAILABLE = (_F.SOURCE_UNAVAILABLE, "{name} could not reach NASA FIRMS, which is temporarily unavailable; try again later.")
RATE_LIMITED = (
    _F.SOURCE_UNAVAILABLE, "{name}: the NASA FIRMS transaction limit for this key is reached. Try again in about {minutes}.",
)
UNREADABLE = (_F.INTERNAL_ERROR, "{name}: NASA FIRMS sent a reply that could not be read, so whether there were fires is unknown.")

GROUP = Group(
    name="sources.fires",
    description="Active fire detections from NASA FIRMS (VIIRS and MODIS): where, when and how strong (FRP).",
    notes=(
        "detections needs the firms connector. Each point is one satellite pixel with a fire, not a fire or its perimeter; "
        "value is fire radiative power in MW and time is UTC. Never call no detections no fires. "
        "by_utc_day gives day=detections, for comparing dates. "
        "Draw them with render.polygon_map as points, with smoke polygons if you have them."
    ),
)


class DetectionsParams(Params):
    area: Annotated[str | None, handle_param("polygons")] = None
    lat: float | None = Field(default=None, ge=-85, le=85)
    lon: float | None = Field(default=None, ge=-180, le=180)
    radius_km: float = Field(default=50, gt=0, le=500, description="Around lat and lon, or an area that is a point.")
    nearby_km: float = Field(default=0, ge=0, le=200, description="Also this far outside an area.")
    start: datetime.date
    end: datetime.date = Field(description="UTC; at most 31 days.")
    min_confidence: Literal["low", "nominal", "high"] = "low"
    sensors: list[Literal["viirs", "modis"]] = Field(default=["viirs", "modis"], min_length=1)
    include_static: bool = Field(default=False, description="Keep volcanoes, gas flares and other static sources.")

    @model_validator(mode="after")
    def _checked(self) -> Self:
        if (self.lat is None) != (self.lon is None) or (self.area is None) == (self.lat is None):
            raise ValueError("give an area, or lat and lon together")
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        return self


@dataclass(frozen=True)
class _Where:
    """The place asked about: the box requested, a mask of the detections in it, and the region recorded."""

    box: Bbox
    region: dict[str, JsonValue]
    label: str
    geometry: BaseGeometry | None = None
    centre: tuple[float, float, float] | None = None  # lat, lon, radius_km

    def inside(self, frame: pd.DataFrame) -> pd.DataFrame:
        lat, lon = frame["lat"].to_numpy(float), frame["lon"].to_numpy(float)
        if self.geometry is not None:
            shapely.prepare(self.geometry)
            return frame[shapely.intersects_xy(self.geometry, lon, lat)]
        assert self.centre is not None
        here_lat, here_lon, radius = self.centre
        a, b = np.radians(lat), math.radians(here_lat)
        h = np.sin((a - b) / 2) ** 2 + np.cos(a) * math.cos(b) * np.sin(np.radians(lon - here_lon) / 2) ** 2
        return frame[2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(h)) <= radius]


def _around(name: str, lat: float, lon: float, radius_km: float, place: str, area: str | None = None) -> _Where:
    """The circle around a point; ``area`` is the area handle the point came from."""
    half_lat = radius_km / _KM_PER_DEGREE
    # A circle is widest a little poleward of its centre.
    widest = min(1.0, math.sin(radius_km / _EARTH_RADIUS_KM) / math.cos(math.radians(lat)))
    half_lon = math.degrees(math.asin(widest))
    west, south, east, north = lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat
    if west < -180 or east > 180 or south < -90 or north > 90:
        raise failures.failure(CROSSES_DATELINE, name=name)
    label = f"the area within {radius_km:g} km of {place}"
    region: dict[str, JsonValue] = {"name": label, "bounds": [round(v, 5) for v in (west, south, east, north)]}
    if area is not None:
        region["area"] = area
    return _Where(firms.outward((west, south, east, north)), region, label, centre=(lat, lon, radius_km))


def _widened(geometry: BaseGeometry, km: float) -> BaseGeometry:
    """The geometry with a margin of ``km`` around it, measured at its middle latitude."""
    _, south, _, north = geometry.bounds
    shrink = math.cos(math.radians((south + north) / 2))
    flat = shapely.transform(geometry, lambda xy: xy * (shrink, 1.0))
    return shapely.transform(flat.buffer(km / _KM_PER_DEGREE), lambda xy: xy / (shrink, 1.0))


async def _where(call: Call[DetectionsParams]) -> _Where:
    p, name = call.params, call.capability.name
    if p.area is not None:
        facts = area_facts(call.handle("area"), call=call)
        west, south, east, north = facts.bounds
        if facts.region_type == "point":
            # A point's footprint is about a kilometre across, too small to hold the fires near it.
            return _around(name, (south + north) / 2, (west + east) / 2, p.radius_km, facts.name, facts.id)
        try:
            geometry: BaseGeometry = shape(await area_geometry(call, "area"))
            if not geometry.is_valid:
                geometry = shapely.make_valid(geometry)
        except (ValueError, TypeError, AttributeError, KeyError):
            raise failures.failure(BAD_AREA, name=name) from None
        if geometry.is_empty:
            raise failures.failure(BAD_AREA, name=name)
        if p.nearby_km:
            geometry = _widened(geometry, p.nearby_km)
            west, south, east, north = geometry.bounds
            if west < -180 or east > 180 or south < -90 or north > 90:
                raise failures.failure(CROSSES_DATELINE, name=name)
        if (east - west) * (north - south) > MAX_AREA_SQUARE_DEGREES:
            raise failures.failure(AREA_TOO_LARGE, name=name)
        if p.nearby_km:
            label = f"the area within {p.nearby_km:g} km of {facts.label or facts.name}"
            region: dict[str, JsonValue] = {
                "name": label, "bounds": [round(v, 5) for v in geometry.bounds], "area": facts.id,
            }
            return _Where(firms.outward(geometry.bounds), region, label, geometry=geometry)
        return _Where(firms.outward(facts.bounds), facts.region(), facts.label or facts.name, geometry=geometry)
    assert p.lat is not None and p.lon is not None
    return _around(name, p.lat, p.lon, p.radius_km, f"{p.lat:g}, {p.lon:g}")


def _failure(call: Call[Any], error: FirmsError) -> StepFailure:
    name = call.capability.name
    if isinstance(error, FirmsKeyRejected):
        return failures.failure(KEY_REJECTED, name=name)
    if isinstance(error, FirmsRateLimited):
        minutes = max(1, math.ceil(error.retry_after_seconds / 60))
        return failures.failure(RATE_LIMITED, name=name, minutes=counted(minutes, "minute"))
    if isinstance(error, FirmsUnavailable):
        return failures.failure(UNAVAILABLE, name=name)
    if isinstance(error, FirmsTooLarge):
        return failures.failure(TOO_MANY, name=name)
    return failures.failure(UNREADABLE, name=name)


def _days_text(days: Iterable[datetime.date]) -> str:
    """The days as ranges, at most three of them."""
    spans: list[list[datetime.date]] = []
    for day in sorted(set(days)):
        if spans and day - spans[-1][1] == datetime.timedelta(days=1):
            spans[-1][1] = day
        else:
            spans.append([day, day])
    shown = [a.isoformat() if a == b else f"{a.isoformat()} to {b.isoformat()}" for a, b in spans[:3]]
    return ", ".join(shown) + (f" and {len(spans) - 3} more gaps" if len(spans) > 3 else "")


def _platform_names(ids: Iterable[str]) -> str:
    wanted = set(ids)
    return ", ".join(p.name for p in PLATFORMS if p.id in wanted)


def _coverage(pieces: list[Piece], uncovered: dict[str, list[datetime.date]], platforms: set[str]) -> list[str]:
    """The days with no data: from every satellite asked for, then from one that has data on other days."""
    covered = {p.platform.id for p in pieces}
    everywhere = set.intersection(*(set(uncovered.get(i, [])) for i in platforms))
    lines = [NO_DATA_DAYS.format(what="satellite", days=_days_text(everywhere))] if everywhere else []
    partly: dict[str, list[str]] = {}
    for platform, days in uncovered.items():
        own = set(days) - everywhere
        if platform in covered and own:
            partly.setdefault(_days_text(own), []).append(platform)
    lines += [f"FIRMS has no {_platform_names(ids)} data for {days}." for days, ids in partly.items()]
    return lines


def _failed_text(failed: list[Piece]) -> str:
    by_days: dict[str, list[str]] = {}
    for platform in dict.fromkeys(p.platform.id for p in failed):
        days = [
            p.start + datetime.timedelta(days=n) for p in failed if p.platform.id == platform for n in range(p.days)
        ]
        by_days.setdefault(_days_text(days), []).append(platform)
    return "; ".join(f"{_platform_names(ids)} on {days}" for days, ids in by_days.items())


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else round(float(value), 1)


def _minute(value: Any) -> str:
    return f"{pd.Timestamp(value):%Y-%m-%dT%H:%MZ}"


def top_clusters(frame: pd.DataFrame, limit: int = TOP_CLUSTERS) -> tuple[list[dict[str, JsonValue]], int]:
    """The clusters with the most detections, and how many clusters there are."""
    if frame.empty:
        return [], 0
    cells = np.floor(frame[["lat", "lon"]].to_numpy(float) / CLUSTER_DEGREES).astype(int)
    unique, cell_of = np.unique(cells, axis=0, return_inverse=True)
    place = {(int(a), int(b)): i for i, (a, b) in enumerate(unique)}
    cluster = [-1] * len(unique)
    found = 0
    for first in range(len(unique)):
        if cluster[first] >= 0:
            continue
        cluster[first] = found
        waiting = [first]
        while waiting:
            row, column = unique[waiting.pop()]
            for near in ((int(row) + i, int(column) + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                index = place.get(near)
                if index is not None and cluster[index] < 0:
                    cluster[index] = found
                    waiting.append(index)
        found += 1
    grouped = frame.groupby(np.asarray(cluster)[cell_of.reshape(-1)])
    facts = grouped.agg(n=("lat", "size"), lat=("lat", "mean"), lon=("lon", "mean"), frp=("value", "max"))
    ranked = facts.sort_values(["n", "frp"], ascending=False, na_position="last").head(limit)
    return [
        {
            "lat": round(float(row["lat"]), 2), "lon": round(float(row["lon"]), 2), "detections": int(row["n"]),
            "max_frp": _number(row["frp"]),
        }
        for row in ranked.to_dict(orient="records")
    ], found


def beside_land_fires(frame: pd.DataFrame) -> np.ndarray:
    """Which rows are offshore detections within ``OFFSHORE_KM`` of a vegetation fire on land."""
    kinds = frame["type"].fillna(-1).to_numpy(int)
    offshore, land = np.flatnonzero(kinds == _OFFSHORE_TYPE), np.flatnonzero(kinds == 0)
    beside = np.zeros(len(frame), dtype=bool)
    if not len(offshore) or not len(land):
        return beside
    # Mercator keeps local shape, so a local distance is the projected one times the cosine of the latitude.
    lat = np.radians(np.clip(frame["lat"].to_numpy(float), -89.0, 89.0))
    places = shapely.points(np.radians(frame["lon"].to_numpy(float)), np.arcsinh(np.tan(lat)))
    (near, _), distance = shapely.STRtree(places[land]).query_nearest(
        places[offshore], return_distance=True, all_matches=False,
    )
    km = distance * np.cos(lat[offshore[near]]) * _EARTH_RADIUS_KM
    beside[offshore[near[km <= OFFSHORE_KM]]] = True
    return beside


def by_utc_day(frame: pd.DataFrame, read: Iterable[datetime.date]) -> str:
    """The detections on each day that was read, as "2025-01: 1=14 2=0 3=5; 2025-02: 1=0". A day that was not
    read is absent, since its fires are unknown."""
    counts = frame["time"].dt.date.value_counts()
    months: dict[str, list[str]] = {}
    for day in sorted(set(read)):
        months.setdefault(f"{day:%Y-%m}", []).append(f"{day.day}={int(counts.get(day, 0))}")
    return "; ".join(f"{month}: {' '.join(days)}" for month, days in months.items())


def _strongest_day(frame: pd.DataFrame) -> str | None:
    """The UTC day of the detection with the highest FRP; None when no detection has one."""
    if frame["value"].isna().all():
        return None
    strongest = int(frame["value"].reset_index(drop=True).idxmax())
    return f"{frame['time'].iloc[strongest]:%Y-%m-%d}"


def _summary(frame: pd.DataFrame, read: set[datetime.date]) -> dict[str, JsonValue]:
    summary: dict[str, JsonValue] = {"detections": len(frame)}
    if len(read) > 1:
        summary["by_utc_day"] = by_utc_day(frame, read)
    if frame.empty:
        return summary
    clusters, count = top_clusters(frame)
    satellites: dict[str, JsonValue] = {
        str(name): {"detections": len(rows), "frp_sum": _number(rows["value"].sum(min_count=1))}
        for name, rows in frame.groupby("satellite")
    }
    classes = frame["confidence"].fillna("unknown").value_counts()
    if len(read) == 1:
        summary.update({"first": _minute(frame["time"].min()), "last": _minute(frame["time"].max())})
    summary.update({
        "max_frp": _number(frame["value"].max()),
        **({"max_frp_utc_day": _strongest_day(frame)} if len(read) > 1 else {}),
        "by_confidence": {name: int(classes[name]) for name in (*CONFIDENCES, "unknown") if name in classes},
        "by_satellite": satellites,
        "clusters": count,
        "top_clusters": list(clusters),
    })
    return summary


async def _detections(
    call: Call[DetectionsParams], *, transport: httpx.AsyncBaseTransport | None, retry_delays: tuple[float, ...],
) -> CapabilityResult:
    p, name = call.params, call.capability.name
    today = call.env.context.clock.now().astimezone(datetime.UTC).date()
    if p.start > today:
        raise failures.failure(FUTURE_DATES, name=name)
    end = min(p.end, today)
    if (end - p.start).days + 1 > MAX_DAYS:
        raise failures.failure(TOO_MANY_DAYS, name=name)
    where = await _where(call)
    key = call.secret
    try:
        available = await firms.fetch_availability(key, transport=transport)
        instruments = tuple(sorted({s.upper() for s in p.sensors}))
        pieces, uncovered = firms.plan(available, p.start, end, instruments)
        if not pieces:
            return CapabilityResult(status="insufficient_evidence", reason=UNCOVERED_ALL)
        replies = await firms.fetch_pieces(key, pieces, where.box, transport=transport, retry_delays=retry_delays)
    except FirmsError as error:
        raise _failure(call, error) from None

    errors = [r for r in replies if isinstance(r, FirmsError)]
    read = [r for r in replies if isinstance(r, Detections)]
    if not read or any(isinstance(e, FirmsTooLarge) for e in errors):
        raise _failure(call, next((e for e in errors if isinstance(e, FirmsTooLarge)), errors[0]))
    frame = pd.concat([r.frame for r in read], ignore_index=True)
    if len(frame) > MAX_DETECTIONS:
        raise failures.failure(TOO_MANY, name=name)
    frame = await call.compute(where.inside, frame)

    static = frame["type"].isin(_STATIC_TYPES).fillna(False).to_numpy(bool)
    beside = await call.compute(beside_land_fires, frame)
    offshore = (frame["type"] == _OFFSHORE_TYPE).fillna(False).to_numpy(bool) & ~beside
    static_count, offshore_count, beside_count = int(static.sum()), int(offshore.sum()), int(beside.sum())
    if not p.include_static:
        frame = frame[~(static | offshore)]
    unclassed = 0
    if p.min_confidence != "low":
        unclassed = int(frame["confidence"].isna().sum())
        kept = CONFIDENCES[CONFIDENCES.index(p.min_confidence):]
        frame = frame[frame["confidence"].isin(kept).fillna(False).astype(bool)]
    failed = [piece for piece, reply in zip(pieces, replies, strict=True) if isinstance(reply, FirmsError)]
    if frame.empty and failed:
        return CapabilityResult(status="insufficient_evidence", reason=FAILED_EMPTY)

    frame = points_frame(frame.sort_values("time", kind="stable"))
    days_read = {
        piece.start + datetime.timedelta(days=n) for piece in pieces if piece not in failed for n in range(piece.days)
    }
    summary = await call.compute(_summary, frame, days_read)
    sources = list(dict.fromkeys(piece.source for piece in pieces if piece not in failed))
    period = p.start.isoformat() if p.start == end else f"{p.start.isoformat()} to {end.isoformat()}"
    skipped = sum(r.skipped_rows for r in read)

    asked = {p.start + datetime.timedelta(days=n) for n in range((p.end - p.start).days + 1)}
    not_read: list[JsonValue] = [day.isoformat() for day in sorted(asked - days_read)]

    disclosures = [NOT_ABSENCE]
    if not frame.empty:
        disclosures += [NOT_FIRES, SUMS]
    if any(source.endswith("_NRT") for source in sources):
        disclosures.append(PRELIMINARY)
    if static_count or offshore_count:
        marked = STATIC_IN if p.include_static else STATIC_OUT
        disclosures.append(marked.format(static=static_count, offshore=offshore_count))
    if beside_count:
        disclosures.append(OFFSHORE_KEPT.format(n=beside_count))
    disclosures += _coverage(pieces, uncovered, {q.id for q in PLATFORMS if q.instrument in instruments})
    if failed:
        disclosures.append(FAILED.format(what=_failed_text(failed)))
    if unclassed:
        disclosures.append(UNCLASSED.format(n=unclassed))
    if skipped:
        disclosures.append(SKIPPED.format(n=skipped))
    record = await call.mint(
        "points", frame,
        Descriptor(
            summary=f"{counted(len(frame), 'active fire detection')}, {where.label}, {period}",
            quantity=QUANTITY, unit="MW", product=PRODUCT, region=where.region,
            period=Period(start=p.start.isoformat(), end=end.isoformat()),
        ),
    )
    return call.done(
        record,
        summary=summary,
        quality={"requests": len(pieces), "failed_requests": len(failed), "skipped_rows": skipped},
        values={"sources": list(sources), "area_name": where.label, "period_text": period, "unread_days": not_read},
        disclosures=tuple(disclosures),
    )


def make_detections(
    transport: httpx.AsyncBaseTransport | None = None, *, retry_delays: tuple[float, ...] = (1.0, 2.0),
) -> Capability[DetectionsParams]:
    """The capability, reading FIRMS through ``transport`` (tests serve it without a network)."""
    return Capability(
        name=NAME,
        description="Active fires over an area, or around lat/lon, for a period: counts, FRP and the top clusters.",
        params=DetectionsParams,
        output_kind="points",
        connector=CONNECTOR,
        label="Finding active fire detections",
        method=(
            "NASA FIRMS active fire detections for {area_name}, {period_text}, were retrieved ({sources}), "
            "giving {summary.detections} detection(s)."
        ),
        retrieves=True,
        retry_safe=True,
        run=partial(_detections, transport=transport, retry_delays=retry_delays),
    )


detections = make_detections()

CAPABILITIES = (detections,)
