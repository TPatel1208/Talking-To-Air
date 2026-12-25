"""Hourly 3 km weather maps and point series from NOAA's HRRR model analyses.

Both capabilities read the public archive in ``domain.weather.hrrr`` and need no
connector. A map is a derived grid, already masked to its area and in the shared
unit; a series has one line per place.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Literal, Self

import httpx
import numpy as np
import pandas as pd
import xarray as xr
from pydantic import Field, JsonValue, field_validator, model_validator
from shapely import make_valid
from shapely.geometry import box, shape
from shapely.geometry.base import BaseGeometry

from tta_backend.domain.masking.geometry import geometry_mask
from tta_backend.domain.weather import hrrr as archive
from tta_backend.domain.weather.variables import CIRCULAR, VARIABLES, WeatherSource
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted, number
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.capabilities.sources.areas import AreaFacts, area_facts, area_geometry, monitors_region
from tta_backend.harness.handles.model import Descriptor, HandleRecord, Period
from tta_backend.harness.trace import FailureCategory

_F = FailureCategory

PRODUCT = "NOAA HRRR"
VARIABLE_KEYS = tuple(archive.FIELDS)

GRID_STEP = 0.03
# The box around the model's domain, as west, south, east, north.
DOMAIN_BOX = (-134.1, 21.1, -60.9, 52.7)
# What a map covers when no area is given: a weather chart's extent, with the ocean beside the coasts.
CHART_BOX = (-125.0, 24.0, -66.0, 50.0)
CHART_AREA = "the contiguous United States and nearby waters"

MAX_MAP_HOURS = 168
# A 31-day month and the UTC day either side of it, which its first and last local days run into.
MAX_SERIES_HOURS = 33 * 24
MAX_POINTS = 10
MAX_MAP_VALUES = 12_000_000
# The archive serves about 100 chunks a second.
# Room for one place's wind direction, two chunks an hour, over the longest series.
MAX_CHUNKS = 1600
# An hour younger than this may still be on its way.
PUBLISHING = datetime.timedelta(hours=3)
_LISTED = 8

MODEL = "NOAA HRRR values are a weather model's hourly analyses, not measurements."
REGRIDDED = (
    f"The model's 3 km Lambert grid was resampled to a {GRID_STEP:g} degree latitude-longitude grid by nearest "
    "neighbour, so neighbouring cells can repeat a model cell."
)
NEAREST = (
    "Each line is the value of the nearest 3 km model cell, whose centre is {distance} km from the place, not a value "
    "at the exact location."
)
ROTATED = "Winds were turned from the model grid's axes to true north."
MISSING = "{missing} of {total} hours have no data in the archive and were skipped: {hours}."
PARTIAL = "{partial} of {total} hours are only partly in the archive for this area and were left out: {hours}."
PLACES_MISSING = "Some places have no value at hours other places have: {places}."
CALM = "{n} calm hours have no wind direction and were left out."
NOT_YET = "Hours appear in the archive about 1 hour 45 minutes after they are analysed, so the latest may still come."
FUTURE_HOURS = "{n} requested hours have not happened yet and were left out."
PARTLY_OUTSIDE = "{percent} of the area lies outside the HRRR domain and holds no values."
POINTS_OUTSIDE = "Places outside the HRRR domain were left out: {names}."
NO_LINE = "No values for: {names}."
FIRST_POINTS = "The points handle lists {n} places; the first {limit} were used."
SMALL_AREA = "The area is smaller than a grid cell, so every cell it touches was kept."
HALF_PRECISION = "Hours before June 2024 are archived at reduced precision, in steps of about {step}."
PRESSURE_GAP = (
    "The archive holds no usable sea-level pressure from {:%Y-%m-%d} through {:%Y-%m-%d}.".format(*archive.PRESSURE_GAP)
)
BELOW_GROUND = (
    "Where the ground is higher than the 850 hPa level (about 1,500 m), the model's value is an extrapolation below ground."
)
VARIABLE_NOTES: dict[str, str] = {
    "mixing_height": (
        "Mixing height is HRRR's own boundary layer height above ground; other models and instruments define it differently."
    ),
    "solar_radiation": (
        "Solar radiation is the model's value at the top of the hour, not an hourly mean, and depends on where the "
        "model places clouds."
    ),
    "cloud_cover": "Cloud cover is the model's total for the whole column at the top of the hour.",
    **dict.fromkeys(("temperature_850hpa", "height_850hpa", "eastward_wind_850hpa", "northward_wind_850hpa"), BELOW_GROUND),
    "sea_level_pressure": "Over high ground, sea-level pressure is an extrapolation below ground.",
}

BAD_AREA = (_F.BAD_INPUT, "{name} could not read the footprint of the area handle.")
OUTSIDE = (
    _F.BAD_INPUT,
    "{name}: {what} outside the HRRR domain, which covers the continental US and nearby parts of Canada, Mexico and "
    "the oceans, but not Alaska, Hawaii or Puerto Rico.",
)
TOO_EARLY = (_F.BAD_INPUT, "{name}: the HRRR archive starts on 2016-08-23.")
FUTURE = (_F.BAD_INPUT, "{name} needs hours that are not in the future; HRRR forecasts are not offered.")
NO_POINTS = (_F.BAD_INPUT, "{name}: the points handle lists no places with coordinates.")
TOO_MANY_HOURS = (_F.REQUEST_TOO_LARGE, "{name} covers at most {limit} hours; {hours} were asked for.")
ONE_HOUR_DIRECTION = (
    _F.BAD_INPUT,
    "{name} maps wind_direction for one hour only, since an angle has no ordinary mean; for several hours map "
    "eastward_wind and northward_wind.",
)
TOO_LARGE = (
    _F.REQUEST_TOO_LARGE,
    "{name}: this area is too large for {hours} hours in one call; ask for at most {allowed} hours, or a smaller area.",
)
TOO_MANY_CHUNKS = (
    _F.REQUEST_TOO_LARGE,
    "{name}: these places are too spread out for {hours} hours in one call; ask for at most {allowed} hours, or fewer places.",
)
UNAVAILABLE = (_F.SOURCE_UNAVAILABLE, "{name} could not reach the HRRR archive, or it answered too slowly; try again later.")
UNREADABLE = (_F.INTERNAL_ERROR, "{name} could not read the HRRR archive's data.")
NO_DATA = "The HRRR archive holds no {variable} for {place} in the {hours} requested, {period} UTC."
ONLY_PARTIAL = (
    "The HRRR archive holds {variable} for only part of {place} at {partial} of the {hours} requested, {period} UTC, and "
    "none at the rest, so no hour was kept."
)

GROUP = Group(
    name="sources.hrrr",
    description="Hourly 3 km weather maps and point series from NOAA's HRRR model analyses.",
    notes=(
        "HRRR is a weather model: values are its hourly analyses, not measurements. It covers the continental US at "
        "3 km from 2016-08-23 to about 2 hours ago. No connector is needed.\n"
        "Times are UTC hours, such as 2024-08-15T18:00; a bare date means that whole UTC day. Convert local times first: "
        "2 pm EDT is 18:00 UTC.\n"
        f"get_map gives an hourly grid over an area handle, on a {GRID_STEP:g} degree grid, for up to {MAX_MAP_HOURS} "
        "hours; large areas take fewer hours. For one hour leave end out. Leave area out for a chart of the contiguous US "
        "with the ocean beside it. For an average wind direction map, get "
        "eastward_wind and northward_wind, average each over time, then combine them with "
        "operations.wind_from_components.\n"
        f"point_series gives one hourly line per place, for up to {MAX_POINTS} places and {MAX_SERIES_HOURS} hours, from "
        "the nearest model cell. Give locations as lat and lon, or a points handle such as monitors, which keeps the "
        "monitor ids as line names.\n"
        "Precipitation is not offered: an analysis has no accumulated rain. " + PRESSURE_GAP
    ),
)

WEATHER_SOURCE = WeatherSource(
    group=GROUP.name,
    product=PRODUCT,
    kind="model",
    variables=VARIABLE_KEYS,
    outputs="Hourly maps over an area, and hourly series at places.",
    coverage="The continental US and nearby land and ocean; not Alaska, Hawaii or Puerto Rico.",
    resolution=f"3 km cells, at the top of each hour; maps are resampled to {GRID_STEP:g} degrees.",
    record="2016-08-23 to now. Some hours missing, mostly in 2016 to 2018. No usable sea-level pressure from July 2018 to August 2021.",
    latency="About 1 hour 45 minutes after each hour.",
    limits=(
        f"Maps: at most {MAX_MAP_HOURS} hours, fewer for large areas (about 7 for the whole "
        f"continental US), and one hour for wind_direction. Series: at most {MAX_POINTS} places and {MAX_SERIES_HOURS} hours."
    ),
    access="open",
    caveats=(
        "Modelled, not measured: it can miss or misplace local winds, clouds and storms. The model version changed in 2018 "
        "and 2020, which long comparisons can show."
    ),
)


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BARE_HOUR = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2})(Z?)")
VariableParam = Annotated[
    Literal[VARIABLE_KEYS],  # type: ignore[valid-type]
    Field(description="The weather variable."),
]


class _Hours(Params):
    variable: VariableParam
    start: datetime.datetime = Field(description="First hour, UTC, as 2024-08-15T18:00, or a date for that whole UTC day.")
    end: datetime.datetime | None = Field(
        default=None, description="Last hour, UTC, included; a date means its last hour. Leave out for one hour or one day.",
    )

    @model_validator(mode="before")
    @classmethod
    def _whole_days(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        start, end = data.get("start"), data.get("end")
        hour = data.get("hour")
        if isinstance(hour, int | float) and 0 <= hour <= 23 and hour == int(hour):
            if not isinstance(start, str) or not _DATE.fullmatch(start) or end is not None:
                raise ValueError("hour goes with a start that is a date, and no end")
            start = data["start"] = f"{start}T{int(hour):02d}:00"
        if isinstance(start, str) and _DATE.fullmatch(start) and end is None:
            end = start
        if isinstance(end, str) and _DATE.fullmatch(end):
            end = f"{end}T23:00"
        for key, value in (("start", start), ("end", end)):
            if isinstance(value, str) and (match := _BARE_HOUR.fullmatch(value)):
                value = f"{match[1]}:00{match[2]}"
            if value is not None:
                data[key] = value
        return data

    @field_validator("start", "end")
    @classmethod
    def _utc_hour(cls, value: datetime.datetime | None) -> datetime.datetime | None:
        if value is None:
            return None
        value = value.replace(tzinfo=datetime.UTC) if value.tzinfo is None else value.astimezone(datetime.UTC)
        if value.minute or value.second or value.microsecond:
            raise ValueError("give whole UTC hours")
        return value

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end is not None and self.end < self.start:
            raise ValueError("start must be at or before end")
        return self


class GetMapParams(_Hours):
    area: Annotated[str | None, handle_param("polygons")] = Field(
        default=None, description="The area handle to map; the contiguous US and nearby waters when left out.",
    )
    hour: int | None = Field(default=None, ge=0, le=23, description="With start as a date, only this UTC hour of it.")


class Location(Params):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    name: str | None = Field(default=None, min_length=1, max_length=80, description="What to call this place's line.")


class PointSeriesParams(_Hours):
    locations: list[Location] | None = Field(default=None, min_length=1, max_length=MAX_POINTS)
    points: Annotated[str | None, handle_param("points")] = Field(
        default=None, description="A points handle, such as monitors, instead of locations.",
    )

    @model_validator(mode="after")
    def _one_place(self) -> Self:
        if (self.locations is None) == (self.points is None):
            raise ValueError("give locations or points, not both")
        return self


# shared


def _name(call: Call[Any]) -> str:
    return call.capability.name


def _stamp(hour: datetime.datetime) -> str:
    return f"{hour:%Y-%m-%dT%H:%MZ}"


def _hours_text(hours: Sequence[datetime.datetime]) -> str:
    first, last = hours[0], hours[-1]
    if first == last:
        return f"{first:%Y-%m-%d %H:%M}"
    return f"{first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M}"


def _hours(call: Call[Any], limit: int) -> tuple[list[datetime.datetime], list[str]]:
    """The requested hours up to now, and a line for the ones that have not happened."""
    p: _Hours = call.params
    now = call.env.context.clock.now()
    end = p.end or p.start
    if p.start > now:
        raise failures.failure(FUTURE, name=_name(call))
    if p.start < archive.RECORD_START:
        raise failures.failure(TOO_EARLY, name=_name(call))
    total = int((end - p.start) / datetime.timedelta(hours=1)) + 1
    if total > limit:
        raise failures.failure(TOO_MANY_HOURS, name=_name(call), limit=str(limit), hours=str(total))
    hours = [p.start + datetime.timedelta(hours=h) for h in range(total)]
    past = [hour for hour in hours if hour <= now]
    return past, [FUTURE_HOURS.format(n=total - len(past))] if len(past) < total else []


async def _read(
    call: Call[Any], hours: Sequence[datetime.datetime], cells: archive.Cells, transport: httpx.AsyncBaseTransport | None,
) -> tuple[archive.Values, dict[str, JsonValue]]:
    """The variable at every hour and cell, and the lineage of what was read."""
    variable: str = call.params.variable
    keys = archive.chunk_keys(variable, hours, cells)
    try:
        found = await archive.fetch(keys, transport=transport)
        dark = archive.silent_dark_headers(variable, hours, cells, found)
        headers = await archive.fetch(dark, transport=transport) if dark else {}
        read = await call.compute(archive.values, variable, hours, cells, found, headers)
    except archive.HRRRUnavailable:
        raise failures.failure(UNAVAILABLE, name=_name(call)) from None
    except archive.HRRRUnreadable:
        raise failures.failure(UNREADABLE, name=_name(call)) from None
    used = [key.url for key in (*keys, *dark) if key in found or key in headers]
    lineage: dict[str, JsonValue] = {
        "files": len(used), "first_url": used[0] if used else None, "last_url": used[-1] if used else None,
        "sha256": read.sha256,
    }
    return read, lineage


def _listed(hours: Sequence[datetime.datetime]) -> str:
    text = ", ".join(f"{hour:%Y-%m-%d %H:%M}" for hour in hours[:_LISTED])
    return f"{text} and {len(hours) - _LISTED} more" if len(hours) > _LISTED else text


def _missing_lines(call: Call[Any], hours: Sequence[datetime.datetime], held: np.ndarray, partial: np.ndarray | None = None) -> list[str]:
    """What to say about the hours left out: those with no value, and those marked ``partial``."""
    missing = [hour for hour, ok in zip(hours, held, strict=True) if not ok]
    if not missing:
        return []
    parts = [hour for hour, part in zip(hours, partial, strict=True) if part] if partial is not None else []
    absent = [hour for hour in missing if hour not in parts]
    lines = [MISSING.format(missing=len(absent), total=len(hours), hours=_listed(absent))] if absent else []
    if parts:
        lines.append(PARTIAL.format(partial=len(parts), total=len(hours), hours=_listed(parts)))
    if missing[-1] > call.env.context.clock.now() - PUBLISHING:
        lines.append(NOT_YET)
    if _in_pressure_gap(call.params.variable, missing):
        lines.append(PRESSURE_GAP)
    return lines


def _in_pressure_gap(variable: str, hours: Sequence[datetime.datetime]) -> bool:
    first, last = archive.PRESSURE_GAP
    return variable == "sea_level_pressure" and any(first <= hour.date() <= last for hour in hours)


def _no_data(call: Call[Any], hours: Sequence[datetime.datetime], place: str, partial: int = 0) -> CapabilityResult:
    variable = call.params.variable
    reason = (ONLY_PARTIAL if partial else NO_DATA).format(
        variable=VARIABLES[variable].name.lower(), place=place, hours=counted(len(hours), "hour"),
        period=_hours_text(hours), partial=partial,
    )
    if hours[-1] > call.env.context.clock.now() - PUBLISHING:
        reason = f"{reason} {NOT_YET}"
    if _in_pressure_gap(variable, hours):
        reason = f"{reason} {PRESSURE_GAP}"
    return CapabilityResult(status="insufficient_evidence", reason=reason)


def _value_lines(variable: str, read: archive.Values) -> list[str]:
    """What to say about the variable itself."""
    lines = [ROTATED] if variable in archive.WINDS and variable != "wind_speed" else []
    if variable in VARIABLE_NOTES:
        lines.append(VARIABLE_NOTES[variable])
    step = archive.FIELDS[variable][0].half_step
    if read.half_precision and step is not None:
        lines.append(HALF_PRECISION.format(step=step))
    return lines


def _range(values: np.ndarray, variable: str, weights: np.ndarray | None = None) -> dict[str, JsonValue]:
    """The extremes and mean; an angle has neither."""
    finite = np.isfinite(values)
    if variable in CIRCULAR or not finite.any():
        return {}
    weight = np.broadcast_to(1.0 if weights is None else weights, values.shape)[finite]
    kept = values[finite].astype("float64")
    mean = float((kept * weight).sum() / weight.sum())
    return {"min": number(round(float(kept.min()), 3)), "max": number(round(float(kept.max()), 3)), "mean": number(round(mean, 3))}


# get_map


@dataclass(frozen=True)
class _MapPlan:
    lats: np.ndarray
    lons: np.ndarray
    mask: np.ndarray
    cells: archive.Cells  # the cells inside the area, row by row
    boundary: bool


def _axis(low: float, high: float) -> np.ndarray:
    """Cell centres at whole multiples of the step, one cell past each end, so maps of different areas line up."""
    first, last = int(np.floor(low / GRID_STEP)) - 1, int(np.ceil(high / GRID_STEP)) + 1
    return np.round(np.arange(first, last + 1) * GRID_STEP, 6)


def _clipped(bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """The part of ``bounds`` in the box around the domain, or None."""
    west, south = max(bounds[0], DOMAIN_BOX[0]), max(bounds[1], DOMAIN_BOX[1])
    east, north = min(bounds[2], DOMAIN_BOX[2]), min(bounds[3], DOMAIN_BOX[3])
    return (west, south, east, north) if west < east and south < north else None


def _plan_map(geometry: BaseGeometry, within: tuple[float, float, float, float]) -> _MapPlan:
    lats, lons = _axis(within[1], within[3]), _axis(within[0], within[2])
    template = xr.DataArray(
        np.zeros((lats.size, lons.size), dtype="uint8"), coords={"lat": lats, "lon": lons}, dims=("lat", "lon"),
    )
    masked = geometry_mask(template, geometry)
    mask = np.asarray(masked.values)
    rows, cols = np.nonzero(mask)
    cells = archive.nearest_cells(lats[rows], lons[cols])
    return _MapPlan(lats, lons, mask, cells, masked.attrs.get("region_type") == "boundary_cells")


async def _footprint(call: Call[GetMapParams]) -> tuple[AreaFacts, BaseGeometry]:
    if call.params.area is None:
        return AreaFacts(id="", name=CHART_AREA, bounds=CHART_BOX, wording=None, region_type=None), box(*CHART_BOX)
    facts = area_facts(call.handle("area"), call=call)
    try:
        geometry: BaseGeometry = shape(await area_geometry(call, "area"))
        if not geometry.is_valid:
            geometry = make_valid(geometry)
    except (ValueError, TypeError, AttributeError, KeyError):
        raise failures.failure(BAD_AREA, name=_name(call)) from None
    if geometry.is_empty:
        raise failures.failure(BAD_AREA, name=_name(call))
    return facts, geometry


def _too_large(call: Call[Any], rule: tuple[FailureCategory, str], hours: int, allowed: int) -> None:
    if hours > allowed:
        raise failures.failure(rule, name=_name(call), hours=str(hours), allowed=str(max(allowed, 1)))


def _grid(variable: str, plan: _MapPlan, hours: Sequence[datetime.datetime], data: np.ndarray) -> xr.Dataset:
    """The grid layout, with the cadence a map needs to play its hours as frames."""
    field = np.full((len(hours), *plan.mask.shape), np.nan, dtype="float32")
    field[:, plan.mask] = data
    times = np.array([hour.replace(tzinfo=None) for hour in hours], dtype="datetime64[ns]")
    return xr.Dataset(
        {variable: (("time", "lat", "lon"), field, {"units": VARIABLES[variable].unit, "cadence": "hourly"})},
        coords={"time": times, "lat": plan.lats, "lon": plan.lons},
    )


async def _get_map(call: Call[GetMapParams], *, transport: httpx.AsyncBaseTransport | None) -> CapabilityResult:
    variable = call.params.variable
    known = VARIABLES[variable]
    hours, disclosed = _hours(call, MAX_MAP_HOURS)
    if variable in CIRCULAR and len(hours) > 1:
        raise failures.failure(ONE_HOUR_DIRECTION, name=_name(call))
    facts, geometry = await _footprint(call)
    within = _clipped(facts.bounds)
    if within is None:
        raise failures.failure(OUTSIDE, name=_name(call), what="the area is")
    plan = await call.compute(_plan_map, geometry, within)
    inside = plan.cells.inside
    if not inside.any():
        raise failures.failure(OUTSIDE, name=_name(call), what="the area is")
    per_hour = len(plan.cells.chunks()) * len(archive.FIELDS[variable])
    _too_large(call, TOO_LARGE, len(hours), min(MAX_MAP_VALUES // plan.mask.size, MAX_CHUNKS // per_hour))

    call.progress(f"Reading {counted(len(hours), 'hour')} of HRRR {known.name.lower()}")
    read, lineage = await _read(call, hours, plan.cells, transport)
    # An hour with cells missing would shift the area's mean, so it is kept only when whole.
    held = read.present[:, inside].all(axis=1)
    partial = read.present.any(axis=1) & ~held
    if not held.any():
        return _no_data(call, hours, facts.name, int(partial.sum()))

    kept = [hour for hour, ok in zip(hours, held, strict=True) if ok]
    data = read.data[held]
    grid = await call.compute(_grid, variable, plan, kept, data)
    period = _hours_text(kept)
    region_cells = int(plan.mask.sum())
    record = await call.mint(
        "grid", grid,
        Descriptor(
            summary=f"{PRODUCT} {known.name.lower()} over {facts.label or facts.name}, {period} UTC"[:500],
            quantity=variable, unit=known.unit, product=PRODUCT, region=facts.region() if facts.id else {"name": facts.name, "bounds": list(facts.bounds)},
            period=Period(start=_stamp(kept[0]), end=_stamp(kept[-1])),
            masking={
                "variable": variable, "region": "boundary_cells" if plan.boundary else "geometry", "region_cells": region_cells,
            },
        ),
        parameters={**call.recorded, "lineage": lineage},
    )
    disclosures = [MODEL, REGRIDDED, *_value_lines(variable, read), *disclosed, *_missing_lines(call, hours, held, partial)]
    if clipped := _outside_line(facts, geometry, plan):
        disclosures.append(clipped)
    if plan.boundary:
        disclosures.append(SMALL_AREA)
    weights = np.cos(np.radians(plan.cells.lat))
    summary: dict[str, JsonValue] = {
        "variable": variable, "hours": len(kept), "hours_requested": len(hours), "first": _stamp(kept[0]), "last": _stamp(kept[-1]),
        "cells": region_cells, **_range(data, variable, weights),
    }
    return call.done(
        record, summary=summary, disclosures=tuple(disclosures),
        values={"variable_name": known.name, "area_name": facts.name, "period_text": f"{period} UTC", "lineage": lineage},
    )


def _outside_line(facts: AreaFacts, geometry: BaseGeometry, plan: _MapPlan) -> str | None:
    """How much of the area the domain leaves out, when it is worth saying."""
    west, south, east, north = _clipped(facts.bounds) or facts.bounds
    clipped = geometry.intersection(shape({
        "type": "Polygon",
        "coordinates": [[(west, south), (east, south), (east, north), (west, north), (west, south)]],
    }))
    covered = float(plan.cells.inside.mean()) * (clipped.area / geometry.area if geometry.area else 1.0)
    outside = 1.0 - covered
    if outside < 1e-6:
        return None
    return PARTLY_OUTSIDE.format(percent="Less than 1%" if outside < 0.01 else f"About {outside:.0%}")


# point_series


@dataclass(frozen=True)
class _Places:
    names: list[str]
    lat: np.ndarray
    lon: np.ndarray
    region: JsonValue
    disclosures: list[str]


def _named(location: Location) -> str:
    return location.name or f"{location.lat:.4f}, {location.lon:.4f}"


async def _places(call: Call[PointSeriesParams]) -> _Places:
    p = call.params
    disclosures: list[str] = []
    found: dict[str, tuple[float, float]] = {}
    if p.locations is not None:
        for location in p.locations:
            name, at = _named(location), (location.lat, location.lon)
            # Two places given one name are told apart by their coordinates.
            if found.get(name, at) != at:
                name = f"{name} ({location.lat:.4f}, {location.lon:.4f})"
            found[name] = at
        source: HandleRecord | None = None
    else:
        source = call.handle("points")
        frame = await call.open("points")
        for row in frame.to_dict("records"):
            name, lat, lon = str(row.get("id") or "").strip(), number(row.get("lat")), number(row.get("lon"))
            if name and lat is not None and lon is not None:
                found.setdefault(name, (lat, lon))
        if not found:
            raise failures.failure(NO_POINTS, name=_name(call))
        if len(found) > MAX_POINTS:
            disclosures.append(FIRST_POINTS.format(n=len(found), limit=MAX_POINTS))
            found = dict(list(found.items())[:MAX_POINTS])
    lats, lons = (np.array([at[axis] for at in found.values()], dtype="float64") for axis in (0, 1))
    return _Places(list(found), lats, lons, _region(call, found, source), disclosures)


def _region(call: Call[PointSeriesParams], found: dict[str, tuple[float, float]], source: HandleRecord | None) -> JsonValue:
    if source is not None:
        return monitors_region(list(found), source)
    given = call.params.locations or []
    if len(found) == 1:
        [at] = found.values()
        region: dict[str, JsonValue] = {"point": list(at)}
        if given[0].name:
            region["name"] = given[0].name
        return region
    return {"points": [list(at) for at in found.values()]}


async def _point_series(call: Call[PointSeriesParams], *, transport: httpx.AsyncBaseTransport | None) -> CapabilityResult:
    variable = call.params.variable
    known = VARIABLES[variable]
    hours, disclosed = _hours(call, MAX_SERIES_HOURS)
    places = await _places(call)
    cells = archive.nearest_cells(places.lat, places.lon)
    inside = cells.inside
    if not inside.any():
        what = "the place is" if len(places.names) == 1 else "the places are"
        raise failures.failure(OUTSIDE, name=_name(call), what=what)
    per_hour = len(cells.chunks()) * len(archive.FIELDS[variable])
    _too_large(call, TOO_MANY_CHUNKS, len(hours), MAX_CHUNKS // per_hour)

    call.progress(f"Reading {counted(len(hours), 'hour')} of HRRR {known.name.lower()}")
    read, lineage = await _read(call, hours, cells, transport)
    finite = np.isfinite(read.data)
    held = read.present.any(axis=1)
    where = counted(len(places.names), "place")
    if not finite.any():
        return _no_data(call, hours, where)

    at_hour, at_place = np.nonzero(finite)
    frame = series_frame(pd.DataFrame({
        "time": pd.DatetimeIndex(hours)[at_hour], "value": read.data[at_hour, at_place],
        "series": np.array(places.names, dtype=object)[at_place],
    }))
    kept = [hour for hour, ok in zip(hours, held, strict=True) if ok]
    period = _hours_text(kept)
    distances = cells.distances_km()
    lat, lon = cells.centres()
    shown = finite.any(axis=0)
    listed: list[JsonValue] = [
        {
            "series": name, "cell_lat": round(float(lat[i]), 4), "cell_lon": round(float(lon[i]), 4),
            "distance_km": round(float(distances[i]), 2), "hours": int(finite[:, i].sum()),
            **_range(read.data[:, i], variable),
        }
        for i, name in enumerate(places.names) if shown[i]
    ]
    record = await call.mint(
        "series", frame,
        Descriptor(
            summary=f"{PRODUCT} hourly {known.name.lower()} at {counted(int(shown.sum()), 'place')}, {period} UTC",
            quantity=variable, unit=known.unit, product=PRODUCT, region=places.region,
            period=Period(start=_stamp(kept[0]), end=_stamp(kept[-1])),
        ),
        parameters={**call.recorded, "lineage": lineage},
    )
    near, far = f"{distances[shown].min():.1f}", f"{distances[shown].max():.1f}"
    disclosures = [
        MODEL, NEAREST.format(distance=near if near == far else f"{near} to {far}"),
        *_value_lines(variable, read), *places.disclosures, *disclosed, *_missing_lines(call, hours, held),
    ]
    if not inside.all():
        disclosures.append(POINTS_OUTSIDE.format(names="; ".join(n for n, ok in zip(places.names, inside, strict=True) if not ok)))
    if (inside & ~shown).any():
        disclosures.append(NO_LINE.format(names="; ".join(n for n, a, b in zip(places.names, inside, shown, strict=True) if a and not b)))
    lacking = (~read.present[held]).sum(axis=0)
    short = [f"{name} ({counted(int(n), 'hour')})" for name, n, ok in zip(places.names, lacking, shown, strict=True) if ok and n]
    if short:
        disclosures.append(PLACES_MISSING.format(places="; ".join(short)))
    if calm := int((read.present & ~finite).sum()):
        disclosures.append(CALM.format(n=calm))
    summary: dict[str, JsonValue] = {
        "variable": variable, "lines": int(shown.sum()), "hours": len(kept), "hours_requested": len(hours),
        "first": _stamp(kept[0]), "last": _stamp(kept[-1]), "places": listed,
    }
    return call.done(
        record, summary=summary, disclosures=tuple(disclosures),
        values={"variable_name": known.name, "period_text": f"{period} UTC", "lineage": lineage},
    )


def make_capabilities(transport: httpx.AsyncBaseTransport | None = None) -> tuple[Capability[Any], ...]:
    """The capabilities, reading the archive through ``transport`` (tests serve it without a network)."""
    return (
        Capability(
            name="sources.hrrr.get_map",
            description="Hourly weather maps over an area from NOAA's HRRR 3 km model analyses, as a grid with a time axis.",
            params=GetMapParams,
            output_kind="grid",
            label="Retrieving HRRR weather",
            method=(
                "{variable_name} from {summary.hours} hourly NOAA HRRR model analyses ({period_text}) was resampled by "
                "nearest neighbour to a 0.03 degree grid and masked to {area_name}."
            ),
            retrieves=True,
            retry_safe=True,
            run=partial(_get_map, transport=transport),
        ),
        Capability(
            name="sources.hrrr.point_series",
            description="Hourly weather at places or monitors from the nearest cell of NOAA's HRRR 3 km model analyses, as a series.",
            params=PointSeriesParams,
            output_kind="series",
            label="Retrieving HRRR weather",
            method=(
                "{variable_name} from {summary.hours} hourly NOAA HRRR model analyses ({period_text}) was read at the "
                "nearest 3 km cell to each of {summary.lines} place(s)."
            ),
            retrieves=True,
            retry_safe=True,
            run=partial(_point_series, transport=transport),
        ),
    )


CAPABILITIES: tuple[Capability[Any], ...] = make_capabilities()
get_map, point_series = CAPABILITIES
