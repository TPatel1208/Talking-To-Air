"""Hourly weather measured at AirNow air quality monitors.

Both capabilities read AirNow's public files through the shared file store and
need no connector. Handles have the shapes of the AirNow pollutant ones, with
the same monitor ids.
"""
from __future__ import annotations

import asyncio
import datetime
import hashlib
from collections.abc import Callable, Sequence
from functools import partial
from typing import Annotated, Any, Literal, Self, cast

import pandas as pd
from pydantic import Field, JsonValue, model_validator

from tta_backend.domain.monitors.airnow import site_id
from tta_backend.domain.monitors.airnow_files import (
    AirNowFileStore,
    AirNowFileUnavailable,
    AirNowHourlyNotPublished,
    FileResult,
    HourlyRow,
    Provenance,
    SiteRow,
    default_store,
)
from tta_backend.domain.weather.airnow import PARAMETERS, RESULTANT, in_shared_unit, plausible
from tta_backend.domain.weather.variables import CIRCULAR, VARIABLES, WeatherSource
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.capabilities.sources.airnow import (
    FILE_UNAVAILABLE,
    PRELIMINARY,
    SEARCH_DEGREES,
    SKIPPED_ROWS,
    MonitorId,
    ReadingsParams,
    _files,
    _http_date,
    _km,
    _period_text,
    _Place,
    _site_list,
    _stale_sites,
    _stats,
    _target,
    _Target,
    _temporary_line,
    _where,
)
from tta_backend.harness.capabilities.sources.monitor_choice import area_choice
from tta_backend.harness.handles.model import Descriptor, Period
from tta_backend.harness.trace import FailureCategory

_F = FailureCategory

# Apart from AirNow's pollutant data, so each gets its own notes.
PRODUCT = "AirNow weather"

# The longest period one call reads: 72 files of about 0.7 MB each, one per hour.
MAX_DAYS = 3
_CONCURRENT_FILES = 4

SITING = (
    "AirNow's site list and hourly files give no sensor height, siting or instrument for weather readings, so how "
    "they compare with an airport weather station is unknown."
)
RESULTANT_NOTE = (
    "Monitors {ids} report only AirNow's {parameter}, which was used; AirNow's file documentation does not define "
    "it, and it is read as the resultant (vector-averaged) wind{converted}."
)
UNITS_LEFT_OUT = "{n} values in a unit that could not be converted to {unit} were left out."
IMPLAUSIBLE = "{n} values outside the physically possible range, such as AirNow's fill values, were left out."
MISSING_HOURS = "AirNow has no hourly file yet, or none at all, for {n} of the {total} hours asked for."
NOT_YET = "Hours from {hour} UTC on have not been published yet."

FUTURE_DATES = (_F.BAD_INPUT, "{name} needs dates that are not in the future.")
TOO_MANY_DAYS = (
    _F.REQUEST_TOO_LARGE,
    "{name} covers at most 3 days, one AirNow file per hour; narrow the dates.",
)
UNKNOWN_MONITORS = (
    _F.BAD_INPUT,
    "{name}: none of the monitors is in AirNow's site list; find them with sources.airnow_weather.find.",
)

GROUP = Group(
    name="sources.airnow_weather",
    description="Hourly weather (wind, temperature, humidity, rain, solar) measured at AirNow air quality monitors.",
    notes=(
        "AirNow's public files carry weather measured at many air quality monitors: " + ", ".join(PARAMETERS)
        + ". No pressure, cloud cover or mixing height. Preliminary, not for regulatory use. No connector needed.\n"
        "find lists active monitors reporting one variable, for an area handle (those inside it first) or near a "
        "lat/lon point (nearest first), as points with their ids in values.monitor_ids. Ids are the same as "
        "sources.airnow.find's, so a pollutant monitor's id gives the weather at that same site if it measures it.\n"
        "Pass up to 10 ids, or the points handle, to hourly for one variable: a series with one line per monitor, "
        "in the variable's shared unit, UTC, each time marking the start of the measured hour. "
        f"A call covers at most {MAX_DAYS} days (one file per hour). Sensor height and siting are not published."
    ),
)

WEATHER_SOURCE = WeatherSource(
    group=GROUP.name,
    product=PRODUCT,
    kind="station measurements",
    variables=tuple(PARAMETERS),
    outputs="Monitor points, and hourly series.",
    coverage=(
        "Air quality monitors that have weather sensors, mainly in the US and Canada. Not every monitor has them, "
        "and dew point has very few sites."
    ),
    resolution="Point measurements, hourly.",
    record="At least 2014 onwards; monitors and variables change over time.",
    latency="About 1 to 2 hours. AirNow keeps revising an hour's values for about 2 days.",
    limits=f"At most 10 monitors and {MAX_DAYS} days per call.",
    access="open",
    caveats=(
        "Preliminary, not fully verified or validated. Sensor height and siting are not published. Some monitors "
        "report only a resultant (vector-averaged) wind."
    ),
)


class FindParams(_Place):
    variable: Literal[tuple(PARAMETERS)] = Field(description="Weather variable.")  # type: ignore[valid-type]
    limit: int = Field(default=10, ge=1, le=50)


class HourlyParams(Params):
    variable: Literal[tuple(PARAMETERS)] = Field(description="Weather variable.")  # type: ignore[valid-type]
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


StoreSource = Callable[[], AirNowFileStore]


def _label(variable: str) -> str:
    """The variable's name as it reads inside a sentence."""
    name = VARIABLES[variable].name
    return name[0].lower() + name[1:]


# find


async def _find(call: Call[FindParams], *, store: StoreSource) -> CapabilityResult:
    p = call.params
    variable = str(p.variable)
    wanted = PARAMETERS[variable]
    where = await _where(call)
    sites: FileResult[SiteRow] = await _site_list(call, store)
    west, south, east, north = where.box
    search = (west - SEARCH_DEGREES, south - SEARCH_DEGREES, east + SEARCH_DEGREES, north + SEARCH_DEGREES)

    nearby: dict[str, tuple[float, SiteRow]] = {}
    reports: dict[str, set[str]] = {}
    for row in sites.rows:
        if row.parameter not in wanted or not row.active:
            continue
        if not (search[1] <= row.lat <= search[3] and search[0] <= row.lon <= search[2]):
            continue
        reports.setdefault(row.site_id, set()).add(row.parameter)
        distance = _km(where.lat, where.lon, row.lat, row.lon)
        if row.site_id not in nearby or distance < nearby[row.site_id][0]:
            nearby[row.site_id] = (distance, row)
    name = _label(variable)
    if not nearby:
        reason = (
            f"AirNow's site list shows no active monitors reporting {name} in {where.label} or within "
            f"{SEARCH_DEGREES:g} degrees of it."
        )
        return CapabilityResult(status="insufficient_evidence", reason=reason)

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
            "variable": variable,
            "parameters": ",".join(sorted(reports[sid])),
            "monitor_type": row.monitor_type,
            "agency": row.agency,
            "gmt_offset": row.gmt_offset,
            "elevation_m": row.elevation,
            "distance_km": round(distance, 3),
            "inside_area": where.inside(row.lat, row.lon),
            "state": row.state or None,
            "county": row.county or None,
        }
        for sid, (distance, row) in chosen
    ]))
    inside = int(frame["inside_area"].sum())
    temporary = sum(row.temporary for _, (_, row) in chosen)
    place = "near the point, nearest first" if p.area is None else f"for {where.label}, those inside it first"
    record = await call.mint(
        "points", frame,
        Descriptor(
            summary=f"{counted(len(frame), 'AirNow monitor')} reporting {name} {place}",
            quantity=variable, product=PRODUCT, region=where.region,
        ),
    )
    disclosures = [PRELIMINARY, f"Monitors are those AirNow's site list shows as active and reporting {name}.", SITING]
    if p.area is not None and inside_found > inside:
        disclosures.append(
            f"{inside_found} monitors lie inside the area; the {inside} listed were chosen to spread across it, "
            "starting from the one nearest its centre."
        )
    if inside < len(frame):
        outside = len(frame) - inside
        disclosures.append(
            f"{outside} of the {len(frame)} monitors lie outside the search box." if p.area is None else
            f"{outside} of the {len(frame)} monitors lie outside the area's boundary; "
            "they are listed as nearby monitors with inside_area false."
        )
    disclosures.extend(_temporary_line(temporary))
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


# hourly


async def _read_hours(
    call: Call[HourlyParams], store: StoreSource, hours: Sequence[datetime.datetime],
) -> list[FileResult[HourlyRow]]:
    """The hours' files that AirNow has, a few at a time. The first that cannot
    be fetched fails the call, and no further file is asked for."""
    slots = asyncio.Semaphore(_CONCURRENT_FILES)
    failed: list[datetime.datetime] = []

    async def read(hour: datetime.datetime) -> FileResult[HourlyRow] | None:
        async with slots:
            if failed:
                return None
            try:
                return await store().hourly(hour)
            except AirNowHourlyNotPublished:
                return None
            except AirNowFileUnavailable:
                failed.append(hour)
                return None

    results = await asyncio.gather(*(read(hour) for hour in hours))
    if failed:
        raise failures.failure(
            FILE_UNAVAILABLE, name=call.capability.name, file=f"hourly file for {failed[0]:%Y-%m-%d %H:00} UTC",
        )
    return [result for result in results if result is not None]


def _lineage(results: Sequence[FileResult[HourlyRow]]) -> JsonValue:
    """The hourly files a read used, as one entry: the first and last URL, the
    newest Last-Modified, and one SHA-256 over each file's URL and SHA-256."""
    provenances: list[Provenance] = [r.provenance for r in results]
    digest = hashlib.sha256("\n".join(f"{p.source_url} {p.sha256}" for p in provenances).encode()).hexdigest()
    dated = [(when, p.last_modified) for p in provenances if (when := _http_date(p.last_modified)) is not None]
    return {
        "hourly_files": len(provenances),
        "first_url": provenances[0].source_url,
        "last_url": provenances[-1].source_url,
        "newest_last_modified": max(dated)[1] if dated else None,
        "sha256": digest,
    }


def _extract(
    results: Sequence[FileResult[HourlyRow]], variable: str, ids: dict[str, str], wanted: set[str],
) -> tuple[dict[str, dict[str, dict[datetime.datetime, float]]], int, int]:
    """Values by monitor, then AirNow parameter, then time, in the shared unit;
    with the counts left out for their unit and for being implausible."""
    parameters = PARAMETERS[variable]
    found: dict[str, dict[str, dict[datetime.datetime, float]]] = {}
    unconverted = implausible = 0
    for result in results:
        for row in result.rows:
            if row.parameter not in parameters:
                continue
            monitor = ids.get(row.aqsid) or site_id(row.aqsid)
            if monitor not in wanted:
                continue
            value = in_shared_unit(variable, row.unit, row.value)
            if value is None:
                unconverted += 1
            elif not plausible(variable, value):
                implausible += 1
            else:
                found.setdefault(monitor, {}).setdefault(row.parameter, {})[row.time] = round(value, 4)
    return found, unconverted, implausible


async def _hourly(call: Call[HourlyParams], *, store: StoreSource) -> CapabilityResult:
    p = call.params
    name = call.capability.name
    variable = str(p.variable)
    shared = VARIABLES[variable]
    if p.start > call.today:
        raise failures.failure(FUTURE_DATES, name=name)
    if (p.end - p.start).days + 1 > MAX_DAYS:
        raise failures.failure(TOO_MANY_DAYS, name=name)
    sites: FileResult[SiteRow] = await _site_list(call, store)
    # The AirNow pollutant helper reads only monitors and points, which both params have.
    target: _Target = await _target(cast("Call[ReadingsParams]", call), variable, sites)

    listed = {row.site_id for row in sites.rows}
    known = [m for m in target.monitors if m.id in listed]
    if not known:
        raise failures.failure(UNKNOWN_MONITORS, name=name)
    unknown = [m.id for m in target.monitors if m.id not in listed]
    if unknown:
        target.disclosures.append(f"Monitors not in AirNow's site list were left out: {', '.join(unknown)}.")
    target.monitors = known

    first = datetime.datetime.combine(p.start, datetime.time(0), tzinfo=datetime.UTC)
    hours = [first + datetime.timedelta(hours=n) for n in range(((p.end - p.start).days + 1) * 24)]
    # A file holds a whole hour, so only hours that have ended are asked for.
    current = call.env.context.clock.now().astimezone(datetime.UTC).replace(minute=0, second=0, microsecond=0)
    ended = [hour for hour in hours if hour < current]
    results = await _read_hours(call, store, ended)

    ids = {code: row.site_id for row in sites.rows for code in (row.aqsid, row.full_aqsid) if code}
    found, unconverted, implausible = _extract(results, variable, ids, set(target.ids))
    lines: list[dict[str, Any]] = []
    resultant: dict[str, list[str]] = {}
    for monitor in target.ids:
        # One parameter per line: the preferred one the monitor has.
        parameter = next((n for n in PARAMETERS[variable] if n in found.get(monitor, {})), None)
        if parameter is None:
            continue
        if parameter in RESULTANT:
            resultant.setdefault(parameter, []).append(monitor)
        lines.extend({"time": time, "value": value, "series": monitor}
                     for time, value in found[monitor][parameter].items())
    label = _label(variable)
    if not lines:
        reason = (
            f"AirNow's hourly files hold no usable {label} values for the requested monitors for "
            f"{_period_text(p.start, p.end)}."
        )
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    frame = series_frame(pd.DataFrame(lines))
    with_data = list(dict.fromkeys(frame["series"].astype(str)))
    disclosures = [
        *target.disclosures, PRELIMINARY,
        f"{shared.name} values are in {shared.unit}, hourly, stamped in UTC at the start of the measured hour.",
        SITING,
    ]
    for parameter, monitors in resultant.items():
        converted = ", converted from knots" if parameter == "RWS" else ""
        disclosures.append(RESULTANT_NOTE.format(ids=", ".join(monitors), parameter=parameter, converted=converted))
    missing = [m for m in target.ids if m not in with_data]
    if missing:
        disclosures.append(f"No {label} readings for monitors: {', '.join(missing)}.")
    if len(ended) < len(hours):
        disclosures.append(NOT_YET.format(hour=f"{current:%Y-%m-%d %H:00}"))
    if len(results) < len(ended):
        disclosures.append(MISSING_HOURS.format(n=len(ended) - len(results), total=len(ended)))
    if unconverted:
        disclosures.append(UNITS_LEFT_OUT.format(n=unconverted, unit=shared.unit))
    if implausible:
        disclosures.append(IMPLAUSIBLE.format(n=implausible))
    disclosures.extend(_temporary_line(target.temporary(with_data)))
    disclosures.extend(_stale_sites(sites))
    skipped = sum(result.skipped_rows for result in results)
    if skipped:
        disclosures.append(SKIPPED_ROWS.format(n=skipped, file="hourly files"))
    record = await call.mint(
        "series", frame,
        Descriptor(
            summary=f"AirNow hourly {label} at {counted(len(with_data), 'monitor')}, {_period_text(p.start, p.end)}",
            quantity=variable, unit=shared.unit, product=PRODUCT, region=target.region,
            period=Period(start=p.start.isoformat(), end=p.end.isoformat()),
        ),
    )
    times = frame["time"]
    # An angle has no ordinary minimum, maximum or mean.
    stats: dict[str, JsonValue] = {} if variable in CIRCULAR else _stats(frame["value"])
    return call.done(
        record,
        summary={
            "monitors": len(with_data),
            "values": len(frame),
            **stats,
            "period": {"start": times.min().isoformat(), "end": times.max().isoformat()},
        },
        values={"monitor_ids": with_data, "files": [*_files(sites.provenance), _lineage(results)]},
        disclosures=tuple(disclosures),
    )


def make_capabilities(store: AirNowFileStore | None = None) -> tuple[Capability[Any], ...]:
    """find and hourly, reading files from ``store`` (the process's default store when None)."""

    def files() -> AirNowFileStore:
        return store if store is not None else default_store()

    return (
        Capability(
            name="sources.airnow_weather.find",
            description=(
                "Find active AirNow monitors that measure a weather variable, in an area handle (those inside it "
                "first) or near a lat/lon point (nearest first)."
            ),
            params=FindParams,
            output_kind="points",
            label="Finding AirNow weather monitors",
            method="AirNow's site list was searched for active monitors reporting {variable}; {summary.monitors} were found.",
            retrieves=False,
            retry_safe=True,
            run=partial(_find, store=files),
        ),
        Capability(
            name="sources.airnow_weather.hourly",
            description=(
                "Hourly weather measured at AirNow monitors (preliminary, UTC): one variable for up to 10 monitors "
                "over up to 3 days, one series line per monitor."
            ),
            params=HourlyParams,
            output_kind="series",
            label="Reading AirNow weather readings",
            method="AirNow hourly {variable} from {start} to {end} was read for {summary.monitors} monitors.",
            retrieves=True,
            retry_safe=True,
            run=partial(_hourly, store=files),
        ),
    )


CAPABILITIES: tuple[Capability[Any], ...] = make_capabilities()
find, hourly = CAPABILITIES
