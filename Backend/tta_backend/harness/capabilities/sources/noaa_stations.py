"""Hourly weather measured at weather stations, from NOAA NCEI's GHCNh.

Both capabilities read NCEI's public station list, search index and
station-year files, and need no connector.
"""
from __future__ import annotations

import asyncio
import datetime
import hashlib
from collections.abc import Sequence
from functools import partial
from typing import Annotated, Any, Literal, Self

import httpx
import pandas as pd
from pydantic import Field, JsonValue, model_validator

from tta_backend.domain.weather.noaa_stations import (
    SEARCH_BATCH,
    STATION_ID,
    VARIABLE_KEYS,
    Extracted,
    Fetched,
    NoaaRequestFailed,
    NoaaStationClient,
    NoaaUnavailable,
    Station,
    YearRecord,
    extract,
    read_year,
)
from tta_backend.domain.weather.variables import CIRCULAR, VARIABLES, WeatherSource
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.capabilities.sources.airnow import SEARCH_DEGREES, _km, _period_text, _Place, _stats, _where
from tta_backend.harness.capabilities.sources.areas import monitors_region
from tta_backend.harness.capabilities.sources.monitor_choice import area_choice
from tta_backend.harness.handles.model import Descriptor, Period
from tta_backend.harness.trace import FailureCategory

_F = FailureCategory

PRODUCT = "NOAA NCEI hourly stations"

MAX_STATIONS = 10
MAX_DAYS = 3660
MAX_STATION_DAYS = 3660
MAX_FOUND = 20
# find asks NCEI about at most this many nearby stations.
MAX_CHECKED = 30
_CONCURRENT_FILES = 4
# The search index lags, so a record ending this close to today is taken to be running.
_RUNNING_DAYS = 45
_DELAY_DAYS = 5
_MAX_LISTED = 5
# A station with values for less than this share of the period is named.
_WELL_COVERED = 0.9
# Overall time limits, in seconds: hourly's grows with the station-year files it reads.
FIND_DEADLINE_SECONDS = 90.0
BASE_DEADLINE_SECONDS = 60.0
FILE_DEADLINE_SECONDS = 5.0
MAX_DEADLINE_SECONDS = 180.0

SOURCE_NOTE = (
    "Values are station measurements from NOAA NCEI's GHCNh, in {unit}, at their observation times in UTC, often "
    "a few minutes before the hour."
)
REPORTS_NOTE = (
    "At most one report per clock hour is used, a routine one (usually METAR) where there is one; special reports are not."
)
RH_NOTE = "Relative humidity is computed from each report's air temperature and dew point (Magnus formula)."
PRECIPITATION_NOTE = (
    "Only 1-hour amounts are used, not 3, 6 or 24-hour totals; a METAR amount is for the hour ending at its time. "
    "An hour with no value is unknown, not zero."
)
CALM_NOTE = "Calm hours, with speed 0 and no direction: {n}."
VARIABLE_WIND_NOTE = (
    "Hours with wind but no direction, such as variable winds: {n}. They have no value here, and "
    "operations.mean_wind leaves them out of its mean speed too."
)
FILLED_NOTE = (
    "Hours set to 0 mm because the station's raw US METAR (AO2, no PNO) omits the hourly precipitation group, "
    "which FMH-1 says means none fell: {n}."
)
PARTIAL_NOTE = (
    "Some hours have no amount, so a mean over the hours present is not a mean over the period, here or in later "
    "operations and charts; it can be far too high."
)
SHORT_NOTE = "Under 90% of the {hours} hours asked for have a value at: {listed}."
TRACE_NOTE = "Hours with a trace of precipitation, kept as 0 mm: {n}."
FLAGGED_NOTE = "Values left out because quality checks mark them suspect or erroneous: {n}."
UNCHECKED_NOTE = "Values carrying no quality code from their source, common in recent data: {n}."
OTHER_REPORTS_NOTE = (
    "Hours taken from a report other than a routine METAR, such as a synoptic or precipitation-network one: {n}."
)
NO_FILE_NOTE = "NCEI has no file for: {listed}."
NO_DATA_NOTE = "No values for stations: {listed}."
NEWEST_NOTE = "Newest values returned, UTC: {listed}. NCEI's station data run about 2 to 3 days behind."
UNKNOWN_NOTE = "Stations not in NCEI's GHCNh station list were left out: {listed}."
RECORD_NOTE = (
    "record_start, record_end and variables come from NCEI's search index, which lags by some days and does not "
    "show gaps within a year."
)

FUTURE_DATES = (_F.BAD_INPUT, "{name} needs dates that are not in the future.")
TOO_MANY_STATIONS = (_F.REQUEST_TOO_LARGE, "{name} takes at most 10 stations; name fewer stations.")
TOO_LONG = (
    _F.REQUEST_TOO_LARGE,
    "{name} covers at most 3660 station-days per call (stations times days); use fewer stations or narrow the dates.",
)
NO_STATION_IDS = (_F.BAD_INPUT, "{name}: the points handle lists no station ids.")
UNKNOWN_STATIONS = (
    _F.BAD_INPUT,
    "{name}: none of the ids is in NCEI's GHCNh station list; find stations with sources.noaa_stations.find.",
)
UNAVAILABLE = (_F.SOURCE_UNAVAILABLE, "{name} could not reach NOAA NCEI, which is temporarily unavailable; try again later.")
TOO_SLOW = (
    _F.SOURCE_UNAVAILABLE,
    "{name} did not finish in time because NOAA NCEI is answering slowly; try again, or ask for fewer stations "
    "or a shorter period.",
)
UNREADABLE = (_F.SOURCE_UNAVAILABLE, "{name} got a reply from NOAA NCEI that it could not use; try again later.")

GROUP = Group(
    name="sources.noaa_stations",
    description="Hourly weather measured at NOAA airport and other stations.",
    notes=(
        "Measured hourly weather at weather stations, mostly airports, worldwide, from NOAA NCEI's GHCNh: "
        + ", ".join(VARIABLE_KEYS)
        + ". No cloud cover, solar radiation or mixing height. No connector needed. Data run about 2 to 3 days behind.\n"
        "find lists stations for an area handle (those inside it first) or near a lat/lon point (nearest first), "
        "as points with ids in values.station_ids, each with its distance, record dates and the variables it has "
        "reported. Give start and end to list only stations with records in those dates.\n"
        f"Pass ids (up to {MAX_STATIONS}), or the points handle, to hourly for one variable: a series with one line "
        "per station, at most one value per clock hour, at its observation time in UTC (such as 00:51); an airport "
        "(METAR) 1-hour precipitation amount is for the hour ending at its time; for other stations that is unconfirmed. "
        f"A call covers at most {MAX_STATION_DAYS} station-days, such as one station for 10 years or 10 stations "
        "for a year."
    ),
)

WEATHER_SOURCE = WeatherSource(
    group=GROUP.name,
    product=PRODUCT,
    kind="station measurements",
    variables=VARIABLE_KEYS,
    outputs="Station points, and hourly series.",
    coverage=(
        "Land weather stations worldwide, densest in the US and Europe. Variables, hours and years differ by "
        "station; many are closed."
    ),
    resolution="Point measurements, hourly (some stations only every 3 or 6 hours), at their observation times.",
    record="Decades at many airports (Newark from 1931); varies by station.",
    latency="About 2 to 3 days.",
    limits=(
        f"At most {MAX_STATIONS} stations and {MAX_STATION_DAYS} station-days per call."
    ),
    access="open",
    caveats=(
        "Recent months have had fewer quality checks. Precipitation is missing at many stations and in many hours. "
        "A station measures one spot, often an airport."
    ),
)

StationId = Annotated[str, Field(pattern=STATION_ID)]


class FindParams(_Place):
    start: datetime.date | None = Field(default=None, description="List only stations with records from this date on.")
    end: datetime.date | None = Field(default=None, description="List only stations with records up to this date.")
    limit: int = Field(default=10, ge=1, le=MAX_FOUND)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("start must be on or before end")
        return self


class HourlyParams(Params):
    variable: Literal[VARIABLE_KEYS] = Field(description="Weather variable.")  # type: ignore[valid-type]
    start: datetime.date
    end: datetime.date
    stations: list[StationId] | None = Field(default=None, min_length=1)
    points: Annotated[str | None, handle_param("points")] = None

    @model_validator(mode="after")
    def _checked(self) -> Self:
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        if (self.stations is None) == (self.points is None):
            raise ValueError("give stations or points, not both")
        return self


def _label(variable: str) -> str:
    """The variable's name as it reads inside a sentence."""
    name = VARIABLES[variable].name
    return name[0].lower() + name[1:]


def _listed(items: Sequence[str]) -> str:
    more = f" and {len(items) - _MAX_LISTED} more" if len(items) > _MAX_LISTED else ""
    return ", ".join(items[:_MAX_LISTED]) + more


def _lineage(reply: Fetched) -> dict[str, JsonValue]:
    return {"source_url": reply.url, "last_modified": reply.last_modified, "sha256": reply.sha256}


async def _station_list(call: Call[Any], client: NoaaStationClient) -> tuple[Fetched, dict[str, Station]]:
    try:
        return await client.stations()
    except NoaaUnavailable:
        raise failures.failure(UNAVAILABLE, name=call.capability.name) from None
    except NoaaRequestFailed:
        raise failures.failure(UNREADABLE, name=call.capability.name) from None


# find


def _overlapping(
    records: Sequence[YearRecord], start: datetime.date | None, end: datetime.date | None, today: datetime.date,
) -> list[YearRecord]:
    found = []
    for record in records:
        running = (today - record.end).days <= _RUNNING_DAYS
        last = today if running else record.end
        if (start is None or last >= start) and (end is None or record.start <= end):
            found.append(record)
    return found


async def _find(call: Call[FindParams], *, client: NoaaStationClient) -> CapabilityResult:
    p = call.params
    name = call.capability.name
    if p.start is not None and p.start > call.today:
        raise failures.failure(FUTURE_DATES, name=name)
    where = await _where(call)
    try:
        async with asyncio.timeout(FIND_DEADLINE_SECONDS):
            return await _search(call, client, where)
    except TimeoutError:
        raise failures.failure(TOO_SLOW, name=name) from None


async def _search(call: Call[FindParams], client: NoaaStationClient, where: Any) -> CapabilityResult:
    p = call.params
    name = call.capability.name
    listing, stations = await _station_list(call, client)
    west, south, east, north = where.box
    ranked = sorted(
        (
            (station.id, (_km(where.lat, where.lon, station.lat, station.lon), station))
            for station in stations.values()
            if south - SEARCH_DEGREES <= station.lat <= north + SEARCH_DEGREES
            and west - SEARCH_DEGREES <= station.lon <= east + SEARCH_DEGREES
        ),
        key=lambda item: (item[1][0], item[0]),
    )
    if not ranked:
        reason = f"NCEI lists no weather stations in {where.label} or within {SEARCH_DEGREES:g} degrees of it."
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    def coords(item: tuple[str, tuple[float, Station]]) -> tuple[float, float]:
        return item[1][1].lat, item[1][1].lon

    if where.footprint is None:
        pool = ranked[:MAX_CHECKED]
    else:
        # Spread across the area first, then the rest, so filtering by record still leaves a spread.
        first = area_choice(ranked, p.limit, geometry=where.footprint, inside=where.inside, coords=coords)
        taken = {sid for sid, _ in first}
        rest = [item for item in ranked if item[0] not in taken]
        pool = [*first, *rest][:MAX_CHECKED]

    matched: list[tuple[str, tuple[float, Station], list[YearRecord]]] = []
    urls: list[str] = []
    checked = 0
    for begin in range(0, len(pool), SEARCH_BATCH):
        batch = pool[begin:begin + SEARCH_BATCH]
        try:
            url, records = await client.records([sid for sid, _ in batch])
        except NoaaUnavailable:
            raise failures.failure(UNAVAILABLE, name=name) from None
        except NoaaRequestFailed:
            raise failures.failure(UNREADABLE, name=name) from None
        urls.append(url)
        checked += len(batch)
        for sid, item in batch:
            spans = records.get(sid, [])
            if _overlapping(spans, p.start, p.end, call.today):
                matched.append((sid, item, spans))
        if len(matched) >= p.limit:
            break
    matched = matched[: p.limit]
    dated = p.start is not None or p.end is not None
    if not matched:
        reason = (
            f"None of the {checked} stations checked nearest {where.label} has records"
            + (" in the dates asked for." if dated else " in NCEI's search index.")
        )
        return CapabilityResult(status="insufficient_evidence", reason=reason)

    matched.sort(key=lambda item: (not where.inside(item[1][1].lat, item[1][1].lon), item[1][0], item[0]))
    rows = []
    for sid, (distance, station), spans in matched:
        shown = _overlapping(spans, p.start, p.end, call.today)
        rows.append({
            "id": sid,
            "name": station.name,
            "lat": station.lat,
            "lon": station.lon,
            "distance_km": round(distance, 3),
            "inside_area": where.inside(station.lat, station.lon),
            "record_start": min(s.start for s in spans).isoformat(),
            "record_end": max(s.end for s in spans).isoformat(),
            "variables": ",".join(sorted(frozenset().union(*(s.variables for s in shown)))),
            "elevation_m": station.elevation_m,
            "state": station.state or None,
        })
    frame = points_frame(pd.DataFrame(rows))
    inside = int(frame["inside_area"].sum())
    place = "near the point, nearest first" if p.area is None else f"for {where.label}, those inside it first"
    record = await call.mint(
        "points", frame,
        Descriptor(
            summary=f"{counted(len(frame), 'NOAA weather station')} {place}",
            quantity="weather station locations", product=PRODUCT, region=where.region,
        ),
    )
    disclosures = [RECORD_NOTE]
    if inside < len(frame):
        outside = len(frame) - inside
        disclosures.append(
            f"{outside} of the {len(frame)} stations lie outside the search box." if p.area is None else
            f"{outside} of the {len(frame)} stations lie outside the area's boundary; "
            "they are listed as nearby stations with inside_area false."
        )
    if len(matched) < p.limit and checked < len(ranked):
        disclosures.append(f"Only the {checked} stations first in line were checked for records.")
    return call.done(
        record,
        summary={
            "stations": len(frame),
            "inside": inside,
            "checked": checked,
            "nearest_km": float(frame["distance_km"].min()),
            "farthest_km": float(frame["distance_km"].max()),
        },
        values={
            "station_ids": list(frame["id"].astype(str)),
            "files": [_lineage(listing), {"search_url": urls[0], "search_requests": len(urls)}],
        },
        disclosures=tuple(disclosures),
    )


# hourly


async def _requested(call: Call[HourlyParams]) -> list[str]:
    p = call.params
    name = call.capability.name
    if p.stations is not None:
        ids = list(dict.fromkeys(p.stations))
    else:
        frame = await call.open("points")
        ids = list(dict.fromkeys(s for s in (str(v).strip() for v in frame["id"].dropna()) if s))
        if not ids:
            raise failures.failure(NO_STATION_IDS, name=name)
    if len(ids) > MAX_STATIONS:
        raise failures.failure(TOO_MANY_STATIONS, name=name)
    return ids


async def _read(
    call: Call[HourlyParams], client: NoaaStationClient, ids: Sequence[str], years: Sequence[int],
) -> tuple[dict[str, Extracted], list[Fetched], dict[str, list[int]]]:
    """Each station's values, the files read, and the years NCEI has no file for."""
    p = call.params
    name = call.capability.name
    gate = asyncio.Semaphore(_CONCURRENT_FILES)

    async def fetch(station: str, year: int) -> tuple[Fetched | None, pd.DataFrame | None]:
        async with gate:
            reply = await client.year_file(station, year, current=year >= call.today.year - 1)
            if reply is None:
                return None, None
            return reply, await call.compute(read_year, reply.content, [p.variable])

    tasks = [asyncio.create_task(fetch(station, year)) for station in ids for year in years]
    try:
        replies = await asyncio.gather(*tasks)
    except NoaaUnavailable:
        raise failures.failure(UNAVAILABLE, name=name) from None
    except NoaaRequestFailed:
        raise failures.failure(UNREADABLE, name=name) from None
    finally:
        # A failure or the deadline stops the reads still waiting.
        for task in tasks:
            task.cancel()

    found: dict[str, Extracted] = {}
    used: list[Fetched] = []
    missing: dict[str, list[int]] = {}
    for index, station in enumerate(ids):
        frames = []
        for year, (reply, rows) in zip(years, replies[index * len(years):(index + 1) * len(years)], strict=True):
            if reply is None or rows is None:
                missing.setdefault(station, []).append(year)
                continue
            used.append(reply)
            # Only the asked days, so what is left out is counted over them alone.
            day = rows["DATE"].astype("string").str[:10]
            frames.append(rows[(day >= p.start.isoformat()) & (day <= p.end.isoformat())])
        if frames:
            found[station] = await call.compute(extract, pd.concat(frames, ignore_index=True), p.variable)
    return found, used, missing


def _data_lineage(used: Sequence[Fetched]) -> dict[str, JsonValue]:
    """The station-year files as one entry: the first and last URL, and one SHA-256 over them all."""
    digest = hashlib.sha256("\n".join(f"{f.url} {f.sha256}" for f in used).encode()).hexdigest()
    return {"data_files": len(used), "first_url": used[0].url, "last_url": used[-1].url, "sha256": digest}


async def _hourly(call: Call[HourlyParams], *, client: NoaaStationClient) -> CapabilityResult:
    p = call.params
    name = call.capability.name
    variable = str(p.variable)
    shared = VARIABLES[variable]
    if p.start > call.today:
        raise failures.failure(FUTURE_DATES, name=name)
    ids = await _requested(call)
    last = min(p.end, call.today)
    days = (last - p.start).days + 1
    if days > MAX_DAYS or days * len(ids) > MAX_STATION_DAYS:
        raise failures.failure(TOO_LONG, name=name)
    years = list(range(p.start.year, last.year + 1))
    deadline = min(MAX_DEADLINE_SECONDS, BASE_DEADLINE_SECONDS + FILE_DEADLINE_SECONDS * len(ids) * len(years))
    try:
        async with asyncio.timeout(deadline):
            listing, stations = await _station_list(call, client)
            known = [i for i in ids if i in stations]
            if not known:
                raise failures.failure(UNKNOWN_STATIONS, name=name)
            found, used, missing = await _read(call, client, known, years)
    except TimeoutError:
        raise failures.failure(TOO_SLOW, name=name) from None

    frames = [e.frame.assign(series=station) for station, e in found.items() if not e.frame.empty]
    label = _label(variable)
    period = _period_text(p.start, p.end)
    if not frames:
        reason = f"NCEI's station files hold no usable {label} values for the requested stations for {period}."
        return CapabilityResult(status="insufficient_evidence", reason=reason)
    frame = series_frame(pd.concat(frames, ignore_index=True))
    with_data = list(dict.fromkeys(frame["series"].astype(str)))

    def total(field: str) -> int:
        return sum(getattr(e, field) for e in found.values())

    disclosures = [SOURCE_NOTE.format(unit=shared.unit), REPORTS_NOTE]
    if variable == "relative_humidity":
        disclosures.append(RH_NOTE)
    if variable == "precipitation":
        disclosures.append(PRECIPITATION_NOTE)
    # Clock hours of the period that have started.
    now = call.env.context.clock.now().astimezone(datetime.UTC)
    first_hour = datetime.datetime.combine(p.start, datetime.time(0), tzinfo=datetime.UTC)
    after = min(datetime.datetime.combine(p.end, datetime.time(0), tzinfo=datetime.UTC) + datetime.timedelta(days=1), now)
    expected = max(1, int((after - first_hour).total_seconds() // 3600))
    lines = {station: rows for station, rows in frame.groupby(frame["series"].astype(str), sort=False)}
    hours = {station: len(lines.get(station, ())) for station in known}
    partial_hours = any(n < expected for n in hours.values())
    if variable == "precipitation" and partial_hours:
        disclosures.append(PARTIAL_NOTE)
    counts = [
        (CALM_NOTE, total("calm") if variable.startswith("wind_") else 0),
        (VARIABLE_WIND_NOTE, total("variable_wind")),
        (TRACE_NOTE, total("trace")),
        (FLAGGED_NOTE, total("flagged")),
        (FILLED_NOTE, total("filled")),
        (UNCHECKED_NOTE, total("unchecked")),
        (OTHER_REPORTS_NOTE, total("not_routine")),
    ]
    disclosures.extend(note.format(n=n) for note, n in counts if n)
    unknown = [i for i in ids if i not in stations]
    if unknown:
        disclosures.append(UNKNOWN_NOTE.format(listed=_listed(unknown)))
    if missing:
        gaps = [
            f"{station} {y[0]}" if len(y) == 1 else f"{station} {len(y)} years from {y[0]} to {y[-1]}"
            for station, y in missing.items()
        ]
        disclosures.append(NO_FILE_NOTE.format(listed=_listed(gaps)))
    without = [i for i in known if i not in with_data]
    if without:
        disclosures.append(NO_DATA_NOTE.format(listed=_listed(without)))
    times = frame["time"]
    # Calm and variable hours have no direction but were reported.
    short = [
        f"{station} ({n} hours)" for station, n in hours.items()
        if station in lines and variable != "wind_direction" and n < _WELL_COVERED * expected
    ]
    if short:
        disclosures.append(SHORT_NOTE.format(hours=expected, listed=_listed(short)))
    # Only a period reaching the last few days is short because of the delay.
    if (call.today - last).days <= _DELAY_DAYS:
        behind = [
            f"{station} {rows['time'].max():%m-%d %H:%M}" for station, rows in lines.items()
            if rows["time"].max().date() < last
        ]
        if behind:
            disclosures.append(NEWEST_NOTE.format(listed=_listed(behind)))
    # What the data covers, which may be less than was asked for.
    covered = (times.min().date(), times.max().date())

    source = None if p.points is None else call.handle("points")
    record = await call.mint(
        "series", frame,
        Descriptor(
            summary=(
                f"NOAA station hourly {label} at {counted(len(with_data), 'station')}, {_period_text(*covered)}"
            ),
            quantity=variable, unit=shared.unit, product=PRODUCT, region=monitors_region(with_data, source),
            period=Period(start=covered[0].isoformat(), end=covered[1].isoformat()),
        ),
    )
    # An angle has no ordinary minimum, maximum or mean.
    stats: dict[str, JsonValue] = {} if variable in CIRCULAR else _stats(frame["value"])
    # Per station: values, first and last time, and for precipitation the total in mm.
    by_station: dict[str, JsonValue] = {}
    for station, rows in lines.items():
        row: list[JsonValue] = [len(rows), f"{rows['time'].min():%Y-%m-%dT%H:%MZ}", f"{rows['time'].max():%Y-%m-%dT%H:%MZ}"]
        if variable == "precipitation":
            row.append(round(float(rows["value"].sum()), 1))
        by_station[station] = row
    amounts: dict[str, JsonValue] = {}
    if variable == "precipitation":
        if partial_hours:
            stats = {"max": stats["max"]}
        if len(known) == 1:
            amounts = {"total_mm": round(float(frame["value"].sum()), 1), "hours_with_amount": len(frame)}
    return call.done(
        record,
        summary={
            "stations": len(with_data),
            "values": len(frame),
            "hours_expected": expected,
            **amounts,
            **stats,
            "period": {"start": times.min().isoformat(), "end": times.max().isoformat()},
            "by_station": by_station,
        },
        values={"station_ids": with_data, "files": [_lineage(listing), _data_lineage(used)]},
        disclosures=tuple(disclosures),
    )


def make_capabilities(
    transport: httpx.AsyncBaseTransport | None = None, *, retry_delays: Sequence[float] = (1.0, 2.0),
) -> tuple[Capability[Any], ...]:
    """find and hourly over one NCEI client; tests pass a fake ``transport``."""
    client = NoaaStationClient(transport, retry_delays=retry_delays)
    return (
        Capability(
            name="sources.noaa_stations.find",
            description=(
                "Find NOAA weather stations in an area handle, those inside it first, or near a lat/lon point, "
                "nearest first, with record dates and variables; optionally only those with records in given dates."
            ),
            params=FindParams,
            output_kind="points",
            label="Finding NOAA weather stations",
            method="NOAA NCEI's station list and record index were searched; {summary.stations} stations were found.",
            retrieves=False,
            retry_safe=True,
            run=partial(_find, client=client),
        ),
        Capability(
            name="sources.noaa_stations.hourly",
            description=(
                "Hourly measured weather at up to 10 NOAA weather stations for one variable (UTC, one series line "
                f"per station), up to {MAX_STATION_DAYS} station-days."
            ),
            params=HourlyParams,
            output_kind="series",
            label="Fetching NOAA station weather",
            method="NOAA NCEI hourly {variable} from {start} to {end} was read for {summary.stations} stations.",
            retrieves=True,
            retry_safe=True,
            run=partial(_hourly, client=client),
        ),
    )


CAPABILITIES: tuple[Capability[Any], ...] = make_capabilities()
find, hourly = CAPABILITIES
