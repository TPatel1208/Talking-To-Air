"""What the exceptional event workflows read from EPA AQS: which monitors, their yearly 4th highs, and local hours.

``choose`` turns monitor ids or a place into the monitors a workflow reads. A
place with more monitors than the workflow takes is a question for the user,
never a silent choice. Workflows run these; they are not offered to
explorations.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Sequence
from typing import Annotated, Any, Self

import pandas as pd
from pydantic import Field, JsonValue, model_validator

from tta_backend.domain.monitors import parsing, queries
from tta_backend.domain.monitors.aqs import AqsNoDataError, Fetch
from tta_backend.domain.monitors.pollutants import AqsPollutant, Pollutant
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.capabilities.sources import monitors as aqs
from tta_backend.harness.capabilities.sources.monitor_choice import area_choice
from tta_backend.harness.handles.model import Descriptor
from tta_backend.harness.trace import FailureCategory, StepFailure

__all__ = ["CAPABILITIES", "annual_highs", "choose", "daily_values", "local_hours"]

MAX_CHOSEN = 4
MAX_OFFERED = 100
MAX_NAME_CHARS = 80
MAX_PLACES_CHARS = 110
FOURTH_HIGH = "fourth_max_value"
_ID_AT_END = re.compile(r"(?:^|\()(\d{2}-\d{3}-\d{4})\)?$")

_SITE = re.compile(r"\d{2}-\d{3}-\d{4}")

NOT_AN_ID = "A monitor is named by its AQS id, like 09-011-0124. For a name such as a town, give it as the place instead."
OUTSIDE_YEARS = "The chosen days must fall in the period read, {start} to {end}."
NOT_LISTED = "EPA AQS lists no {pollutant} monitor with the id {ids} for these dates; check the id."
NO_PLACE = "Name a monitor by its AQS id (like 09-011-0124) or give a place to look for monitors."
NOT_YET = "These dates have not come yet, so there are no readings for them."
FUTURE_YEAR = "{year} has not started, so there are no readings for it yet."
TOO_MANY_PICKED = "At most {limit} monitors can be used at once; name fewer."
TOO_MANY_AGAIN = "At most {limit} monitors can be used at once. Which ones, up to {limit}, should be used?"
TOO_MANY_FOUND = "{found} {pollutant} monitors lie in {place}, too many to choose from; name a smaller place or a monitor."
NONE_INSIDE = "No {pollutant} monitor lies inside {place}, so a nearby one outside it is used: {monitor}, about {km:.0f} km from its centre."


def _refused(reason: str) -> StepFailure:
    return StepFailure(FailureCategory.BAD_INPUT, reason)


def label(site: str, names: dict[str, str]) -> str:
    """A monitor as a reader knows it, as "Groton Fort Griswold (09-011-0124)"; the id alone without a name."""
    name = names.get(site)
    return f"{name} ({site})" if name and name != site else site


def _site_name(row: dict[str, Any]) -> str | None:
    for key in ("local_site_name", "city_name"):
        text = " ".join(str(row.get(key) or "").split())
        if text and text.lower() != "not in a city":
            return text[:MAX_NAME_CHARS]
    return None


# choose


class ChooseParams(Params):
    pollutant: Pollutant
    also: Pollutant | None = Field(default=None, description="A second pollutant whose monitors are listed too.")
    monitors: list[str] | None = Field(default=None, min_length=1)
    monitor: str | None = None
    area: Annotated[str | None, handle_param("polygons")] = None
    limit: int = Field(default=1, ge=1, le=MAX_CHOSEN, description="Most monitors the workflow takes.")
    year: int | None = Field(default=None, ge=1980, le=2100, description="The last calendar year read.")
    years: int = Field(default=1, ge=1, le=5, description="Calendar years read, ending with year.")
    start: datetime.date | None = None
    end: datetime.date | None = None
    days: list[datetime.date] | None = Field(default=None, description="The user's chosen days, checked before anything is read.")
    picked: list[str] | str | None = Field(default=None, description="The user's pick among the monitors offered.")

    @model_validator(mode="after")
    def _one_period(self) -> Self:
        dated = self.start is not None and self.end is not None
        if (self.year is None) == (not dated):
            raise ValueError("give year, or start and end")
        if dated and self.start > self.end:  # type: ignore[operator]
            raise ValueError("start must be on or before end")
        return self

    def period(self) -> tuple[datetime.date, datetime.date]:
        if self.year is not None:
            return datetime.date(self.year - self.years + 1, 1, 1), datetime.date(self.year, 12, 31)
        assert self.start is not None and self.end is not None
        return self.start, self.end


def _picked_ids(picked: list[str] | str) -> list[str]:
    found = [_ID_AT_END.search(text) for text in ([picked] if isinstance(picked, str) else picked)]
    if not all(found):
        raise _refused(NO_PLACE)
    return [match.group(1) for match in found if match]


async def _listed(
    fetch: Fetch, pollutants: Sequence[AqsPollutant], ids: list[str], start: str, end: str,
) -> tuple[dict[str, str], list[str]]:
    """The names AQS gives the monitors, and the ids it does not list for any of ``pollutants`` in the period."""
    names: dict[str, str] = {}
    unlisted: list[str] = []
    for site in ids:
        state, county, number = site.split("-")
        for pollutant in pollutants:
            rows = queries.records_of(await fetch("monitors/bySite", {
                "param": pollutant.param_code, "bdate": start, "edate": end, "state": state, "county": county, "site": number,
            }))
            if rows:
                name = next((n for n in (_site_name(row) for row in rows) if n), None)
                if name:
                    names[site] = name
                break
        else:
            unlisted.append(site)
    return names, unlisted


def _offer(site: str, names: dict[str, str], measured: dict[str, list[str]], wanted: int) -> str:
    """A monitor as an option, saying so when it measures only one of two pollutants; it ends with the id."""
    only = f", {measured[site][0]} only" if wanted > 1 and len(measured[site]) == 1 else ""
    return f"{names.get(site) or 'Unnamed monitor'}{only} ({site})"


def _hourly_title(ids: list[str], names: dict[str, str], start: datetime.date, end: datetime.date) -> str:
    known = [names.get(site, site) for site in ids]
    places = ", ".join(label(site, names) if known.count(name) > 1 else name for site, name in zip(ids, known, strict=True))
    if len(places) > MAX_PLACES_CHARS:
        places = counted(len(ids), "monitor")
    return f"Hourly readings at {places}, {aqs._period_text(start, end)}, local standard time"


async def _choose(call: Call[ChooseParams]) -> CapabilityResult:
    p = call.params
    pollutant = aqs._pollutant(p.pollutant)
    start, end = p.period()
    if p.year is not None and p.year > call.today.year:
        raise _refused(FUTURE_YEAR.format(year=p.year))
    if start > call.today:
        raise _refused(NOT_YET)
    if any(not start <= day <= end for day in p.days or ()):
        raise _refused(OUTSIDE_YEARS.format(start=start.isoformat(), end=end.isoformat()))
    named = p.monitors or ([p.monitor] if p.monitor else None)
    if named is None and p.area is None:
        raise _refused(NO_PLACE)
    wanted = [pollutant, *([aqs._pollutant(p.also)] if p.also else [])]
    called = " or ".join(item.name for item in wanted)
    if named is not None and not all(_SITE.fullmatch(site) for site in named):
        raise _refused(NOT_AN_ID)
    fetch, dates = aqs._fetch(call), (start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
    disclosures: list[str] = []
    if named is not None:
        ids = list(dict.fromkeys(named))
        if len(ids) > p.limit:
            raise _refused(TOO_MANY_PICKED.format(limit=p.limit))
        names, unlisted = await _listed(fetch, wanted, ids, *dates)
        if len(unlisted) == len(ids):
            return CapabilityResult(
                status="insufficient_evidence", reason=NOT_LISTED.format(pollutant=called, ids=", ".join(unlisted)),
            )
        if unlisted:
            disclosures.append(NOT_LISTED.format(pollutant=called, ids=", ".join(unlisted)))
            ids = [site for site in ids if site not in unlisted]
    else:
        area = await aqs._area_target(call)
        assert area.bounds is not None and area.footprint is not None
        west, south, east, north = area.bounds
        geometry = area.footprint.context
        # Listed for the last year read, so a monitor that closed before it is not offered.
        latest = max(start, datetime.date(end.year, 1, 1)).strftime("%Y%m%d")
        box = parsing.enforce_min_bbox([south, north, west, east])
        rows: list[dict[str, Any]] = []
        measured: dict[str, list[str]] = {}
        for item in wanted:
            found = await queries.fetch_active_monitors(fetch, box, item.param_code, latest, dates[1], 1, count_sites=True)
            rows += found
            for site in {parsing.site_id(row) for row in found}:
                measured.setdefault(site, []).append(item.name)
        if not rows:
            return aqs._no_data(f"active {called} monitors", "the place", start, end, call.today)
        sites: dict[str, dict[str, Any]] = {}
        for row in parsing.nearest_k(rows, geometry.centroid.y, geometry.centroid.x, len(rows)):
            sites.setdefault(parsing.site_id(row), row)
        names = {site: name for site, row in sites.items() if (name := _site_name(row))}
        inside = [site for site, row in sites.items() if area.inside(row["latitude"], row["longitude"])]
        region = call.handle("area").descriptor.region
        place = str(region.get("name") or "the place") if isinstance(region, dict) else "the place"
        offered = sorted((_offer(site, names, measured, len(wanted)) for site in inside), key=str.casefold)
        if p.picked is not None:
            ids = _picked_ids(p.picked)
            if len(ids) > p.limit:
                return call.ask(TOO_MANY_AGAIN.format(limit=p.limit), offered, many=True, param="picked")
        elif len(inside) > MAX_OFFERED:
            raise _refused(TOO_MANY_FOUND.format(found=len(inside), pollutant=called, place=place))
        elif len(inside) > p.limit:
            which = "Which one" if p.limit == 1 else f"Which ones, up to {p.limit},"
            prompt = f"{place[:200]} has {len(inside)} {called} monitors. {which} should be used?"
            return call.ask(prompt, offered, many=p.limit > 1, param="picked")
        elif inside:
            ids = inside
        else:
            [(site, row)] = area_choice(
                list(sites.items()), 1, geometry=geometry, inside=area.inside,
                coords=lambda item: (float(item[1]["latitude"]), float(item[1]["longitude"])),
            )
            ids = [site]
            disclosures.append(NONE_INSIDE.format(
                pollutant=called, place=place, monitor=label(site, names), km=row["_dist"] * aqs._KM_PER_MILE,
            ))
    shown = "; ".join(label(site, names) for site in ids)
    disclosures.insert(0, f"The EPA AQS monitor used is {shown}." if len(ids) == 1 else f"The EPA AQS monitors used are {shown}.")
    chosen: dict[str, JsonValue] = {site: names[site] for site in ids if site in names}
    return CapabilityResult(
        status="done",
        summary={"monitors": len(ids)},
        values={
            "monitor_ids": list(ids), "names": chosen, "start": start.isoformat(), "end": end.isoformat(),
            "monitor_names": shown,
            "hourly_title": _hourly_title(ids, names, start, end),
        },
        disclosures=tuple(disclosures),
    )


choose = Capability(
    name="sources.monitors.choose",
    description="Choose the EPA AQS monitors a workflow reads, from monitor ids or a place, asking the user when the place has several.",
    params=ChooseParams,
    output_kind=None,
    label="Choosing the monitors",
    method="Readings were taken from EPA AQS at {monitor_names}.",
    retrieves=True,
    retry_safe=True,
    connector=aqs.CONNECTOR,
    workflow_only=True,
    run=_choose,
)


# annual highs


class _Named(Params):
    monitors: list[aqs.MonitorId] = Field(min_length=1, max_length=MAX_CHOSEN)
    names: dict[str, str] = Field(default={}, description="The monitors' names by id.")
    start: datetime.date
    end: datetime.date


CONCURRED = "Concurred Events Excluded"
ANNUAL_COLUMNS = ["site_id", "name", "year", "fourth_high", "fourth_high_concurred", "valid_days", "required_days", "certified", "instruments"]


def _count(row: dict[str, Any], key: str) -> int | None:
    value = parsing.float_or_none(row.get(key))
    return None if value is None else int(value)


async def _annual_highs(call: Call[_Named]) -> CapabilityResult:
    p = call.params
    pollutant = aqs._pollutant("o3")
    standard, unit = pollutant.standard(), aqs._unit(pollutant)
    target = aqs._Target(tuple(dict.fromkeys(p.monitors)), None, {"monitors": list(p.monitors)})
    spans = aqs._check_size(call, target, p.start, p.end)
    found = await aqs._summary_rows(aqs._fetch(call), "annualData", pollutant, standard, target, spans, call.today)
    by_site = aqs._by_site(found.rows)
    # A year with days EPA has agreed to exclude has a row without them as well.
    concurred = {
        (parsing.site_id(r), str(r.get("poc")), str(r.get("year"))): r for r in found.every if r.get("event_type") == CONCURRED
    }
    lines: list[dict[str, Any]] = []
    for site in target.monitors:
        yearly: dict[str, list[dict[str, Any]]] = {}
        for row in by_site.get(site, []):
            yearly.setdefault(str(row.get("year")), []).append(row)
        # A site with several instruments has a row for each, none of which speaks for the site.
        for rows in yearly.values():
            row = min(rows, key=lambda r: (-(_count(r, "valid_day_count") or 0), aqs._poc(r.get("poc"))))
            other = concurred.get((site, str(row.get("poc")), str(row.get("year"))), row)
            lines.append({
                "site_id": site, "name": p.names.get(site, site), "year": int(row["year"]),
                "fourth_high_concurred": aqs._converted(parsing.float_or_none(other.get(FOURTH_HIGH)), other, unit),
                "fourth_high": aqs._converted(parsing.float_or_none(row.get(FOURTH_HIGH)), row, unit),
                "valid_days": _count(row, "valid_day_count"), "required_days": _count(row, "required_day_count"),
                "certified": row.get("certification_indicator"), "instruments": len({str(r.get("poc")) for r in rows}),
            })
    frame = pd.DataFrame(lines, columns=ANNUAL_COLUMNS).astype({
        "fourth_high": "float64", "fourth_high_concurred": "float64", "valid_days": "Int64", "required_days": "Int64", "instruments": "Int64",
    })
    record = await call.mint("table", frame, Descriptor(
        summary=f"EPA AQS yearly 4th-highest 8-hour ozone at {counted(len(target.monitors), 'monitor')}, {p.start.year} to {p.end.year}",
        quantity="Ozone 4th-highest daily maximum 8-hour average", unit=unit, product=aqs.PRODUCT, region=target.region,
        period=aqs._period(p.start, p.end),
    ))
    return call.done(record, summary={"rows": len(frame)})


annual_highs = Capability(
    name="sources.monitors.annual_highs",
    description="The yearly 4th-highest 8-hour ozone EPA AQS publishes per monitor, with and without days EPA agreed to exclude, and its valid days.",
    params=_Named,
    output_kind="table",
    label="Fetching the 4th highs EPA publishes",
    method="The yearly 4th-highest ozone values and counts of valid days EPA AQS publishes were fetched for {start} to {end}.",
    retrieves=True,
    retry_safe=True,
    connector=aqs.CONNECTOR,
    workflow_only=True,
    run=_annual_highs,
)


# site days


class DaysParams(_Named):
    pollutant: Pollutant


FILLED = (
    "{site} has more than one instrument: on {days} its main one had no valid value, so another's was used."
)
FILLED_HOURLY = " EPA fills in missing ozone hours rather than days, so its own values can differ slightly."
SHORT_DAYS = "{site} had {days} with too few hours measured to count; these are left out unless above the standard."


def _site_days(
    rows: list[dict[str, Any]], pollutant: AqsPollutant, unit: str, field: str, level: float,
) -> tuple[list[dict[str, Any]], int, int]:
    """One reading per day for a site: its main instrument's, or another's where that one has no valid value.

    Also how many days another instrument filled, and how many had no valid value from any."""
    def measured(row: dict[str, Any]) -> float | None:
        return aqs._converted(parsing.float_or_none(row.get(field)), row, unit)

    main, _ = aqs._one_line(rows, measured)
    first = {id(row) for row in main}
    days: dict[str, list[tuple[tuple[bool, bool, int], float, dict[str, Any]]]] = {}
    for row in rows:
        value, day = measured(row), row.get("date_local")
        if value is None or not day:
            continue
        # AQS marks a day "N" when too few of its hours were measured; one above the standard counts anyway.
        valid = str(row.get("validity_indicator") or "").upper() != "N" or aqs._at_precision(pollutant, value) > level
        days.setdefault(str(day), []).append(((not valid, id(row) not in first, aqs._poc(row.get("poc"))), value, row))
    lines: list[dict[str, Any]] = []
    filled = short = 0
    for day, options in sorted(days.items()):
        (invalid, other, _), value, row = min(options, key=lambda option: option[0])
        filled += other and not invalid
        short += invalid
        lines.append({
            # Rounded so that equal days compare equal.
            "time": day, "value": round(value, 6), "series": parsing.site_id(row), "poc": str(row.get("poc", "")), "valid": not invalid,
        })
    return lines, filled, short


async def _daily_values(call: Call[DaysParams]) -> CapabilityResult:
    p = call.params
    pollutant = aqs._pollutant(p.pollutant)
    standard, unit = pollutant.standard(), aqs._unit(pollutant)
    target = aqs._Target(tuple(dict.fromkeys(p.monitors)), None, {"monitors": list(p.monitors)})
    spans = aqs._check_size(call, target, p.start, p.end)
    found = await aqs._summary_rows(aqs._fetch(call), "dailyData", pollutant, standard, target, spans, call.today)
    by_site = aqs._by_site(found.rows)
    level = pollutant.naaqs(standard.averaging_period).level
    lines: list[dict[str, Any]] = []
    notes: list[str] = []
    silent: list[str] = []
    for site in target.monitors:
        days, filled, short = _site_days(by_site.get(site, []), pollutant, unit, standard.daily_field, level)
        lines += days
        name = label(site, p.names)
        if not days:
            silent.append(name)
        if filled:
            notes.append(FILLED.format(site=name, days=counted(filled, "day")) + (FILLED_HOURLY if p.pollutant == "o3" else ""))
        if short:
            notes.append(SHORT_DAYS.format(site=name, days=counted(short, "day")))
    if not lines:
        return aqs._no_data(f"daily {pollutant.name} readings", "the requested monitors", p.start, p.end, call.today)
    if silent:
        notes.append(f"EPA AQS has no daily {pollutant.name} for {', '.join(silent)}.")
    frame = series_frame(pd.DataFrame(lines))
    record = await call.mint("series", frame, Descriptor(
        summary=f"EPA AQS daily {pollutant.name} at {counted(len(target.monitors) - len(silent), 'monitor')}, {aqs._period_text(p.start, p.end)}",
        quantity=f"{pollutant.name} concentration", unit=unit, product=aqs.PRODUCT, region=target.region,
        period=aqs._period(p.start, p.end),
    ))
    return call.done(
        record,
        summary={"monitors": len(target.monitors) - len(silent), "values": len(frame), **aqs._stats(frame["value"])},
        disclosures=(
            f"Daily values are the {standard.statistic} EPA AQS reports for the {standard.name} standard, by local calendar day.",
            *found.disclosures, *notes, *aqs._preliminary(found.rows, p.end, call.today),
        ),
    )


daily_values = Capability(
    name="sources.monitors.site_days",
    description="One daily EPA AQS value per monitoring site and day over up to 5 years, using every instrument at the site.",
    params=DaysParams,
    output_kind="series",
    label="Fetching daily monitor readings",
    method="EPA AQS daily {pollutant} readings from {start} to {end} were fetched for {summary.monitors} monitor(s).",
    retrieves=True,
    retry_safe=True,
    connector=aqs.CONNECTOR,
    workflow_only=True,
    run=_daily_values,
)


# local hours


class HoursParams(_Named):
    pollutant: Pollutant


MISSING_HOURS = "{site} has no {pollutant} value for {hours} of the period; the chart's line runs straight across any gap between readings."
FILLED_HOURS = "{site} has more than one instrument: hours missing from its main one were read from another ({hours})."
LOCAL_TIME = (
    "Hourly values are EPA AQS 1-hour samples at the hour each began, in local standard time all year; during "
    "daylight saving time the clock on the wall reads one hour later."
)


def _site_hours(rows: list[dict[str, Any]], unit: str) -> tuple[list[tuple[str, float, dict[str, Any]]], int]:
    """One reading per hour for a site, its main instrument's or another's where that one has none, and how many
    hours another filled."""
    def measured(row: dict[str, Any]) -> float | None:
        return aqs._converted(parsing.float_or_none(row.get("sample_measurement")), row, unit)

    main, _ = aqs._one_line(rows, measured)
    first = {id(row) for row in main}
    hours: dict[str, list[tuple[tuple[bool, int], float, dict[str, Any]]]] = {}
    for row in rows:
        value = measured(row)
        if value is None or not row.get("date_local") or not row.get("time_local"):
            continue
        hours.setdefault(f"{row['date_local']}T{row['time_local']}", []).append(
            ((id(row) not in first, aqs._poc(row.get("poc"))), value, row),
        )
    best = {when: min(options, key=lambda option: option[0]) for when, options in sorted(hours.items())}
    # Rounded so that equal hours compare equal.
    return [(when, round(value, 6), row) for when, (_, value, row) in best.items()], sum(key[0] for key, _, _ in best.values())


async def _local_hours(call: Call[HoursParams]) -> CapabilityResult:
    p = call.params
    pollutant = aqs._pollutant(p.pollutant)
    unit = aqs._unit(pollutant)
    target = aqs._Target(tuple(dict.fromkeys(p.monitors)), None, {"monitors": list(p.monitors)})
    if p.start > p.end:
        raise aqs._bad_input()
    if (p.end - p.start).days + 1 > aqs.MAX_HOURLY_DAYS:
        raise aqs._too_large()
    spans = aqs._check_size(call, target, p.start, p.end)
    try:
        raw = await aqs._hourly_rows(aqs._fetch(call), pollutant, target, spans)
    except AqsNoDataError:
        raw = []
    by_site = aqs._by_site(raw)
    disclosures: list[str] = []
    lines: list[dict[str, Any]] = []
    peaks: list[str] = []
    qualified = 0
    silent: list[str] = []
    used: list[dict[str, Any]] = []
    for site in target.monitors:
        found, filled = _site_hours(by_site.get(site, []), unit)
        if filled:
            disclosures.append(FILLED_HOURS.format(site=label(site, p.names), hours=counted(filled, "hour")))
        name = p.names.get(site, site)
        # Two monitors of one name are told apart by their ids.
        shared = sum(p.names.get(other, other) == name for other in target.monitors) > 1
        line = f"{label(site, p.names) if shared else name} {pollutant.name}"
        read: list[tuple[str, float]] = []
        for when, value, row in found:
            qualified += bool(row.get("qualifier"))
            read.append((when, value))
            used.append(row)
            lines.append({"time": when, "value": value, "series": line, "site_id": site})
        if read:
            value = max(v for _, v in read)
            hours = sorted(when for when, v in read if v == value)
            again = f" and {counted(len(hours) - 1, 'later hour')}" if len(hours) > 1 else ""
            peaks.append(f"{label(site, p.names)} {value:g} {unit} at {hours[0].replace('T', ' ')}{again}")
            absent = ((p.end - p.start).days + 1) * 24 - len({when for when, _ in read})
            if absent > 0:
                disclosures.append(MISSING_HOURS.format(
                    site=label(site, p.names), pollutant=pollutant.name, hours=counted(absent, "hour"),
                ))
        else:
            silent.append(label(site, p.names))
    if not lines:
        return aqs._no_data(f"hourly {pollutant.name} readings", "the requested monitors", p.start, p.end, call.today)
    frame = series_frame(pd.DataFrame(lines))
    if silent:
        disclosures.append(f"EPA AQS has no hourly {pollutant.name} for {', '.join(silent)}.")
    disclosures.append(LOCAL_TIME)
    if qualified:
        disclosures.append(f"Hourly {pollutant.name} values with an AQS qualifier flag, such as one marking an exceptional event: {qualified}.")
    disclosures.extend(aqs._preliminary(used, p.end, call.today))
    record = await call.mint("series", frame, Descriptor(
        summary=f"EPA AQS hourly {pollutant.name} at {counted(len(peaks), 'monitor')}, {aqs._period_text(p.start, p.end)}, local standard time",
        quantity=f"{pollutant.name} concentration", unit=unit, product=aqs.PRODUCT, region=target.region,
        period=aqs._period(p.start, p.end),
    ))
    return call.done(
        record,
        summary={"monitors": len(peaks), "hours": len(frame), "peaks": "; ".join(peaks), **aqs._stats(frame["value"])},
        disclosures=tuple(disclosures),
    )


local_hours = Capability(
    name="sources.monitors.local_hours",
    description="Hourly EPA AQS readings of one pollutant at named monitors for up to 31 days, in local standard time.",
    params=HoursParams,
    output_kind="series",
    label="Fetching hourly monitor readings",
    method="EPA AQS hourly {pollutant} from {start} to {end} was read at {summary.monitors} monitor(s), in local standard time.",
    retrieves=True,
    retry_safe=True,
    connector=aqs.CONNECTOR,
    workflow_only=True,
    run=_local_hours,
)

CAPABILITIES: tuple[Capability[Any], ...] = (choose, daily_values, annual_highs, local_hours)
