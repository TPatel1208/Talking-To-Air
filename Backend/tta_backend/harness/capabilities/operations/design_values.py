"""Ozone design values with and without chosen days, from daily readings.

Every monitor starts from its values with exceptional events included, since
the question is what leaving days out would change. Nothing here says that a
day may be left out: that is EPA's decision. Workflows run these; they are not
offered to explorations.
"""
from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from typing import Annotated, Any

import pandas as pd
from pydantic import Field, JsonValue

from tta_backend.datasets.printing import prose_dates
from tta_backend.domain.monitors.design_values import YEARS, DesignValue, design_value, rank_in, whole_ppb
from tta_backend.domain.monitors.seasons import season_of
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import derived, valid_days
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.trace import FailureCategory, StepFailure

__all__ = ["CAPABILITIES", "GROUP", "design_value_days", "design_values"]

UNIT = "ppm"
# 40 CFR Part 50 Appendix U: valid days as a share of the days required, over the three years and in each.
MEAN_COMPLETE = 0.90
YEAR_COMPLETE = 0.75
MAX_DAYS = 60

WRONG_UNIT = "Ozone design values are worked out in ppm, and these readings are not in ppm."
OUTSIDE_YEARS = "Days to leave out must fall in {first} to {last}, the years this design value covers. Outside them: {days}."
NO_DAYS = "No days to leave out were given, so there is no day-by-day effect to show."
NOTHING = "No monitor has 4 valid ozone days in each of {first}, {middle} and {last}, so no design value can be worked out."
METHOD = (
    "A design value is the 4th-highest daily maximum 8-hour ozone average of each year, averaged over three years, in ppm "
    "with digits past the third decimal dropped (40 CFR Part 50, Appendix U). It meets the 2015 standard at 0.070 ppm or below."
)
STARTS_FROM = (
    "Values start from every measurement, including days EPA AQS flags as exceptional events; only the days named here are left out."
)
NOT_A_FINDING = (
    "This shows the effect of leaving the days out; whether they may be left out is EPA's decision, and EPA can agree to some "
    "days and not others."
)
WHOLE_DAYS = (
    "Each chosen day is left out whole, as state demonstrations do. The rule excludes hours, not days, so a day excluded by EPA "
    "can keep a low value from its late-evening hours; that rarely changes a 4th high."
)
DECIDED = (
    "Without the days EPA has already agreed to exclude, the design values from the 4th highs EPA AQS publishes are {values}, in ppm."
)
UNCHECKED = (
    "Not every yearly 4th high could be compared with EPA AQS for {monitors}: in some year it gives none, or one for each "
    "of several instruments, or none could be worked out here."
)
INCOMPLETE = "not complete enough to count"
NOT_CHECKED = "completeness not checked"
AGREED_UNKNOWN = (
    "EPA has agreed to exclude some days at {name}. The design value without them could not be worked out from what EPA AQS "
    "publishes, as it gives no single 4th high for every year."
)
CRITICAL = (
    "The critical value is the highest 4th high in {year} that would still meet the standard, with the other two years as "
    "they are{without}."
)


class DesignParams(Params):
    readings: Annotated[str, handle_param("series"), Field(description="Daily ozone, one line per monitor, over the three years.")]
    published: Annotated[str, handle_param("table"), Field(description="The yearly 4th highs EPA AQS publishes.")]
    names: dict[str, str] = Field(default={}, description="The monitors' names by id.")
    year: int = Field(ge=1982, le=2100, description="The last of the three years.")
    without: list[datetime.date] | None = Field(default=None, max_length=MAX_DAYS, description="Days to leave out.")


def _daily(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Each monitor's valid days in ppb."""
    frame = series_frame(frame).dropna(subset=["value"])
    ppb, kept = frame["value"].map(whole_ppb), valid_days(frame)
    found: dict[str, dict[str, int]] = {}
    for site, day, value in zip(frame["series"][kept], frame["time"][kept].dt.strftime("%Y-%m-%d"), ppb[kept], strict=True):
        found.setdefault(str(site), {})[day] = int(value)
    return found


def _ppm(ppb: int | None) -> float | None:
    return None if ppb is None else ppb / 1000


def _shown(ppb: int | None) -> str:
    return "unknown" if ppb is None else f"{ppb / 1000:.3f}"


def _days(p: DesignParams) -> list[str]:
    days = sorted({day.isoformat() for day in p.without or []})
    outside = [day for day in days if not p.year - YEARS < int(day[:4]) <= p.year]
    if outside:
        raise StepFailure(FailureCategory.BAD_INPUT, OUTSIDE_YEARS.format(
            first=p.year - YEARS + 1, last=p.year, days=_prose(outside[:5]),
        ))
    return days


def _prose(days: Sequence[str]) -> str:
    return prose_dates([datetime.date.fromisoformat(day) for day in days])


def _label(site: str, names: dict[str, str]) -> str:
    name = names.get(site)
    return f"{name} ({site})" if name else site


def _tenths(share: float) -> str:
    """A share in percent, rounded down so that one short of a limit never reads as reaching it."""
    return f"{int(share * 1000 + 1e-9) / 10:.1f}%"


def _published(published: pd.DataFrame, site: str) -> pd.DataFrame:
    """A site's yearly rows. EPA's 4th highs are dropped where it has several instruments, as each is of one alone."""
    rows = published[published["site_id"].astype(str) == site].copy()
    rows.loc[rows["instruments"] > 1, ["fourth_high", "fourth_high_concurred"]] = float("nan")
    return rows


def _valid_season_days(values: Mapping[str, int], site: str, year: int, required: float) -> int | None:
    """A site's valid days in its ozone season, from any instrument; None when the season is not the one EPA requires."""
    first, last, _ = season_of("o3", site)
    length = (datetime.date(year + last // 12, last % 12 + 1, 1) - datetime.date(year, first, 1)).days
    return sum(first <= int(day[5:7]) <= last for day in values if day.startswith(f"{year}-")) if length == required else None


def _completeness(
    rows: pd.DataFrame, site: str, name: str, values: Mapping[str, int], found: DesignValue, less: DesignValue,
) -> tuple[str | None, list[str]]:
    """What keeps the record from showing that the standard was met, if anything, and what to say of it.

    Days EPA agrees to exclude still count as valid days, so one judgement serves with and without them."""
    rows = rows.set_index("year")
    shares: dict[int, float] = {}
    for year in found.years:
        if year in rows.index:
            valid, required = rows.loc[year, "valid_days"], rows.loc[year, "required_days"]
            if rows.loc[year, "instruments"] > 1 and pd.notna(required):
                valid = _valid_season_days(values, site, year, float(required))
            if pd.notna(valid) and pd.notna(required) and required > 0:
                shares[year] = float(valid) / float(required)
    low = [f"{year} ({_tenths(share)})" for year, share in shares.items() if share < YEAR_COMPLETE]
    known = len(shares) == YEARS
    mean = sum(min(share, 1.0) for share in shares.values()) / YEARS
    if not low and not known:
        return NOT_CHECKED, [
            f"EPA AQS does not give one count of valid days for {name} in every year, so the completeness of its data was not checked."
        ]
    if not low and mean >= MEAN_COMPLETE:
        return None, []
    under = f"{', '.join(low)} under 75%"
    if known:
        what = f"valid days cover {_tenths(mean)} of the required days over the three years" + (f", with {under}" if low else "")
    else:
        what = f"the share of required days with valid readings is {under}, and is not known for every year"
    # An incomplete record can still show that the standard was not met.
    short = f"{name}: {what}, short of EPA's 90% over three years and 75% in each."
    if found.meets or less.meets:
        return INCOMPLETE, [f"{short} A design value of 0.070 ppm or below is not complete enough to show the standard was met."]
    return INCOMPLETE, [f"{short} A design value above the standard counts all the same, but the critical value assumes a complete record."]


def _differences(rows: pd.DataFrame, name: str, found: DesignValue) -> list[str]:
    given = {int(r.year): whole_ppb(float(r.fourth_high)) for r in rows.itertuples() if pd.notna(r.fourth_high)}
    return [
        f"{name}: the {year} 4th high worked out here is {_shown(high)} ppm and the one EPA AQS publishes is {_shown(given[year])} ppm; "
        "check this year before relying on the design value."
        for year, high in zip(found.years, found.fourth_highs, strict=True)
        if high is not None and year in given and given[year] != high
    ]


def _has_agreed_days(published: pd.DataFrame, site: str, found: DesignValue) -> bool:
    rows = published[(published["site_id"].astype(str) == site) & published["year"].isin(found.years)]
    rows = rows.dropna(subset=["fourth_high", "fourth_high_concurred"])
    return bool((rows["fourth_high"] != rows["fourth_high_concurred"]).any())


def _decided(rows: pd.DataFrame, found: DesignValue) -> int | None:
    """The design value, in ppb, from published 4th highs without the days EPA agreed to exclude; None when no year
    has such days or a year is missing."""
    rows = rows[rows["year"].isin(found.years)]
    rows = rows.dropna(subset=["fourth_high", "fourth_high_concurred"])
    if set(rows["year"]) != set(found.years) or (rows["fourth_high"] == rows["fourth_high_concurred"]).all():
        return None
    return sum(whole_ppb(float(v)) for v in rows["fourth_high_concurred"]) // YEARS


async def _design_values(call: Call[DesignParams]) -> CapabilityResult:
    p = call.params
    source = call.handle("readings")
    if source.descriptor.unit != UNIT:
        raise StepFailure(FailureCategory.BAD_INPUT, WRONG_UNIT)
    days = _days(p)
    daily = await call.compute(_daily, await call.open("readings"))
    published = await call.open("published")
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    before: list[str] = []
    after: list[str] = []
    critical: list[str] = []
    changed: list[str] = []
    decided: list[str] = []
    unchecked: list[str] = []
    checked = 0
    for site, values in daily.items():
        name = _label(site, p.names)
        full, less = design_value(values, p.year), design_value(values, p.year, days)
        row: dict[str, Any] = {"monitor": p.names.get(site, site), "site_id": site}
        for year, high in zip(full.years, full.fourth_highs, strict=True):
            row[f"{year} 4th high (ppm)"] = _ppm(high)
        row["design value (ppm)"] = _ppm(full.value)
        if days:
            for year, high in zip(less.years, less.fourth_highs, strict=True):
                if any(day.startswith(f"{year}-") for day in days):
                    row[f"{year} 4th high without the days (ppm)"] = _ppm(high)
            row["design value without the days (ppm)"] = _ppm(less.value)
        row[f"critical {p.year} 4th high (ppm)"] = _ppm(less.critical)
        rows.append(row)
        given = _published(published, site)
        differing = _differences(given, name, full)
        notes += differing
        years = {int(r.year) for r in given.itertuples() if pd.notna(r.fourth_high)}
        comparable = set(full.years) <= years and None not in full.fourth_highs
        if not comparable:
            unchecked.append(name)
        checked += comparable and not differing
        if full.value is None:
            short = [str(y) for y, high in zip(full.years, full.fourth_highs, strict=True) if high is None]
            notes.append(f"{name} has fewer than 4 valid ozone days in {', '.join(short)}, so it has no design value.")
            continue
        before.append(f"{name} {_shown(full.value)}")
        if days:
            after.append(f"{name} {_shown(less.value)}")
        if less.critical is not None:
            critical.append(f"{name} {_shown(less.critical)}")
        doubt, said = _completeness(given, site, name, values, full, less)
        notes += said
        if days and full.meets is False and less.meets:
            changed.append(f"{name}, {doubt}" if doubt else name)
        settled = _decided(given, full)
        if settled is not None:
            decided.append(f"{name} {_shown(settled)}")
        elif _has_agreed_days(published, site, full):
            notes.append(AGREED_UNKNOWN.format(name=name))
        absent = [day for day in days if day not in values]
        if absent:
            notes.append(f"{name} has no valid reading on {_prose(absent)}, so leaving {'it' if len(absent) == 1 else 'them'} out changes nothing there.")
    if not before:
        first, middle, last = range(p.year - YEARS + 1, p.year + 1)
        return CapabilityResult(status="insufficient_evidence", reason=NOTHING.format(first=first, middle=middle, last=last))

    disclosures = [METHOD, STARTS_FROM]
    if days:
        disclosures.append(f"The days left out are {_prose(days)}.")
        disclosures += [WHOLE_DAYS, NOT_A_FINDING]
    if critical:
        disclosures.append(CRITICAL.format(year=p.year, without=" once the days are left out" if days else ""))
    if checked == len(daily):
        disclosures.append("Every yearly 4th high matches the one EPA AQS publishes.")
    if unchecked:
        disclosures.append(UNCHECKED.format(monitors="; ".join(unchecked)))
    if decided:
        disclosures.append(DECIDED.format(values="; ".join(decided)))
    if p.year >= call.today.year:
        disclosures.append(f"{p.year} is not over, so its 4th high and design value can still rise.")
    summary: dict[str, JsonValue] = {
        "monitors": len(before), "design_values": "; ".join(before), "critical_values": "; ".join(critical) or None,
    }
    if decided:
        summary["without_agreed_days"] = "; ".join(decided)
    if days:
        summary |= {"without_days": "; ".join(after), "brought_to_standard": "; ".join(changed) or "none"}
    record = await call.mint("table", pd.DataFrame(rows), derived(
        source, f"Ozone design values for {p.year - YEARS + 1} to {p.year}" + (", with and without the chosen days" if days else ""),
        quantity="Ozone design value", unit=UNIT,
    ))
    return call.done(record, summary=summary, values={"has_days": bool(days)}, disclosures=(*disclosures, *notes))


design_values = Capability(
    name="operations.design_values",
    description="Ozone design values per monitor for three years, with and without chosen days, and the critical value.",
    params=DesignParams,
    output_kind="table",
    label="Working out design values",
    method=(
        "Ozone design values for the three years ending {year} were worked out for {summary.monitors} monitor(s) from daily "
        "maximum 8-hour averages, following 40 CFR Part 50, Appendix U."
    ),
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_design_values,
)


async def _design_value_days(call: Call[DesignParams]) -> CapabilityResult:
    """Each chosen day at each monitor: its value and rank, and the design value with that day alone left out."""
    p = call.params
    source, days = call.handle("readings"), _days(p)
    if source.descriptor.unit != UNIT:
        raise StepFailure(FailureCategory.BAD_INPUT, WRONG_UNIT)
    if not days:
        return CapabilityResult(status="insufficient_evidence", reason=NO_DAYS)
    daily = await call.compute(_daily, await call.open("readings"))
    rows: list[dict[str, Any]] = []
    for site, values in daily.items():
        for day in days:
            row: dict[str, Any] = {"date": day, "monitor": p.names.get(site, site), "site_id": site}
            value = values.get(day)
            year = int(day[:4])
            alone = design_value(values, p.year, [day])
            row["value"] = _ppm(value)
            row["rank in its year"] = None
            row["4th high without this day (ppm)"] = row["design value without this day (ppm)"] = None
            if value is not None:
                row["rank in its year"] = rank_in([v for d, v in values.items() if d.startswith(day[:4])], value)[0]
                row["4th high without this day (ppm)"] = _ppm(alone.fourth_highs[alone.years.index(year)])
                row["design value without this day (ppm)"] = _ppm(alone.value)
            rows.append(row)
    frame = pd.DataFrame(rows).astype({"value": "float64", "rank in its year": "Int64"})
    record = await call.mint("table", frame, derived(
        source, "Each chosen day's ozone, its rank in its year, and the design value with that day alone left out",
        quantity="Ozone daily maximum 8-hour average", unit=UNIT,
    ))
    return call.done(record, summary={"rows": len(frame)}, disclosures=(
        "Leaving out one day at a time shows each day's own effect; days left out together can lower a design value more than any one of them.",
        "Days with the same value share the higher rank.",
    ))


design_value_days = Capability(
    name="operations.design_value_days",
    description="Each chosen day's ozone and rank, and the design value with that day alone left out.",
    params=DesignParams,
    output_kind="table",
    label="Working out each day's effect",
    method="The design value was worked out again with each chosen day left out on its own.",
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_design_value_days,
)

CAPABILITIES: tuple[Capability[Any], ...] = (design_values, design_value_days)
