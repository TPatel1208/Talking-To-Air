"""How unusual chosen days are at one monitor, against several years of daily readings.

Percentiles are among the monitor's season days, ranks among all days of the
year. The chosen days stay in the record they are compared with. Workflows run
these; they are not offered to explorations.
"""
from __future__ import annotations

import datetime
from collections.abc import Sequence
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field, JsonValue

from tta_backend.datasets.printing import prose_dates
from tta_backend.domain.charts.ranked import reference_text
from tta_backend.domain.monitors.design_values import RANK, rank_in
from tta_backend.domain.monitors.seasons import season_of
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import derived, valid_days
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.trace import FailureCategory, StepFailure

__all__ = ["CAPABILITIES", "GROUP", "day_ranks", "season_days"]

MAX_DAYS = 60
HIGH_PERCENTILE = 99
# Fewer season days than this leave no day above the 99th percentile but the highest.
MIN_DAYS = 100

ONE_MONITOR = "A history is of one monitor, and these readings are not of exactly one."
NO_SEASON_DAYS = "The monitor has no readings in the months {season} of these years."
TOO_FEW = "The monitor has only {days} season days with readings; at least {least} are needed to place a day among the highest 1%."
NONE_READ = "The monitor has no valid reading on any of the chosen days, so there is nothing to compare."
NOT_OVER = "{year} is not over, so ranks within it can still change."
OUTSIDE = "The chosen days must fall in {first} to {last}, the years read. Outside them: {days}."
# EPA recommends at least this many days for a percentile.
RECOMMENDED_DAYS = 300
FEW_DAYS = "Only {days} season days had readings; EPA recommends at least 300 for a percentile."
STILL_IN = "Chosen days in the season, and any other day flagged as an exceptional event, stay among the days compared with."
FORMULA = (
    "EPA sets no percentile formula, so states' figures can differ by a few tenths. "
    "Here a day's percentile is the share of the other season days with a lower value, so tied days share the lower percentile. "
    "The 99th percentile is found by linear interpolation between ranked days, as a spreadsheet's PERCENTILE.INC does."
)
OFF_SEASON = "Outside the season, but compared with its days all the same: {days}."
AT_P99 = "Equal to the 99th percentile rather than above it: {days}."
NOT_A_FINDING = "A rare value is one part of showing that an event affected ozone or PM2.5; it does not show the cause."


# season_days


class SeasonParams(Params):
    readings: Annotated[str, handle_param("series"), Field(description="Daily readings of one monitor.")]
    pollutant: str = Field(max_length=10)
    first_month: int | None = Field(default=None, ge=1, le=12)
    last_month: int | None = Field(default=None, ge=1, le=12)
    subject: str = Field(default="", max_length=300, description="The monitor's name, for the chart title.")


def _counted_days(frame: pd.DataFrame) -> pd.DataFrame:
    frame = series_frame(frame).dropna(subset=["value"])
    return frame[valid_days(frame)]


def _one_site(frame: pd.DataFrame) -> str:
    sites = frame["series"].dropna().unique()
    if len(sites) != 1:
        raise StepFailure(FailureCategory.BAD_INPUT, ONE_MONITOR)
    return str(sites[0])


def _in_season(months: pd.Series, first: int, last: int) -> pd.Series:
    """Months from ``first`` to ``last``, over the new year when ``last`` comes first."""
    return months.between(first, last) if first <= last else (months >= first) | (months <= last)


def _month(number: int) -> str:
    return datetime.date(2000, number, 1).strftime("%B")


async def _season_days(call: Call[SeasonParams]) -> CapabilityResult:
    p = call.params
    source = call.handle("readings")
    frame = _counted_days(await call.open("readings"))
    site = _one_site(frame)
    first, last, why = season_of(p.pollutant, site)
    if p.first_month is not None or p.last_month is not None:
        first, last, why = p.first_month or first, p.last_month or last, "as asked"
    season = "all year" if (first, last) == (1, 12) else f"{_month(first)} to {_month(last)}"
    kept = frame[_in_season(frame["time"].dt.month, first, last)].copy()
    if kept.empty:
        return CapabilityResult(status="insufficient_evidence", reason=NO_SEASON_DAYS.format(season=season))
    # A line per year, so a chart does not join one season to the next.
    kept["series"] = kept["time"].dt.year.astype("string")
    record = await call.mint("series", kept, derived(
        source, f"{source.descriptor.summary}; {season}, one line per year",
    ))
    years = kept["time"].dt.year
    return call.done(
        record,
        summary={"days": len(kept), "season": season, "years": f"{years.min()} to {years.max()}"},
        values={"label": f"{years.min()}–{years.max()}, {season}", "title": f"{source.descriptor.quantity}{f' at {p.subject}' if p.subject else ''}, by day, {years.min()}–{years.max()}"[:200]},
        disclosures=(f"The season is {season} ({why}); {counted(len(kept), 'season day')} from {years.min()} to {years.max()} had readings.",),
    )


season_days = Capability(
    name="operations.season_days",
    description="One monitor's daily readings in its season, as one line per year.",
    params=SeasonParams,
    output_kind="series",
    label="Keeping the season's days",
    method="Days in the season ({summary.season}) of {summary.years} were kept, {summary.days} with readings.",
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_season_days,
)


# day_ranks


class RanksParams(Params):
    readings: Annotated[str, handle_param("series"), Field(description="Every daily reading of the monitor.")]
    season: Annotated[str, handle_param("series"), Field(description="Its season days, from operations.season_days.")]
    days: list[datetime.date] = Field(min_length=1, max_length=MAX_DAYS)
    first_year: datetime.date
    last_year: datetime.date


def percentile_of(values: np.ndarray[Any, Any], value: float, *, among: bool) -> float:
    """The share, in percent, of the other values that are lower. ``among`` says ``value`` is one of ``values``."""
    others = len(values) - 1 if among else len(values)
    return 100.0 * float((values < value).sum()) / others


def _shown(value: float, unit: str) -> str:
    return f"{value:.3f}" if unit == "ppm" else f"{value:.2f}"


def _prose(days: Sequence[str]) -> str:
    return prose_dates([datetime.date.fromisoformat(day) for day in days])


async def _day_ranks(call: Call[RanksParams]) -> CapabilityResult:
    p = call.params
    source = call.handle("readings")
    days = sorted({day.isoformat() for day in p.days})
    outside = [d for d in days if not p.first_year.isoformat() <= d <= p.last_year.isoformat()]
    if outside:
        raise StepFailure(FailureCategory.BAD_INPUT, OUTSIDE.format(
            first=p.first_year.year, last=p.last_year.year, days=_prose(outside[:5]),
        ))
    every = _counted_days(await call.open("readings"))
    _one_site(every)
    season = series_frame(await call.open("season")).dropna(subset=["value"])
    if len(season) < MIN_DAYS:
        return CapabilityResult(status="insufficient_evidence", reason=TOO_FEW.format(days=len(season), least=MIN_DAYS))
    # Rounded so that equal readings compare equal.
    by_day = {f"{t:%Y-%m-%d}": round(float(v), 6) for t, v in zip(every["time"], every["value"], strict=True)}
    in_season = {f"{t:%Y-%m-%d}" for t in season["time"]}
    values = np.round(season["value"].to_numpy(float), 6)
    high = round(float(np.percentile(values, HIGH_PERCENTILE)), 6)
    unit = source.descriptor.unit or ""
    rows: list[dict[str, Any]] = []
    for day in days:
        value = by_day.get(day)
        row: dict[str, Any] = {
            "date": day, "value": value, "percentile": None, "above 99th percentile": None, "rank in its year": None,
            "days tied at that rank": None, "among its year's 4 highest": None,
        }
        if value is not None:
            rank, tied = rank_in([v for d, v in by_day.items() if d[:4] == day[:4]], value)
            row |= {
                # Kept below 100 for a day that is not the highest, whatever the rounding.
                "percentile": np.floor(percentile_of(values, value, among=day in in_season) * 10) / 10,
                "above 99th percentile": "yes" if value > high else "equal" if value == high else "no",
                "rank in its year": rank, "days tied at that rank": tied if tied > 1 else None,
                "among its year's 4 highest": "yes" if rank <= RANK else "no",
            }
        rows.append(row)
    read = [row for row in rows if row["value"] is not None]
    if not read:
        return CapabilityResult(status="insufficient_evidence", reason=NONE_READ)
    frame = pd.DataFrame(rows).astype({
        "value": "float64", "percentile": "float64", "rank in its year": "Int64", "days tied at that rank": "Int64",
    })
    missing = [row["date"] for row in rows if row["value"] is None]
    off_season = [row["date"] for row in read if row["date"] not in in_season]
    above = [row["date"] for row in read if row["above 99th percentile"] == "yes"]
    at_least = [row["date"] for row in read if row["above 99th percentile"] == "equal"]
    top = [row["date"] for row in read if row["among its year's 4 highest"] == "yes"]
    disclosures = [FORMULA, STILL_IN]
    if len(values) < RECOMMENDED_DAYS:
        disclosures.append(FEW_DAYS.format(days=len(values)))
    if missing:
        disclosures.append(f"The monitor has no valid reading on {_prose(missing)}.")
    if off_season:
        disclosures.append(OFF_SEASON.format(days=_prose(off_season)))
    if at_least:
        disclosures.append(AT_P99.format(days=_prose(at_least)))
    disclosures.append("Ranks count every day of the year with a reading, and days with the same value share the higher rank.")
    if p.last_year.year >= call.today.year:
        disclosures.append(NOT_OVER.format(year=p.last_year.year))
    disclosures.append(NOT_A_FINDING)
    summary: dict[str, JsonValue] = {
        "percentile_99": f"{reference_text(high, unit)} {unit}".strip(), "season_days": len(values), "days_with_readings": len(read),
        "above_99th": _prose(above) if above else "none", "among_four_highest": _prose(top) if top else "none",
        "day_values": "; ".join(f"{row['date']} {_shown(row['value'], unit)} {unit}, percentile {row['percentile']:.1f}, rank {row['rank in its year']} in its year" for row in read),
    }
    record = await call.mint("table", frame, derived(source, "Each chosen day against the monitor's own record"))
    return call.done(record, summary=summary, values={"p99": high}, disclosures=tuple(disclosures))


day_ranks = Capability(
    name="operations.day_ranks",
    description="Each chosen day's percentile among several years of season days, and its rank within its year.",
    params=RanksParams,
    output_kind="table",
    label="Ranking the chosen days",
    method=(
        "Each chosen day was placed among {summary.season_days} season days by percentile and among its own year's days by "
        "rank; the 99th percentile is {summary.percentile_99}."
    ),
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_day_ranks,
)

CAPABILITIES: tuple[Capability[Any], ...] = (season_days, day_ranks)
