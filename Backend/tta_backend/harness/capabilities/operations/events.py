"""Days that stand out: each day's peak, and what is above a threshold or a standard."""
from __future__ import annotations

from typing import Annotated, Any, Iterable, Literal, Self

import pandas as pd
from pydantic import Field, JsonValue, model_validator

from tta_backend.datasets.standards import load_standards
from tta_backend.domain.analysis.checks import units_mismatch
from tta_backend.domain.analysis.peaks import daily_line_means, daily_peaks_grid, daily_peaks_series
from tta_backend.domain.analysis.thresholds import (
    UnknownStandard,
    grid_exceedances,
    naaqs_for,
    reporting_decimals,
    series_exceedances,
)
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted, number, plain, refusal
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.failures import STANDARD_REQUIRED, failure
from tta_backend.harness.capabilities.operations.common import (
    MAX_LISTED,
    derived,
    insufficient,
    open_grid_input,
    open_series_input,
    refuse,
    valid_days,
)
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.results import RANKING

__all__ = ["CAPABILITIES", "GROUP", "daily_peak", "threshold"]

Pollutant = Literal["o3", "pm25", "pm10", "no2", "so2", "co"]
_DURATION_ORDER = ("1-hour", "8-hour", "24-hour", "annual")


def _by_duration(periods: Iterable[str]) -> list[str]:
    """Averaging periods shortest first; any not in the table follow, by name."""
    rank = {period: i for i, period in enumerate(_DURATION_ORDER)}
    return sorted(dict.fromkeys(periods), key=lambda period: (rank.get(period, len(rank)), period))


def _pollutant_periods(pollutant: str) -> list[str]:
    return _by_duration(s.averaging_period for s in load_standards()[pollutant].naaqs)


_AVERAGING_PERIODS = _by_duration(s.averaging_period for p in load_standards().values() for s in p.naaqs)
_AVERAGING_DESCRIPTION = (
    "Which of the pollutant's standards, required when it has several; one of: " + ", ".join(_AVERAGING_PERIODS) + "."
)


def _dates(frame: pd.DataFrame, column: str = "date") -> list[JsonValue]:
    return [str(d) for d in list(dict.fromkeys(frame[column].dropna().astype(str)))[:MAX_LISTED]]


async def _opened(call: Call[Any], line: str | None) -> tuple[HandleRecord, Any, str | None, JsonValue]:
    """The input's record, its field or frame, its unit and its masking provenance."""
    source = call.handle("data")
    if source.kind == "grid":
        if line is not None:
            raise refuse(call, "line_not_found", param="data", line=line)
        grid = await open_grid_input(call, "data")
        return source, grid, grid.unit, grid.masking
    series = await open_series_input(call, "data", line)
    return source, series, series.unit, source.descriptor.masking


# daily_peak

MEAN_OF_GRID = "{name}: across=mean is for a series; for a grid, run operations.regional_series first."
# How many of the highest and of the lowest days are given with their values.
RANKED_DAYS = 10


def _ranked(table: pd.DataFrame, *, highest: bool) -> list[JsonValue]:
    """The days with the highest or lowest peaks, most extreme first and tied days by date, as date=value."""
    ordered = table.sort_values(["value", "date"], ascending=[not highest, True], kind="stable").head(RANKED_DAYS)
    return [f"{day}={float(f'{value:.6g}')}" for day, value in zip(ordered["date"], ordered["value"], strict=True)]


class DailyPeakParams(Params):
    data: Annotated[str, handle_param("grid", "series"), Field(description="A grid with a time axis, or a series.")]
    line: str | None = Field(default=None, description="For a series with several lines, the one line to use.")
    across: Literal["highest", "mean"] = Field(
        default="highest",
        description="For a series with several lines, such as monitors: a day's value is the highest line, or the mean of all the lines, which suits a place as a whole.",
    )


HIGHEST_LINE = RANKING + "each day's value is the highest of its {lines} lines, such as monitors, not an average of them, which can rank the days differently."
HIGHEST_CELL = RANKING + "each day's value is its highest grid cell, not an average over the area."
MEAN_LINES = RANKING + "each day's value is the plain mean of its lines, such as monitors, not an area-weighted average."
FEWER_LINES = RANKING + "{days} had fewer than {lines} lines with data, so those means are not of the same places."


async def _daily_peak(call: Call[DailyPeakParams]) -> CapabilityResult:
    source, opened, unit, masking = await _opened(call, call.params.line)
    if source.kind == "grid":
        if not opened.has_time:
            raise refuse(call, "no_time_axis", param="data")
        if call.params.across == "mean":
            raise refusal(call, MEAN_OF_GRID, "mean_of_grid")
        table = await call.compute(daily_peaks_grid, opened.data)
        where, basis = "grid cell", [HIGHEST_CELL]
    else:
        lines, mean = int(opened.frame["series"].nunique()), call.params.across == "mean"
        frame = opened.frame[valid_days(opened.frame)] if mean else opened.frame
        table = await call.compute(daily_line_means if mean else daily_peaks_series, frame)
        where, basis = "reading", []
        if lines > 1:
            basis.append(MEAN_LINES if mean else HIGHEST_LINE.format(lines=lines))
        if mean and (short := int((table["lines"] < lines).sum())):
            basis.append(FEWER_LINES.format(days=counted(short, "day"), lines=lines))
    if table.empty:
        return insufficient(source.descriptor.summary)
    record = await call.mint(
        "table", table,
        derived(source, f"Daily {'means across the lines' if call.params.across == 'mean' else 'peaks'} of {source.descriptor.summary}", unit=unit, masking=masking),
    )
    top = table.loc[table["value"].idxmax()]
    location: JsonValue = (
        {"lat": float(top["lat"]), "lon": float(top["lon"])} if source.kind == "grid" else str(top["series"])
    )
    summary: dict[str, JsonValue] = {
        "days": len(table),
        "max": number(top["value"]),
        "max_date": str(top["date"]),
        "max_time": str(top["time"]),
        "max_location": location,
    }
    values: dict[str, JsonValue] = {"where": where, "dates": _dates(table), "dates_truncated": len(table) > MAX_LISTED}
    values |= {"highest_days": _ranked(table, highest=True), "lowest_days": _ranked(table, highest=False)}
    values["how"] = (
        "value is the mean of its lines, each averaged over the day first" if call.params.across == "mean"
        else f"highest value was found over every valid {where} and time step"
    )
    return call.done(record, summary=summary, values=values, disclosures=tuple(basis))


daily_peak = Capability(
    name="operations.daily_peak",
    description=(
        "Each day's highest value of a grid with a time axis or a series, with when and where it occurred, or its mean across a "
        "series' lines, as a table; the highest and lowest days come with their values."
    ),
    params=DailyPeakParams,
    output_kind="table",
    label="Finding daily peaks",
    method="Each day's {how}, for {summary.days} days.",
    retrieves=False,
    retry_safe=True,
    run=_daily_peak,
)


# threshold


class ThresholdParams(Params):
    data: Annotated[str, handle_param("grid", "series"), Field(description="A grid or a series.")]
    level: float | None = Field(default=None, description="The threshold, in the data's unit.")
    pollutant: Pollutant | None = Field(default=None, description="Use this pollutant's NAAQS level instead of a level.")
    averaging_period: str | None = Field(default=None, description=_AVERAGING_DESCRIPTION)
    line: str | None = Field(default=None, description="For a series with several lines, the one line to use.")

    @model_validator(mode="after")
    def _one_threshold(self) -> Self:
        if (self.level is None) == (self.pollutant is None):
            raise ValueError("give a level or a pollutant, not both")
        if self.averaging_period is not None and self.pollutant is None:
            raise ValueError("averaging_period goes with pollutant")
        return self


async def _threshold(call: Call[ThresholdParams]) -> CapabilityResult:
    p = call.params
    source, opened, unit, masking = await _opened(call, p.line)
    disclosures: list[str] = []
    level_unit: str | None
    if p.pollutant is not None:
        try:
            standard = naaqs_for(p.pollutant, p.averaging_period)
        except UnknownStandard:
            raise refuse(
                call, "unknown_standard", pollutant=p.pollutant, averaging_period=p.averaging_period,
                periods=", ".join(_pollutant_periods(p.pollutant)),
            ) from None
        if isinstance(standard, list):
            raise failure(
                STANDARD_REQUIRED, name=call.capability.name, pollutant=p.pollutant,
                standards=", ".join(_by_duration(standard)),
            )
        mismatch = units_mismatch(unit, standard.unit)
        if mismatch is not None:
            facts = mismatch.facts
            raise refuse(
                call, "standard_unit_mismatch", pollutant=p.pollutant,
                a=facts.get("a") or "no declared unit", b=facts.get("b") or standard.unit,
            )
        level, level_unit = standard.level, standard.unit
        name = f"the {p.pollutant} {standard.averaging_period} NAAQS level of {level:g} {level_unit}"
        truncate_for = p.pollutant
        decimals = reporting_decimals(p.pollutant)
        comparison = f"truncated to {decimals} decimal(s) ({level_unit}) before comparing, as for the AQI category"
        disclosures.append(
            f"Values were compared with {name}; the standard's averaging and form "
            f"({standard.form}) were not computed, so a value above it is not a violation."
        )
        disclosures.append(f"Each value was {comparison}, so a value counts as above the level only once truncated.")
    else:
        assert p.level is not None
        level, level_unit = p.level, unit
        name = f"a threshold of {level:g}" + (f" {level_unit}" if level_unit else "")
        truncate_for = None
        comparison = "compared as given, without truncation"

    if source.kind == "grid":
        table, overall = await call.compute(grid_exceedances, opened.data, level, truncate_for=truncate_for)
        days = table[table["cells_above"] > 0]
        what = "days"
    else:
        table, overall = await call.compute(series_exceedances, opened.frame, level, truncate_for=truncate_for)
        days = table
        what = "values"
    if not overall["days_with_data"]:
        return insufficient(source.descriptor.summary)
    record = await call.mint(
        "table", table,
        derived(source, f"{what.capitalize()} above {name} in {source.descriptor.summary}", unit=level_unit, masking=masking),
    )
    summary: dict[str, JsonValue] = {
        "level": level, "unit": level_unit, "truncated": truncate_for is not None,
        **{k: plain(v) for k, v in overall.items()},
    }
    values: dict[str, JsonValue] = {
        "standard": name,
        "comparison": comparison,
        "days": _dates(days),
        "days_truncated": int(days["date"].nunique()) > MAX_LISTED,
    }
    return call.done(record, summary=summary, values=values, disclosures=tuple(disclosures))


threshold = Capability(
    name="operations.threshold",
    description="What in a grid or series is above a level, given or taken from a pollutant's NAAQS, as a table; a grid reports the area above.",
    params=ThresholdParams,
    output_kind="table",
    label="Checking against a threshold",
    method=(
        "Values were compared with {standard} ({comparison}), a value exceeding it when above it; "
        "{summary.days_above} of {summary.days_with_data} days with data had a value above it."
    ),
    retrieves=False,
    retry_safe=True,
    run=_threshold,
)


CAPABILITIES: tuple[Capability[Any], ...] = (daily_peak, threshold)
