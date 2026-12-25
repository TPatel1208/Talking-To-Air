"""Averaging a measurement over the days someone chose, and over other days to compare them with.

A day is a local standard-time day, as a ground monitor's day is. Times are in
UTC, so they are moved by the offset given, or by ``round(longitude / 15)``
hours for the place the data records. Data stamped only at midnight holds one
value per date, so its dates are used as they are; weather is always hourly.
"""
from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Self

import pandas as pd
from pydantic import Field, JsonValue, model_validator

from tta_backend.domain.analysis.chosen_days import DailyMeans, daily_means, group_rows
from tta_backend.domain.analysis.reduction import regional_series
from tta_backend.domain.analysis.wind import with_vector
from tta_backend.domain.weather.variables import VARIABLES, WIND_COMPONENTS
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted, number, refusal, region_title
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import (
    derived,
    insufficient,
    open_grid_input,
    open_series_input,
    refuse,
    valid_days,
)
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.operations.wind import check_wind
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.handles.errors import HandleError
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.results import INVERSION, OVERLAP, RATIO

__all__ = ["CAPABILITIES", "GROUP", "average_days"]

MAX_CHOSEN = 100
# Listed day by day when there are at most this many in a group.
MAX_SHOWN = 20
# A country's clock can be this far from its longitude; further is taken as a mistake, such as a lost minus sign.
MAX_OFFSET_ERROR = 3.5
# Its times are already in local standard time.
LOCAL_OPERATIONS = frozenset({"sources.monitors.local_hours"})

NO_PLACE = (
    "{name}: the data does not record where it is, so local days are not known; give utc_offset_hours, the place's "
    "standard time (for example -5 for New Jersey, -7 for Utah)."
)
WRONG_OFFSET = "{name}: utc_offset_hours {given} does not fit the place's longitude, which is near UTC{near}; check its sign."
DAILY_HOURS = "{name}: the data has one value a day, so hours cannot be chosen."
GRID_DIRECTION = "{name}: a direction needs a wind_speed series, not a grid."
NO_DAYS = "None of the {which} has enough data to average: {why}."

LOCAL = "Days are local standard time, UTC{offset}, {basis}; daylight saving time is not applied."
FROM_LONGITUDE = "estimated from longitude, so it can be an hour off near a time zone's edge"
GIVEN = "as given"
AS_DATED = "The data has one value a day, used under its own date."
LEFT_OUT = "Left out for having under three quarters of the {expected} hours a full day holds here{where}: {days}."
LAST_EVENING = "A local day can run into the next UTC day, so fetching one more UTC day on each side may complete it."
WIDE = "The area spans more than one time zone; one offset was used for all of it."
AT_SOME = ", at one or more lines"
ABSENT = "No data for {days}."
SOME_HOURS = "{count} averaged from fewer than all {expected} hours; the lowest had {least}."
UNEVEN = "{count} of {lines} lines lack some of the days, so their means cover different days."
NOT_CAUSE = "A difference between two sets of days shows what went with them, not what caused it."
APART = OVERLAP + "none; every chosen day was {side} than every comparison day, by at least {gap}."
MIXED = (
    OVERLAP + "the chosen days ran from {low} to {high} and the comparison days from {low_compared} to {high_compared}. "
    "{exceptions}, so the difference holds on average, not for every day."
)
MIXED_LINES = OVERLAP + "at {count} of {lines} lines the two sets of days overlap, so the difference holds on average there, not for every day."
NO_INVERSION = INVERSION + "surface air temperature alone cannot show one; that takes temperatures at more than one height."
SHARE = RATIO + "the chosen days' mean is {share} the comparison days' mean."
# Their zero is a convention or far from any value seen, or they carry a sign, so one mean over another means nothing.
NO_RATIO = WIND_COMPONENTS | {
    "air_temperature", "dew_point", "temperature_850hpa", "sea_level_pressure", "surface_pressure",
    "height_500hpa", "height_850hpa",
}
HOURLY_RAIN = "Precipitation is the mean amount per hour, not a day's total."


class AverageDaysParams(Params):
    data: Annotated[str, handle_param("series", "grid"), Field(
        description="An hourly or daily series, or a grid with a time axis, which is first averaged over its area.",
    )]
    days: Annotated[list[date], Field(min_length=1, max_length=MAX_CHOSEN, description="The local days to average, such as the worst days.")]
    compare_days: Annotated[list[date], Field(
        max_length=MAX_CHOSEN, description="Other days to average and compare with, such as the cleanest days.",
    )] = []
    direction: Annotated[str | None, handle_param("series"), Field(
        description="With a wind_speed series: the wind_direction series of the same stations, to add the direction of the mean wind.",
    )] = None
    start_hour: int | None = Field(default=None, ge=0, le=23, description="With end_hour: keep local standard hours from this one, such as 12 to 16 for afternoon mixing height.")
    end_hour: int | None = Field(default=None, ge=1, le=24, description="The local hour to stop before.")
    utc_offset_hours: float | None = Field(
        default=None, ge=-12, le=14, description="The place's standard time from UTC, such as -7 for Utah; estimated from longitude when left out.",
    )

    @model_validator(mode="after")
    def _sensible(self) -> Self:
        if set(self.days) & set(self.compare_days):
            raise ValueError("a day is in days or in compare_days, not both")
        if (self.start_hour is None) != (self.end_hour is None):
            raise ValueError("start_hour and end_hour are given together")
        if self.start_hour is not None and self.end_hour is not None and self.start_hour >= self.end_hour:
            raise ValueError("start_hour is before end_hour")
        return self


async def _longitude(call: Call[Any], record: HandleRecord) -> float | None:
    """The middle longitude of the place ``record`` or the area it names covers; None when neither says."""
    region = record.descriptor.region
    if not isinstance(region, dict):
        return None
    point, bounds = region.get("point"), region.get("bounds")
    if isinstance(point, list) and len(point) == 2:
        return float(point[1])  # type: ignore[arg-type]
    if isinstance(bounds, list) and len(bounds) == 4:
        return (float(bounds[0]) + float(bounds[2])) / 2  # type: ignore[arg-type]
    area = region.get("area")
    if isinstance(area, str) and area != record.id:
        try:
            return await _longitude(call, await call.env.resolver.get(call.user_id, area))
        except HandleError:
            return None
    return None


def _signed(offset: float) -> str:
    return f"{offset:+g}"


def _is_weather(quantity: str | None) -> bool:
    return bool(quantity) and str(quantity).split()[0] in VARIABLES


async def _offset(call: Call[AverageDaysParams], record: HandleRecord, frame: pd.DataFrame) -> tuple[float | None, str]:
    """The hours from UTC to local standard time, None when the times are already dates, and the wording for it."""
    given = call.params.utc_offset_hours
    if record.operation in LOCAL_OPERATIONS:
        return 0.0, "Days and hours are local standard time, as the monitors record them."
    if (frame["time"] == frame["time"].dt.normalize()).all() and not _is_weather(record.descriptor.quantity):
        return None, AS_DATED
    lon = await _longitude(call, record)
    near = None if lon is None else round(lon / 15)
    if given is None:
        if near is None:
            raise refusal(call, NO_PLACE, "place_unknown")
        return float(near), LOCAL.format(offset=_signed(near), basis=FROM_LONGITUDE)
    if near is not None and abs(given - near) > MAX_OFFSET_ERROR:
        raise refusal(call, WRONG_OFFSET, "offset_unlikely", given=_signed(given), near=_signed(near))
    return given, LOCAL.format(offset=_signed(given), basis=GIVEN)


def _table(first: pd.DataFrame, second: pd.DataFrame | None) -> pd.DataFrame:
    """One row per line, the comparison days' columns and the difference beside the chosen days'."""
    if second is None:
        return first
    table = first.merge(second, on="series", how="outer", suffixes=("", "_compared"))
    table["difference"] = table["mean"] - table["mean_compared"]
    return table.astype({"days": "Int64", "days_compared": "Int64"})


def _listed(days: list[str]) -> str:
    more = len(days) - MAX_SHOWN
    return ", ".join(days[:MAX_SHOWN]) + (f" and {more} more" if more > 0 else "")


def _coverage(means: DailyMeans, wanted: list[str]) -> list[str]:
    """What the chosen days lack: days left out, days with no data and days short of some hours."""
    lines: list[str] = []
    partial = means.partial[means.partial["date"].isin(wanted)]
    if len(partial):
        lines.append(LEFT_OUT.format(expected=means.expected, where=AT_SOME if len(means.days["series"].unique()) > 1 else "", days=_listed(sorted(set(partial["date"])))))
    absent = [day for day in wanted if day not in set(means.days["date"]) | set(means.partial["date"])]
    if absent:
        lines.append(ABSENT.format(days=_listed(absent)))
    if means.expected is not None:
        used = means.days[means.days["date"].isin(wanted)]
        short = used[used["hours"] < means.expected]
        if len(short):
            count = counted(len(short), "daily mean") + (" was" if len(short) == 1 else " were")
            lines.append(SOME_HOURS.format(count=count, expected=means.expected, least=int(short["hours"].min())))
        if len(partial) or len(short):
            lines.append(LAST_EVENING)
    return lines


def _overlaps(first: pd.DataFrame, second: pd.DataFrame) -> tuple[bool, list[str]]:
    """Whether a line's chosen days (date, value) lie below its comparison days on average, and the days of either
    set that reach into the other's range."""
    lower = bool(first["value"].mean() < second["value"].mean())
    if lower:
        inside = [second[second["value"] <= first["value"].max()], first[first["value"] >= second["value"].min()]]
    else:
        inside = [second[second["value"] >= first["value"].min()], first[first["value"] <= second["value"].max()]]
    # The set with fewer such days names the exceptions.
    fewest = min((rows for rows in inside if len(rows)), key=len, default=inside[0])
    return lower, [f"{row.date} ({row.value:.4g})" for row in fewest.sort_values("date").itertuples()]


def _overlap_line(days: pd.DataFrame, chosen: list[str], compared: list[str], unit: str | None) -> str | None:
    """How far the two sets of days are apart, in words; None when each has a single day."""
    pairs = []
    for _, rows in days.groupby("series"):
        first, second = rows[rows["date"].isin(chosen)], rows[rows["date"].isin(compared)]
        if len(first) and len(second) and len(first) + len(second) > 2:
            pairs.append((first, second, *_overlaps(first, second)))
    if not pairs:
        return None
    if len(pairs) > 1:
        return MIXED_LINES.format(count=sum(bool(exceptions) for *_, exceptions in pairs), lines=len(pairs))
    [(first, second, lower, exceptions)] = pairs
    a, b, shown = first["value"], second["value"], f" {unit}" if unit else ""
    if not exceptions:
        gap = b.min() - a.max() if lower else a.min() - b.max()
        return APART.format(side="lower" if lower else "higher", gap=f"{gap:.3g}{shown}")
    return MIXED.format(
        low=f"{a.min():.4g}", high=f"{a.max():.4g}{shown}", low_compared=f"{b.min():.4g}", high_compared=f"{b.max():.4g}{shown}",
        exceptions=_listed(exceptions) + (" reaches" if len(exceptions) == 1 else " reach") + " into the other set's range",
    )


def _share(quantity: str | None, unit: str | None, mean: float, compared: float) -> str | None:
    """The chosen mean over the comparison mean in words; None where a ratio means nothing."""
    if quantity in NO_RATIO or unit in ("degC", "degF") or mean < 0 or compared <= 0:
        return None
    ratio = mean / compared
    return SHARE.format(share=f"{ratio:.1f} times" if ratio >= 2 else f"{ratio:.0%} of")


async def _average_days(call: Call[AverageDaysParams]) -> CapabilityResult:
    p = call.params
    source = call.handle("data")
    unit, masking = source.descriptor.unit, source.descriptor.masking
    if source.kind == "grid":
        if p.direction is not None:
            raise refusal(call, GRID_DIRECTION, "wrong_wind_part")
        grid = await open_grid_input(call, "data")
        if not grid.has_time:
            raise refuse(call, "no_time_axis", param="data")
        raw = await call.compute(regional_series, grid.data, "mean")
        raw["series"] = region_title(source)
        frame, unit, masking = series_frame(raw), grid.unit, grid.masking
    else:
        frame = (await open_series_input(call, "data", None)).frame
        frame = frame[valid_days(frame)]
    if p.direction is not None:
        direction = await open_series_input(call, "direction", None, circular=True)
        check_wind(call, source, direction.record, ("wind_speed", "wind_direction"))
        frame = await call.compute(with_vector, frame, direction.frame)
    if frame.empty:
        return insufficient(source.descriptor.summary)

    offset, basis = await _offset(call, source, frame)
    hours = None if p.start_hour is None or p.end_hour is None else (p.start_hour, p.end_hour)
    if offset is None and hours is not None:
        raise refusal(call, DAILY_HOURS, "no_hours")
    means = await call.compute(daily_means, frame, offset, hours)

    chosen, compared = (sorted({d.isoformat() for d in days}) for days in (p.days, p.compare_days))
    first = group_rows(means.days, chosen)
    second = group_rows(means.days, compared) if compared else None
    coverage = _coverage(means, [*chosen, *compared])
    for rows, which in ((first, "chosen days"), (second, "comparison days")):
        if rows is not None and rows.empty:
            return insufficient(
                source.descriptor.summary, reason=NO_DAYS.format(which=which, why=" ".join(coverage).rstrip(".") or "no data"),
            )
    table = await call.compute(_table, first, second)
    both = table if second is None else table.dropna(subset=["mean", "mean_compared"])
    if both.empty:
        return insufficient(source.descriptor.summary, reason=NO_DAYS.format(
            which="lines", why="no line has data on both the chosen and the comparison days",
        ))

    window = "" if hours is None else f", {hours[0]:02d}:00 to {hours[1]:02d}:00 local standard time"
    record = await call.mint(
        "table", table,
        derived(source, f"Averages over chosen days{window} of {source.descriptor.summary}", unit=unit, masking=masking),
        parameters={**call.recorded, "utc_offset_used": offset},
    )
    summary: dict[str, JsonValue] = {
        "mean": number(both["mean"].mean()), "lines": len(both), "days_used": int(first["days"].max()), "days_asked": len(chosen),
    }
    if second is not None:
        summary |= {
            "compared_mean": number(both["mean_compared"].mean()), "difference": number(both["difference"].mean()),
            "compared_days_used": int(second["days"].max()), "compared_days_asked": len(compared),
        }
    values: dict[str, JsonValue] = {"rows": "each line's own mean, days used, lowest and highest daily mean" + (", and difference" if compared else "")}
    if len(table) == 1:
        by_day = dict(zip(means.days["date"], means.days["value"], strict=True))
        for key, days in (("day_means", chosen), ("compared_day_means", compared)):
            if days:
                values[key] = list[JsonValue]([f"{day}={by_day[day]:.4g}" for day in days if day in by_day][:MAX_SHOWN])
        if "direction" in table:
            summary["direction"] = number(table["direction"].iloc[0])
            if second is not None:
                summary["compared_direction"] = number(table["direction_compared"].iloc[0])

    bounds = source.descriptor.region.get("bounds") if isinstance(source.descriptor.region, dict) else None
    wide = offset is not None and isinstance(bounds, list) and len(bounds) == 4 and float(bounds[2]) - float(bounds[0]) > 15  # type: ignore[arg-type]
    disclosures = [basis, *([WIDE] if wide else []), *coverage]
    short = table[(table["days"].fillna(0) < len(chosen)) | (table["days_compared"].fillna(0) < len(compared) if second is not None else False)]
    if len(table) > 1 and len(short):
        disclosures.append(UNEVEN.format(count=len(short), lines=len(table)))
    if source.descriptor.quantity == "precipitation":
        disclosures.append(HOURLY_RAIN)
    if second is not None:
        if overlap := _overlap_line(means.days, chosen, compared, unit):
            disclosures.append(overlap)
        if share := _share(source.descriptor.quantity, unit, float(both["mean"].mean()), float(both["mean_compared"].mean())):
            disclosures.append(share)
        if source.descriptor.quantity == "air_temperature":
            disclosures.append(NO_INVERSION)
        disclosures.append(NOT_CAUSE)
    return call.done(record, summary=summary, values=values, disclosures=tuple(disclosures))


average_days = Capability(
    name="operations.average_days",
    description=(
        "The average of a series or grid over days you choose, such as the worst days, beside its average over other days, such "
        "as the cleanest, with the difference; days are local, and wind direction is averaged as a vector."
    ),
    params=AverageDaysParams,
    output_kind="table",
    label="Averaging over chosen days",
    method=(
        "Each chosen day was averaged first and the days then averaged with equal weight, over up to {summary.days_used} of "
        "{summary.days_asked} chosen days; across several lines, the lines' means were averaged."
    ),
    retrieves=False,
    retry_safe=True,
    run=_average_days,
)


CAPABILITIES: tuple[Capability[Any], ...] = (average_days,)
