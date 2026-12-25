"""Matching EMBER's modelled fire part of ozone with monitor readings, monitor by monitor and day by day.

A reading is the daily maximum 8-hour average, which is what EMBER models; it
is put in ppb, EMBER's unit. Readings and model values are paired by monitor
id and local day. A monitor-day that lacks either one keeps its row with the
gap shown, and a missing model value is never read as no fire effect.
Workflows run this; it is not offered to explorations.
"""
from __future__ import annotations

import datetime
from collections.abc import Iterable
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field, JsonValue

from tta_backend.datasets.printing import prose_dates
from tta_backend.domain.monitors.pollutants import POLLUTANTS, convert
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import derived, refuse
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.capabilities.sources.ember import MODERATE
from tta_backend.harness.handles.model import Period
from tta_backend.harness.results import BELOW_STANDARD, FLAGGED_EVENTS, MODEL_TOO_LOW

__all__ = ["CAPABILITIES", "GROUP", "match_fire_ozone"]

NONE = "none"
# What is listed one by one, and how much of a monitor's name; a step's whole result must fit the trace's 4 KB.
MAX_DAYS_LISTED = 3
MAX_LOW_DAYS_LISTED = 1
MAX_FLAGGED_LISTED = 4
MAX_NAME_CHARS = 32
UNIT = "ppb"
OZONE = f"{POLLUTANTS['o3'].name} concentration"
MEASURED = "measured (ppb)"
ABOVE_STANDARD = "above standard"
MODELLED = "modelled with fires (ppb)"
FIRE = "modelled fire part (ppb)"
DIFFERENCE = "model minus measured (ppb)"
BAND = "fire part band"
# In 2023 EMBER's foreign run removes Canadian fires only.
FOREIGN = "Canadian and Mexican fire part (ppb)"
FOREIGN_2023 = "Canadian fire part (ppb)"
BANDS = {"large": "large", "moderate": "moderate", "between": "between minimal and moderate", "minimal": "minimal"}

NO_PAIRS = (
    "No monitor has both an ozone reading and an EMBER value on the same day in the period, so the modelled fire part "
    "cannot be set beside the readings. This says nothing about whether fires affected ozone."
)
ABOVE = "Ozone was above the standard at one or more monitors on {high} of the {read} with readings: {dates}."
NO_HIGH = "Ozone was not above the standard at these monitors on any of the {read} with readings."
ON_DAYS = "Largest modelled fire part at a monitor above the standard, {which}: {parts}."
NOT_MODELLED = (
    "EMBER has no value for {dates} at the monitors above the standard, so the modelled fire part there is unknown, "
    "not zero."
)
SOME_NOT_MODELLED = "On {dates}, EMBER has no value for some of the monitors above the standard."
NO_READING = "{count} with an EMBER value had no reading and could not be compared."
NOT_COVERED = "{count} with a reading had no EMBER value and could not be compared."
LARGEST = "The largest modelled fire part was {largest}."
BIAS = "EMBER's ozone was on average {bias} over {pairs} with both{above}."
BIAS_ABOVE = ", and {bias} over the {pairs} above the standard"
NO_CHECK = "with no reading there to check the model against"
TOO_LOW = MODEL_TOO_LOW + (
    "on {dates}, EMBER's ozone was at least {least:g} ppb lower than measured at a monitor above the standard, enough to "
    "hide a moderate fire effect there, so a small modelled fire part does not rule fires out."
)
FLAGGED = FLAGGED_EVENTS + (
    "AQS holds flagged exceptional-event data for readings above the standard on {dates}; the daily data does not say what "
    "kind of event, so the flag alone is not evidence of smoke."
)
# Fires can add ozone on a day that stays under the standard.
STAYED_BELOW = BELOW_STANDARD + (
    "no reading was above it on {days}, which alone is not evidence that fires added no ozone. Modelled fire part "
    "{which}: {parts}."
)
NOT_SUBTRACTED = (
    "The modelled fire part is not taken from the measured ozone: the two come from different sources and the "
    "difference is not what the monitor would have read without fires."
)


class MatchParams(Params):
    modelled: Annotated[str, handle_param("table"), Field(description="EMBER's daily values at the monitors.")]
    readings: Annotated[str, handle_param("series"), Field(description="Daily ozone readings, one line per monitor.")]
    exceedances: Annotated[str, handle_param("table"), Field(description="The monitor days above the standard.")]
    monitors: Annotated[str, handle_param("points"), Field(description="The monitors, for their names.")]
    start: datetime.date
    end: datetime.date


def _labels(monitors: pd.DataFrame) -> dict[str, str]:
    """Each monitor's name by id, with the id added where monitors share a name."""
    names = {str(row.id): str(row.name) for row in monitors[["id", "name"]].itertuples(index=False)}
    repeated = {name for name in names.values() if list(names.values()).count(name) > 1}
    return {site: f"{name} ({site})" if name in repeated else name for site, name in names.items()}


def _match(
    modelled: pd.DataFrame, readings: pd.DataFrame, exceedances: pd.DataFrame, start: datetime.date, end: datetime.date,
    factor: float,
) -> pd.DataFrame:
    """One row per monitor and day with a reading or a model value, unrounded; ``factor`` puts readings in ppb."""
    valid = readings.dropna(subset=["value"])
    measured = pd.DataFrame({
        "date": valid["time"].dt.strftime("%Y-%m-%d").astype(object), "site_id": valid["series"].astype(str),
        "measured": valid["value"] * factor,
    })
    columns = ["modelled_ozone", "fire_ozone", "foreign_fire_ozone", "band"]
    model = modelled[["date", "site_id", *columns]].astype({"date": str, "site_id": str})
    model = model[model[["modelled_ozone", "fire_ozone"]].notna().any(axis=1)]
    frame = measured.merge(model, on=["date", "site_id"], how="outer", validate="one_to_one")
    frame = frame[frame["date"].between(start.isoformat(), end.isoformat())]
    above = set(zip(exceedances["date"].astype(str), exceedances["site_id"].astype(str), strict=True))
    frame["above"] = [key in above for key in zip(frame["date"], frame["site_id"], strict=True)]
    frame["difference"] = frame["modelled_ozone"] - frame["measured"]
    return frame.sort_values(["date", "site_id"], kind="stable").reset_index(drop=True)


def _table(frame: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    foreign = FOREIGN_2023 if set(frame["date"].str[:4]) == {"2023"} else FOREIGN
    return pd.DataFrame({
        "date": frame["date"],
        "monitor": [labels.get(site, site) for site in frame["site_id"]],
        MEASURED: frame["measured"].round(1),
        ABOVE_STANDARD: [
            "yes" if above else None if pd.isna(value) else "no"
            for above, value in zip(frame["above"], frame["measured"], strict=True)
        ],
        MODELLED: frame["modelled_ozone"].round(1),
        FIRE: frame["fire_ozone"].round(1),
        foreign: frame["foreign_fire_ozone"].round(1),
        BAND: [BANDS.get(band) if isinstance(band, str) else None for band in frame["band"]],
        DIFFERENCE: frame["difference"].round(1),
    })


def _prose(days: Iterable[str]) -> str:
    found = [datetime.date.fromisoformat(day) for day in days]
    return prose_dates(found) if found else NONE


def _days_by_band(high: pd.DataFrame) -> dict[str, list[str]]:
    """Each day above the standard under the band of the largest fire part among the monitors above it."""
    days: dict[str, list[str]] = {band: [] for band in BANDS}
    known = high.dropna(subset=["fire_ozone"])
    for index in known.groupby("date")["fire_ozone"].idxmax():
        days[str(known.at[index, "band"])].append(str(known.at[index, "date"]))
    return days


def _against_measured(difference: float) -> str:
    """How the model's ozone compares with the reading, as ``32.3 ppb higher than measured``."""
    size = float(np.round(difference, 1))
    return "the same as measured" if size == 0 else f"{abs(size):g} ppb {'higher' if size > 0 else 'lower'} than measured"


def _bias(differences: pd.Series, above: pd.Series) -> str:
    high = BIAS_ABOVE.format(
        bias=_against_measured(above.mean()), pairs=counted(len(above), "monitor-day"),
    ) if len(above) else ""
    return BIAS.format(
        bias=_against_measured(differences.mean()), pairs=counted(len(differences), "monitor-day"), above=high,
    )


def _part(row: pd.Series, labels: dict[str, str]) -> tuple[str, str]:
    """A row's fire part with its band, and its monitor with how the model's ozone compares with the reading there."""
    site = str(row["site_id"])
    fit = NO_CHECK if pd.isna(row["difference"]) else f"where the model was {_against_measured(row['difference'])}"
    return f"{float(np.round(row['fire_ozone'], 1)):.1f} ppb ({BANDS[str(row['band'])]})", f"at {_named(site, labels)}, {fit}"


def _parts_by_day(rows: pd.DataFrame, labels: dict[str, str], most: int) -> tuple[str, str]:
    """The largest fire part among the rows of each day, and which days are listed: those with the highest
    readings when there are more than ``most``."""
    known = rows.dropna(subset=["fire_ozone"])
    if known.empty:
        return NONE, ""
    listed = known.groupby("date")["measured"].max().nlargest(most).index
    which = "by day" if known["date"].nunique() <= most else f"on the {counted(most, 'day') if most > 1 else 'day'} with the highest readings"
    kept = known[known["date"].isin(listed)]
    texts = []
    for index in kept.groupby("date")["fire_ozone"].idxmax():
        size, where = _part(kept.loc[index], labels)
        texts.append(f"{_prose([str(kept.at[index, 'date'])])}, {size} {where}")
    return "; ".join(texts), which


def _named(site: str, labels: dict[str, str]) -> str:
    label = labels.get(site, site)
    return label if len(label) <= MAX_NAME_CHARS else label[: MAX_NAME_CHARS - 1] + "…"


def _too_low(high: pd.DataFrame) -> list[str]:
    """The days the model fell short of a reading above the standard by enough to hide a moderate fire part."""
    return sorted(set(high[high["difference"].round(1) <= -MODERATE]["date"]))


def _flagged(high: pd.DataFrame, recorded: JsonValue, labels: dict[str, str]) -> tuple[list[str], str]:
    """The readings above the standard with flagged event data: their days, and each day and monitor as text."""
    marked = {str(item) for item in recorded} if isinstance(recorded, list) else set()
    held = [(day, site) for day, site in zip(high["date"], high["site_id"], strict=True) if f"{day} {site}" in marked]
    found = [f"{_prose([day])} at {_named(site, labels)}" for day, site in held]
    more = f"; and {len(found) - MAX_FLAGGED_LISTED} more" if len(found) > MAX_FLAGGED_LISTED else ""
    return sorted({day for day, _ in held}), "; ".join(found[:MAX_FLAGGED_LISTED]) + more if found else NONE


async def _match_ozone(call: Call[MatchParams]) -> CapabilityResult:
    p = call.params
    source, model_record = call.handle("readings"), call.handle("modelled")
    unit = source.descriptor.unit
    if source.descriptor.quantity != OZONE:
        raise refuse(call, "variable_mismatch", a=source.descriptor.quantity, b="ozone")
    factor = convert(1.0, unit, UNIT)
    if factor is None:
        raise refuse(call, "unit_mismatch", a=unit, b=UNIT)
    modelled, readings = await call.open("modelled"), series_frame(await call.open("readings"))
    exceedances, monitors = await call.open("exceedances"), points_frame(await call.open("monitors"))
    labels = _labels(monitors)
    frame = await call.compute(_match, modelled, readings, exceedances, p.start, p.end, factor)
    differences = frame["difference"].dropna()
    if differences.empty or frame["fire_ozone"].isna().all():
        return CapabilityResult(status="insufficient_evidence", reason=NO_PAIRS)

    has_reading, has_model = frame["measured"].notna(), frame["fire_ozone"].notna()
    high = frame[frame["above"]]
    high_days = sorted(set(high["date"]))
    by_band = _days_by_band(high)
    known_days = {day for days in by_band.values() for day in days}
    unknown = [day for day in high_days if day not in known_days]
    partly = sorted(set(high[high["fire_ozone"].isna()]["date"]) - set(unknown))
    top = frame.loc[frame["fire_ozone"].idxmax()]
    top_day = str(top["date"])
    top_size, top_where = _part(top, labels)
    largest = f"{top_size} on {_prose([top_day])} {top_where}"
    parts, which = _parts_by_day(high, labels, MAX_DAYS_LISTED)
    low = frame[has_reading & ~frame["date"].isin(high_days)]
    low_parts, low_which = _parts_by_day(low, labels, MAX_LOW_DAYS_LISTED)
    above_differences = high["difference"].dropna()
    low_days = _too_low(high)
    flagged_days, flagged = _flagged(high, call.handle("exceedances").parameters.get("event_flagged"), labels)
    read_days = frame[has_reading]["date"].nunique()

    readings_text = counted(read_days, "day")
    if high_days:
        disclosures = [ABOVE.format(high=len(high_days), read=readings_text, dates=_prose(high_days))]
        if parts != NONE:
            disclosures.append(ON_DAYS.format(which=which, parts=parts))
        if low_days:
            disclosures.append(TOO_LOW.format(dates=_prose(low_days), least=MODERATE))
        if flagged_days:
            disclosures.append(FLAGGED.format(dates=_prose(flagged_days)))
        if unknown:
            disclosures.append(NOT_MODELLED.format(dates=_prose(unknown)))
        if partly:
            disclosures.append(SOME_NOT_MODELLED.format(dates=_prose(partly)))
    else:
        disclosures = [NO_HIGH.format(read=readings_text)]
    if low_parts != NONE:
        disclosures.append(STAYED_BELOW.format(days=counted(low["date"].nunique(), "day"), which=low_which, parts=low_parts))
    disclosures += [LARGEST.format(largest=largest), _bias(differences, above_differences)]
    for template, count in (
        (NOT_COVERED, int((has_reading & ~has_model).sum())), (NO_READING, int((~has_reading & has_model).sum())),
    ):
        if count:
            disclosures.append(template.format(count=counted(count, "monitor-day")))
    disclosures.append(NOT_SUBTRACTED)

    summary: dict[str, JsonValue] = {
        "monitor_days_compared": len(differences),
        "days_with_readings": read_days,
        "days_above_standard": len(high_days),
        "above_with_large_impact": _prose(by_band["large"]),
        "above_with_moderate_impact": _prose(by_band["moderate"]),
        "above_between_minimal_and_moderate": _prose(by_band["between"]),
        "above_with_minimal_impact": _prose(by_band["minimal"]),
        "above_not_modelled": _prose(unknown),
        "largest_fire_impact": largest,
        "fire_part_by_day_above_standard": parts,
        "model_too_low_above_standard": _prose(low_days),
        "event_flagged_above_standard": flagged,
        "mean_bias": round(float(differences.mean()), 1),
    }
    if len(above_differences):
        summary["mean_bias_above_standard"] = round(float(above_differences.mean()), 1)
    products: list[JsonValue] = [str(model_record.descriptor.product), str(source.descriptor.product)]
    record = await call.mint(
        "table", _table(frame, labels),
        derived(
            source, "EMBER modelled fire part of ozone beside monitor readings, by monitor and local day",
            quantity=f"{OZONE} and modelled fire part", unit=UNIT, product=None,
            region=model_record.descriptor.region, period=Period(start=p.start.isoformat(), end=p.end.isoformat()),
        ),
        parameters={**call.recorded, "products": products},
    )
    return call.done(
        record, summary=summary,
        values={"largest_impact_day": top_day, "map_title": f"Modelled fire part of daily maximum 8-hour ozone, {_prose([top_day])}"},
        disclosures=tuple(disclosures),
    )


match_fire_ozone = Capability(
    name="operations.match_fire_ozone",
    description="Match EMBER's modelled fire part of ozone with monitor readings, by monitor and day.",
    params=MatchParams,
    output_kind="table",
    label="Matching modelled fire ozone and readings",
    method=(
        "EPA EMBER's modelled ozone and its fire part were set beside each monitor's daily maximum 8-hour ozone by "
        "local day, over {summary.monitor_days_compared} monitor-days with both; readings were converted to ppb and "
        "left otherwise unchanged."
    ),
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_match_ozone,
)

CAPABILITIES: tuple[Capability[Any], ...] = (match_fire_ozone,)
