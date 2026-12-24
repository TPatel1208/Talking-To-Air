"""The ratio of two satellite columns from one instrument, as a map: formaldehyde over NO2.

The two grids are paired scan by scan, each is averaged over the values both
have, and the means are divided (``domain.analysis.ratio``). Only the pairs in
``RATIO_PAIRS`` are divided. Grids that do not line up are refused, never
regridded, which rules out OMI: its NO2 is on 0.25 degree cells and its
formaldehyde on 0.1 degree cells.

Two maps already averaged over time can be divided when they cover the same
dates, with a disclosure that their scans were not paired. A map with time and
one without cannot: nothing says which scans the averaged one holds.

Regime classes are given only when the caller names a threshold set, and never
chosen from the location: the choice is a scientific one.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import xarray as xr
from pydantic import Field, JsonValue

from tta_backend.datasets.registry import CollectionConfig, load_registry
from tta_backend.domain.analysis.checks import disjoint_periods, grid_mismatch, units_mismatch
from tta_backend.domain.analysis.comparison import field_summary, shared_cells
from tta_backend.domain.analysis.ratio import (
    TimePairs,
    class_shares,
    in_midday,
    keep_midday,
    pair_times,
    percentiles,
    ratio_of_means,
)
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import plain, refusal
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import (
    GridInput,
    agreed,
    derived,
    grid_dataset,
    insufficient,
    open_grid_input,
    period_range,
    refuse,
    refuse_mismatch,
    shared_masking,
)
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.handles.model import Period

__all__ = ["CAPABILITIES", "GROUP", "MIN_CELLS", "MIN_DAYS", "RATIO_PAIRS", "THRESHOLDS", "ratio"]

# (numerator quantity, denominator quantity) to the quantity their ratio is.
RATIO_PAIRS: dict[tuple[str, str], str] = {
    ("hcho_total_column", "no2_tropospheric_column"): "hcho_no2_ratio",
}
# Spellings of the unit the NO2 floor is in.
COLUMN_UNITS = frozenset({"molecules/cm^2", "molecules/cm2", "molec/cm^2", "molec/cm2"})
# Jin et al. (2020) used only sites whose long-term OMI NO2 is above this.
DEFAULT_MIN_NO2 = 1.5e15
# One scan's formaldehyde noise is about as large as the column (nearly a third of TEMPO values are negative).
# Independent noise falls with the square root of the count, so two weeks of days leave about a quarter of it.
MIN_DAYS = 14
# Below this many cells, percentiles and class shares would describe a handful of values.
MIN_CELLS = 10
# The months the published thresholds were set for.
WARM_MONTHS = range(5, 11)


@dataclass(frozen=True)
class ThresholdSet:
    """A published transitional range: below it is VOC-limited, above it NOx-limited."""

    low: float
    high: float
    where: str
    source: str
    basis: str


_JIN = "Jin et al. 2020 (doi 10.1021/acs.est.9b07785)"
_JIN_BASIS = "were set with OMI data at about 13:30 local time, May to October"
THRESHOLDS: dict[str, ThresholdSet] = {
    "jin2020_us": ThresholdSet(3.2, 4.1, "seven US cities together", _JIN, _JIN_BASIS),
    "jin2020_los_angeles": ThresholdSet(4.1, 5.0, "Los Angeles", _JIN, _JIN_BASIS),
    "jin2020_houston": ThresholdSet(2.6, 3.5, "Houston", _JIN, _JIN_BASIS),
    "duncan2010": ThresholdSet(
        1.0, 2.0, "the United States", "Duncan et al. 2010 (doi 10.1016/j.atmosenv.2010.03.010)",
        "came from a model and were used with OMI data",
    ),
}
ThresholdName = Literal["jin2020_us", "jin2020_los_angeles", "jin2020_houston", "duncan2010"]
_THRESHOLD_INSTRUMENT = "OMI"

UNSUPPORTED_PAIR = "{name}: {a} over {b} is not a supported ratio; numerator over denominator must be one of: {pairs}."
NOT_A_MEAN = "{name}: {param} is the {stat} over time; the ratio divides means, so pass the retrieved grid or its mean."
INSTRUMENT_MISMATCH = "{name}: the inputs must come from one instrument, and they are from {a} and {b}."
WRONG_UNIT = "{name}: the inputs are in {unit}; the ratio needs molecules/cm^2, the unit its NO2 floor is in."
ONE_TIME_AXIS = (
    "{name}: {param} has no time axis and the other input has one, so their scans cannot be paired; pass both grids "
    "as retrieved."
)
PERIODS_DIFFER = (
    "{name}: the inputs are already averaged and cover different dates ({a} and {b}), so the ratio would mix "
    "different days; pass both grids as retrieved, or averages over the same dates."
)
NO_HOURS = "{name}: the inputs hold no times of day, so hours=midday cannot be applied; use hours=all."

NO_SHARED_SCANS = "Too little valid data: the two grids have no {what} at the same time."
TOO_FEW_CELLS = (
    "Too little valid data: {cells} of {paired} paired cells can be divided and at least {minimum} are needed; {low} have "
    "a mean NO2 under {floor} molecules/cm², and {negative} more a mean HCHO that is not positive."
)

SCREENING = (
    "The HCHO/NO2 ratio compares two satellite columns. It is a screening indicator of whether ozone formation is more "
    "sensitive to NOx or to VOC emissions, not a surface measurement and not a regulatory determination."
)
HIDDEN = (
    "{share:.0%} of the paired cells are hidden: {low} with a mean NO2 under {floor} molecules/cm², where the ratio is "
    "not reliable, and {negative} more with a mean HCHO that is not positive."
)
FEW_DAYS = (
    "{basis}, and this ratio needs at least {minimum}: a short average of formaldehyde is mostly retrieval noise, so "
    "neither single cells nor fine patterns should be read from it."
)
COLD_MONTHS = "The {what} includes {months}. Published thresholds for this ratio were set for May to October."
OTHER_HOURS = (
    "{count} of {total} scans fall outside 11:30 to 15:30 local solar time. The ratio changes through the day, and "
    "published thresholds were set for about 13:30."
)
NOT_PAIRED = (
    "The inputs were already averaged over time, so they were not paired scan by scan: a scan missing from one may "
    "count in the other. The number of days with data is unknown and may be far fewer than the period covers, and so "
    "are the hours of day."
)
PERIODS = "The inputs cover different dates ({a} and {b}); only scans both have were used."
VERSIONS = "The HCHO is product version {a} and the NO2 version {b}, so the two were not processed alike."
CLASSES = (
    "The regime classes are a draft method. They take {low:g} to {high:g} as transitional, lower as VOC-limited and "
    "higher as NOx-limited, for {where}, from {source}. Those thresholds {basis}{applied}. Thresholds vary by city, so "
    "class edges are approximate. The shares are of the area where a ratio is shown, not of the whole area: cells with "
    "low NO2 are left out, and those are often rural."
)


class RatioParams(Params):
    numerator: Annotated[str, handle_param("grid"), Field(description="The formaldehyde (hcho_total_column) grid.")]
    denominator: Annotated[str, handle_param("grid"), Field(description="The NO2 (no2_tropospheric_column) grid.")]
    hours: Literal["all", "midday"] = Field(
        default="all",
        description="midday keeps only scans from 11:30 to 15:30 local solar time, near the hour published thresholds were set for.",
    )
    min_no2: float = Field(
        default=DEFAULT_MIN_NO2, gt=0,
        description="Cells whose mean NO2 (molecules/cm^2) is under this are hidden; the default is from Jin et al. 2020.",
    )
    thresholds: ThresholdName | None = Field(
        default=None,
        description=(
            "Give area shares of VOC-limited, transitional and NOx-limited by a published transitional range: "
            "jin2020_us 3.2 to 4.1 (seven US cities), jin2020_los_angeles 4.1 to 5.0, jin2020_houston 2.6 to 3.5, "
            "duncan2010 1 to 2 (older, model based). Thresholds vary by city; leave it out unless classes are wanted."
        ),
    )


def _config(grid: GridInput) -> CollectionConfig | None:
    return load_registry().get(grid.record.descriptor.product or "")


def _span(period: Period | None) -> str:
    return "unrecorded dates" if period is None else f"{period.start[:10]} to {period.end[:10]}"


def _check(call: Call[RatioParams], a: GridInput, b: GridInput) -> str:
    """The ratio's quantity, once the inputs are known to be divisible."""
    da, db = a.record.descriptor, b.record.descriptor
    quantity = RATIO_PAIRS.get((da.quantity or "", db.quantity or ""))
    if quantity is None:
        raise refusal(
            call, UNSUPPORTED_PAIR, "unsupported_pair", a=da.quantity or "an unrecorded quantity",
            b=db.quantity or "an unrecorded quantity", pairs=", ".join(f"{n} over {d}" for n, d in RATIO_PAIRS),
        )
    for param, grid in (("numerator", a), ("denominator", b)):
        stat = grid.record.parameters.get("stat")
        if grid.record.operation == "operations.aggregate_time" and stat != "mean":
            raise refusal(call, NOT_A_MEAN, "not_a_mean", param=param, stat=stat)
    ca, cb = _config(a), _config(b)
    if ca is None or cb is None or not ca.instrument or ca.instrument != cb.instrument:
        names = [(c.instrument if c is not None else "") or "an unrecorded instrument" for c in (ca, cb)]
        raise refusal(call, INSTRUMENT_MISMATCH, "instrument_mismatch", a=names[0], b=names[1])
    mismatch = grid_mismatch(a.data["lat"].values, a.data["lon"].values, b.data["lat"].values, b.data["lon"].values)
    if mismatch is None and not {a.unit, b.unit} <= COLUMN_UNITS:
        mismatch = units_mismatch(a.unit, b.unit)
        if mismatch is None:
            raise refusal(call, WRONG_UNIT, "wrong_unit", unit=a.unit or "no recorded unit")
    mismatch = mismatch or disjoint_periods(period_range(a), period_range(b))
    if mismatch is not None:
        raise refuse_mismatch(call, mismatch)
    if a.has_time != b.has_time:
        raise refusal(call, ONE_TIME_AXIS, "one_time_axis", param="denominator" if a.has_time else "numerator")
    if not a.has_time and da.period != db.period:
        raise refusal(call, PERIODS_DIFFER, "periods_differ", a=_span(da.period), b=_span(db.period))
    return quantity


def _one_step(data: xr.DataArray) -> xr.DataArray:
    """One time step, which is enough to compare the cells two grids hold."""
    return data.isel(time=0) if "time" in data.dims and data.sizes["time"] else data


def _pairs(call: Call[RatioParams], a: GridInput, b: GridInput) -> TimePairs | None:
    pairs = pair_times(a.data, b.data) if a.has_time else None
    if call.params.hours == "midday":
        if pairs is None or pairs.hours is None:
            raise refusal(call, NO_HOURS, "no_hours")
        pairs = keep_midday(pairs)
    return pairs


def _common_period(a: Period | None, b: Period | None) -> Period | None:
    """The dates both periods cover."""
    if a is None or b is None or a == b:
        return agreed(a, b)  # type: ignore[no-any-return]
    return Period(start=max(a.start[:10], b.start[:10]), end=min(a.end[:10], b.end[:10]))


def _period_days(period: Period | None) -> list[str]:
    if period is None:
        return []
    start, end = (datetime.date.fromisoformat(text[:10]) for text in (period.start, period.end))
    return [(start + datetime.timedelta(days=n)).isoformat() for n in range((end - start).days + 1)]


def _scientific(value: float) -> str:
    """A column amount as "1.5 × 10¹⁵"."""
    mantissa, exponent = f"{value:.2e}".split("e")
    power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{float(mantissa):g} × 10{power}"


def _time_notes(out: dict[str, Any], period: Period | None) -> list[str]:
    """What the days, months and hours used say about how far to trust the ratio."""
    notes: list[str] = []
    paired = bool(out["days"])
    days: list[str] = out["days"] or _period_days(period)
    typical = out["median_days"] if paired else len(days)
    if days and typical < MIN_DAYS:
        counted = f"{typical:g} day{'' if typical == 1 else 's'}"
        basis = f"Half of the cells have data on {counted} or fewer" if paired else f"The averages span at most {counted}"
        notes.append(FEW_DAYS.format(basis=basis, minimum=MIN_DAYS))
    months = sorted({int(day[5:7]) for day in days} - set(WARM_MONTHS))
    if months:
        notes.append(COLD_MONTHS.format(what="data" if paired else "period", months=", ".join(datetime.date(2000, m, 1).strftime("%B") for m in months)))
    hours = out["hours"] or []
    outside = sum(not in_midday(hour) for hour in hours)
    if outside:
        notes.append(OTHER_HOURS.format(count=outside, total=len(hours)))
    return notes


def _classes(field: xr.DataArray, name: str, instrument: str) -> tuple[dict[str, JsonValue], str]:
    """The area share of each regime, and the disclosure of where the thresholds come from."""
    chosen = THRESHOLDS[name]
    below, between, above = class_shares(field, chosen.low, chosen.high)
    applied = "" if instrument.startswith(_THRESHOLD_INSTRUMENT) else f" and are applied here to {instrument}"
    shares: dict[str, JsonValue] = {
        "thresholds": name, "transitional_from": chosen.low, "transitional_to": chosen.high,
        "voc_limited_share": round(below, 3), "transitional_share": round(between, 3), "nox_limited_share": round(above, 3),
    }
    return shares, CLASSES.format(
        low=chosen.low, high=chosen.high, where=chosen.where, source=chosen.source, basis=chosen.basis, applied=applied,
    )


async def _ratio(call: Call[RatioParams]) -> CapabilityResult:
    p = call.params
    a = await open_grid_input(call, "numerator")
    b = await open_grid_input(call, "denominator")
    quantity = _check(call, a, b)
    if not await call.compute(shared_cells, _one_step(a.data), _one_step(b.data)):
        raise refuse(call, "empty_overlap")
    pairs = _pairs(call, a, b)
    if pairs is not None and not pairs.numerator:
        what = "scans" if p.hours == "all" else "scans in early afternoon"
        return insufficient("the paired scans", situation="no_shared_scans", reason=NO_SHARED_SCANS.format(what=what))
    out = await call.compute(ratio_of_means, a.data, b.data, pairs=pairs, cadence=a.cadence, floor=p.min_no2)
    if not out["paired_cells"]:
        return insufficient("the cells the two grids share")
    floor = _scientific(p.min_no2)
    if out["cells"] < MIN_CELLS:
        return insufficient("the ratio", situation="too_few_cells", reason=TOO_FEW_CELLS.format(
            cells=out["cells"], paired=out["paired_cells"], minimum=MIN_CELLS, low=out["hidden_low"], floor=floor,
            negative=out["hidden_not_positive"],
        ))

    da, db = a.record.descriptor, b.record.descriptor
    ca, cb = _config(a), _config(b)
    assert ca is not None and cb is not None
    period = _common_period(da.period, db.period)
    hidden = out["hidden_low"] + out["hidden_not_positive"]
    field = out["field"].rename(quantity)
    stats = await call.compute(field_summary, field)
    assert stats is not None

    disclosures = [SCREENING]
    if pairs is None:
        disclosures.append(NOT_PAIRED)
    elif da.period != db.period:
        disclosures.append(PERIODS.format(a=_span(da.period), b=_span(db.period)))
    if ca.version != cb.version:
        disclosures.append(VERSIONS.format(a=ca.version, b=cb.version))
    if hidden:
        disclosures.append(HIDDEN.format(
            share=hidden / out["paired_cells"], low=out["hidden_low"], floor=floor, negative=out["hidden_not_positive"],
        ))
    disclosures.extend(_time_notes(out, period))

    summary: dict[str, JsonValue] = {
        "mean_of_cells": plain(stats["mean"]),
        **{k: plain(v) for k, v in (await call.compute(percentiles, field)).items()},
        **{k: plain(stats[k]) for k in ("min", "max", "max_location")},
        "cells": out["cells"],
        "paired_cells": out["paired_cells"],
        "paired_fraction": round(out["paired_fraction"], 3),
        "hidden_low_no2": out["hidden_low"],
        "hidden_hcho_not_positive": out["hidden_not_positive"],
        "min_no2": p.min_no2,
        "paired_time_steps": out["steps_used"] if pairs is not None else None,
        "paired_days": len(out["days"]) if pairs is not None else None,
        "median_days_per_cell": out["median_days"] if pairs is not None else None,
    }
    if p.thresholds is not None:
        shares, note = await call.compute(_classes, field, p.thresholds, ca.instrument)
        summary["classes"] = shares
        disclosures.append(note)

    region = da.region if da.region == db.region else {"a": da.region, "b": db.region}
    products: list[JsonValue] = [str(da.product), str(db.product)]
    record = await call.mint(
        "grid", grid_dataset(field, None),
        derived(
            a.record, f"HCHO/NO2 ratio (unitless): {da.summary} over {db.summary}",
            quantity=quantity, unit=None, product=None, region=region, period=period, masking=shared_masking(a, b),
        ),
        # The descriptor holds one product, so both are kept here for captions and references.
        parameters={**call.recorded, "products": products},
    )
    if pairs is None:
        pairing = "taken as time means"
    else:
        steps = out["steps_used"]
        when = " between 11:30 and 15:30 local solar time" if p.hours == "midday" else ""
        pairing = f"paired over {steps} scan{'' if steps == 1 else 's'}{when} and averaged where both had valid data"
    return call.done(record, summary=summary, values={"pairing": pairing, "floor": floor}, disclosures=tuple(disclosures))


ratio = Capability(
    name="operations.ratio",
    description=(
        "Map the formaldehyde to NO2 column ratio (HCHO/NO2, FNR), a screening indicator of whether ozone formation is "
        "NOx- or VOC-sensitive: the ratio of the two time means over scans valid in both, from one instrument, with "
        "optional regime classes."
    ),
    params=RatioParams,
    output_kind="grid",
    label="Computing a column ratio",
    method=(
        "The HCHO and NO2 columns were {pairing}, and the mean HCHO was divided by the mean NO2 in {summary.cells} "
        "cells; cells with a mean NO2 under {floor} molecules/cm² or a mean HCHO that is not positive were left out."
    ),
    retrieves=False,
    retry_safe=True,
    run=_ratio,
)

CAPABILITIES: tuple[Capability[Any], ...] = (ratio,)
