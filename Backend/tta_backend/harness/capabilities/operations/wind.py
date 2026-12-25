"""Wind from its parts: speed and direction from components, and the average wind of a series."""
from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
import xarray as xr
from pydantic import Field, JsonValue

from tta_backend.domain.analysis.checks import grid_mismatch
from tta_backend.domain.analysis.wind import combine, combine_series, mean_winds
from tta_backend.domain.weather.variables import VARIABLES
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import number, plain
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import (
    derived,
    grid_dataset,
    insufficient,
    open_grid_input,
    open_series_input,
    refuse,
    refuse_mismatch,
)
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import series_frame
from tta_backend.harness.handles.model import HandleRecord

__all__ = ["CAPABILITIES", "GROUP", "check_wind", "mean_wind", "wind_from_components", "wind_series_from_components"]

Output = Literal["speed", "direction"]
_OUTPUT = Field(description="speed in m/s, or direction: where the wind blows from, in degrees clockwise from true north.")


def check_wind(call: Call[Any], a: HandleRecord, b: HandleRecord, wanted: tuple[str, str]) -> None:
    """Refuse inputs that are not the two wind parts wanted, in m/s where they are speeds, from one source."""
    for record, quantity in ((a, wanted[0]), (b, wanted[1])):
        if record.descriptor.quantity != quantity:
            raise refuse(call, "wrong_wind_part", wanted=quantity, found=record.descriptor.quantity or "no named quantity")
        if record.descriptor.unit != VARIABLES[quantity].unit:
            raise refuse(call, "unit_mismatch", a=record.descriptor.unit or "no unit", b=VARIABLES[quantity].unit)
    if _family(a) != _family(b):
        raise refuse(call, "two_wind_sources", a=a.descriptor.product or "unnamed", b=b.descriptor.product or "unnamed")


def _family(record: HandleRecord) -> str:
    """The source a product belongs to; MERRA-2 has one product per NASA collection."""
    product = record.descriptor.product or ""
    return "MERRA2" if product.upper().startswith("MERRA2") else product


def _pair_grids(u: xr.DataArray, v: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """Both fields at the times they share, on ``u``'s cells; the grids are known to line up."""
    if "time" in u.dims:
        times = np.intersect1d(u["time"].values, v["time"].values)
        u, v = u.sel(time=times), v.sel(time=times)
    paired = v.reindex(lat=u["lat"], lon=u["lon"], method="nearest", tolerance=1e-3)
    return u, paired


def _stats(field: xr.DataArray) -> dict[str, JsonValue]:
    """The valid values' count and, for a speed, their range; the extremes of an angle mean nothing."""
    values = np.asarray(field.values, dtype=float)
    valid = values[np.isfinite(values)]
    stats: dict[str, JsonValue] = {"time_steps": int(field.sizes.get("time", 1)), "valid_values": int(valid.size)}
    if valid.size and field.name == "wind_speed":
        stats |= {"min": number(valid.min()), "max": number(valid.max())}
    return stats


class FromComponentsParams(Params):
    eastward: Annotated[str, handle_param("grid"), Field(description="An eastward_wind grid.")]
    northward: Annotated[str, handle_param("grid"), Field(description="A northward_wind grid from the same source, area and times.")]
    output: Output = _OUTPUT


async def _from_components(call: Call[FromComponentsParams]) -> CapabilityResult:
    p = call.params
    a, b = await open_grid_input(call, "eastward"), await open_grid_input(call, "northward")
    check_wind(call, a.record, b.record, ("eastward_wind", "northward_wind"))
    mismatch = grid_mismatch(a.data["lat"].values, a.data["lon"].values, b.data["lat"].values, b.data["lon"].values)
    if mismatch is not None:
        raise refuse_mismatch(call, mismatch)
    if a.has_time != b.has_time or a.record.descriptor.period != b.record.descriptor.period or (
        a.record.parameters.get("times_averaged") != b.record.parameters.get("times_averaged")
    ):
        raise refuse(call, "wind_times_differ")
    u, v = await call.compute(_pair_grids, a.data, b.data)
    if a.has_time and not u.sizes["time"]:
        raise refuse(call, "wind_times_differ")
    field = await call.compute(combine, u, v, p.output)
    stats = await call.compute(_stats, field)
    if not stats["valid_values"]:
        return insufficient("the wind")
    variable = VARIABLES[f"wind_{p.output}"]
    grid = grid_dataset(field, variable.unit)
    if a.has_time and "cadence" in a.data.attrs:
        # A map needs it to play the times as frames.
        grid[variable.key].attrs["cadence"] = a.data.attrs["cadence"]
    record = await call.mint(
        "grid", grid,
        derived(
            a.record, f"{variable.name} from the eastward and northward wind of {a.record.descriptor.summary}",
            quantity=variable.key, unit=variable.unit, masking=a.masking,
        ),
    )
    return call.done(record, summary=stats)


wind_from_components = Capability(
    name="operations.wind_from_components",
    description="Wind speed or direction as a grid, from an eastward and a northward wind grid of the same source and times.",
    params=FromComponentsParams,
    output_kind="grid",
    label="Combining wind components",
    method="Wind {output} was computed in each cell from the eastward and northward wind.",
    retrieves=False,
    retry_safe=True,
    run=_from_components,
)


class SeriesFromComponentsParams(Params):
    eastward: Annotated[str, handle_param("series"), Field(description="An eastward_wind series.")]
    northward: Annotated[str, handle_param("series"), Field(description="A northward_wind series from the same source and place.")]
    output: Output = _OUTPUT


async def _series_from_components(call: Call[SeriesFromComponentsParams]) -> CapabilityResult:
    p = call.params
    a, b = await open_series_input(call, "eastward", None), await open_series_input(call, "northward", None)
    check_wind(call, a.record, b.record, ("eastward_wind", "northward_wind"))
    frame = await call.compute(combine_series, a.frame, b.frame, p.output)
    if frame.empty:
        return insufficient("the times both components share")
    variable = VARIABLES[f"wind_{p.output}"]
    record = await call.mint(
        "series", series_frame(frame),
        derived(
            a.record, f"{variable.name} from the eastward and northward wind of {a.record.descriptor.summary}",
            quantity=variable.key, unit=variable.unit,
        ),
    )
    return call.done(record, summary={"points": len(frame), "lines": int(frame["series"].nunique())})


wind_series_from_components = Capability(
    name="operations.wind_series_from_components",
    description="Wind speed or direction as a series, from an eastward and a northward wind series of the same source and place.",
    params=SeriesFromComponentsParams,
    output_kind="series",
    label="Combining wind components",
    method="Wind {output} was computed at each of {summary.points} times from the eastward and northward wind.",
    retrieves=False,
    retry_safe=True,
    run=_series_from_components,
)


class MeanWindParams(Params):
    speed: Annotated[str, handle_param("series"), Field(description="A wind_speed series.")]
    direction: Annotated[str, handle_param("series"), Field(description="A wind_direction series of the same stations or points.")]
    by: Literal["period", "day"] = Field(default="period", description="One row per line for the whole period, or one per UTC day.")


async def _mean_wind(call: Call[MeanWindParams]) -> CapabilityResult:
    p = call.params
    speed = await open_series_input(call, "speed", None)
    direction = await open_series_input(call, "direction", None, circular=True)
    check_wind(call, speed.record, direction.record, ("wind_speed", "wind_direction"))
    table = await call.compute(mean_winds, speed.frame, direction.frame, by_day=p.by == "day")
    if table.empty:
        return insufficient("the times with both a wind speed and a direction")
    record = await call.mint(
        "table", table,
        derived(
            speed.record, f"Mean wind per {'line and UTC day' if p.by == 'day' else 'line'} of {speed.record.descriptor.summary}",
            quantity="mean_wind",
        ),
    )
    first = {k: plain(v) for k, v in table.iloc[0].items()}
    first = {k: number(v) if isinstance(v, float) else v for k, v in first.items()}
    summary: dict[str, JsonValue] = {"rows": len(table), "hours": int(table["hours"].sum()), "first_row": first}
    return call.done(record, summary=summary)


mean_wind = Capability(
    name="operations.mean_wind",
    description=(
        "The average wind of each line of a wind_speed and wind_direction series, for the period or each day: the mean speed, "
        "and the speed, direction and steadiness of the vector mean."
    ),
    params=MeanWindParams,
    output_kind="table",
    label="Averaging the wind",
    method=(
        "Each hour's wind was averaged as a vector, a calm hour as zero, and the plain mean of the speeds was taken beside it, "
        "over {summary.hours} hours; directions are where the wind blows from."
    ),
    retrieves=False,
    retry_safe=True,
    run=_mean_wind,
)


CAPABILITIES: tuple[Capability[Any], ...] = (wind_from_components, wind_series_from_components, mean_wind)
