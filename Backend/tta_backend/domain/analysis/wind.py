"""Wind arithmetic: speed and direction from components, and a vector mean from speed and direction.

Direction is where the wind blows from, in degrees clockwise from true north.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

# A resultant this small, in m/s, has no meaningful direction.
CALM_SPEED = 0.05
MEAN_WIND_COLUMNS = ["series", "date", "mean_speed", "vector_speed", "direction", "steadiness", "hours", "calm_hours"]


def _speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asarray(np.hypot(u, v), dtype=float)


def _direction(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """NaN where the wind is calm or a component is missing."""
    degrees = np.degrees(np.arctan2(-u, -v)) % 360.0
    return np.where(_speed(u, v) >= CALM_SPEED, degrees, np.nan)


def combine(u: xr.DataArray, v: xr.DataArray, output: str) -> xr.DataArray:
    """The speed or direction of paired component fields, on ``u``'s coordinates."""
    v = v.transpose(*u.dims)
    a, b = np.asarray(u.values, dtype=float), np.asarray(v.values, dtype=float)
    return xr.DataArray(_speed(a, b) if output == "speed" else _direction(a, b), coords=u.coords, dims=u.dims, name=f"wind_{output}")


def combine_series(u: pd.DataFrame, v: pd.DataFrame, output: str) -> pd.DataFrame:
    """The speed or direction at each time both components hold a value, per line."""
    paired = u.merge(v, on=["series", "time"], suffixes=("_u", "_v")).dropna(subset=["value_u", "value_v"])
    a, b = paired["value_u"].to_numpy(dtype=float), paired["value_v"].to_numpy(dtype=float)
    out = paired[["time", "series"]].assign(value=_speed(a, b) if output == "speed" else _direction(a, b))
    return out.dropna(subset=["value"]).reset_index(drop=True)


def vector_wind(u: float, v: float) -> tuple[float, float | None]:
    """The speed and direction of one mean vector; no direction when it is calm."""
    angle = float(_direction(np.array([u]), np.array([v]))[0])
    return float(np.hypot(u, v)), angle if np.isfinite(angle) else None


def with_vector(speed: pd.DataFrame, direction: pd.DataFrame) -> pd.DataFrame:
    """The speeds whose direction is known or that are calm, each with its eastward and northward parts, u and v.
    A calm hour's parts are zero."""
    paired = speed.merge(direction[["series", "time", "value"]], on=["series", "time"], how="left", suffixes=("", "_direction"))
    calm = paired["value"] < CALM_SPEED
    paired = paired[paired["value"].notna() & (calm | paired["value_direction"].notna())].copy()
    calm = paired["value"] < CALM_SPEED
    radians = np.radians(paired["value_direction"].where(~calm, 0.0).astype(float))
    paired["u"] = (-paired["value"] * np.sin(radians)).where(~calm, 0.0)
    paired["v"] = (-paired["value"] * np.cos(radians)).where(~calm, 0.0)
    return paired.drop(columns="value_direction")


def mean_winds(speed: pd.DataFrame, direction: pd.DataFrame, *, by_day: bool) -> pd.DataFrame:
    """One row per line, or per line and UTC day: the mean speed, and the speed and direction of the vector mean.

    A time counts when its speed is known and either its direction is too or
    the wind is calm; a calm hour adds a zero vector. ``steadiness`` is the
    vector mean's speed over the mean speed: 1 is one constant direction,
    near 0 is winds that cancel out.
    """
    paired = with_vector(speed, direction)
    paired["calm"] = paired["value"] < CALM_SPEED
    paired["date"] = pd.to_datetime(paired["time"], utc=True).dt.date.astype(str) if by_day else ""
    rows = []
    for (line, day), group in paired.groupby(["series", "date"], sort=True):
        u, v = np.array([group["u"].mean()]), np.array([group["v"].mean()])
        mean_speed, vector_speed = float(group["value"].mean()), float(_speed(u, v)[0])
        angle = float(_direction(u, v)[0])
        rows.append({
            "series": str(line), "date": day, "mean_speed": mean_speed, "vector_speed": vector_speed,
            "direction": angle if np.isfinite(angle) else None,
            "steadiness": vector_speed / mean_speed if mean_speed >= CALM_SPEED else None,
            "hours": len(group), "calm_hours": int(group["calm"].sum()),
        })
    table = pd.DataFrame(rows, columns=MEAN_WIND_COLUMNS)
    return table if by_day else table.drop(columns="date")


__all__ = ["CALM_SPEED", "MEAN_WIND_COLUMNS", "combine", "combine_series", "mean_winds", "vector_wind", "with_vector"]
