"""What an upper-air chart draws over its temperature field: height contours, wind barbs, and highs and lows.

The inputs are latitude-longitude fields with ascending axes. Heights are
averaged onto a coarser grid and smoothed before they are contoured, since a
3 km analysis is too detailed for a continental chart; winds are averaged
over the space between barbs. Cells where the pressure level lies below
ground hold no real air, so nothing is drawn there.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from contourpy import LineType, contour_generator
from shapely.geometry import LineString

KM_PER_DEGREE = 111.195
KNOTS = 1.943844
# The usual spacing of height contours at 850 hPa.
CONTOUR_INTERVAL_M = 30.0
# Heights are averaged onto cells of at least this size, then smoothed over this distance.
WORKING_STEP = 0.2
SMOOTHING_KM = 50.0
# A line shorter than this, in degrees, is noise at the scale of the chart.
MIN_LINE_DEGREES = 1.5
_SIMPLIFY_DEGREES = 0.03

# A centre stands above (or below) everything this far from it by at least this much. Highs are flatter than lows.
CENTRE_RADIUS_KM = 400.0
HIGH_MIN_M = 5.0
LOW_MIN_M = 10.0
# The part of that circle that must hold values for a centre to be judged.
_CENTRE_MIN_RING = 0.6

BARBS_ACROSS = 22


@dataclass(frozen=True)
class Field:
    """Values on ascending latitudes and longitudes, NaN where there are none."""

    lats: np.ndarray
    lons: np.ndarray
    values: np.ndarray


def _block_means(field: Field, rows: int, cols: int, *, min_valid: float = 0.5) -> Field:
    """The means of blocks of ``rows`` by ``cols`` cells; a block with too few valid cells is NaN. Cells left
    over past the last whole block are dropped."""
    height, width = (field.lats.size // rows) * rows, (field.lons.size // cols) * cols
    blocks = field.values[:height, :width].astype("float64").reshape(height // rows, rows, width // cols, cols)
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, blocks, 0.0).sum(axis=(1, 3))
    means = np.where(count >= min_valid * rows * cols, total / np.maximum(count, 1), np.nan)
    return Field(
        field.lats[:height].reshape(-1, rows).mean(axis=1), field.lons[:width].reshape(-1, cols).mean(axis=1), means,
    )


def _step(axis: np.ndarray) -> float:
    return float(np.median(np.diff(axis)))


def _convolve(values: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    """A Gaussian filter along one axis, with zeros past the ends."""
    reach = min(max(1, math.ceil(3 * sigma)), values.shape[axis] - 1)
    offsets = np.arange(-reach, reach + 1)
    kernel = np.exp(-0.5 * (offsets / max(sigma, 1e-6)) ** 2)
    kernel /= kernel.sum()
    return np.apply_along_axis(np.convolve, axis, values, kernel, mode="same")


def smoothed(field: Field) -> Field:
    """The field averaged to cells of about WORKING_STEP and smoothed over SMOOTHING_KM, empty where it was empty."""
    rows, cols = (max(1, round(WORKING_STEP / _step(axis))) for axis in (field.lats, field.lons))
    coarse = _block_means(field, rows, cols)
    valid = np.isfinite(coarse.values)
    middle = math.cos(math.radians(float(coarse.lats.mean())))
    down = SMOOTHING_KM / (KM_PER_DEGREE * _step(coarse.lats))
    across = SMOOTHING_KM / (KM_PER_DEGREE * middle * _step(coarse.lons))
    total, weight = np.where(valid, coarse.values, 0.0), valid.astype("float64")
    for sigma, axis in ((down, 0), (across, 1)):
        total, weight = _convolve(total, sigma, axis), _convolve(weight, sigma, axis)
    return Field(coarse.lats, coarse.lons, np.where(valid, total / np.maximum(weight, 1e-9), np.nan))


def contour_lines(heights: Field, interval: float = CONTOUR_INTERVAL_M) -> dict[str, Any]:
    """The contours of a smoothed field at whole multiples of ``interval``, as GeoJSON lines with their ``level``."""
    features: list[dict[str, Any]] = []
    if np.isfinite(heights.values).any():
        low, high = float(np.nanmin(heights.values)), float(np.nanmax(heights.values))
        generator = contour_generator(
            x=heights.lons, y=heights.lats, z=np.ma.masked_invalid(heights.values), line_type=LineType.Separate,
        )
        for number in range(math.ceil(low / interval), math.floor(high / interval) + 1):
            level = number * interval
            for points in generator.lines(level):
                line = LineString(points) if len(points) > 1 else None
                if line is None or line.length < MIN_LINE_DEGREES:
                    continue
                kept = line.simplify(_SIMPLIFY_DEGREES)
                features.append({
                    "type": "Feature", "properties": {"level": level},
                    "geometry": {
                        "type": "LineString", "coordinates": [[round(x, 3), round(y, 3)] for x, y in kept.coords],
                    },
                })
    return {"type": "FeatureCollection", "features": features}


def _distances_km(field: Field, row: int, col: int) -> np.ndarray:
    """From one cell to every cell, along great circles."""
    lat, lat0 = np.radians(field.lats)[:, None], math.radians(field.lats[row])
    apart = np.radians(field.lons - field.lons[col])[None, :]
    half = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * math.cos(lat0) * np.sin(apart / 2) ** 2
    distances: np.ndarray = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))
    return distances


def centres(heights: Field) -> list[dict[str, Any]]:
    """The highs and lows of a smoothed height field, strongest first.

    A cell is a centre when no cell within CENTRE_RADIUS_KM is higher (or
    lower), and it stands at least HIGH_MIN_M (or LOW_MIN_M) beyond every cell
    at that distance. One where much of that circle has no values is left out: the
    real centre may lie where the field ends.
    """
    found: list[tuple[float, dict[str, Any]]] = []
    values = heights.values
    if min(values.shape) < 3:
        return []
    ring_km = 1.5 * KM_PER_DEGREE * max(_step(heights.lats), _step(heights.lons))
    for kind, signed, least in (("high", values, HIGH_MIN_M), ("low", -values, LOW_MIN_M)):
        filled = np.where(np.isfinite(signed), signed, -np.inf)
        middle = filled[1:-1, 1:-1]
        neighbours = np.stack([
            filled[1 + i : filled.shape[0] - 1 + i, 1 + j : filled.shape[1] - 1 + j]
            for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)
        ])
        peaks = np.argwhere(np.isfinite(middle) & np.isfinite(neighbours).all(axis=0) & (middle >= neighbours.max(axis=0))) + 1
        for row, col in peaks.tolist():
            distance = _distances_km(heights, row, col)
            peak = float(signed[row, col])
            if float(filled[distance < CENTRE_RADIUS_KM].max()) > peak:
                continue
            ring = (distance >= CENTRE_RADIUS_KM) & (distance < CENTRE_RADIUS_KM + ring_km)
            around = filled[ring]
            held = np.isfinite(around)
            # What the whole circle would hold away from the field's edge.
            whole = _ring_cells(heights, row, ring_km)
            if held.sum() < _CENTRE_MIN_RING * whole:
                continue
            stands = peak - float(around[held].max())
            if stands >= least:
                found.append((stands, {
                    "kind": kind, "lat": round(float(heights.lats[row]), 2), "lon": round(float(heights.lons[col]), 2),
                    "value": round(float(values[row, col])),
                }))
    return [centre for _, centre in sorted(found, key=lambda item: -item[0])]


def _ring_cells(field: Field, row: int, ring_km: float) -> float:
    """How many cells a full circle at CENTRE_RADIUS_KM of ``row`` holds, by its area."""
    area = math.pi * ((CENTRE_RADIUS_KM + ring_km) ** 2 - CENTRE_RADIUS_KM**2)
    cell = KM_PER_DEGREE**2 * _step(field.lats) * _step(field.lons) * math.cos(math.radians(float(field.lats[row])))
    return area / cell


def wind_barbs(eastward: Field, northward: Field, across: int = BARBS_ACROSS) -> list[dict[str, float]]:
    """About ``across`` winds from west to east, each the vector mean of the cells around it: its place, its speed
    in knots and the direction it blows from."""
    lat_step, lon_step = _step(eastward.lats), _step(eastward.lons)
    span = lon_step * eastward.lons.size
    cols = max(1, math.ceil(span / across / lon_step))
    middle = math.cos(math.radians(float(eastward.lats.mean())))
    rows = max(1, round(cols * lon_step * middle / lat_step))
    u, v = _block_means(eastward, rows, cols), _block_means(northward, rows, cols)
    barbs = []
    for row, col in np.argwhere(np.isfinite(u.values) & np.isfinite(v.values)).tolist():
        east, north = float(u.values[row, col]), float(v.values[row, col])
        barbs.append({
            "lat": round(float(u.lats[row]), 3), "lon": round(float(u.lons[col]), 3),
            "speed": round(math.hypot(east, north) * KNOTS, 1),
            "direction": round(math.degrees(math.atan2(-east, -north)) % 360, 1),
        })
    return barbs


__all__ = [
    "CENTRE_RADIUS_KM",
    "CONTOUR_INTERVAL_M",
    "HIGH_MIN_M",
    "LOW_MIN_M",
    "SMOOTHING_KM",
    "Field",
    "centres",
    "contour_lines",
    "smoothed",
    "wind_barbs",
]
