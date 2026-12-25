"""The colormap a chart payload ships, by quantity or by the palette asked for.

The same table as ``utils.colormaps``, which the overlay renderer and the
export read; a test keeps the two identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import matplotlib as mpl
import numpy as np
from matplotlib.colors import ListedColormap

_LUT_SAMPLES = 256

# The palettes a map can ask for: matplotlib names, and no2_omi registered below.
SequentialPalette = Literal[
    "viridis", "cividis", "plasma", "magma", "inferno", "no2_omi",
    "YlOrBr", "YlOrRd", "YlGnBu", "Blues", "RdYlBu_r", "twilight",
]
DivergingPalette = Literal["RdBu_r", "PuOr_r", "BrBG"]
Palette = Literal[SequentialPalette, DivergingPalette]
SEQUENTIAL_PALETTES: tuple[str, ...] = get_args(SequentialPalette)
DIVERGING_PALETTES: tuple[str, ...] = get_args(DivergingPalette)

# Quantity, in lower case -> its default palette; any other quantity is drawn in viridis.
_SEQUENTIAL_COLORMAPS = {
    "no2": "no2_omi",
    "no2_tropospheric_column": "no2_omi",
    "hcho_total_column": "plasma",
    "so2_total_column": "magma",
    "aod_550nm": "YlOrBr",
    "air_temperature": "RdYlBu_r",
    "dew_point": "RdYlBu_r",
    "temperature_850hpa": "RdYlBu_r",
    "relative_humidity": "YlGnBu",
    "precipitation": "YlGnBu",
    "wind_speed": "cividis",
    "solar_radiation": "YlOrRd",
    "fire_ozone_impact": "YlOrRd",
    "foreign_fire_ozone_impact": "YlOrRd",
    # Cyclic, so 0 and 360 degrees share a color.
    "wind_direction": "twilight",
}
_DEFAULT_SEQUENTIAL = "viridis"
_DIVERGING_COLORMAP = "RdBu_r"

_NO2_OMI_NAME = "no2_omi"
# NASA/OMI-style tropospheric-NO2 stops (dark purple -> blue -> green ->
# yellow -> red).
_NO2_OMI_STOPS = [
    (0.0, (28, 28, 92)),
    (0.2, (30, 100, 180)),
    (0.4, (40, 170, 120)),
    (0.6, (190, 210, 40)),
    (0.8, (240, 130, 30)),
    (1.0, (170, 20, 20)),
]


@dataclass(frozen=True)
class ColormapResolution:
    name: str
    lut: list[list[int]]  # [N][4] RGBA, 0-255


def resolve(quantity: str | None, *, diverging: bool = False) -> ColormapResolution:
    if diverging:
        return _resolve_named(_DIVERGING_COLORMAP)

    name = _SEQUENTIAL_COLORMAPS.get((quantity or "").lower(), _DEFAULT_SEQUENTIAL)
    return _resolve_named(name)


def by_name(name: str) -> ColormapResolution | None:
    """A colormap this module hands out, looked up by the name a payload
    records. None for any other name, so a request can't pick an arbitrary
    matplotlib colormap."""
    return _resolve_named(name) if name in SEQUENTIAL_PALETTES or name in DIVERGING_PALETTES else None


def _resolve_named(name: str) -> ColormapResolution:
    cmap = mpl.colormaps[name]
    samples = cmap(np.linspace(0.0, 1.0, _LUT_SAMPLES))
    lut = [[int(round(channel * 255)) for channel in rgba] for rgba in samples]
    return ColormapResolution(name=name, lut=lut)


def _sampled_stops_to_rgba(stops: list[tuple[float, tuple[int, int, int]]], n: int) -> np.ndarray:
    positions = np.array([p for p, _ in stops])
    colors = np.array([c for _, c in stops], dtype=float) / 255.0
    xs = np.linspace(0.0, 1.0, n)
    channels = [np.interp(xs, positions, colors[:, i]) for i in range(3)]
    rgba = np.ones((n, 4))
    rgba[:, 0], rgba[:, 1], rgba[:, 2] = channels
    return rgba


def _register_no2_omi() -> None:
    if _NO2_OMI_NAME in mpl.colormaps:
        return
    rgba = _sampled_stops_to_rgba(_NO2_OMI_STOPS, _LUT_SAMPLES)
    mpl.colormaps.register(ListedColormap(rgba, name=_NO2_OMI_NAME))


_register_no2_omi()
