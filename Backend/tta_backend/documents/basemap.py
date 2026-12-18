"""Natural Earth outlines under a printed map, read from a directory on disk.

The shapefiles are baked into the image at build time under
``$TTA_NATURAL_EARTH_DIR`` (default ``/opt/natural_earth``), laid out as
cartopy lays out its own cache: ``cultural/<name>.shp`` and
``physical/<name>.shp``. Nothing is downloaded: a layer whose file is missing
is left off the map, with one warning in the log.

Each layer is read once per process, under a lock, because exports draw on
worker threads. After that every map only reads the cached geometries and
their spatial index.
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

logger = logging.getLogger(__name__)

NATURAL_EARTH_ENV = "TTA_NATURAL_EARTH_DIR"
DEFAULT_NATURAL_EARTH_DIR = "/opt/natural_earth"

Extent = tuple[float, float, float, float]  # (west, east, south, north)


@dataclass(frozen=True)
class _Layer:
    name: str
    category: str
    shapefile: str
    # Polygons drawn as their outlines only; a filled layer keeps its polygons.
    outline: bool
    style: dict[str, Any]


# Drawn in this order: lakes under the lines, state lines on top.
LAYERS: tuple[_Layer, ...] = (
    _Layer("lakes", "physical", "ne_10m_lakes", False,
           {"facecolor": "#dce9f5", "edgecolor": "#9db8d3", "linewidth": 0.3, "zorder": 0.6}),
    _Layer("coastline", "physical", "ne_10m_coastline", False,
           {"facecolor": "none", "edgecolor": "#6b7280", "linewidth": 0.5, "zorder": 2.0}),
    _Layer("borders", "cultural", "ne_10m_admin_0_boundary_lines_land", False,
           {"facecolor": "none", "edgecolor": "#4b5563", "linewidth": 0.6, "zorder": 2.0}),
    _Layer("states", "cultural", "ne_10m_admin_1_states_provinces_lakes", True,
           {"facecolor": "none", "edgecolor": "#6b7280", "linewidth": 0.4, "zorder": 2.0}),
)


@dataclass(frozen=True)
class _Loaded:
    geometries: tuple[BaseGeometry, ...]
    index: STRtree


_lock = threading.Lock()
# Keyed by (directory, layer name); None is a layer whose file is missing or unreadable.
_cache: dict[tuple[str, str], _Loaded | None] = {}


def natural_earth_dir() -> Path:
    """The directory the shapefiles are read from."""
    return Path(os.environ.get(NATURAL_EARTH_ENV) or DEFAULT_NATURAL_EARTH_DIR)


def _read(path: Path, outline: bool) -> _Loaded | None:
    geometries: list[BaseGeometry] = []
    for geometry in Reader(str(path)).geometries():
        if geometry is None or geometry.is_empty:
            continue
        if outline and geometry.geom_type in ("Polygon", "MultiPolygon"):
            geometry = geometry.boundary
        geometries.append(geometry)
    if not geometries:
        return None
    return _Loaded(tuple(geometries), STRtree(geometries))


def _layer(layer: _Layer) -> _Loaded | None:
    directory = natural_earth_dir()
    key = (str(directory), layer.name)
    if key in _cache:
        return _cache[key]
    with _lock:
        if key in _cache:
            return _cache[key]
        path = directory / layer.category / f"{layer.shapefile}.shp"
        loaded: _Loaded | None = None
        if not path.is_file():
            logger.warning("Natural Earth %s not found at %s; maps are drawn without it", layer.name, path)
        else:
            try:
                loaded = _read(path, layer.outline)
            except Exception as exc:  # a corrupt file leaves the layer off, as a missing one does
                logger.warning("Could not read Natural Earth %s at %s: %s", layer.name, path, exc)
        _cache[key] = loaded
        return loaded


def basemap_layers() -> tuple[str, ...]:
    """The names of the layers whose shapefiles are present and readable."""
    return tuple(layer.name for layer in LAYERS if _layer(layer) is not None)


def reset_cache() -> None:
    """Forget every loaded layer, so the next map reads the directory again."""
    with _lock:
        _cache.clear()


def _clip_box(extent: Extent) -> BaseGeometry:
    """The extent widened well past its edges, so a clipped polygon's cut never shows on the map."""
    west, east, south, north = extent
    pad_lon = max((east - west) * 0.5, 2.0)
    pad_lat = max((north - south) * 0.5, 2.0)
    return box(max(west - pad_lon, -180.0), max(south - pad_lat, -90.0), min(east + pad_lon, 180.0), min(north + pad_lat, 90.0))


def _within(loaded: _Loaded, clip: BaseGeometry) -> list[BaseGeometry]:
    found: list[BaseGeometry] = []
    for index in loaded.index.query(clip):
        geometry = loaded.geometries[int(index)].intersection(clip)
        if not geometry.is_empty:
            found.append(geometry)
    return found


def draw_basemap(ax: Any, extent: Extent | Sequence[float]) -> bool:
    """Draw lakes, coastlines, country borders and state lines on a cartopy GeoAxes.

    Only the geometry near ``extent`` (west, east, south, north) is drawn.
    True when at least one layer had something there to draw.
    """
    west, east, south, north = (float(v) for v in extent)
    clip = _clip_box((west, east, south, north))
    drawn = False
    for layer in LAYERS:
        loaded = _layer(layer)
        if loaded is None:
            continue
        geometries = _within(loaded, clip)
        if not geometries:
            continue
        ax.add_geometries(geometries, crs=ccrs.PlateCarree(), **layer.style)
        drawn = True
    return drawn


__all__ = [
    "DEFAULT_NATURAL_EARTH_DIR",
    "LAYERS",
    "NATURAL_EARTH_ENV",
    "basemap_layers",
    "draw_basemap",
    "natural_earth_dir",
    "reset_cache",
]
