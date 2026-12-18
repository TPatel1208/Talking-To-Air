"""Choosing monitors for an area: those inside it first, spread across it when
more lie inside than the limit, then those just outside nearest its boundary.

The monitor sources share this rule so an area's figures come from monitors
in the area rather than from closer ones across its border.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from shapely.affinity import scale
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from tta_backend.domain.monitors.parsing import haversine_miles

# A monitor's (lat, lon).
type Coords[T] = Callable[[T], tuple[float, float]]


def spread[T](items: Sequence[T], k: int, coords: Coords[T]) -> list[T]:
    """``k`` of ``items`` spread across them by farthest-point sampling: the
    first item, then each time the item farthest from every one already picked.
    Keeps the order of ``items``."""
    if len(items) <= k:
        return list(items)
    points = [coords(item) for item in items]

    def apart(i: int, j: int) -> float:
        return haversine_miles(*points[i], *points[j])

    picked = {0}
    gap = [apart(0, i) for i in range(len(items))]
    while len(picked) < k:
        # The first of equal gaps wins, so the earlier item is preferred.
        best = max((i for i in range(len(items)) if i not in picked), key=lambda i: gap[i])
        picked.add(best)
        gap = [min(g, apart(best, i)) for i, g in enumerate(gap)]
    return [item for i, item in enumerate(items) if i in picked]


def area_choice[T](
    items: Sequence[T], limit: int, *, geometry: BaseGeometry,
    inside: Callable[[float, float], bool], coords: Coords[T],
) -> list[T]:
    """Up to ``limit`` of ``items``, given nearest the area's centre first:
    those inside the area, spread across it from the one nearest its centre,
    then those outside, nearest its boundary first."""
    within = [item for item in items if inside(*coords(item))]
    outside = [item for item in items if not inside(*coords(item))]
    chosen = spread(within, limit, coords)
    if len(chosen) < limit and outside:
        # Degrees, with longitude shrunk by the cosine of the latitude so both axes measure about the same distance.
        shrink = math.cos(math.radians(geometry.centroid.y))
        flat = scale(geometry, xfact=shrink, yfact=1.0, origin=(0, 0))

        def from_boundary(item: T) -> float:
            lat, lon = coords(item)
            return float(flat.distance(Point(lon * shrink, lat)))

        chosen += sorted(outside, key=from_boundary)[: limit - len(chosen)]
    return chosen
