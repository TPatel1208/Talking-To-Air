"""What a document may show of a run's charts and tables, and how each is told apart.

A run's ``Result.charts`` lists chart ids and table ids together. A chart is
shown as a figure. A table is shown as a table, except a map table, which
``render.monitor_map`` stores: rows with coordinates, coloured by AQI
category. A map table may also be shown as a figure, drawn as a map.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from tta_backend.services.artifact_store import is_table_id

MONITOR_MAP = "monitor_map"
TABLE = "table"

Role = Literal["figure", "table"]


def is_map_table(metadata: Mapping[str, Any] | None) -> bool:
    """Whether a table's metadata marks it as a map table: coordinates, coloured by AQI category."""
    if not isinstance(metadata, Mapping) or metadata.get("has_coordinates") is not True:
        return False
    colouring = metadata.get("colouring")
    return isinstance(colouring, Mapping) and colouring.get("method") == "aqi_category"


# Chart types a document cannot print, so a writer is never offered one.
NOT_PRINTED = frozenset({"satellite_image"})


@dataclass(frozen=True)
class ArtifactInfo:
    """A chart or table as a writer is told of it."""

    id: str
    # A chart or a map table is a figure; any other table is a table.
    role: Role
    # The chart type, MONITOR_MAP for a map table, or TABLE.
    kind: str
    title: str


def describe(
    artifact_ids: Sequence[str],
    charts: Mapping[str, Mapping[str, Any]],
    tables: Mapping[str, Mapping[str, Any]],
) -> dict[str, ArtifactInfo]:
    """Each id found among ``charts`` (stored payloads) or ``tables`` (each ``{"title", "metadata"}``), by id.

    An id found in neither, or of a chart that cannot be printed, is left out.
    """
    found: dict[str, ArtifactInfo] = {}
    for artifact_id in dict.fromkeys(artifact_ids):
        if is_table_id(artifact_id):
            table = tables.get(artifact_id)
            if table is None:
                continue
            title = str(table.get("title") or "Table")
            if is_map_table(table.get("metadata")):
                found[artifact_id] = ArtifactInfo(artifact_id, "figure", MONITOR_MAP, title)
            else:
                found[artifact_id] = ArtifactInfo(artifact_id, "table", TABLE, title)
            continue
        payload = charts.get(artifact_id)
        if payload is None or payload.get("type") in NOT_PRINTED:
            continue
        kind = str(payload.get("type") or "chart")
        found[artifact_id] = ArtifactInfo(artifact_id, "figure", kind, str(payload.get("title") or f"{kind} chart"))
    return found


__all__ = ["MONITOR_MAP", "TABLE", "ArtifactInfo", "Role", "describe", "is_map_table"]
