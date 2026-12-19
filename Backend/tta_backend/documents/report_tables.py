"""How a table prints in a report: column order, labels, a units row, decimals and emphasised exceedances.

Pure layout. The caller supplies the rows; nothing here reads data or builds Word objects.
"""
from __future__ import annotations

import datetime
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tta_backend.datasets.standards import load_standards
from tta_backend.documents.numbers import format_value, plain_number, unit_key
from tta_backend.domain.monitors import parsing

MAX_REPORT_ROWS = 2_000
MISSING = "—"

EXCEEDANCE_DAYS = "exceedance_days"
MONITOR_SUMMARY = "monitor_summary"
MONITOR_MAP = "monitor_map"
LINE_SUMMARY = "line_summary"
GENERIC = "generic"


@dataclass(frozen=True)
class ReportCell:
    text: str
    emphasis: bool = False  # bold and shaded: an exceedance
    numeric: bool = False  # right-aligned


@dataclass(frozen=True)
class ReportTable:
    layout: str
    headers: tuple[str, ...]
    units: tuple[str, ...] | None  # one per column, "" where none; None when no column has a unit
    rows: tuple[tuple[ReportCell, ...], ...]
    total_rows: int  # rows given before the cap
    truncated: bool

    @property
    def notice(self) -> str | None:
        if not self.truncated:
            return None
        return f"The table shows the first {len(self.rows):,} of {self.total_rows:,} rows."


def table_layout(columns: Sequence[str]) -> str:
    """The layout a table with these columns prints in."""
    have = set(columns)
    if {"date", "site_id", "value", "level", "measured"} <= have:
        return EXCEEDANCE_DAYS
    if {"site_id", "local_site_name", "latitude", "longitude", "value", "aqi_category"} <= have:
        return MONITOR_MAP
    if {"site_id", "name", "value", "unit"} <= have and have & {"mean", "min", "max", "observation_count"}:
        return MONITOR_SUMMARY
    if {"series", "min", "mean", "max", "count"} <= have and "unit" not in have:
        return LINE_SUMMARY
    return GENERIC


def report_table(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    *,
    pollutant: str | None = None,
    unit: str | None = None,
) -> ReportTable:
    """The table laid out for print.

    ``pollutant`` is a standards key (``o3``, ``pm25``, ...); with it, a value
    in the pollutant's standards unit is truncated to its reporting decimals.
    ``unit`` is the value unit of the table, used where rows carry no unit.
    """
    known = pollutant if pollutant in load_standards() else None
    total = len(rows)
    kept = rows[:MAX_REPORT_ROWS]
    layout = table_layout(columns)
    build = {
        EXCEEDANCE_DAYS: _exceedance_days,
        MONITOR_MAP: _monitor_map,
        MONITOR_SUMMARY: _monitor_summary,
        LINE_SUMMARY: _line_summary,
        GENERIC: _generic,
    }[layout]
    headers, units, cells = build(list(columns), kept, known, unit)
    return ReportTable(
        layout=layout,
        headers=tuple(headers),
        units=tuple(units) if any(units) else None,
        rows=tuple(tuple(row) for row in cells),
        total_rows=total,
        truncated=total > MAX_REPORT_ROWS,
    )


# values


def _is_missing(value: Any) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    if isinstance(value, (str, bool, np.bool_)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _truncates(pollutant: str | None, unit: str) -> bool:
    return pollutant is not None and bool(unit) and unit_key(unit) == unit_key(load_standards()[pollutant].unit)


def _text(value: Any, *, pollutant: str | None = None, truncate: bool = False, emphasis: bool = False) -> ReportCell:
    """One cell: numbers at the pollutant's decimals when ``truncate``, plainly otherwise."""
    if _is_missing(value):
        return ReportCell(MISSING)
    if isinstance(value, (bool, np.bool_)):
        return ReportCell("Yes" if value else "No")
    number = _number(value)
    if number is not None:
        if truncate and pollutant is not None:
            text = format_value(number, pollutant)
        elif isinstance(value, (int, np.integer)):
            text = str(int(value))
        else:
            text = plain_number(number)
        return ReportCell(text, emphasis=emphasis, numeric=True)
    if isinstance(value, float | np.floating):
        return ReportCell(MISSING)
    if isinstance(value, datetime.datetime | pd.Timestamp):
        return ReportCell(value.date().isoformat(), emphasis=emphasis)
    if isinstance(value, datetime.date):
        return ReportCell(value.isoformat(), emphasis=emphasis)
    return ReportCell(str(value), emphasis=emphasis)


def _unit_text(value: Any) -> str:
    return "" if _is_missing(value) else str(value).strip()


def _row_unit(row: Mapping[str, Any], column: str, fallback: str | None) -> str:
    return _unit_text(row.get(column)) or (fallback or "")


def _above(row: Mapping[str, Any]) -> bool:
    flag = row.get("above_standard_level")
    return flag is True or (isinstance(flag, np.bool_) and bool(flag))


def _first_units(columns: Sequence[str], unit_rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Per column, the first unit any row gave it."""
    return [next((u[c] for u in unit_rows if u.get(c)), "") for c in columns]


Layout = tuple[list[str], list[str], list[list[ReportCell]]]


def _build(
    specs: Sequence[tuple[str, str]],
    rows: Sequence[Mapping[str, Any]],
    cell: Callable[[Mapping[str, Any], str], tuple[ReportCell, str]],
) -> Layout:
    """``specs`` are (column, header) pairs; ``cell`` returns a cell and the unit it was printed in."""
    out: list[list[ReportCell]] = []
    seen: list[dict[str, str]] = []
    for row in rows:
        printed: list[ReportCell] = []
        units: dict[str, str] = {}
        for column, _ in specs:
            made, unit = cell(row, column)
            printed.append(made)
            if unit:
                units[column] = unit
        out.append(printed)
        seen.append(units)
    columns = [c for c, _ in specs]
    return [h for _, h in specs], _first_units(columns, seen), out


def _present(columns: Sequence[str], wanted: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(c, h) for c, h in wanted if c in columns]


# exceedance days

_EXCEEDANCE_COLUMNS = (
    ("date", "Date"), ("site_id", "Site ID"), ("name", "Site name"), ("value", "Value"),
    ("level", "NAAQS level"), ("measured", "Measured"), ("aqi", "AQI"),
)
_EXCEEDANCE_UNITED = frozenset({"value", "level", "measured"})


def _exceedance_days(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> Layout:
    def cell(row: Mapping[str, Any], column: str) -> tuple[ReportCell, str]:
        row_unit = _row_unit(row, "unit", unit)
        shown = row_unit if column in _EXCEEDANCE_UNITED else ""
        if column == "value":
            value, level = _number(row.get("value")), _number(row.get("level"))
            emphasis = _above(row) or (value is not None and level is not None and value > level)
            return _text(row.get("value"), pollutant=pollutant, truncate=_truncates(pollutant, row_unit), emphasis=emphasis), shown
        if column == "level":
            return _text(row.get("level"), pollutant=pollutant, truncate=_truncates(pollutant, row_unit)), shown
        return _text(row.get(column)), shown

    return _build(_present(columns, _EXCEEDANCE_COLUMNS), rows, cell)


# monitor summary

_SUMMARY_COLUMNS = (
    ("site_id", "Site ID"), ("name", "Site name"), ("date", "Date"), ("year", "Year"), ("quarter", "Quarter"),
    ("value", "Value"), ("mean", "Mean"), ("min", "Min"), ("max", "Max"),
    ("observation_count", "Observations"), ("observation_percent", "% observed"),
)
_SUMMARY_STATS = frozenset({"mean", "min", "max"})


def _monitor_summary(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> Layout:
    def cell(row: Mapping[str, Any], column: str) -> tuple[ReportCell, str]:
        row_unit = _row_unit(row, "unit", unit)
        if column == "value":
            return _text(row.get(column), pollutant=pollutant, truncate=_truncates(pollutant, row_unit), emphasis=_above(row)), row_unit
        if column in _SUMMARY_STATS:
            stat_unit = _unit_text(parsing.unit_code(row.get("units"))) or row_unit
            return _text(row.get(column), pollutant=pollutant, truncate=_truncates(pollutant, stat_unit)), stat_unit
        if column == "name":
            return _text(row.get("name") if not _is_missing(row.get("name")) else row.get("local_site_name")), ""
        return _text(row.get(column)), ""

    return _build(_present(columns, _SUMMARY_COLUMNS), rows, cell)


# monitor map

_MAP_COLUMNS = (
    ("site_id", "Site ID"), ("local_site_name", "Site name"), ("value", "Value"),
    ("aqi_category", "AQI category"), ("standard_level", "NAAQS level"),
)


def _monitor_map(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> Layout:
    def cell(row: Mapping[str, Any], column: str) -> tuple[ReportCell, str]:
        row_unit = _row_unit(row, "units", unit)
        if column == "value":
            return _text(row.get(column), pollutant=pollutant, truncate=_truncates(pollutant, row_unit), emphasis=_above(row)), row_unit
        if column == "standard_level":
            return _text(row.get(column), pollutant=pollutant, truncate=_truncates(pollutant, row_unit)), row_unit
        return _text(row.get(column)), ""

    return _build(_present(columns, _MAP_COLUMNS), rows, cell)


# generic


# one row per line of a series

_LINE_HEADERS = {"series": "Series", "min": "Min", "mean": "Mean", "max": "Max", "count": "Values"}


def _line_summary(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> Layout:
    """The table's unit under every value column, a day's or a statistic; the line and its count have none."""
    truncate = unit is not None and _truncates(pollutant, unit)

    def cell(row: Mapping[str, Any], column: str) -> tuple[ReportCell, str]:
        if column in ("series", "count"):
            return _text(row.get(column)), ""
        return _text(row.get(column), pollutant=pollutant, truncate=truncate), unit or ""

    return _build([(c, _LINE_HEADERS.get(c, c)) for c in columns], rows, cell)


def _single_unit(rows: Sequence[Mapping[str, Any]]) -> str | None:
    distinct = {_unit_text(row.get("unit")) for row in rows} - {""}
    return next(iter(distinct)) if len(distinct) == 1 else None


def _generic(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> Layout:
    """Every column as given. A lone ``unit`` value moves into the units row under ``value``; with
    several, each row's value keeps its own ``unit`` and is truncated only when that is the standards unit."""
    moved = "value" in columns and "unit" in columns and _single_unit(rows) is not None
    mixed = "value" in columns and "unit" in columns and not moved
    value_unit = _single_unit(rows) if moved else (unit if "value" in columns and not mixed else None)
    shown = [c for c in columns if not (moved and c == "unit")]

    def cell(row: Mapping[str, Any], column: str) -> tuple[ReportCell, str]:
        if column == "value" and mixed:
            own = row.get("unit")
            truncate = isinstance(own, str) and _truncates(pollutant, own)
            return _text(row.get(column), pollutant=pollutant, truncate=truncate, emphasis=_above(row)), ""
        if column == "value" and value_unit:
            made = _text(
                row.get(column), pollutant=pollutant, truncate=_truncates(pollutant, value_unit), emphasis=_above(row),
            )
            return made, value_unit
        return _text(row.get(column), emphasis=column == "value" and _above(row)), ""

    return _build([(c, c) for c in shown], rows, cell)


__all__ = [
    "MAX_REPORT_ROWS",
    "ReportCell",
    "ReportTable",
    "report_table",
    "table_layout",
]
