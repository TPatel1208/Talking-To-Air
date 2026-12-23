"""How a table prints in a report: column order, headers with their units, decimals, dates and emphasised
exceedances, with columns that say nothing left out.

Pure layout. The caller supplies the rows; nothing here reads data or builds Word objects.

The rules, the same for every layout:

- A column's unit is in its header, as "Value (ppm)"; there is no units row.
- A number in the pollutant's standards unit prints at the pollutant's reporting decimals, truncated as EPA
  truncates. Any other column of numbers prints every value with the decimals its most precise value needs
  as ``plain_number`` gives it, so 0.080 and 0.08 never share a column and 0.0709 keeps its last digit. When
  that is more than 3 decimals and the largest value is over MAX_SPREAD times the smallest, or a value needs
  scientific form, each value prints as ``plain_number`` gives it instead. A column of whole numbers prints
  them whole. In a generic table only ``value`` is known to be in the table's unit, so only it is truncated.
- Thousands are grouped, except in a column of whole numbers all under 10,000 and in a column named as an
  identifier (``_is_identifier``), such as a ZIP code.
- A cell holding a date prints "Jun 3, 2024", and a date and minute "Jun 3, 2024 14:00".
- A column holding a standard or a threshold with one printed value in every row is left out and stated once
  in ``notes``, which the caption carries after its what, where and when: a standard as "Standard: 0.070 ppm
  (8-hour).", a ``threshold``, which a person may have chosen, as "Threshold: 35.". ``level`` is the standard
  in the exceedance-day layout; in a generic table it may be anything, so there it stays a column.
- In a table of at least two rows, a column missing ("—") in every row is left out, unless every column is; a
  day of a line summary stays, so a day with no values still shows. In a table of one row the dash is kept, as
  the only sign its value is missing.
- ``measured`` in the exceedance-day layout restates ``value``, so it is left out when they print the same in
  every row. No other column is left out for matching another: equal values are data.
- A line summary's days are compared with a standard, emphasised and counted only when the caller says which
  averaging period its daily values belong to (``daily_period``).
- A line summary whose columns would number more than MAX_PORTRAIT_COLUMNS prints one row per line with its
  statistics; its day columns go to ``daily``, turned so each day is a row and each line a column, in parts
  of at most MAX_APPENDIX_VALUE_COLUMNS lines, for an appendix. A line's column is headed by its site's name
  over its id, on two lines, when the name is known, else by its id.
"""
from __future__ import annotations

import datetime
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tta_backend.datasets.printing import plain_number, printed_unit, short_date, table_date, unit_key
from tta_backend.datasets.standards import load_standards, truncate_to_reporting_precision
from tta_backend.domain.monitors import parsing
from tta_backend.domain.monitors.pollutants import POLLUTANTS

MAX_REPORT_ROWS = 2_000
MISSING = "—"
# 6.5 in of portrait text over 9 columns leaves 0.72 in a column: room for "34-021-0005" or "Jun 30, 2024" at 8 pt.
MAX_PORTRAIT_COLUMNS = 9
# 9 in of landscape text over a date column and 10 values leaves 0.82 in a column.
MAX_APPENDIX_VALUE_COLUMNS = 10
# What a note calls the one value of a column that holds a standard or a threshold, not a measurement.
_STANDARD = "Standard"
_NOTE_LABELS = {"standard_level": _STANDARD, "naaqs_level": _STANDARD, "standard": _STANDARD, "threshold": "Threshold"}
# Whole numbers from here up have their thousands grouped.
_GROUP_WHOLE_FROM = 10_000
# Column names, lower case with words joined by "_", whose numbers are identifiers, and endings that say the same.
_IDENTIFIERS = frozenset({"id", "code", "zip", "fips", "year"})
_IDENTIFIER_ENDINGS = ("_id", "_code", "_zip", "_fips")
# Past this many decimals, a column whose largest value is over MAX_SPREAD times its smallest prints each value
# with its own decimals.
_SHARED_DECIMALS = 3
MAX_SPREAD = 100
# Date columns are the days of a daily series when some two are at most this far apart.
_MAX_DAY_GAP = datetime.timedelta(days=6)

EXCEEDANCE_DAYS = "exceedance_days"
MONITOR_SUMMARY = "monitor_summary"
MONITOR_MAP = "monitor_map"
LINE_SUMMARY = "line_summary"
GENERIC = "generic"
DAILY = "daily"


@dataclass(frozen=True)
class ReportCell:
    text: str
    emphasis: bool = False  # bold and shaded: an exceedance
    numeric: bool = False  # right-aligned


@dataclass(frozen=True)
class DailyValues:
    """A line summary's day-by-day values: each part a table of a Date column and at most
    MAX_APPENDIX_VALUE_COLUMNS lines, every value in ``unit``."""

    unit: str
    # The standard values above which are emphasised, as "0.070 ppm (8-hour)"; None when none applies.
    standard: str | None
    parts: tuple[ReportTable, ...]


@dataclass(frozen=True)
class ReportTable:
    layout: str
    headers: tuple[str, ...]
    rows: tuple[tuple[ReportCell, ...], ...]
    total_rows: int  # rows given before the cap
    truncated: bool
    # Sentences for the caption about columns left out, as "Standard: 0.070 ppm (8-hour)."
    notes: tuple[str, ...] = ()
    # Day columns moved out of a wide line summary, for an appendix.
    daily: DailyValues | None = None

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
    site_names: Mapping[str, str] | None = None,
    daily_period: str | None = None,
) -> ReportTable:
    """The table laid out for print.

    ``pollutant`` is a standards key (``o3``, ``pm25``, ...); with it, a value
    in the pollutant's standards unit is truncated to its reporting decimals.
    ``unit`` is the value unit of the table, used where rows carry no unit.
    ``site_names`` names a line summary's lines by site id. ``daily_period``
    is the averaging period ("8-hour") of the standard whose daily statistic
    a line summary's daily values are; None when they are not known to be one,
    and then they are compared with no standard.
    """
    known = pollutant if pollutant in load_standards() else None
    total = len(rows)
    kept = rows[:MAX_REPORT_ROWS]
    layout = table_layout(columns)
    if layout == LINE_SUMMARY:
        made = _line_summary(list(columns), kept, known, unit, site_names or {}, daily_period)
    else:
        build = {
            EXCEEDANCE_DAYS: _exceedance_days,
            MONITOR_MAP: _monitor_map,
            MONITOR_SUMMARY: _monitor_summary,
            GENERIC: _generic,
        }[layout]
        made = _Layout(build(list(columns), kept, known, unit))
    headers, cells, notes = _finish(made.columns, known, len(kept))
    return ReportTable(
        layout=layout,
        headers=tuple(headers),
        rows=tuple(tuple(row) for row in cells),
        total_rows=total,
        truncated=total > MAX_REPORT_ROWS,
        notes=tuple(dict.fromkeys([*made.notes, *notes])),
        daily=made.daily,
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


def _reported(number: float, pollutant: str) -> str:
    """``number`` at the pollutant's reporting decimals, truncated, thousands grouped."""
    decimals = load_standards()[pollutant].decimals
    # "+ 0.0" turns a negative zero, which a tiny negative truncates to, into zero.
    return f"{truncate_to_reporting_precision(pollutant, number) + 0.0:,.{decimals}f}"


def _decimals(numbers: Sequence[float]) -> int | None:
    """The decimals a column of numbers prints with: as many as its most precise value needs. None when each
    value prints as ``plain_number`` gives it: one is in scientific form, or more than _SHARED_DECIMALS are
    needed and the largest is over MAX_SPREAD times the smallest, zeros aside."""
    texts = [plain_number(n) for n in numbers]
    if any("e" in text for text in texts):
        return None
    places = max((len(text.split(".")[1]) for text in texts if "." in text), default=0)
    sizes = [abs(n) for n in numbers if n]
    if places > _SHARED_DECIMALS and max(sizes) > MAX_SPREAD * min(sizes):
        return None
    return places


def _is_identifier(name: str) -> bool:
    """Whether a column's name says its numbers identify something, as "zip" and "Site ID" do."""
    key = re.sub(r"[\s-]+", "_", name.strip().lower())
    return key in _IDENTIFIERS or key.endswith(_IDENTIFIER_ENDINGS)


def _unit_text(value: Any) -> str:
    return "" if _is_missing(value) else str(value).strip()


def _row_unit(row: Mapping[str, Any], column: str, fallback: str | None) -> str:
    return _unit_text(row.get(column)) or (fallback or "")


def _above(row: Mapping[str, Any]) -> bool:
    flag = row.get("above_standard_level")
    return flag is True or (isinstance(flag, np.bool_) and bool(flag))


# columns


@dataclass
class _Column:
    key: str
    label: str
    values: list[Any]
    unit: str = ""  # printed after the label
    # Per row: whether the value is in the pollutant's standards unit, so it prints at its reporting decimals.
    reported: list[bool] = field(default_factory=list)
    emphasis: list[bool] = field(default_factory=list)
    # The key of a column this one restates.
    restates: str | None = None
    # What a note calls its value when every row prints the same one; None keeps it a column.
    note: str | None = None
    # Kept when missing in every row.
    keep_empty: bool = False

    @property
    def header(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


@dataclass
class _Layout:
    columns: list[_Column]
    notes: list[str] = field(default_factory=list)
    daily: DailyValues | None = None


def _cells(column: _Column, pollutant: str | None) -> list[ReportCell]:
    """A column's cells, its numbers printed alike (see the module's rules)."""
    count = len(column.values)
    reported = column.reported or [False] * count
    emphasis = column.emphasis or [False] * count
    plain = [n for v, r in zip(column.values, reported, strict=True) if not r and (n := _number(v)) is not None]
    whole = all(n.is_integer() for n in plain)
    decimals = 0 if whole else _decimals(plain)
    group = not _is_identifier(column.key) and (not whole or any(abs(n) >= _GROUP_WHOLE_FROM for n in plain))
    return [
        _cell(value, pollutant if is_reported else None, decimals, group, emphasised)
        for value, is_reported, emphasised in zip(column.values, reported, emphasis, strict=True)
    ]


def _cell(value: Any, pollutant: str | None, decimals: int | None, group: bool, emphasis: bool) -> ReportCell:
    if _is_missing(value):
        return ReportCell(MISSING)
    if isinstance(value, (bool, np.bool_)):
        return ReportCell("Yes" if value else "No")
    number = _number(value)
    if number is not None:
        if pollutant is not None:
            text = _reported(number, pollutant)
        elif decimals is None:
            text = plain_number(number)
        else:
            text = f"{number + 0.0:{',' if group else ''}.{decimals}f}"
        return ReportCell(text, emphasis=emphasis, numeric=True)
    if isinstance(value, float | np.floating):
        return ReportCell(MISSING)
    if isinstance(value, datetime.datetime | pd.Timestamp):
        day = short_date(value.date())
        return ReportCell(day if value.time() == datetime.time() else f"{day} {value:%H:%M}", emphasis=emphasis)
    if isinstance(value, datetime.date):
        return ReportCell(short_date(value), emphasis=emphasis)
    text = str(value)
    return ReportCell(table_date(text) or text, emphasis=emphasis)


def _naaqs_period(pollutant: str | None, level: float | None, unit: str) -> str | None:
    """The averaging period of the pollutant's one NAAQS at ``level`` in ``unit``, if there is exactly one."""
    if pollutant is None or level is None or not unit:
        return None
    periods = [
        n.averaging_period for n in load_standards()[pollutant].naaqs
        if unit_key(n.unit) == unit_key(unit) and math.isclose(n.level, level, rel_tol=1e-9)
    ]
    return periods[0] if len(periods) == 1 else None


def _standard_text(shown: str, unit: str, period: str | None) -> str:
    """A standard or threshold as a note states it: "0.070 ppm (8-hour)"."""
    text = f"{shown} {unit}" if unit else shown
    return f"{text} ({period})" if period else text


def _finish(
    columns: Sequence[_Column], pollutant: str | None, count: int,
) -> tuple[list[str], list[list[ReportCell]], list[str]]:
    """Headers, rows and notes, with the columns that say nothing left out (see the module's rules)."""
    cells = [_cells(column, pollutant) for column in columns]
    texts = [[cell.text for cell in made] for made in cells]
    empty = {i for i, shown in enumerate(texts) if count >= 2 and set(shown) == {MISSING} and not columns[i].keep_empty}
    if len(empty) == len(columns):
        empty = set()
    keep: list[int] = []
    notes: list[str] = []
    for index, column in enumerate(columns):
        if index in empty:
            continue
        shown = texts[index]
        distinct = set(shown)
        if column.note is not None and count and len(distinct) == 1 and MISSING not in distinct:
            level = next((n for n in (_number(v) for v in column.values) if n is not None), None)
            period = _naaqs_period(pollutant, level, column.unit) if column.note == _STANDARD else None
            notes.append(f"{column.note}: {_standard_text(shown[0], column.unit, period)}.")
            continue
        if column.restates is not None and any(
            columns[k].key == column.restates and texts[k] == shown for k in keep
        ):
            continue
        keep.append(index)
    headers = [columns[k].header for k in keep]
    rows = [[cells[k][r] for k in keep] for r in range(count)]
    return headers, rows, notes


def _present(columns: Sequence[str], wanted: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(c, h) for c, h in wanted if c in columns]


def _first(units: Sequence[str]) -> str:
    return printed_unit(next((u for u in units if u), ""))


# exceedance days

_EXCEEDANCE_COLUMNS = (
    ("date", "Date"), ("site_id", "Site ID"), ("name", "Site name"), ("value", "Value"),
    ("level", "NAAQS level"), ("measured", "Measured"), ("aqi", "AQI"),
)
_EXCEEDANCE_UNITED = frozenset({"value", "level", "measured"})


def _exceedance_days(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> list[_Column]:
    units = [_row_unit(row, "unit", unit) for row in rows]
    reported = [_truncates(pollutant, u) for u in units]
    out: list[_Column] = []
    for key, label in _present(columns, _EXCEEDANCE_COLUMNS):
        values = [row.get(key) for row in rows]
        if key not in _EXCEEDANCE_UNITED:
            out.append(_Column(key, label, values))
            continue
        column = _Column(
            key, label, values, _first(units), reported, restates="value" if key == "measured" else None,
            note=_STANDARD if key == "level" else None,
        )
        if key == "value":
            column.emphasis = [_exceeds(row) for row in rows]
        out.append(column)
    return out


def _exceeds(row: Mapping[str, Any]) -> bool:
    value, level = _number(row.get("value")), _number(row.get("level"))
    return _above(row) or (value is not None and level is not None and value > level)


# monitor summary

_SUMMARY_COLUMNS = (
    ("site_id", "Site ID"), ("name", "Site name"), ("date", "Date"), ("year", "Year"), ("quarter", "Quarter"),
    ("value", "Value"), ("mean", "Mean"), ("min", "Min"), ("max", "Max"),
    ("observation_count", "Observations"), ("observation_percent", "% observed"),
)
_SUMMARY_STATS = frozenset({"mean", "min", "max"})


def _monitor_summary(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> list[_Column]:
    value_units = [_row_unit(row, "unit", unit) for row in rows]
    stat_units = [_unit_text(parsing.unit_code(row.get("units"))) or u for row, u in zip(rows, value_units, strict=True)]
    out: list[_Column] = []
    for key, label in _present(columns, _SUMMARY_COLUMNS):
        values = [row.get(key) for row in rows]
        if key == "value":
            out.append(_Column(
                key, label, values, _first(value_units), [_truncates(pollutant, u) for u in value_units],
                [_above(row) for row in rows],
            ))
        elif key in _SUMMARY_STATS:
            out.append(_Column(key, label, values, _first(stat_units), [_truncates(pollutant, u) for u in stat_units]))
        elif key == "name":
            out.append(_Column(key, label, [
                row.get("name") if not _is_missing(row.get("name")) else row.get("local_site_name") for row in rows
            ]))
        else:
            out.append(_Column(key, label, values))
    return out


# monitor map

_MAP_COLUMNS = (
    ("site_id", "Site ID"), ("local_site_name", "Site name"), ("value", "Value"),
    ("aqi_category", "AQI category"), ("standard_level", "NAAQS level"),
)


def _monitor_map(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> list[_Column]:
    units = [_row_unit(row, "units", unit) for row in rows]
    reported = [_truncates(pollutant, u) for u in units]
    out: list[_Column] = []
    for key, label in _present(columns, _MAP_COLUMNS):
        values = [row.get(key) for row in rows]
        if key == "value":
            out.append(_Column(key, label, values, _first(units), reported, [_above(row) for row in rows]))
        elif key == "standard_level":
            out.append(_Column(key, label, values, _first(units), reported, note=_STANDARD))
        else:
            out.append(_Column(key, label, values))
    return out


# one row per line of a series

_LINE_STATS = (("min", "Min"), ("mean", "Mean"), ("max", "Max"))
_LINE_OWN = frozenset({"series", "min", "mean", "max", "count"})


@dataclass(frozen=True)
class _Standard:
    level: float
    text: str  # "0.070 ppm (8-hour)"


def _date_columns(columns: Sequence[str]) -> list[str]:
    """The line summary's columns named by a date, one per day it has a value for."""
    return [c for c in columns if c not in _LINE_OWN and len(c) == 10 and table_date(c) is not None]


def _are_days(columns: Sequence[str]) -> bool:
    """Whether date columns are the days of a daily series: some two at most _MAX_DAY_GAP apart, so a gap in the
    series does not matter, and weekly and monthly values are not days."""
    dates = sorted(datetime.date.fromisoformat(c) for c in columns)
    return any(later - earlier <= _MAX_DAY_GAP for earlier, later in zip(dates, dates[1:], strict=False))


def _daily_standard(pollutant: str | None, unit: str | None, period: str | None) -> _Standard | None:
    """The pollutant's NAAQS for ``period``, whose daily statistic the daily values are; None without a period,
    for an annual standard, which no single day is compared with, when the pollutant has no such standard, and
    when the table's unit is not the standard's."""
    found = POLLUTANTS.get(pollutant or "")
    if found is None or not unit or period is None or period == "annual":
        return None
    try:
        naaqs = found.naaqs(period)
    except KeyError:
        return None
    if unit_key(naaqs.unit) != unit_key(unit):
        return None
    shown = _reported(naaqs.level, found.key) if _truncates(found.key, naaqs.unit) else plain_number(naaqs.level)
    return _Standard(naaqs.level, _standard_text(shown, printed_unit(naaqs.unit), period))


def _line_summary(
    columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None,
    names: Mapping[str, str], period: str | None,
) -> _Layout:
    """Site, its name when known, each day's value, min, mean and max in the table's unit, how many values, and
    how many days were above the standard; past MAX_PORTRAIT_COLUMNS, the days move to ``daily``. ``period`` is
    the averaging period the daily values belong to; without one there is no standard. Date columns that are not
    the days of a daily series are laid out alike, their count as values."""
    days = _date_columns(columns)
    daily = bool(days) and (period is not None or _are_days(days))
    shown_unit = printed_unit(unit or "")
    truncating = unit is not None and _truncates(pollutant, unit)
    reported = [truncating] * len(rows)
    standard = _daily_standard(pollutant, unit, period) if daily else None

    def above(value: Any) -> bool:
        number = _number(value)
        if standard is None or number is None:
            return False
        compared = truncate_to_reporting_precision(pollutant, number) if truncating and pollutant else number
        return compared > standard.level

    sites = [row.get("series") for row in rows]
    lead = [_Column("series", "Site ID", sites)]
    named = [names.get(str(site)) for site in sites]
    if any(named):
        lead.append(_Column("name", "Site name", named))
    stats = [_Column(key, label, [row.get(key) for row in rows], shown_unit, reported) for key, label in _LINE_STATS]
    tail = [_Column("count", "Days with data" if daily else "Values", [row.get("count") for row in rows])]
    if standard is not None:
        tail.append(_Column("days_above", "Days above standard", [sum(above(row.get(d)) for d in days) for row in rows]))
    others = [
        _Column(c, c, [row.get(c) for row in rows], note=_NOTE_LABELS.get(c))
        for c in columns if c not in _LINE_OWN and c not in days
    ]
    notes = [f"Standard: {standard.text}."] if standard is not None else []
    day_columns = [
        _Column(
            d, table_date(d) or d, [row.get(d) for row in rows], shown_unit, reported, [above(row.get(d)) for row in rows],
            keep_empty=True,
        )
        for d in days
    ]
    summary = lead + stats + tail + others
    if len(summary) + len(day_columns) <= MAX_PORTRAIT_COLUMNS:
        return _Layout(lead + day_columns + stats + tail + others, notes)
    moved = DailyValues(
        unit=shown_unit,
        standard=standard.text if standard is not None else None,
        parts=_daily_parts(sites, day_columns, pollutant, names),
    )
    return _Layout(summary, notes, moved)


def _line_header(site: Any, names: Mapping[str, str]) -> str:
    """A line's column header: its site's name over its id when the name is known, else its id."""
    shown = _cell(site, None, 0, False, False).text
    name = names.get(str(site))
    return f"{name}\n{shown}" if name else shown


def _daily_parts(
    sites: Sequence[Any], days: Sequence[_Column], pollutant: str | None, names: Mapping[str, str],
) -> tuple[ReportTable, ...]:
    """The day columns turned: a Date column and one column per line, the lines split evenly into parts of at
    most MAX_APPENDIX_VALUE_COLUMNS."""
    if not sites or not days:
        return ()
    parts = -(-len(sites) // MAX_APPENDIX_VALUE_COLUMNS)
    size = -(-len(sites) // parts)
    # Each line is a column of the turned table, so its values share one number of decimals.
    lines: list[list[ReportCell]] = []
    for index, site in enumerate(sites):
        values = [day.values[index] for day in days]
        reported = [day.reported[index] if day.reported else False for day in days]
        emphasis = [day.emphasis[index] if day.emphasis else False for day in days]
        lines.append(_cells(_Column(str(site), str(site), values, reported=reported, emphasis=emphasis), pollutant))
    dates = [ReportCell(day.label) for day in days]
    out: list[ReportTable] = []
    for start in range(0, len(sites), size):
        chunk = range(start, min(start + size, len(sites)))
        headers = ("Date", *(_line_header(sites[i], names) for i in chunk))
        rows = tuple((dates[d], *(lines[i][d] for i in chunk)) for d in range(len(days)))
        out.append(ReportTable(DAILY, headers, rows, total_rows=len(rows), truncated=False))
    return tuple(out)


# generic


def _single_unit(rows: Sequence[Mapping[str, Any]]) -> str | None:
    distinct = {_unit_text(row.get("unit")) for row in rows} - {""}
    return next(iter(distinct)) if len(distinct) == 1 else None


def _generic(columns: list[str], rows: Sequence[Mapping[str, Any]], pollutant: str | None, unit: str | None) -> list[_Column]:
    """Every column as given. A lone ``unit`` value moves into the ``value`` header; with several, each row's
    value keeps its own ``unit`` and is truncated only when that is the standards unit."""
    moved = "value" in columns and "unit" in columns and _single_unit(rows) is not None
    mixed = "value" in columns and "unit" in columns and not moved
    value_unit = _single_unit(rows) if moved else (unit if "value" in columns and not mixed else None)
    out: list[_Column] = []
    for key in columns:
        if moved and key == "unit":
            continue
        values = [row.get(key) for row in rows]
        if key != "value":
            out.append(_Column(key, key, values, note=_NOTE_LABELS.get(key)))
        elif mixed:
            own = [row.get("unit") for row in rows]
            out.append(_Column(
                key, key, values, "", [isinstance(u, str) and _truncates(pollutant, u) for u in own],
                [_above(row) for row in rows],
            ))
        else:
            truncate = bool(value_unit) and _truncates(pollutant, value_unit or "")
            out.append(_Column(
                key, key, values, printed_unit(value_unit or ""), [truncate] * len(rows), [_above(row) for row in rows],
            ))
    return out


__all__ = [
    "MAX_APPENDIX_VALUE_COLUMNS",
    "MAX_PORTRAIT_COLUMNS",
    "MAX_REPORT_ROWS",
    "MAX_SPREAD",
    "MISSING",
    "DailyValues",
    "ReportCell",
    "ReportTable",
    "report_table",
    "table_layout",
]
