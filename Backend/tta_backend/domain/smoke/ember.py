"""EPA EMBER: daily 8-hour ozone modelled by CMAQ, with and without wildland fires.

EPA's public bucket holds one NetCDF classic file per run and season on a 36 km
Lambert conformal grid, row 0 in the south. A day of one variable is one
contiguous block of the file, so only the header and the days asked for are read.
"""
from __future__ import annotations

import asyncio
import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import httpx
import numpy as np
from pyproj import Proj

BASE_URL = "https://epa-ember.s3.amazonaws.com"
ROWS, COLS = 148, 172
RUNS = ("base", "no_fires", "no_foreign_fires")

_CELL_M = 36000.0
_X0, _Y0 = -2952000.0, -2772000.0  # the south-west corner of the south-west cell
_PROJ = Proj(proj="lcc", lat_1=33.0, lat_2=45.0, lat_0=40.0, lon_0=-97.0, R=6370000)
# What every file's header must say, so that the constants above hold for it.
_GRID = {
    "GDTYP": 2, "P_ALP": 33.0, "P_BET": 45.0, "P_GAM": -97.0, "XCENT": -97.0, "YCENT": 40.0,
    "XORIG": _X0, "YORIG": _Y0, "XCELL": _CELL_M, "YCELL": _CELL_M, "NCOLS": COLS, "NROWS": ROWS, "NLAYS": 1,
    "STIME": 0, "TSTEP": 240000,
}

CONCURRENCY = 16
ATTEMPTS = 3
RETRY_DELAY = 0.5
TIMEOUT_SECONDS = 15.0
DEADLINE_SECONDS = 50.0
_RETRIED = frozenset({429, 500, 502, 503, 504})
_HEADER_BYTES = 16384  # the headers are about 13 KB
_DAY_BYTES = ROWS * COLS * 4
_FLOAT = 5
_TYPE_BYTES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}
_NUMBERS = {4: "i", 5: "f", 6: "d"}
# Fill values are around -1e37 and 1e37; no modelled ozone is outside this range.
_HIGHEST_PPB = 10000.0

_V55 = "{y}/CMAQ/outputs/HR2DAY_CMAQv55_cb6r5_ae7_aq.36US3.35.{run}{y}_{y}_O3_PM25_01Apr{y}to30Sep{y}.nc"
_V54 = "{y}/CMAQ/outputs/HR2DAY_CMAQv54_cb6r5_ae7_aq.36US3.35.basecase2023_{run}2023_O3_PM25_11Apr2023to29Sep2023.nc"
_MERGED = "{y}/CMAQ/outputs/hr2day_merged_{y}.{run}_AMD_36US3_35.v55_m3dry.Apr-Sep.keyvars.ncf"


@dataclass(frozen=True)
class _Season:
    first: date
    last: date
    path: str
    names: tuple[str, str, str]  # as RUNS
    variable: str


_SEASONS = {
    **{
        y: _Season(date(y, 4, 11), date(y, 9, 30), _V55, ("basecase", "noFires", "noCN-MXfires"), "O3_MDA8")
        for y in (2021, 2022)
    },
    # The third run of 2023 removes Canadian fires only.
    2023: _Season(date(2023, 4, 11), date(2023, 9, 29), _V54, ("", "nofires_", "noCAfires_"), "O3_MDA8"),
    **{
        y: _Season(
            date(y, 4, 11), date(y, 9, 30), _MERGED, (f"{y}basecase", "EMBER_noFires", "EMBER_noCA-MXfires"), "O3_8HRMAX",
        )
        for y in (2024, 2025)
    },
}


class EmberUnavailable(Exception):
    """The archive could not be reached, or did not answer in time."""


class EmberUnreadable(Exception):
    """The archive answered with something that is not the known layout."""


def season(year: int) -> tuple[date, date] | None:
    """The first and last day EPA supports in a year, or None when it has no data for it."""
    held = _SEASONS.get(year)
    return (held.first, held.last) if held else None


def covered(day: date) -> bool:
    span = season(day.year)
    return span is not None and span[0] <= day <= span[1]


def file_url(year: int, run: str) -> str:
    held = _SEASONS[year]
    return f"{BASE_URL}/{held.path.format(y=year, run=held.names[RUNS.index(run)])}"


@dataclass(frozen=True)
class Cells:
    """The model cells that contain some places, and the cells' centres. Where ``inside``
    is false the place is off the grid: row and column are 0 and the centre is NaN."""

    rows: np.ndarray
    cols: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    inside: np.ndarray


def nearest_cells(lat: np.ndarray, lon: np.ndarray) -> Cells:
    x, y = _PROJ(np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64"))
    col = np.floor((np.asarray(x) - _X0) / _CELL_M)
    row = np.floor((np.asarray(y) - _Y0) / _CELL_M)
    # Comparisons are false for the infinities pyproj gives for places it cannot project.
    inside = (row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS)
    rows, cols = np.where(inside, row, 0).astype("int64"), np.where(inside, col, 0).astype("int64")
    centre_lon, centre_lat = _PROJ(_X0 + (cols + 0.5) * _CELL_M, _Y0 + (rows + 0.5) * _CELL_M, inverse=True)
    return Cells(rows, cols, np.where(inside, centre_lat, np.nan), np.where(inside, centre_lon, np.nan), inside)


@dataclass(frozen=True)
class _Layout:
    """Where a file keeps its days of ozone."""

    first_day: date
    records: int
    begin: int
    record_bytes: int
    size: int

    def offset(self, day: date) -> int:
        record = (day - self.first_day).days
        if not 0 <= record < self.records:
            raise EmberUnreadable
        return self.begin + record * self.record_bytes


class _Header:
    """Reads a NetCDF classic header front to back; every number in it is big-endian."""

    def __init__(self, content: bytes) -> None:
        self.content, self.at = content, 0

    def take(self, count: int) -> bytes:
        end = self.at + count
        if count < 0 or end > len(self.content):
            raise ValueError("the header ends early")
        taken, self.at = self.content[self.at:end], end
        return taken

    def integer(self) -> int:
        return int.from_bytes(self.take(4), "big", signed=True)

    def padded(self, count: int) -> bytes:
        taken = self.take(count)
        self.take(-count % 4)
        return taken

    def name(self) -> str:
        return self.padded(self.integer()).decode("latin1")

    def attributes(self) -> dict[str, str | float]:
        """Text attributes, and the first value of numeric ones."""
        self.integer()
        found: dict[str, str | float] = {}
        for _ in range(self.integer()):
            name, kind, count = self.name(), self.integer(), self.integer()
            raw = self.padded(count * _TYPE_BYTES[kind])
            if kind == 2:
                found[name] = raw.decode("latin1").strip(" \0")
            elif kind in _NUMBERS and count > 0:
                found[name] = struct.unpack_from(f">{_NUMBERS[kind]}", raw)[0]
        return found


def _parse(content: bytes, variable: str) -> _Layout:
    if content[:3] != b"CDF" or content[3:4] not in (b"\1", b"\2"):
        raise ValueError("not NetCDF classic")
    offset_bytes = 8 if content[3] == 2 else 4
    header = _Header(content)
    header.take(4)
    records = header.integer()
    header.integer()
    lengths = [(header.name(), header.integer())[1] for _ in range(header.integer())]
    about = header.attributes()
    if any(about[name] != value for name, value in _GRID.items()):
        raise ValueError("another grid")
    record_bytes, begins, begin = 0, [], None
    header.integer()
    for _ in range(header.integer()):
        name = header.name()
        shape = [lengths[header.integer()] for _ in range(header.integer())]
        units = header.attributes().get("units")
        kind, size = header.integer(), header.integer()
        start = int.from_bytes(header.take(offset_bytes), "big")
        # The record dimension has length 0, and records interleave every variable that has it.
        if shape[:1] == [0]:
            record_bytes += size
            begins.append(start)
        if name == variable:
            if shape != [0, 1, ROWS, COLS] or kind != _FLOAT or size != _DAY_BYTES or units != "ppbV":
                raise ValueError("another kind of variable")
            begin = start
    if begin is None or records <= 0:
        raise ValueError("no ozone")
    year, day_of_year = divmod(int(about["SDATE"]), 1000)
    first_day = date(year, 1, 1) + timedelta(days=day_of_year - 1)
    return _Layout(first_day, records, begin, record_bytes, min(begins) + records * record_bytes)


# The files do not change, so a header is read once in the life of the process.
_layouts: dict[str, _Layout] = {}


async def _read(client: httpx.AsyncClient, url: str, start: int, count: int) -> tuple[bytes, int]:
    """``count`` bytes of the file from ``start``, and the size of the whole file."""
    last = start + count - 1
    for attempt in range(ATTEMPTS):
        try:
            async with client.stream("GET", url, headers={"Range": f"bytes={start}-{last}"}) as response:
                if response.status_code not in _RETRIED:
                    span, _, size = response.headers.get("content-range", "").partition("/")
                    # A server that ignores the range would send the whole file, so nothing is read before this check.
                    if response.status_code != 206 or span != f"bytes {start}-{last}" or not size.isdecimal():
                        raise EmberUnreadable
                    content = bytearray()
                    async for part in response.aiter_bytes():
                        content += part
                        if len(content) > count:
                            break
                    if len(content) != count:
                        raise EmberUnreadable
                    return bytes(content), int(size)
        except httpx.TransportError:
            pass
        except httpx.DecodingError:
            raise EmberUnreadable from None
        if attempt + 1 < ATTEMPTS:
            await asyncio.sleep(RETRY_DELAY * 2**attempt)
    raise EmberUnavailable


async def _layout(client: httpx.AsyncClient, year: int, run: str) -> None:
    url = file_url(year, run)
    if url in _layouts:
        return
    content, size = await _read(client, url, 0, _HEADER_BYTES)
    try:
        layout = _parse(content, _SEASONS[year].variable)
    except (ValueError, KeyError, IndexError, OverflowError, TypeError):
        raise EmberUnreadable from None
    if layout.size != size:
        raise EmberUnreadable
    _layouts[url] = layout


@dataclass(frozen=True)
class Fields:
    """``ozone`` maps each run to its (day, row, col) field in ppb, float32, NaN where the
    archive holds no number. ``sha256`` covers the days' bytes, run by run."""

    days: tuple[date, ...]
    ozone: dict[str, np.ndarray]
    urls: tuple[str, ...]
    sha256: str


async def _day(client: httpx.AsyncClient, run: str, day: date) -> bytes:
    url = file_url(day.year, run)
    layout = _layouts[url]
    content, size = await _read(client, url, layout.offset(day), _DAY_BYTES)
    if size != layout.size:
        # The file was replaced, so its header has to be read again.
        _layouts.pop(url, None)
        raise EmberUnreadable
    return content


def _decode(blocks: Sequence[bytes]) -> np.ndarray:
    field = np.frombuffer(b"".join(blocks), dtype=">f4").astype("float32").reshape(len(blocks), ROWS, COLS)
    field[~((field >= 0) & (field < _HIGHEST_PPB))] = np.nan
    return field


async def fetch_days(
    days: Sequence[date], runs: Sequence[str], *, transport: httpx.AsyncBaseTransport | None = None,
) -> Fields:
    """The modelled ozone of the runs on each day, days in order and once each.

    Raises ValueError for a day outside EPA's coverage or a run it does not have.
    """
    wanted, runs = tuple(sorted(set(days))), tuple(dict.fromkeys(runs))
    if not wanted or not all(covered(day) for day in wanted):
        raise ValueError("every day must be covered")
    if not runs or not set(runs) <= set(RUNS):
        raise ValueError("unknown run")
    years = sorted({day.year for day in wanted})
    jobs = [(run, day) for run in runs for day in wanted]
    blocks: dict[tuple[str, date], bytes] = {}
    pending = iter(jobs)

    async def work(client: httpx.AsyncClient) -> None:
        for job in pending:
            blocks[job] = await _day(client, *job)

    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    # Compression would hide the length of what is sent.
    headers = {"Accept-Encoding": "identity"}
    try:
        async with (
            asyncio.timeout(DEADLINE_SECONDS),
            httpx.AsyncClient(
                timeout=TIMEOUT_SECONDS, limits=limits, headers=headers, follow_redirects=False, transport=transport,
            ) as client,
        ):
            async with asyncio.TaskGroup() as group:
                for year in years:
                    for run in runs:
                        group.create_task(_layout(client, year, run))
            async with asyncio.TaskGroup() as group:
                for _ in range(min(CONCURRENCY, len(jobs))):
                    group.create_task(work(client))
    except TimeoutError:
        raise EmberUnavailable from None
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    digest = hashlib.sha256()
    for job in jobs:
        digest.update(blocks[job])
    return Fields(
        days=wanted,
        ozone={run: _decode([blocks[run, day] for day in wanted]) for run in runs},
        urls=tuple(file_url(year, run) for year in years for run in runs),
        sha256=digest.hexdigest(),
    )
