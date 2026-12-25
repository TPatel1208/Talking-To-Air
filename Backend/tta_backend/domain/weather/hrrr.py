"""HRRR hourly analyses from the University of Utah's public Zarr archive.

An archived field is a 1059 x 1799 array on HRRR's 3 km Lambert conformal grid,
row 0 in the south, stored as Blosc-compressed chunks of 150 x 150 cells. Only
the chunks a request touches are read. Winds are archived relative to the model
grid; ``values`` turns them to true north.
"""
from __future__ import annotations

import asyncio
import datetime
import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import httpx
import numpy as np
from numcodecs.blosc import Blosc
from pyproj import Geod, Proj

BASE_URL = "https://hrrrzarr.s3.amazonaws.com/sfc"
RECORD_START = datetime.datetime(2016, 8, 23, tzinfo=datetime.UTC)
# Archived sea-level pressure overflowed its 16-bit storage between these dates and holds no numbers.
PRESSURE_GAP = (datetime.date(2018, 7, 12), datetime.date(2021, 8, 2))

ROWS, COLS, CELL_M, CHUNK = 1059, 1799, 3000.0, 150
_X0, _Y0 = -2697520.1425219304, -1587306.1525566636
_CENTRAL_LON, _PARALLEL = -97.5, 38.5
_PROJ = Proj(proj="lcc", lat_1=_PARALLEL, lat_2=_PARALLEL, lat_0=_PARALLEL, lon_0=_CENTRAL_LON, R=6371229)
_GEOD = Geod(ellps="WGS84")

CONCURRENCY = 24
ATTEMPTS = 3
RETRY_DELAY = 0.5
TIMEOUT_SECONDS = 15.0
DEADLINE_SECONDS = 50.0
_RETRIED = frozenset({429, 500, 502, 503, 504})
# A chunk's cells times its value size: half or single precision.
_DTYPES = {CHUNK * CHUNK * 2: "<f2", CHUNK * CHUNK * 4: "<f4"}
_FILL_AT_MOST = -9999.0


@dataclass(frozen=True)
class Field:
    """One archived field and how it becomes the shared unit. ``half_step`` is the
    rounding of hours archived in half precision, in the shared unit, where it matters."""

    path: str
    scale: float = 1.0
    offset: float = 0.0
    half_step: str | None = None


_KELVIN = -273.15
_U, _V = Field("10m_above_ground/UGRD"), Field("10m_above_ground/VGRD")
_U850, _V850 = Field("850mb/UGRD"), Field("850mb/VGRD")
_EASTWARD = frozenset({"eastward_wind", "eastward_wind_850hpa"})
_NORTHWARD = frozenset({"northward_wind", "northward_wind_850hpa"})
WINDS = frozenset({"wind_speed", "wind_direction"}) | _EASTWARD | _NORTHWARD
FIELDS: Mapping[str, tuple[Field, ...]] = {
    "air_temperature": (Field("2m_above_ground/TMP", offset=_KELVIN, half_step="0.25 degC"),),
    "dew_point": (Field("2m_above_ground/DPT", offset=_KELVIN, half_step="0.25 degC"),),
    "relative_humidity": (Field("2m_above_ground/RH"),),
    "wind_speed": (_U, _V),
    "wind_direction": (_U, _V),
    "eastward_wind": (_U, _V),
    "northward_wind": (_U, _V),
    "sea_level_pressure": (Field("mean_sea_level/MSLMA", scale=0.01),),
    "solar_radiation": (Field("surface/DSWRF"),),
    "cloud_cover": (Field("entire_atmosphere/TCDC"),),
    "mixing_height": (Field("surface/HPBL"),),
    "temperature_850hpa": (Field("850mb/TMP", offset=_KELVIN, half_step="0.25 degC"),),
    "height_850hpa": (Field("850mb/HGT", half_step="1 m"),),
    "eastward_wind_850hpa": (_U850, _V850),
    "northward_wind_850hpa": (_U850, _V850),
    "height_500hpa": (Field("500mb/HGT", half_step="4 m"),),
    "surface_pressure": (Field("surface/PRES", scale=0.01),),
}


class HRRRUnavailable(Exception):
    """The archive could not be reached, or did not answer in time."""


class HRRRUnreadable(Exception):
    """The archive answered with something that is not a chunk of the known layout."""


@dataclass(frozen=True)
class Cells:
    """The model cells nearest some places, as row and column, with the places' longitudes
    and latitudes. Row and column are -1 where ``inside`` is false: off the model's domain."""

    lat: np.ndarray
    lon: np.ndarray
    row: np.ndarray
    col: np.ndarray

    @property
    def inside(self) -> np.ndarray:
        return self.row >= 0

    def chunks(self) -> list[tuple[int, int]]:
        keep = self.inside
        return sorted(set(zip((self.row[keep] // CHUNK).tolist(), (self.col[keep] // CHUNK).tolist(), strict=True)))

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Latitude and longitude of the cells' centres."""
        lon, lat = _PROJ(_X0 + self.col * CELL_M, _Y0 + self.row * CELL_M, inverse=True)
        return np.asarray(lat), np.asarray(lon)

    def distances_km(self) -> np.ndarray:
        """From each place to its cell's centre."""
        lat, lon = self.centres()
        return np.asarray(_GEOD.inv(self.lon, self.lat, lon, lat)[2]) / 1000.0


def nearest_cells(lat: np.ndarray, lon: np.ndarray) -> Cells:
    lat, lon = np.asarray(lat, dtype="float64"), np.asarray(lon, dtype="float64")
    x, y = _PROJ(lon, lat)
    col = np.rint((np.asarray(x) - _X0) / CELL_M)
    row = np.rint((np.asarray(y) - _Y0) / CELL_M)
    # Comparisons are false for the infinities pyproj gives for places it cannot project.
    inside = (row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS)
    return Cells(lat, lon, np.where(inside, row, -1).astype("int64"), np.where(inside, col, -1).astype("int64"))


def to_true_north(u: np.ndarray, v: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid-relative wind components as eastward and northward ones at longitude ``lon``.

    East of the central longitude the grid's own north points east of true north, and west of it, west.
    """
    angle = np.sin(np.radians(_PARALLEL)) * np.radians(np.asarray(lon) - _CENTRAL_LON)
    cos, sin = np.cos(angle), np.sin(angle)
    return cos * u + sin * v, cos * v - sin * u


def sun_is_down(when: datetime.datetime, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Whether the sun's centre is below the horizon (NOAA's low-precision solar position)."""
    hour = when.hour + when.minute / 60
    g = 2 * np.pi / 365 * (when.timetuple().tm_yday - 1 + (hour - 12) / 24)
    equation = 229.18 * (
        0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g)
    )
    declination = (
        0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    )
    hour_angle = np.radians((hour * 60 + equation + 4 * np.asarray(lon)) / 4 - 180)
    phi = np.radians(np.asarray(lat))
    down: np.ndarray = (
        np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(hour_angle)
    ) < 0
    return down


@dataclass(frozen=True)
class Key:
    """One object of the archive: a chunk of a field at one hour, or the field's header."""

    hour: datetime.datetime
    path: str
    name: str

    @property
    def url(self) -> str:
        store = f"{self.hour:%Y%m%d}/{self.hour:%Y%m%d_%H}z_anl.zarr"
        return f"{BASE_URL}/{store}/{self.path}/{self.path}/{self.name}"


HEADER = ".zarray"


def chunk_keys(variable: str, hours: Iterable[datetime.datetime], cells: Cells) -> list[Key]:
    chunks = cells.chunks()
    return [
        Key(hour, field.path, f"{row}.{col}")
        for hour in hours for field in FIELDS[variable] for row, col in chunks
    ]


async def _get(client: httpx.AsyncClient, key: Key) -> bytes | None:
    """The object's bytes, or None when the archive does not hold it."""
    for attempt in range(ATTEMPTS):
        try:
            response = await client.get(key.url)
        except httpx.TransportError:
            pass
        else:
            if response.status_code == 200:
                return response.content
            if response.status_code == 404:
                return None
            if response.status_code not in _RETRIED:
                break
        if attempt + 1 < ATTEMPTS:
            await asyncio.sleep(RETRY_DELAY * 2**attempt)
    raise HRRRUnavailable


async def fetch(keys: Sequence[Key], *, transport: httpx.AsyncBaseTransport | None = None) -> dict[Key, bytes]:
    """The objects the archive holds among ``keys``; one it does not hold is left out."""
    found: dict[Key, bytes] = {}
    pending = iter(keys)

    async def work(client: httpx.AsyncClient) -> None:
        for key in pending:
            content = await _get(client, key)
            if content is not None:
                found[key] = content

    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    try:
        async with (
            asyncio.timeout(DEADLINE_SECONDS),
            httpx.AsyncClient(timeout=TIMEOUT_SECONDS, limits=limits, transport=transport) as client,
            asyncio.TaskGroup() as group,
        ):
            for _ in range(min(CONCURRENCY, len(keys))):
                group.create_task(work(client))
    except TimeoutError:
        raise HRRRUnavailable from None
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None
    return found


def decode(content: bytes) -> tuple[np.ndarray, bool]:
    """A chunk as float32 with NaN where it holds no number, and whether it was stored in half precision."""
    # Bytes 4 to 8 of a Blosc header are the decompressed size.
    dtype = _DTYPES.get(int.from_bytes(content[4:8], "little")) if len(content) >= 16 else None
    if dtype is None:
        raise HRRRUnreadable
    try:
        raw = np.frombuffer(Blosc().decode(content), dtype=dtype)
        chunk = raw.astype("float32").reshape(CHUNK, CHUNK)
    except (RuntimeError, ValueError):
        raise HRRRUnreadable from None
    chunk[~np.isfinite(chunk) | (chunk <= _FILL_AT_MOST)] = np.nan
    return chunk, dtype == "<f2"


@dataclass(frozen=True)
class Values:
    """``data`` is (hour, place) in the shared unit, and ``present`` is where the archive held
    every field the value needs: a calm is present and has no direction. ``half_precision``
    counts the hours archived in half precision, and ``sha256`` covers every chunk read."""

    data: np.ndarray
    present: np.ndarray
    half_precision: int
    sha256: str


def values(
    variable: str, hours: Sequence[datetime.datetime], cells: Cells, found: Mapping[Key, bytes],
    headers: Mapping[Key, bytes] | None = None,
) -> Values:
    """The variable at each hour and place, NaN where the archive has none.

    The archive writes no chunks for a field that is one constant, which solar
    radiation is while the whole domain is dark. With ``headers``, such a field
    reads as zero where the sun is down.
    """
    inside, chunks = cells.inside, cells.chunks()
    chunk_row, chunk_col = cells.row // CHUNK, cells.col // CHUNK
    members = [np.flatnonzero(inside & (chunk_row == r) & (chunk_col == c)) for r, c in chunks]
    digest = hashlib.sha256()
    data = np.full((len(hours), cells.row.size), np.nan, dtype="float32")
    present = np.zeros(data.shape, dtype=bool)
    half_hours = 0
    for h, hour in enumerate(hours):
        parts = []
        half = False
        for field in FIELDS[variable]:
            part = np.full(cells.row.size, np.nan, dtype="float64")
            for (r, c), at in zip(chunks, members, strict=True):
                content = found.get(Key(hour, field.path, f"{r}.{c}"))
                if content is None:
                    continue
                digest.update(content)
                chunk, stored_half = decode(content)
                half = half or stored_half
                part[at] = chunk[cells.row[at] % CHUNK, cells.col[at] % CHUNK]
            parts.append(part * field.scale + field.offset)
        half_hours += half
        data[h] = _combine(variable, parts, cells.lon)
        present[h] = np.isfinite(parts).all(axis=0)
        if headers is not None and Key(hour, FIELDS[variable][0].path, HEADER) in headers:
            dark = inside & ~present[h] & sun_is_down(hour, cells.lat, cells.lon)
            data[h, dark] = 0.0
            present[h, dark] = True
    return Values(data, present, half_hours, digest.hexdigest())


def _combine(variable: str, parts: Sequence[np.ndarray], lon: np.ndarray) -> np.ndarray:
    if variable not in WINDS:
        return parts[0]
    east, north = to_true_north(parts[0], parts[1], lon)
    if variable in _EASTWARD:
        return east
    if variable in _NORTHWARD:
        return north
    speed = np.hypot(east, north)
    if variable == "wind_speed":
        return np.asarray(speed)
    # A calm has no direction.
    return np.where(speed > 0, np.degrees(np.arctan2(-east, -north)) % 360, np.nan)


def silent_dark_headers(
    variable: str, hours: Iterable[datetime.datetime], cells: Cells, found: Mapping[Key, bytes],
) -> list[Key]:
    """The headers that tell a dark hour, whose constant field has no chunks, from an hour never archived."""
    if variable != "solar_radiation":
        return []
    path = FIELDS[variable][0].path
    held = {key.hour for key in found}
    return [
        Key(hour, path, HEADER) for hour in hours
        if hour not in held and bool(sun_is_down(hour, cells.lat, cells.lon).any())
    ]
