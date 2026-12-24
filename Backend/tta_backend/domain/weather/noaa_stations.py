"""NOAA NCEI's Global Historical Climatology Network hourly (GHCNh): the station list,
record dates, the station-year files and their parsing.

GHCNh replaces the Integrated Surface Database (NCEI's ``global-hourly`` dataset),
whose data stop in August 2025. All of it is public and fetched without a key.
"""
from __future__ import annotations

import asyncio
import datetime
import hashlib
import io
import json
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE_URL = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly"
STATION_LIST_URL = f"{BASE_URL}/doc/ghcnh-station-list.txt"
SEARCH_URL = "https://www.ncei.noaa.gov/access/services/search/v1/data"
DATASET = "global-historical-climatology-network-hourly"
USER_AGENT = "tta-weather-client"

STATION_ID = r"^[A-Z0-9_-]{11}$"
# Stations asked about in one search request, which holds one entry per station and year.
SEARCH_BATCH = 5
_SEARCH_LIMIT = 1000

_TIMEOUT_SECONDS = 60
_RETRY_DELAYS = (1.0, 2.0)
_LONG_TTL = 24 * 3600.0
_SEARCH_TTL = 6 * 3600.0
_CURRENT_YEAR_TTL = 3600.0
_CACHE_BYTES = 100 * 1024 * 1024

# Each variable's GHCNh column. Relative humidity is computed from the first two.
COLUMNS: Mapping[str, str] = {
    "air_temperature": "temperature",
    "dew_point": "dew_point_temperature",
    "wind_speed": "wind_speed",
    "wind_direction": "wind_direction",
    "sea_level_pressure": "sea_level_pressure",
    "precipitation": "precipitation",
}
VARIABLE_KEYS: tuple[str, ...] = (
    "air_temperature", "dew_point", "relative_humidity", "wind_speed", "wind_direction",
    "sea_level_pressure", "precipitation",
)

# Physically possible values; anything else is a fill value such as 999.9 or -9999.
_PLAUSIBLE: Mapping[str, tuple[float, float]] = {
    "temperature": (-95.0, 60.0),
    "dew_point_temperature": (-100.0, 40.0),
    "wind_speed": (0.0, 120.0),
    "wind_direction": (0.0, 360.0),
    "sea_level_pressure": (850.0, 1100.0),
    "precipitation": (0.0, 500.0),
}

# Special reports, sent between routine ones when conditions change.
_SPECIAL_REPORTS = frozenset({"FM16", "SAOSP"})
# Report types whose precipitation column is the amount of one hour: routine METAR
# and the US hourly precipitation networks.
_HOURLY_PRECIPITATION = frozenset({"FM15", "PCP60", "H-derived-HPD-C-high-res", "4"})

# Quality codes mean different things by data source (GHCNh documentation, table 3).
_NCEI_SOURCES = frozenset({"313", "314", "315", "322", "335", "343", "344", "346"})
_USAF_SOURCES = frozenset({"220", "221", "222", "223", "347", "348"})
_HPD_SOURCE = "382"

# Raw remarks of a US automated METAR (FMH-1). At an AO2 station the hourly amount group,
# Prrrr, is left out when no precipitation fell since the last routine report, unless PNO
# says the gauge is not working.
_US_METAR = r"\b(?:K[A-Z0-9]{3}|P[AHG][A-Z]{2}|TJ[A-Z]{2}) \d{6}Z\b"
_AUTOMATED = r" RMK\b.*\bAO2A?\b"
_AMOUNT_GROUP = r" RMK\b.*? P[\d/]{4}"
_GAUGE_OUT = r"\bPNO\b"


class NoaaUnavailable(RuntimeError):
    """NCEI could not be reached or answered with a server error."""


class NoaaRequestFailed(RuntimeError):
    """NCEI refused the request or answered with something unreadable."""


@dataclass(frozen=True)
class Fetched:
    """One reply and where it came from."""

    url: str
    content: bytes
    last_modified: str | None
    sha256: str


@dataclass(frozen=True)
class Station:
    id: str
    name: str
    lat: float
    lon: float
    elevation_m: float | None
    state: str


@dataclass(frozen=True)
class YearRecord:
    """What NCEI's search index says one station-year file holds."""

    start: datetime.date
    end: datetime.date
    variables: frozenset[str]


def year_url(station: str, year: int) -> str:
    return f"{BASE_URL}/access/by-year/{year}/parquet/GHCNh_{station}_{year}.parquet"


def parse_station_list(text: str) -> dict[str, Station]:
    """The fixed-width station list; unreadable lines are skipped."""
    stations: dict[str, Station] = {}
    for line in text.splitlines():
        station = line[0:11].strip()
        try:
            lat, lon = float(line[12:20]), float(line[21:30])
        except ValueError:
            continue
        if not re.match(STATION_ID, station) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        try:
            elevation: float | None = float(line[31:37])
        except ValueError:
            elevation = None
        if elevation is not None and elevation <= -999:
            elevation = None
        stations[station] = Station(station, line[41:71].strip() or station, lat, lon, elevation, line[38:40].strip())
    return stations


def parse_search(content: bytes) -> dict[str, list[YearRecord]]:
    """Station-year records by station from a search reply."""
    try:
        results = json.loads(content)["results"]
        found: dict[str, list[YearRecord]] = {}
        for entry in results:
            start = datetime.date.fromisoformat(str(entry["startDate"])[:10])
            end = datetime.date.fromisoformat(str(entry["endDate"])[:10])
            for station in entry["stations"]:
                held = {d["id"] for d in station.get("dataTypes", []) if (d.get("coverage") or 0) > 0}
                variables = {key for key, column in COLUMNS.items() if column in held}
                if {"air_temperature", "dew_point"} <= variables:
                    variables.add("relative_humidity")
                found.setdefault(str(station["id"]), []).append(YearRecord(start, end, frozenset(variables)))
    except (ValueError, KeyError, TypeError, AttributeError):
        raise NoaaRequestFailed("unreadable search reply") from None
    return found


# ---------------------------------------------------------------------------
# Station-year files
# ---------------------------------------------------------------------------

_SUFFIXES = ("", "_Measurement_Code", "_Quality_Code", "_Report_Type", "_Source_Code")


def read_year(content: bytes, variables: Sequence[str]) -> pd.DataFrame:
    """The columns of one station-year file that ``variables`` need.

    For precipitation, ``DRY`` marks the rows whose raw METAR shows that nothing fell.
    """
    wanted = ["DATE", *(f"{COLUMNS[v]}{s}" for v in _needed(variables) for s in _SUFFIXES)]
    precipitation = "precipitation" in variables
    if precipitation:
        # A row without an amount has its report type only on its other values.
        wanted = list(dict.fromkeys([*wanted, "temperature_Report_Type", "wind_speed_Report_Type", "REM"]))
    try:
        present = set(pq.read_schema(io.BytesIO(content)).names)
        frame = pq.read_table(io.BytesIO(content), columns=[c for c in wanted if c in present]).to_pandas()
    except (pa.ArrowException, OSError):
        raise NoaaRequestFailed("unreadable station file") from None
    if "DATE" not in frame.columns:
        raise NoaaRequestFailed("station file without dates")
    frame = frame.reindex(columns=wanted)
    if precipitation:
        remarks = _text(frame, "REM")
        amounts = remarks.str.contains(_AMOUNT_GROUP, regex=True)
        # Only a station that codes hourly amounts says anything by leaving one out.
        frame["DRY"] = (
            bool(amounts.any())
            & remarks.str.contains(_US_METAR, regex=True)
            & remarks.str.contains(_AUTOMATED, regex=True)
            & ~amounts
            & ~remarks.str.contains(_GAUGE_OUT, regex=True)
        ).astype(bool)
        frame = frame.drop(columns="REM")
    return frame


def _needed(variables: Sequence[str]) -> list[str]:
    needed: list[str] = []
    for variable in variables:
        if variable == "relative_humidity":
            needed += ["air_temperature", "dew_point"]
        elif variable == "wind_direction":
            # A calm is told by its speed.
            needed += ["wind_direction", "wind_speed"]
        else:
            needed.append(variable)
    return list(dict.fromkeys(needed))


def _text(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].astype("string").fillna("").str.strip()


def _number(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(_text(frame, column), errors="coerce").astype("float64")
    low, high = _PLAUSIBLE[column]
    return values.where((values >= low) & (values <= high))


def _rejected(frame: pd.DataFrame, column: str) -> pd.Series:
    """Rows whose value the source or GHCNh's own checks mark as suspect or erroneous."""
    quality, source = _text(frame, f"{column}_Quality_Code"), _text(frame, f"{column}_Source_Code")
    # GHCNh's own failed checks are lower-case letters.
    failed = quality.str.contains(r"[a-z]", regex=True)
    ncei, usaf, hpd = source.isin(_NCEI_SOURCES), source.isin(_USAF_SOURCES), source == _HPD_SOURCE
    failed |= ncei & quality.isin(["2", "3", "6", "7"])
    failed |= usaf & quality.isin(["2", "3", "5"])
    failed |= ~(ncei | usaf | hpd) & quality.isin(["2", "3"])
    failed |= hpd & (quality != "")
    return failed.astype(bool)


@dataclass(frozen=True)
class Extracted:
    """One station's hourly values of one variable, and what was left out."""

    frame: pd.DataFrame  # time (UTC, when observed), value
    flagged: int = 0
    calm: int = 0
    variable_wind: int = 0  # hours with a wind speed and no direction
    filled: int = 0  # dry hours set to 0 mm from the raw METAR
    trace: int = 0
    unchecked: int = 0  # values carrying no quality code at all
    not_routine: int = 0  # hours taken from a report other than a routine METAR


def extract(rows: pd.DataFrame, variable: str) -> Extracted:
    """At most one value per clock hour from routine reports, at the time each was observed.

    A routine METAR (FM15) is preferred, at the minute the station usually
    sends it; an hour without one takes another non-special report, such as a
    synoptic one. Special reports are never used.
    """
    columns = [COLUMNS[v] for v in _needed([variable])]
    first = columns[0]
    # A missing direction has no report type of its own, so both wind variables go by the speed's.
    report = _text(rows, f"{'wind_speed' if variable == 'wind_direction' else first}_Report_Type")
    time_ = pd.to_datetime(rows["DATE"], utc=True, errors="coerce")

    values = {column: _number(rows, column) for column in columns}
    flagged = pd.Series(False, index=rows.index)
    for column in columns:
        bad = _rejected(rows, column) & values[column].notna()
        flagged |= bad
        values[column] = values[column].mask(bad)

    calm = variable_wind = trace = filled = pd.Series(False, index=rows.index)
    if variable == "relative_humidity":
        t, d = values["temperature"], values["dew_point_temperature"]
        rh = 100.0 * np.exp(17.625 * d / (243.04 + d) - 17.625 * t / (243.04 + t))
        # A dew point well above the temperature is a bad pair; a hair above is rounding.
        value = rh.where(d <= t + 0.5).clip(upper=100.0).round(1)
    elif variable in ("wind_speed", "wind_direction"):
        speed = values["wind_speed"]
        code = _text(rows, "wind_speed_Measurement_Code")
        calm = (code == "C") | (speed == 0)
        value = speed.mask(calm & speed.notna(), 0.0)
        if variable == "wind_direction":
            direction = values["wind_direction"]
            # Blank or 999 as sent; a direction dropped by a quality check is not counted.
            absent = _text(rows, "wind_direction").isin(["", "999", "999.0"])
            variable_wind = ~calm & speed.notna() & absent
            value = direction.mask(calm)
    elif variable == "precipitation":
        code = _text(rows, "precipitation_Measurement_Code")
        source = _text(rows, "precipitation_Source_Code")
        trace = (code == "T") | ((code == "2") & (source != _HPD_SOURCE))
        # HPD's numbers here are hours accumulated; elsewhere they mark broken or longer periods.
        usable = trace | (code == "") | ((source == _HPD_SOURCE) & code.isin(["1", "g", "Z"]))
        # NCEI can put another feed's zero, over an unknown period, on a METAR's row; it is no amount of its own.
        empty = (_text(rows, "precipitation") == "") | (
            (values["precipitation"] == 0) & ~report.isin(_HOURLY_PRECIPITATION)
        )
        for other in ("temperature", "wind_speed"):
            of_row = _text(rows, f"{other}_Report_Type")
            report = report.mask(empty & (of_row != ""), of_row)
        value = values["precipitation"].where(usable & report.isin(_HOURLY_PRECIPITATION) & ~empty)
        filled = rows["DRY"] & empty & (code == "") & (report == "FM15")
        value = value.mask(filled, 0.0)
    else:
        value = values[first]

    table = pd.DataFrame({
        "time": time_, "value": value, "report": report, "calm": calm, "variable_wind": variable_wind,
        "trace": trace, "filled": filled, "unchecked": (_text(rows, f"{first}_Quality_Code") == "") & ~filled,
    })
    table = table[table["time"].notna() & ~table["report"].isin(_SPECIAL_REPORTS)]
    routine = table["report"] == "FM15"
    # Directions come from the report a speed would, so the two series pair hour by hour.
    present = values["wind_speed"].loc[table.index].notna() if variable == "wind_direction" else table["value"].notna()
    table = table[present]
    minutes = table.loc[routine.loc[table.index], "time"].dt.minute
    usual = int(minutes.mode().iloc[-1]) if len(minutes) else -1
    rank = np.where(table["report"] == "FM15", 0, np.where(table["report"] == "FM12", 1, 2))
    table = table.assign(
        hour=table["time"].dt.floor("h"), rank=rank, odd=table["time"].dt.minute != usual,
    ).sort_values(["hour", "rank", "odd", "time"], ascending=[True, True, True, False], kind="stable")
    chosen = table.drop_duplicates("hour")

    kept = chosen[chosen["value"].notna()]
    return Extracted(
        frame=pd.DataFrame({"time": kept["time"].to_numpy(), "value": kept["value"].to_numpy(dtype="float64")}),
        flagged=int(flagged.sum()),
        calm=int(chosen["calm"].sum()),
        variable_wind=int(chosen["variable_wind"].sum()),
        filled=int(kept["filled"].sum()),
        trace=int(kept["trace"].sum()),
        unchecked=int(kept["unchecked"].sum()),
        not_routine=int((kept["report"] != "FM15").sum()),
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class NoaaStationClient:
    """Fetches from NCEI, keeping replies in memory for a while."""

    def __init__(
        self,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        retry_delays: Sequence[float] = _RETRY_DELAYS,
        clock: Callable[[], float] = time.monotonic,
        max_bytes: int = _CACHE_BYTES,
    ) -> None:
        self._transport = transport
        self._delays = tuple(retry_delays)
        self._clock = clock
        self._max_bytes = max_bytes
        # url -> (expiry, reply); a reply of None records that NCEI has no such file.
        self._cache: OrderedDict[str, tuple[float, Fetched | None]] = OrderedDict()
        self._stations: tuple[Fetched, dict[str, Station]] | None = None

    async def _get(self, url: str, ttl: float) -> Fetched | None:
        """The reply at ``url``, or None for a 404."""
        cached = self._cache.get(url)
        if cached is not None and cached[0] > self._clock():
            self._cache.move_to_end(url)
            return cached[1]
        reply = await self._request(url)
        self._cache[url] = (self._clock() + ttl, reply)
        self._cache.move_to_end(url)
        held = sum(len(r.content) for _, r in self._cache.values() if r is not None)
        while held > self._max_bytes and len(self._cache) > 1:
            _, (_, dropped) = self._cache.popitem(last=False)
            held -= len(dropped.content) if dropped is not None else 0
        return reply

    async def _request(self, url: str) -> Fetched | None:
        for attempt in range(len(self._delays) + 1):
            try:
                async with httpx.AsyncClient(
                    transport=self._transport, timeout=_TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT},
                    follow_redirects=True,
                ) as client:
                    response = await client.get(url)
            except httpx.HTTPError:
                response = None
            if response is not None:
                if response.status_code == 200:
                    content = response.content
                    return Fetched(url, content, response.headers.get("Last-Modified"), hashlib.sha256(content).hexdigest())
                if response.status_code == 404:
                    return None
                if response.status_code != 429 and response.status_code < 500:
                    raise NoaaRequestFailed(f"HTTP {response.status_code}")
            if attempt < len(self._delays):
                await asyncio.sleep(self._delays[attempt])
        raise NoaaUnavailable("NCEI is unavailable")

    async def stations(self) -> tuple[Fetched, dict[str, Station]]:
        reply = await self._get(STATION_LIST_URL, _LONG_TTL)
        if reply is None:
            raise NoaaUnavailable("station list not found")
        if self._stations is None or self._stations[0].sha256 != reply.sha256:
            parsed = await asyncio.to_thread(parse_station_list, reply.content.decode("utf-8", "replace"))
            if not parsed:
                raise NoaaRequestFailed("unreadable station list")
            self._stations = (reply, parsed)
        return self._stations

    async def records(self, ids: Sequence[str]) -> tuple[str, dict[str, list[YearRecord]]]:
        """The search URL and each station's yearly records; a station without data is absent."""
        url = str(httpx.URL(SEARCH_URL, params={"dataset": DATASET, "stations": ",".join(ids), "limit": _SEARCH_LIMIT}))
        reply = await self._get(url, _SEARCH_TTL)
        if reply is None:
            raise NoaaRequestFailed("search not found")
        return url, await asyncio.to_thread(parse_search, reply.content)

    async def year_file(self, station: str, year: int, *, current: bool) -> Fetched | None:
        """One station's file for one year, or None when NCEI has none."""
        return await self._get(year_url(station, year), _CURRENT_YEAR_TTL if current else _LONG_TTL)


__all__ = [
    "COLUMNS", "STATION_ID", "STATION_LIST_URL", "VARIABLE_KEYS", "Extracted", "Fetched", "NoaaRequestFailed",
    "NoaaStationClient", "NoaaUnavailable", "Station", "YearRecord", "extract", "parse_search", "parse_station_list",
    "read_year", "year_url",
]
