"""True-color satellite images from NASA GIBS, the public imagery service behind Worldview. No key is needed.

An image is requested in Web Mercator, so it lines up with the map panels when
drawn between its corner coordinates. GIBS answers a date it has no picture
for with HTTP 200 and a solid black image, and leaves the gaps between a
satellite's passes black, so ``missing`` is counted from the pixels.
"""
from __future__ import annotations

import asyncio
import datetime
import io
import math
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlencode

import httpx
import numpy as np

GIBS_WMS = "https://gibs.earthdata.nasa.gov/wms/epsg3857/best/wms.cgi"
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_SIDE_PX = 1600
MIN_SIDE_PX = 64
# The imagery's own resolution; asking for more only enlarges it.
METRES_PER_PIXEL = 250
# The smallest frame, in degrees, so a city is shown with its surroundings.
MIN_SPAN_DEG = 1.0
MARGIN = 0.05
# An image missing at least this share of its pixels shows nothing usable.
EMPTY_SHARE = 0.99

_EARTH_RADIUS_M = 6378137.0
_MAX_LATITUDE = 85.0
_ATTEMPTS = 3
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

Bounds = tuple[float, float, float, float]  # west, south, east, north
SatelliteId = Literal["viirs_noaa20", "viirs_noaa21", "viirs_snpp", "modis_terra", "modis_aqua"]
ErrorStatus = Literal["unavailable", "too_large", "unexpected"]


@dataclass(frozen=True)
class Satellite:
    name: str
    layer: str
    first_day: datetime.date


SATELLITES: dict[SatelliteId, Satellite] = {
    "viirs_noaa20": Satellite("NOAA-20 VIIRS", "VIIRS_NOAA20_CorrectedReflectance_TrueColor", datetime.date(2018, 1, 5)),
    "viirs_noaa21": Satellite("NOAA-21 VIIRS", "VIIRS_NOAA21_CorrectedReflectance_TrueColor", datetime.date(2023, 2, 10)),
    "viirs_snpp": Satellite("Suomi NPP VIIRS", "VIIRS_SNPP_CorrectedReflectance_TrueColor", datetime.date(2015, 11, 24)),
    "modis_terra": Satellite("Terra MODIS", "MODIS_Terra_CorrectedReflectance_TrueColor", datetime.date(2000, 2, 24)),
    "modis_aqua": Satellite("Aqua MODIS", "MODIS_Aqua_CorrectedReflectance_TrueColor", datetime.date(2002, 7, 3)),
}
_PREFERRED: tuple[SatelliteId, ...] = ("viirs_noaa20", "viirs_snpp", "modis_terra")


class ImageryError(RuntimeError):
    def __init__(self, status: ErrorStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Image:
    png: bytes
    bounds: Bounds
    width: int
    height: int
    # The share of pixels with no picture, 0 to 1.
    missing: float
    source_url: str


def default_satellite(day: datetime.date) -> SatelliteId | None:
    """The satellite to use for ``day`` when none is named; None before the first of them."""
    return next((key for key in _PREFERRED if day >= SATELLITES[key].first_day), None)


def frame(bounds: Bounds) -> Bounds:
    """``bounds`` with a margin, grown to at least MIN_SPAN_DEG each way, within what Web Mercator can show."""
    west, south, east, north = bounds
    half_lon = max((east - west) * (0.5 + MARGIN), MIN_SPAN_DEG / 2)
    half_lat = max((north - south) * (0.5 + MARGIN), MIN_SPAN_DEG / 2)
    lon, lat = (west + east) / 2, (south + north) / 2
    return (
        max(lon - half_lon, -180.0), max(lat - half_lat, -_MAX_LATITUDE),
        min(lon + half_lon, 180.0), min(lat + half_lat, _MAX_LATITUDE),
    )


def _mercator(lon: float, lat: float) -> tuple[float, float]:
    return (
        _EARTH_RADIUS_M * math.radians(lon),
        _EARTH_RADIUS_M * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)),
    )


def image_request(satellite: Satellite, day: datetime.date, bounds: Bounds) -> tuple[str, int, int]:
    """The GetMap URL for ``bounds``, and the width and height it asks for."""
    left, bottom = _mercator(bounds[0], bounds[1])
    right, top = _mercator(bounds[2], bounds[3])
    if right <= left or top <= bottom:
        raise ValueError("the bounds hold no area Web Mercator can show")
    longest = max(right - left, top - bottom)
    scale = min(MAX_SIDE_PX, longest / METRES_PER_PIXEL) / longest
    width, height = (max(MIN_SIDE_PX, round(side * scale)) for side in (right - left, top - bottom))
    query = {
        "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.1.1", "LAYERS": satellite.layer, "STYLES": "",
        "SRS": "EPSG:3857", "BBOX": f"{left:.2f},{bottom:.2f},{right:.2f},{top:.2f}",
        "WIDTH": width, "HEIGHT": height, "FORMAT": "image/png", "TIME": day.isoformat(),
    }
    return f"{GIBS_WMS}?{urlencode(query)}", width, height


async def _download(url: str, transport: httpx.AsyncBaseTransport | None) -> bytes:
    async with httpx.AsyncClient(timeout=60, transport=transport, follow_redirects=False) as client:
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                async with client.stream("GET", url) as response:
                    if response.status_code == 200:
                        # A refused request also comes back as 200, holding an XML error.
                        if not response.headers.get("content-type", "").startswith("image/png"):
                            raise ImageryError("unexpected", "GIBS sent a reply that is not an image")
                        content = bytearray()
                        async for chunk in response.aiter_bytes():
                            content.extend(chunk)
                            if len(content) > MAX_IMAGE_BYTES:
                                raise ImageryError("too_large", "the GIBS image is too large")
                        return bytes(content)
                    if response.status_code not in _RETRY_STATUSES:
                        raise ImageryError("unexpected", f"GIBS answered HTTP {response.status_code}")
            except httpx.TransportError:
                pass
            if attempt < _ATTEMPTS:
                await asyncio.sleep(0.5 * 2 ** (attempt - 1))
    raise ImageryError("unavailable", "GIBS could not be reached")


def missing_share(png: bytes, width: int, height: int) -> float:
    """The share of black or transparent pixels. Raises ImageryError for anything but a PNG of the size asked for."""
    from PIL import Image as Pillow

    try:
        with Pillow.open(io.BytesIO(png), formats=("PNG",)) as opened:
            if opened.size != (width, height):
                raise ImageryError("unexpected", "GIBS sent an image of another size")
            pixels = np.asarray(opened.convert("RGBA"))
    except (OSError, SyntaxError, ValueError):
        raise ImageryError("unexpected", "GIBS sent an image that cannot be read") from None
    blank = (pixels[..., 3] == 0) | ~pixels[..., :3].any(axis=-1)
    return float(blank.mean())


async def fetch_image(
    satellite: Satellite, day: datetime.date, bounds: Bounds, *, transport: httpx.AsyncBaseTransport | None = None,
) -> Image:
    """The day's image over ``bounds``. Raises ImageryError when GIBS sends none."""
    url, width, height = image_request(satellite, day, bounds)
    png = await _download(url, transport)
    missing = await asyncio.to_thread(missing_share, png, width, height)
    return Image(png=png, bounds=bounds, width=width, height=height, missing=missing, source_url=url)
