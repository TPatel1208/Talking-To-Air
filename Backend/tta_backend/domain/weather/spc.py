"""The Storm Prediction Center's 850 mb upper-air charts, drawn from the 00 and 12 UTC weather balloons. No key is needed.

Each chart is one GIF named for its time. The archive goes back to about 2000,
and answers 404 for a time it holds no chart for.
"""
from __future__ import annotations

import asyncio
import datetime
import io
from dataclasses import dataclass
from typing import Literal

import httpx

ARCHIVE = "https://www.spc.noaa.gov/obswx/maps"
MAX_BYTES = 2 * 1024 * 1024
MAX_SIDE_PX = 4000
_ATTEMPTS = 3
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

ErrorStatus = Literal["unavailable", "unexpected"]


class SPCError(RuntimeError):
    def __init__(self, status: ErrorStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Chart:
    png: bytes
    source_url: str


def chart_url(time: datetime.datetime) -> str:
    return f"{ARCHIVE}/850_{time:%y%m%d_%H}.gif"


def as_png(content: bytes) -> bytes:
    """The chart as a PNG of the same pixels. Raises SPCError for anything but a GIF of a chart's size."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(content), formats=("GIF",)) as opened:
            if max(opened.size) > MAX_SIDE_PX:
                raise SPCError("unexpected", "SPC sent an image too large to be a chart")
            output = io.BytesIO()
            picture = opened.convert("RGB")
            # Older charts name a transparent colour, which cannot be carried over and which they do not use.
            picture.info.clear()
            picture.quantize(256, dither=Image.Dither.NONE).save(output, format="PNG", optimize=True)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise SPCError("unexpected", "SPC sent an image that cannot be read") from None
    return output.getvalue()


async def _download(url: str, transport: httpx.AsyncBaseTransport | None) -> bytes | None:
    async with httpx.AsyncClient(timeout=30, transport=transport, follow_redirects=False) as client:
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                async with client.stream("GET", url) as response:
                    if response.status_code == 404:
                        return None
                    if response.status_code == 200:
                        content = bytearray()
                        async for chunk in response.aiter_bytes():
                            content.extend(chunk)
                            if len(content) > MAX_BYTES:
                                raise SPCError("unexpected", "the SPC chart is too large")
                        return bytes(content)
                    if response.status_code not in _RETRY_STATUSES:
                        raise SPCError("unexpected", f"SPC answered HTTP {response.status_code}")
            except httpx.TransportError:
                pass
            if attempt < _ATTEMPTS:
                await asyncio.sleep(0.5 * 2 ** (attempt - 1))
    raise SPCError("unavailable", "SPC could not be reached")


async def fetch_chart(time: datetime.datetime, *, transport: httpx.AsyncBaseTransport | None = None) -> Chart | None:
    """The 850 mb chart for ``time``, or None when the archive holds none. Raises SPCError when it cannot be read."""
    url = chart_url(time)
    content = await _download(url, transport)
    return None if content is None else Chart(png=await asyncio.to_thread(as_png, content), source_url=url)
