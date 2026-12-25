"""A fake EPA EMBER bucket answering range requests with the fixture's bytes."""
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np

from tta_backend.domain.smoke import ember

DAYS = {
    2023: (date(2023, 6, 6), date(2023, 6, 7), date(2023, 6, 8)),
    2025: (date(2025, 6, 5), date(2025, 6, 6)),
}
# The part of the grid with values; the rest reads as missing.
WINDOW = (slice(70, 105), slice(108, 150))
NEWARK = (40.7, -74.1)
MISSING = -9.999e36

with np.load(Path(__file__).parent / "fixtures" / "ember" / "june.npz") as _held:
    ARRAYS = {name: _held[name] for name in _held.files}
_RUNS = {ember.file_url(year, run): (year, run) for year in range(2021, 2026) for run in ember.RUNS}


def header(year: int, run: str = "base") -> bytes:
    """The file's real header, without the padding a request for more bytes would bring."""
    return ARRAYS[f"{year}_{run}_header"].tobytes()


def layout(year: int, run: str = "base") -> ember._Layout:
    return ember._parse(header(year, run), ember._SEASONS[year].variable)


def day_bytes(day: date, run: str) -> bytes:
    field = np.full((ember.ROWS, ember.COLS), MISSING, dtype=">f4")
    field[WINDOW] = ARRAYS[f"{day.year}_{run}_days"][DAYS[day.year].index(day)]
    return field.tobytes()


class FakeEmber:
    """Serves the fixture's headers and days. ``answer``, when set, sees each request first: it returns a
    response to send instead, raises, or returns None to let the fixture answer."""

    def __init__(self, answer: Callable[[httpx.Request], httpx.Response | None] | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.answer = answer
        self.transport = httpx.MockTransport(self._answer)

    def patched(self) -> AbstractContextManager[Any]:
        """A context manager under which ``ember.fetch_days`` reads from this bucket."""
        real = ember.fetch_days

        async def fetch_days(days, runs, *, transport=None):
            return await real(days, runs, transport=transport or self.transport)

        return patch.object(ember, "fetch_days", fetch_days)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.answer is not None and (response := self.answer(request)) is not None:
            return response
        year, run = _RUNS[str(request.url)]
        start, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["range"]).groups())
        held = layout(year, run)
        if start == 0:
            content = header(year, run).ljust(last + 1, b"\0")
        else:
            day = next((d for d in DAYS.get(year, ()) if held.offset(d) == start), None)
            if day is None:
                raise AssertionError(f"the EMBER fixture has no such day in {year}; it holds {DAYS}")
            content = day_bytes(day, run)
        return partial(content, start, held.size)


def partial(content: bytes, start: int, size: int) -> httpx.Response:
    """A 206 reply holding ``content`` as the bytes of the file from ``start``."""
    span = f"bytes {start}-{start + len(content) - 1}/{size}"
    return httpx.Response(206, content=content, headers={"content-range": span})
