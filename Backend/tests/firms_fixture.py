"""A fake FIRMS area service answering with the fixtures' rows."""
import csv
import datetime
import io
from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote

import httpx

FIXTURES = Path(__file__).parent / "fixtures" / "firms"
KEY = "0123456789abcdef0123456789abcdef"
NOW = datetime.datetime(2026, 11, 27, 12, 0, tzinfo=datetime.UTC)
FILES = {
    "VIIRS_NOAA20_NRT": "viirs_nrt.csv", "VIIRS_NOAA21_NRT": "viirs_nrt.csv", "VIIRS_SNPP_NRT": "viirs_nrt.csv",
    "VIIRS_SNPP_SP": "viirs_sp.csv", "VIIRS_NOAA20_SP": "viirs_sp.csv", "MODIS_NRT": "modis_nrt.csv",
    "MODIS_SP": "modis_nrt.csv",
}


def text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeFirms:
    """Answers each request with the source's fixture rows for the days asked for. ``answers`` replaces a
    source's reply with a status and text, or an exception to raise."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.answers: dict[str, tuple[int, str] | Callable[[httpx.Request], Exception]] = {}
        self.transport = httpx.MockTransport(self._answer)

    @property
    def paths(self) -> list[list[str]]:
        """Each request's path after the format, without the key."""
        return [unquote(r.url.path).split("/")[5:] for r in self.requests]

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        _, _, service, _, key, source, *rest = unquote(request.url.path).split("/")
        if source in self.answers:
            answer = self.answers[source]
            if callable(answer):
                raise answer(request)
            return httpx.Response(answer[0], text=answer[1])
        if key != KEY:
            return httpx.Response(200, text="Invalid MAP_KEY.")
        if service == "data_availability":
            return httpx.Response(200, text=text("availability.csv"))
        _, days, start = rest
        first = datetime.date.fromisoformat(start)
        last = first + datetime.timedelta(days=int(days) - 1)
        header, *rows = csv.reader(io.StringIO(text(FILES[source])))
        kept = [r for r in rows if first <= datetime.date.fromisoformat(r[header.index("acq_date")]) <= last]
        return httpx.Response(200, text="\n".join(",".join(r) for r in [header, *kept]) + "\n")
