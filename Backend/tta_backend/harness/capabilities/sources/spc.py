"""``sources.spc.upper_air_chart``: the Storm Prediction Center's own 850 mb chart for one time, stored as a chart.

Stored as a ``weather_chart`` chart. ``image`` holds the picture itself as a
base64 PNG, so a report can print it long after; ``valid_time`` is the time it
shows, and ``provenance`` has the public URL it came from. The handle is a
one-row table of the chart's time and URL: a picture holds no values to
compute with, but the record is what an answer or a report cites.
"""
from __future__ import annotations

import base64
import datetime
from functools import partial
from typing import Any, Literal

import httpx
import pandas as pd
from pydantic import Field

from tta_backend.domain.weather.spc import SPCError, fetch_chart
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.definition import Capability, Params
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.render.common import chart_summary, day_label, store_and_emit
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.handles import Descriptor
from tta_backend.harness.handles.model import Period
from tta_backend.harness.trace import FailureCategory

NAME = "sources.spc.upper_air_chart"
PRODUCT = "NOAA SPC upper-air charts"
CHART_TYPE = "weather_chart"
QUANTITY = "upper_air_chart_850hpa"
ATTRIBUTION = "Chart: NOAA/NWS Storm Prediction Center"

BAD_TIME = (FailureCategory.BAD_INPUT, "{name} needs a date as YYYY-MM-DD whose 00 or 12 UTC hour is not in the future.")
NO_CHART = (
    "The Storm Prediction Center has no 850 mb chart for {when}. Its archive starts around 2000, and a new chart takes "
    "a few hours to appear."
)

OBSERVED = "The chart was drawn by NOAA's Storm Prediction Center from weather balloon readings, and is shown unchanged."
KEY = (
    "How to read it: dark grey lines are the height of the 850 mb level in tens of metres (150 is 1,500 m); red dashed "
    "lines are temperature in °C, blue below zero; green lines are dew point of 8 °C and above. At each station, red is "
    "temperature, green is dew point, purple is height with the leading 1 left out (536 is 1,536 m), and the blue barb "
    "is wind in knots, pointing to where it comes from."
)
NOT_READ = "Nothing on the chart was measured or identified automatically; highs, lows and fronts are not marked on it."

GROUP = Group(
    name="sources.spc",
    description="NOAA Storm Prediction Center 850 mb weather charts, drawn from weather balloons at 00 and 12 UTC.",
    notes=(
        "upper_air_chart stores the finished chart for the user and returns its id in charts; its handle only "
        "records the chart's time and source, and it needs no render step. It is the usual 850 mb chart in air quality reports, so use it for any 850 mb map at 00 or "
        "12 UTC, and when no hour is given (12 UTC). It always covers the whole contiguous US and nothing can be added to it: "
        "for another hour, a marked place, or fires, draw the HRRR fields with render.upper_air_map. You cannot see the "
        "chart: never say what it shows."
    ),
)


class UpperAirChartParams(Params):
    date: str = Field(description="Date as YYYY-MM-DD, in UTC.")
    hour: Literal["00", "12"] = Field(default="12", description="UTC hour of the weather balloons.")


def _time(call: Call[UpperAirChartParams]) -> datetime.datetime:
    text = call.params.date
    try:
        day = datetime.date.fromisoformat(text)
    except ValueError:
        day = None
    if day is not None and day.isoformat() == text:
        time = datetime.datetime(day.year, day.month, day.day, int(call.params.hour), tzinfo=datetime.UTC)
        if time <= call.env.context.clock.now():
            return time
    raise failures.failure(BAD_TIME, name=call.capability.name)


async def _upper_air_chart(
    call: Call[UpperAirChartParams], *, transport: httpx.AsyncBaseTransport | None,
) -> CapabilityResult:
    time = _time(call)
    when = f"{day_label(time.date())}, {time:%H:%M} UTC"
    try:
        chart = await fetch_chart(time, transport=transport)
    except SPCError as error:
        category = "provider_unavailable" if error.status == "unavailable" else "contract"
        raise failures.failure(failures.SOURCE_CATEGORIES[category], name=call.capability.name) from None
    if chart is None:
        return CapabilityResult(status="insufficient_evidence", reason=NO_CHART.format(when=when))

    date, valid = time.date().isoformat(), f"{time:%Y-%m-%dT%H:%M}Z"
    record = await call.mint(
        "table", pd.DataFrame({"valid_time": [valid], "source_url": [chart.source_url]}),
        Descriptor(
            summary=f"The 850 mb upper-air chart for {when}: its time and source", quantity=QUANTITY, product=PRODUCT,
            period=Period(start=valid, end=valid),
        ),
    )
    payload: dict[str, Any] = {
        "type": CHART_TYPE,
        "title": f"850 mb upper-air chart, contiguous United States, {when}",
        "valid_time": valid,
        "attribution": ATTRIBUTION,
        "caption": KEY,
        "image": {"media_type": "image/png", "data": base64.b64encode(chart.png).decode("ascii")},
        "provenance": {
            "source_handles": [record.id],
            "source_url": chart.source_url,
            "sources": [{
                "product": PRODUCT, "quantity": QUANTITY, "period": {"start": date, "end": date},
                "summary": f"NOAA Storm Prediction Center 850 mb upper-air chart for {when}.",
            }],
        },
        "metadata": {"source_handles": [record.id]},
    }
    ref = await store_and_emit(call, payload)
    return call.done(
        record,
        charts=(ref.id,),
        summary={**chart_summary(payload), "valid_time": when},
        values={"source_url": chart.source_url, "valid_time": when, "period_text": date},
        disclosures=(OBSERVED, KEY, NOT_READ),
    )


def make_upper_air_chart(transport: httpx.AsyncBaseTransport | None = None) -> Capability[UpperAirChartParams]:
    """The capability, reading the archive through ``transport`` (tests serve it without a network)."""
    return Capability(
        name=NAME,
        description="The Storm Prediction Center's 850 mb chart for one date at 00 or 12 UTC, shown to the user.",
        params=UpperAirChartParams,
        output_kind="table",
        label="Getting the 850 mb weather chart",
        method="The 850 mb upper-air chart for {summary.valid_time} was retrieved from NOAA's Storm Prediction Center.",
        retrieves=True,
        retry_safe=True,
        run=partial(_upper_air_chart, transport=transport),
    )


upper_air_chart = make_upper_air_chart()

CAPABILITIES = (upper_air_chart,)
