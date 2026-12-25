"""``sources.imagery.true_color``: a photo-like satellite image of an area on one day, stored as a chart.

Stored as a ``satellite_image`` chart. ``overlay`` holds the stored PNG and its
``bounds`` ([west, south, east, north]), served like a map's overlay;
``outline`` is the area's footprint, and ``provenance`` names the satellite,
the day and the public URL the image came from. No handle is made: an image
holds no values to compute with.
"""
from __future__ import annotations

import datetime
from functools import partial
from typing import Annotated, Any

import httpx
from pydantic import Field

from tta_backend.domain.imagery.gibs import (
    EMPTY_SHARE,
    SATELLITES,
    ImageryError,
    SatelliteId,
    default_satellite,
    fetch_image,
    frame,
)
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.render.common import chart_summary, day_label, store_and_emit
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import polygons_collection
from tta_backend.harness.capabilities.sources.areas import area_facts
from tta_backend.harness.trace import FailureCategory

NAME = "sources.imagery.true_color"
PRODUCT = "NASA GIBS true-color imagery"
CHART_TYPE = "satellite_image"
QUANTITY = "true_color_image"
ATTRIBUTION = "Imagery: NASA GIBS / ESDIS"

BAD_DATE = (FailureCategory.BAD_INPUT, "{name} needs a date that is not in the future, as YYYY-MM-DD.")
TOO_EARLY = "{satellite} true-color imagery starts on {first}, so there is none for {date}."
NOTHING_THAT_EARLY = "True-color imagery starts on {first}, so there is none for {date}."
NO_IMAGE = "NASA GIBS has no {satellite} image of this area for {date}. It may not be published yet, or the satellite may have missed that day."

TAKEN = "The image was taken by {satellite} on {date}."
NOT_ANALYSED = "Nothing in this image was measured or identified automatically; what it shows has to be judged by looking at it."
CAVEAT = (
    "A true-color image shows smoke, haze and cloud as seen from above on one daytime pass. Cloud can hide smoke, "
    "and an image cannot show whether smoke reached the ground."
)
GAPS = "About {percent}% of the image is black because the satellite has no picture there."

GROUP = Group(
    name="sources.imagery",
    description="Photo-like (true-color) satellite images of an area on one day, from NASA GIBS.",
    notes=(
        "true_color stores the image for the user as a chart and returns its id in charts; it makes no handle and "
        "needs no render step. Use it when the user asks to see satellite imagery, a satellite photo, or what smoke, "
        "haze or cloud looked like from space. You cannot see the image: never say what it shows. For smoke "
        "extent use sources.smoke, and for pollutant amounts sources.satellite. Leave satellite out unless the user names one. "
        "A day with no image is reported as insufficient evidence, never as clear sky."
    ),
)


class TrueColorParams(Params):
    area: Annotated[str, handle_param("polygons")] = Field(description="Area handle to show.")
    date: str = Field(description="Date as YYYY-MM-DD; not in the future.")
    satellite: SatelliteId | None = Field(
        default=None, description="Satellite and instrument; chosen from the date when omitted.",
    )


def _day(call: Call[TrueColorParams]) -> datetime.date:
    text = call.params.date
    try:
        day = datetime.date.fromisoformat(text)
    except ValueError:
        day = None
    if day is None or day.isoformat() != text or day > call.today:
        raise failures.failure(BAD_DATE, name=call.capability.name)
    return day


def _none(reason: str) -> CapabilityResult:
    return CapabilityResult(status="insufficient_evidence", reason=reason)


async def _true_color(call: Call[TrueColorParams], *, transport: httpx.AsyncBaseTransport | None) -> CapabilityResult:
    name, day = call.capability.name, _day(call)
    facts = area_facts(call.handle("area"), call=call)
    key = call.params.satellite or default_satellite(day)
    if key is None:
        first = min(s.first_day for s in SATELLITES.values())
        return _none(NOTHING_THAT_EARLY.format(first=first, date=day))
    satellite = SATELLITES[key]
    if day < satellite.first_day:
        return _none(TOO_EARLY.format(satellite=satellite.name, first=satellite.first_day, date=day))

    outline = polygons_collection(await call.open("area"))
    try:
        image = await fetch_image(satellite, day, frame(facts.bounds), transport=transport)
    except ImageryError as error:
        category = {"unavailable": "provider_unavailable", "too_large": "too_large"}.get(error.status, "contract")
        raise failures.failure(failures.SOURCE_CATEGORIES[category], name=name) from None
    if image.missing >= EMPTY_SHARE:
        return _none(NO_IMAGE.format(satellite=satellite.name, date=day))

    stored = await call.compute(call.env.context.artifacts.store_image, image.png)
    if not stored:
        raise failures.failure(failures.INTERNAL, name=name)

    place, date = facts.label or facts.name, day.isoformat()
    disclosures = [TAKEN.format(satellite=satellite.name, date=date), NOT_ANALYSED, CAVEAT]
    percent = round(image.missing * 100)
    if percent >= 1:
        disclosures.append(GAPS.format(percent=percent))
    handles = list(call.input_ids())
    payload: dict[str, Any] = {
        "type": CHART_TYPE,
        "title": f"{satellite.name} true-color image, {place}, {day_label(day)}",
        "date": date,
        "satellite": satellite.name,
        "attribution": ATTRIBUTION,
        "caveat": CAVEAT,
        "bounds": list(image.bounds),
        "overlay": {**stored, "bounds": list(image.bounds)},
        "outline": outline,
        "provenance": {
            "source_handles": handles,
            "source_url": image.source_url,
            "sources": [{
                "product": PRODUCT, "quantity": QUANTITY, "period": {"start": date, "end": date},
                "summary": f"{satellite.name} true-color image of {place} on {date}.",
            }],
        },
        "metadata": {"source_handles": handles},
    }
    ref = await store_and_emit(call, payload)
    return call.done(
        charts=(ref.id,),
        product=PRODUCT,
        summary={**chart_summary(payload), "satellite": satellite.name, "date": date},
        quality={"missing_fraction": round(image.missing, 3)},
        values={"source_url": image.source_url, "area_name": place, "period_text": date},
        disclosures=tuple(disclosures),
    )


def make_true_color(transport: httpx.AsyncBaseTransport | None = None) -> Capability[TrueColorParams]:
    """The capability, reading GIBS through ``transport`` (tests serve it without a network)."""
    return Capability(
        name=NAME,
        description="A photo-like (true-color) satellite image of an area on one day, shown to the user.",
        params=TrueColorParams,
        output_kind=None,
        label="Getting a satellite image",
        method="The {summary.satellite} true-color image for {date} was retrieved from NASA GIBS.",
        retrieves=True,
        retry_safe=True,
        run=partial(_true_color, transport=transport),
    )


true_color = make_true_color()

CAPABILITIES = (true_color,)
