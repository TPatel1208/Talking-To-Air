"""The reference a document gives each data product it draws on.

A satellite product is cited from NASA's own catalogue record, as the data
service's ``cite_dataset`` returns it: ``{doi, collection_citations: [{Creator,
Title, SeriesName, Version, ReleaseDate, Publisher}, ...]}``, any of them
possibly missing. Without a record it is cited by what the product registry
holds, which has no DOI. Products from outside the catalogue have fixed
references here.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Collection, Mapping
from typing import Any

from tta_backend.datasets.printing import prose_dates
from tta_backend.datasets.registry import CollectionConfig, load_registry

# By product name, as a handle's descriptor records it. EPA AQS is in the form EPA asks for, and AirNow credits
# the agencies its data guidelines name. NOAA gives no form for HMS smoke.
FIXED_REFERENCES: Mapping[str, str] = {
    "EPA AQS": (
        "US Environmental Protection Agency. Air Quality System Data Mart [internet database] available via "
        "https://www.epa.gov/outdoor-air-quality-data."
    ),
    "AirNow": (
        "Federal, state, local, and tribal air quality agencies and the U.S. EPA AirNow program. AirNow air quality "
        "data (preliminary). https://www.airnow.gov."
    ),
    "AirNow weather": (
        "Federal, state, local, and tribal air quality agencies and the U.S. EPA AirNow program. AirNow meteorological "
        "data (preliminary). https://www.airnow.gov."
    ),
    "NOAA NCEI hourly stations": (
        "NOAA National Centers for Environmental Information. Global Historical Climatology Network hourly (GHCNh). "
        "https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly."
    ),
    "NOAA HRRR": (
        "NOAA National Centers for Environmental Prediction. High-Resolution Rapid Refresh (HRRR) model analyses. "
        "https://registry.opendata.aws/noaa-hrrr-pds/."
    ),
    "EPA EMBER": (
        "U.S. Environmental Protection Agency. Expedited Modeling of Burn Events Results (EMBER). "
        "https://www.epa.gov/air-quality-analysis/expedited-modeling-burn-events-results-ember."
    ),
    "NASA FIRMS active fires": (
        "NASA Fire Information for Resource Management System (FIRMS), part of the Land, Atmosphere Near real-time "
        "Capability for Earth observation (LANCE). MODIS and VIIRS active fire detections. "
        "https://firms.modaps.eosdis.nasa.gov/."
    ),
    "NOAA SPC upper-air charts": (
        "NOAA National Weather Service, Storm Prediction Center. 850 mb upper-air observation charts. "
        "https://www.spc.noaa.gov/obswx/maps/."
    ),
    "NASA GIBS true-color imagery": (
        "NASA Global Imagery Browse Services (GIBS), part of the Earth Science Data and Information System (ESDIS). "
        "Corrected reflectance (true color) imagery from MODIS and VIIRS. "
        "https://www.earthdata.nasa.gov/engage/open-data-services-software/earthdata-developer-portal/gibs-api."
    ),
    "NOAA HMS smoke": (
        "National Oceanic and Atmospheric Administration (NOAA). Hazard Mapping System Fire and Smoke Product. "
        "https://www.ospo.noaa.gov/products/land/hms.html."
    ),
}

_DOI_PREFIX = re.compile(r"^(?:https?://(?:www\.|dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def is_catalogued(product: str) -> bool:
    """Whether the product is a satellite collection, cited from NASA's catalogue."""
    return product in load_registry()


def _text(value: Any) -> str:
    return " ".join(str(value).split()) if value else ""


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _catalogue_entry(citation: Mapping[str, Any] | None) -> Mapping[str, Any]:
    entries = citation.get("collection_citations") if citation is not None else None
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, Mapping) and _text(entry.get("Title")):
            return entry
    return {}


def has_doi(citation: Mapping[str, Any] | None) -> bool:
    return citation is not None and bool(_text(citation.get("doi")))


def _collection(config: CollectionConfig, citation: Mapping[str, Any] | None) -> str:
    """Creator (year). Title (short name). Version. Publisher. DOI, or the collection's id without one."""
    entry = _catalogue_entry(citation)
    creator = _text(entry.get("Creator"))
    publisher = _text(entry.get("Publisher")) or config.provider
    year = _text(entry.get("ReleaseDate"))[:4]
    title = _text(entry.get("Title")) or config.description or config.short_name
    name = _text(entry.get("SeriesName")) or config.short_name
    version = _text(entry.get("Version")) or config.version

    author = creator or publisher
    parts = [_sentence(f"{author} ({year})" if year else author)] if author else []
    parts.append(_sentence(f"{title} ({name})" if name and name not in title else title))
    if version and not re.search(rf"\bv(?:ersion)?\s*{re.escape(version.lstrip('vV'))}\b", title, re.IGNORECASE):
        parts.append(_sentence(f"Version {version}"))
    if creator and publisher:
        parts.append(_sentence(publisher))
    doi = _DOI_PREFIX.sub("", _text(citation.get("doi"))) if citation is not None else ""
    parts.append(f"https://doi.org/{doi}." if doi else f"NASA Earthdata collection {config.collection_id}.")
    return " ".join(parts)


def reference_text(product: str, citation: Mapping[str, Any] | None, accessed: Collection[datetime.date]) -> str:
    """The reference for ``product``, ending with the days its data was retrieved when they are known."""
    config = load_registry().get(product)
    text = _collection(config, citation) if config is not None else FIXED_REFERENCES.get(product, _sentence(product))
    return f"{text} Accessed {prose_dates(sorted(accessed))}." if accessed else text


__all__ = ["FIXED_REFERENCES", "has_doi", "is_catalogued", "reference_text"]
