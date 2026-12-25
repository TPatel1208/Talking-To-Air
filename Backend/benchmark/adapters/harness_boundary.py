"""The fake data boundary the harness adapters run on.

The earthdata MCP fake behind the app's own session, EPA AQS behind a
capturing fetch, AirNow's recorded replies and files behind an httpx transport
(with a file store in a temporary directory), EPA's EMBER archive behind its
recorded days, an offline geocoder, memory stores, an in-memory checkpointer
and a fixed clock. ``harness_boundary`` sets it up for one case and yields what
the adapters read afterwards.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, Mock, patch

from benchmark.cases import BenchmarkCase, PatchSpec
from benchmark.fake_airnow import AIRNOW_KEY, AirNowCall, FakeAirNow
from benchmark.outcome import BoundaryCall

USER_ID = "benchmark-user"
_CONVERSATION_ID = "benchmark-conversation"
PACKS_ROOT = Path(__file__).resolve().parents[2] / "packs"
_AQS_FETCHER_TARGET = "tta_backend.domain.monitors.aqs.fetcher"
_GEOCODER_TARGET = "tta_backend.utils.plotting.GeocodingService"
_EMPTY_AQS_RESPONSE = {"Header": [{"status": "success"}], "Data": []}

# Connector secrets the fakes accept; they never leave the process.
EARTHDATA_SECRET = "benchmark-earthdata-secret"
AQS_EMAIL = "benchmark@example.test"
AQS_KEY = "benchmark-aqs-key"
CREDENTIAL_STRINGS = (EARTHDATA_SECRET, AQS_EMAIL, AQS_KEY, AIRNOW_KEY)

# The benchmark's today: the day after the last day AirNow's recorded files cover in full, so recent-day
# cases have recorded data. Relative dates are worked out from it.
BENCHMARK_NOW = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)

# Offline geocoder answers for the places cases name, in Nominatim's shape
# (bbox is south, north, west, east); any other place geocodes to nothing.
_NEWARK = {
    "latitude": 40.7357, "longitude": -74.1724, "display_name": "Newark, New Jersey, United States",
    "polygon": None, "bbox": [40.6718, 40.7885, -74.2515, -74.1252],
}
_NEW_YORK_CITY = {
    "latitude": 40.7127, "longitude": -74.006, "display_name": "City of New York, New York, United States",
    "polygon": None, "bbox": [40.4774, 40.9176, -74.2591, -73.7002],
}
_LOS_ANGELES = {
    "latitude": 34.0537, "longitude": -118.2428, "display_name": "Los Angeles, California, United States",
    "polygon": None, "bbox": [33.7037, 34.3373, -118.6682, -118.1553],
}
_PLACES: dict[str, dict[str, Any]] = {
    "houston": {
        "latitude": 29.7604, "longitude": -95.3698, "display_name": "Houston, Texas, United States",
        "polygon": None, "bbox": [29.5370, 30.1107, -95.9097, -94.9446],
    },
    "newark nj": _NEWARK,
    "newark new jersey": _NEWARK,
    "new york city": _NEW_YORK_CITY,
    "los angeles ca": _LOS_ANGELES,
    "los angeles california": _LOS_ANGELES,
    "death valley": {
        "latitude": 36.5054, "longitude": -117.0794, "display_name": "Death Valley, California, United States",
        "polygon": None, "bbox": [35.6, 37.4, -117.9, -116.3],
    },
}


def _geocode(location_name: str) -> dict[str, Any] | None:
    """The hit for exactly this wording, as Nominatim answers a place name it knows; anything else finds nothing."""
    key = " ".join(re.sub(r"[^a-z0-9 ]", " ", location_name.lower()).split())
    hit = _PLACES.get(key)
    return None if hit is None else dict(hit)


async def _ageocode(self: Any, location_name: str) -> dict[str, Any] | None:
    return _geocode(location_name)


def _geocode_sync(self: Any, location_name: str) -> dict[str, Any] | None:
    return _geocode(location_name)


def _mock_for(spec: PatchSpec) -> AsyncMock | Mock:
    return AsyncMock(return_value=spec.return_value) if spec.is_async else Mock(return_value=spec.return_value)


class FixedClock:
    """The run clock: always ``BENCHMARK_NOW``, so dates the cases work out stay on recorded data."""

    def __init__(self, now: datetime = BENCHMARK_NOW) -> None:
        self._now = now

    def today(self) -> date:
        return self._now.date()

    def now(self) -> datetime:
        return self._now


@dataclass
class Boundary:
    """One case's run context and environment factory, and what crossed the boundary."""

    context: Any
    build_env: Any
    events: Any
    artifacts: Any
    stores: Any
    boundary_calls: list[BoundaryCall]
    aqs_calls: list[tuple[str, dict[str, Any]]]
    clock: FixedClock
    run_day: date
    # Each request that reached the AirNow fake, without the key.
    airnow_calls: list[AirNowCall] = field(default_factory=list)
    # The session ``build_env`` hands every run, for a caller that needs it directly.
    earthdata: Any = None


@asynccontextmanager
async def harness_boundary(case: BenchmarkCase, *, models: Any = None) -> AsyncIterator[Boundary]:
    """The fake boundary for ``case``, torn down on exit.

    ``models`` is what the run environment offers a specialist; None offers none.
    """
    from benchmark.fake_earthdata import FakeEarthdataMCPServer, build_fake_mcp
    from tests.ember_fixture import FakeEmber
    from tta_backend.domain.monitors import airnow as airnow_client
    from tta_backend.domain.monitors import airnow_files
    from tta_backend.earthdata_mcp.client import load_raw_mcp_tools
    from tta_backend.harness.run_context import Identity, RunContext
    from tta_backend.harness.storage import memory_stores
    from tta_backend.harness.testing import (
        MemoryArtifacts,
        RecordingEvents,
        StaticCredentials,
        env_factory,
    )
    from tta_backend.infrastructure.settings import Settings, get_settings
    from tta_backend.services.harness_host import (
        AdmissionCompute,
        McpEarthdataSession,
        ResolverPlaces,
        limits_from_settings,
        open_retrieval_over,
    )
    from tta_backend.utils.plotting import RegionResolver

    boundary_calls: list[BoundaryCall] = []
    aqs_calls: list[tuple[str, dict[str, Any]]] = []

    def capturing_fetcher(credential: Any, *, transport: Any = None) -> Any:
        async def fetch(endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
            aqs_calls.append((endpoint, dict(params)))
            if case.aqs_get is None:
                return dict(_EMPTY_AQS_RESPONSE)
            return await case.aqs_get(endpoint, params)

        return fetch

    airnow_calls: list[AirNowCall] = []
    airnow = FakeAirNow(airnow_calls)
    real_fetch_hourly = airnow_client.fetch_hourly

    async def fetch_hourly(*args: Any, transport: Any = None, **kwargs: Any) -> Any:
        return await real_fetch_hourly(*args, transport=airnow.transport, **kwargs)

    clock = FixedClock()
    events = RecordingEvents()
    artifacts = MemoryArtifacts()
    stores = memory_stores()
    credentials = StaticCredentials({
        "earthdata": EARTHDATA_SECRET,
        "epa_aqs": json.dumps({"email": AQS_EMAIL, "key": AQS_KEY}),
        "airnow": AIRNOW_KEY,
    })
    context = RunContext(
        identity=Identity(user_id=USER_ID, conversation_id=_CONVERSATION_ID),
        events=events, artifacts=artifacts, credentials=credentials, storage=stores, clock=clock,
    )
    server = FakeEarthdataMCPServer(build_fake_mcp(case.handlers, recorder=boundary_calls))
    server.start()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {
                "CUBE_STORE_DIR": os.path.join(tmp, "cubes"), "AIRNOW_STORE_DIR": os.path.join(tmp, "airnow_store"),
            }))
            get_settings.cache_clear()
            stack.callback(get_settings.cache_clear)
            # AirNow's request cache and limiter are per process; each case starts with neither.
            airnow_client.reset_request_state()
            stack.callback(airnow_client.reset_request_state)
            store = airnow_files.AirNowFileStore(
                get_settings().airnow_store_dir, max_bytes=get_settings().airnow_store_max_bytes,
                transport=airnow.transport, clock=clock.now, retry_delays=(0.0, 0.0),
            )
            stack.enter_context(patch.object(airnow_files, "_default_store", store))
            stack.enter_context(patch.object(airnow_client, "fetch_hourly", fetch_hourly))
            stack.enter_context(FakeEmber().patched())
            stack.enter_context(patch(f"{_GEOCODER_TARGET}.ageocode", _ageocode))
            stack.enter_context(patch(f"{_GEOCODER_TARGET}.geocode", _geocode_sync))
            stack.enter_context(patch(_AQS_FETCHER_TARGET, capturing_fetcher))
            for spec in case.patches:
                stack.enter_context(patch(spec.target, _mock_for(spec)))

            settings = Settings(earthdata_mcp_url=server.url, earthdata_mcp_token=None)
            tools = await load_raw_mcp_tools(settings)
            earthdata = McpEarthdataSession(tools)
            build = env_factory(
                os.path.join(tmp, "payloads"),
                earthdata=earthdata,
                compute=AdmissionCompute(),
                limits=limits_from_settings(settings),
                open_retrieval=open_retrieval_over(tools, USER_ID),
                places=ResolverPlaces(RegionResolver()),
                models=models,
            )
            yield Boundary(
                context=context, build_env=build, events=events, artifacts=artifacts, stores=stores,
                boundary_calls=boundary_calls, aqs_calls=aqs_calls, clock=clock, run_day=clock.today(),
                earthdata=earthdata, airnow_calls=airnow_calls,
            )
    finally:
        server.stop()


def airnow_requests(boundary: Boundary) -> list[tuple[str, dict[str, Any]]]:
    """The AirNow requests as (url, params without the key), the way the checks read them."""
    return [(call.url, dict(call.params)) for call in boundary.airnow_calls]


async def finding_products(boundary: Boundary, results: Any) -> dict[str, str | None]:
    """The product of the handle each result's findings come from, read from the user's handle registry."""
    products: dict[str, str | None] = {}
    for result in results:
        handles = {finding.source_handle for finding in result.findings} - products.keys()
        if not handles:
            continue
        env = await boundary.build_env(boundary.context, result.trace_id)
        for handle in sorted(handles):
            try:
                record = await env.resolver.get(USER_ID, handle)
            except Exception:
                products[handle] = None
                continue
            products[handle] = record.descriptor.product
    return products
