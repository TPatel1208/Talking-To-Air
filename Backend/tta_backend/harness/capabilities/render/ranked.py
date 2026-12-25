"""``render.ranked``: daily values from highest to lowest as the ``ranked`` chart, with chosen days marked."""
from __future__ import annotations

import datetime
from typing import Annotated

import pandas as pd
from pydantic import Field

from tta_backend.datasets.printing import prose_dates
from tta_backend.domain.charts.ranked import ranked_payload
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import region_name
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.render.common import chart_summary, sources, store_and_emit
from tta_backend.harness.capabilities.render.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import series_frame

__all__ = ["CAPABILITIES", "GROUP", "render_ranked"]

UNMARKED = "The ranked chart shows only the days it ranks, so these chosen days, outside the season or without a valid reading, are not on it: {days}."
NO_VALUES = "The series holds no valid values, so there is nothing to rank."


class RankedParams(Params):
    series: Annotated[str, handle_param("series")] = Field(description="Daily readings, one value a day.")
    days: list[datetime.date] = Field(default=[], max_length=60, description="Days to mark.")
    reference: float | None = Field(default=None, description="The 99th percentile, drawn as a line.")
    title: str | None = Field(default=None, max_length=200)
    period: str | None = Field(default=None, max_length=100, description="The years and season ranked, for the title.")
    subject: str | None = Field(default=None, max_length=300, description="The monitor's name, for the title.")


def _by_date(frame: pd.DataFrame) -> pd.DataFrame:
    frame = series_frame(frame)
    return pd.DataFrame({"date": frame["time"].dt.strftime("%Y-%m-%d"), "value": frame["value"]})


async def _render_ranked(call: Call[RankedParams]) -> CapabilityResult:
    p = call.params
    record = call.handle("series")
    days = _by_date(await call.open("series"))
    if not days["value"].notna().any():
        return CapabilityResult(status="insufficient_evidence", reason=NO_VALUES)
    variable = record.descriptor.quantity or ""
    years = sorted({d[:4] for d in days["date"]})
    title = p.title or (
        f"{variable or 'Daily values'}{f' at {p.subject}' if p.subject else ''}, "
        f"{p.period or (years[0] + (f'–{years[-1]}' if len(years) > 1 else ''))}, ranked by day"
    )
    payload = ranked_payload(
        days, title=title[:200], variable=variable, units=record.descriptor.unit or "",
        highlighted_days=[day.isoformat() for day in p.days],
        reference=None if p.reference is None else ("99th percentile", p.reference),
    )
    handles = list(call.input_ids())
    payload["provenance"] = {
        "variable": variable, "units": payload["units"], "region_name": region_name(record),
        "start_date": min(payload["dates"]), "end_date": max(payload["dates"]),
        "source_handles": handles, "sources": sources((record,)),
    }
    payload["export"] = {
        "type": "ranked", "variable": variable, "units": payload["units"], "chart_parameters": {"chart_type": "ranked"},
        "source_handles": handles,
    }
    payload["metadata"] = {"source_handles": handles}
    ref = await store_and_emit(call, payload)
    return call.done(
        charts=(ref.id,), summary=chart_summary(payload),
        values={"days": len(payload["values"]), "marked": len(payload["highlighted"])},
        disclosures=(UNMARKED.format(days=prose_dates([datetime.date.fromisoformat(d) for d in payload["unmarked"]])),)
        if payload["unmarked"] else (),
    )


render_ranked = Capability(
    name="render.ranked",
    description="Draw one monitor's daily values from highest to lowest, with chosen days and the 99th percentile marked.",
    params=RankedParams,
    output_kind=None,
    label="Drawing the ranked days",
    method="The chart ranks {days} days from highest to lowest and marks {marked}.",
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_render_ranked,
)

CAPABILITIES = (render_ranked,)
