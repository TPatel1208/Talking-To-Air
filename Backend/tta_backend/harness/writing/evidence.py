"""What a document is written from: the conversation's finished runs, and the mark of a document run.

A document run's first trace entry is an ``agent`` entry of step
``DOCUMENT_STEP`` holding the user's request; a section rewrite's is one of
step ``REWRITE_STEP`` holding the comment, a revision from chat's one of step
``REVISE_STEP`` holding the request, and a consistency review's one of step
``REVIEW_STEP``. Evidence is the conversation's
top-level runs with a saved result that ended done, incomplete,
insufficient_evidence or failed, other than document runs and runs whose
result holds no finding, chart or gap (a turn's lookups).
"""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any

from tta_backend.datasets.printing import printed_finding
from tta_backend.harness.handles.errors import HandleError
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.handles.pollutant import finding_pollutant
from tta_backend.harness.results import Finding, Result
from tta_backend.harness.run_context import RunContext
from tta_backend.harness.trace import RunNotFound, TraceEntry
from tta_backend.harness.writing.port import DeskArtifact

DOCUMENT_STEP = "document.request"
REWRITE_STEP = "document.rewrite"
REVIEW_STEP = "document.review"
REVISE_STEP = "document.revise"
_DOCUMENT_STEPS = frozenset({DOCUMENT_STEP, REWRITE_STEP, REVIEW_STEP, REVISE_STEP})
EVIDENCE_STATUSES = frozenset({"done", "incomplete", "insufficient_evidence", "failed"})
# Statuses a section's writer is given a run in; the others make the section a gap.
WRITABLE_STATUSES = frozenset({"done", "incomplete"})
# The newest runs a document may draw on.
MAX_EVIDENCE_RUNS = 30

_MAX_FINDINGS = 30
_MAX_LINES = 10
_LINE_CHARS = 300
_OUTLINE_INTERPRETATION_CHARS = 300
_WRITER_INTERPRETATION_CHARS = 2000
_TITLE_CHARS = 120


@dataclass(frozen=True)
class Evidence:
    """One run a document may draw on, with its saved result."""

    run_id: str
    mode_label: str
    status: str
    result: Result


def is_document_entries(entries: Sequence[TraceEntry]) -> bool:
    """Whether a run with these entries, in order, is a document run."""
    return bool(entries) and entries[0].kind == "agent" and entries[0].step in _DOCUMENT_STEPS


async def is_document_run(context: RunContext, run_id: str) -> bool:
    """Whether the context user's run ``run_id`` is a document run; raises RunNotFound for another user's."""
    return is_document_entries(await context.storage.traces.entries(context.identity.user_id, run_id))


async def eligible_runs(context: RunContext) -> tuple[Evidence, ...]:
    """The conversation's runs a document may draw on, oldest first, at most the newest ``MAX_EVIDENCE_RUNS``."""
    traces, user_id = context.storage.traces, context.identity.user_id
    runs = [
        run for run in await traces.list_runs(user_id, context.identity.conversation_id)
        if run.parent_run_id is None and run.status in EVIDENCE_STATUSES
    ]
    saved = await context.storage.results.for_runs(user_id, [run.id for run in runs])
    found: list[Evidence] = []
    for run in runs:
        result = saved.get(run.id)
        if result is None or not (result.findings or result.charts or result.gaps):
            continue
        if is_document_entries(await traces.entries(user_id, run.id)):
            continue
        found.append(Evidence(run_id=run.id, mode_label=run.mode.label(), status=run.status, result=result))
    return tuple(found[-MAX_EVIDENCE_RUNS:])


async def evidence_for(context: RunContext, run_ids: Sequence[str]) -> tuple[Evidence, ...]:
    """The context user's runs ``run_ids`` with a saved result, in that order; others are left out."""
    traces, user_id = context.storage.traces, context.identity.user_id
    saved = await context.storage.results.for_runs(user_id, list(run_ids))
    found: list[Evidence] = []
    for run_id in dict.fromkeys(run_ids):
        result = saved.get(run_id)
        if result is None:
            continue
        try:
            run = await traces.get_run(user_id, run_id)
        except RunNotFound:
            continue
        found.append(Evidence(run_id=run.id, mode_label=run.mode.label(), status=run.status, result=result))
    return tuple(found)


def _cut(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _lines(texts: Sequence[str]) -> list[str]:
    return [_cut(text, _LINE_CHARS) for text in list(dict.fromkeys(texts))[:_MAX_LINES]]


# Findings that list a value per day as compact text for the agent to compare; a report shows such values in a table.
_NOT_FOR_REPORTS = frozenset({
    "fire_detections_by_utc_day", "exceedance_days_highest_values", "modelled_fire_part_by_day_above_standard",
})


def _reportable(evidence: Evidence) -> list[tuple[int, Finding]]:
    """The findings a report may cite, each with its place in the run's findings."""
    return [
        (index, f) for index, f in enumerate(evidence.result.findings[:_MAX_FINDINGS]) if f.name not in _NOT_FOR_REPORTS
    ]


def _reading(finding: Any) -> dict[str, Any]:
    read: dict[str, Any] = {"value": finding.value}
    for name in ("unit", "period", "region"):
        value = getattr(finding, name)
        if value is not None:
            read[name] = value
    return read


# A finding's printed text by its run id and its place in the run's findings.
Printed = Mapping[tuple[str, int], str]


async def printed_findings(context: RunContext, runs: Sequence[Evidence]) -> dict[tuple[str, int], str]:
    """Each finding a writer is shown, as the document will print it: at its pollutant's reporting decimals
    when the handles behind it name one. A handle that cannot be read counts as naming none."""
    user_id = context.identity.user_id
    cache: MutableMapping[str, HandleRecord | None] = {}

    async def lookup(handle_id: str) -> HandleRecord | None:
        try:
            return await context.storage.handles.get(user_id, handle_id)
        except HandleError:
            return None

    printed: dict[tuple[str, int], str] = {}
    for run in runs:
        for index, finding in enumerate(run.result.findings[:_MAX_FINDINGS]):
            pollutant = await finding_pollutant(finding, lookup, cache)
            printed[(run.run_id, index)] = printed_finding(finding.value, finding.unit, pollutant)
    return printed


def _common(evidence: Evidence, interpretation_chars: int) -> dict[str, Any]:
    result = evidence.result
    view: dict[str, Any] = {"run_id": evidence.run_id, "mode": evidence.mode_label, "status": evidence.status}
    if result.reason:
        view["reason"] = _cut(result.reason, _LINE_CHARS)
    if result.disclosures:
        view["disclosures"] = _lines(result.disclosures)
    if result.gaps:
        view["gaps"] = _lines([gap.reason for gap in result.gaps])
    if result.interpretation:
        view["interpretation"] = _cut(result.interpretation, interpretation_chars)
    return view


def outline_view(evidence: Evidence, artifacts: Mapping[str, DeskArtifact] | None = None) -> dict[str, Any]:
    """A run as the outline proposer reads it: its figures by kind and title and its tables by title, as
    the desk described them, so it can plan a section for each; a count of its charts when the desk
    described none of them."""
    view = _common(evidence, _OUTLINE_INTERPRETATION_CHARS)
    findings = _reportable(evidence)
    if findings:
        view["findings"] = [{"name": f.name, **_reading(f)} for _, f in findings]
    described = [artifacts[i] for i in dict.fromkeys(evidence.result.charts) if i in artifacts] if artifacts else []
    if not described:
        view["charts"] = len(evidence.result.charts)
        return view
    figures = [{"kind": a.kind, "title": _cut(a.title, _TITLE_CHARS)} for a in described if a.role == "figure"]
    tables = [{"title": _cut(a.title, _TITLE_CHARS)} for a in described if a.role == "table"]
    if figures:
        view["figures"] = figures
    if tables:
        view["tables"] = tables
    return view


def writer_view(
    evidence: Evidence, artifacts: Mapping[str, DeskArtifact], printed: Printed | None = None,
) -> dict[str, Any]:
    """A run as the section writer reads it: each finding with what to cite it by, what it says and the text
    it prints as, and its figures and tables in the result's order. A chart or table the desk did not describe
    is left out.

    ``printed`` holds findings' texts as ``printed_findings`` gives them. A finding it lacks prints here
    without a pollutant's reporting decimals, so the writer sees its shape but not always its final decimals.
    """
    view = _common(evidence, _WRITER_INTERPRETATION_CHARS)
    findings = _reportable(evidence)
    if findings:
        shown = printed or {}
        view["findings"] = [
            {
                "cite": {"run_id": evidence.run_id, "name": f.name},
                **_reading(f),
                "prints": shown.get((evidence.run_id, index)) or printed_finding(f.value, f.unit),
            }
            for index, f in findings
        ]
    described = [artifacts[i] for i in dict.fromkeys(evidence.result.charts) if i in artifacts]
    figures = [
        {"id": a.id, "kind": a.kind, "title": _cut(a.title, _TITLE_CHARS)} for a in described if a.role == "figure"
    ]
    tables = [{"id": a.id, "title": _cut(a.title, _TITLE_CHARS)} for a in described if a.role == "table"]
    if figures:
        view["figures"] = figures
    if tables:
        view["tables"] = tables
    return view
