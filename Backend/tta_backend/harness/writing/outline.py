"""The outline proposer: one no-tool model call that plans a document from the conversation's runs.

The model returns a title and 1 to ``MAX_SECTIONS`` sections, each a title,
the run ids it draws on and a short guidance line. Code checks the outline:
every run id must be one of the runs offered, and section titles must be
non-empty and distinct. An outline with problems is asked for again once,
with the problems; a second one fails with fixed wording.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from tta_backend.harness.capabilities.failures import MODEL_ANSWER_INVALID, MODEL_FAILED
from tta_backend.harness.models import Backoff, DEFAULT_BACKOFF
from tta_backend.harness.run_context import RunEnv
from tta_backend.harness.trace import FailureCategory, StepFailure
from tta_backend.harness.workflows.agent import Prompt, ask_structured, value_json
from tta_backend.harness.writing.evidence import Evidence, outline_view
from tta_backend.harness.writing.port import DeskArtifact
from tta_backend.harness.writing.recording import usage_view
from tta_backend.infrastructure.llm_usage import llm_step

OUTLINE_STEP = "document.outline"
MAX_TITLE_CHARS = 120
MAX_GUIDANCE_CHARS = 300
MAX_SECTIONS = 10
MAX_SECTION_RUNS = 20
_MAX_PROBLEMS = 5
_QUOTED_CHARS = 40

OUTLINE_FAILED = "The language model could not propose an outline for the report, so nothing was written."
OUTLINE_INVALID = (
    "The proposed outline did not pass its checks twice, so nothing was written; "
    "ask for the report again, naming the sections you want."
)

_RunId = Annotated[str, StringConstraints(strict=True, max_length=_QUOTED_CHARS)]


class OutlineSection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS, description="The section's heading.")
    run_ids: tuple[_RunId, ...] = Field(
        default=(), max_length=MAX_SECTION_RUNS, description="Ids of listed runs the section draws on; may be empty.",
    )
    guidance: str = Field(
        default="", max_length=MAX_GUIDANCE_CHARS, description="One short line on what the section covers.",
    )


class Outline(BaseModel):
    """The report's title and its sections in order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS, description="The document's title.")
    sections: tuple[OutlineSection, ...] = Field(min_length=1, max_length=MAX_SECTIONS)


OUTLINE_TOOL = Outline.__name__
SYSTEM = (
    "You plan a report written from results already in this conversation. Propose the document's title and its "
    "sections in order. Each section has a title, the ids of the listed runs it draws on, and one short guidance "
    "line saying what it should cover. When the request names sections, use them as written, in its order. "
    "Use only run ids from the list. A section the request asks for, such as a table or a figure, draws on the "
    "runs whose tables or figures hold it; never fold a requested table or figure into another section. "
    "An overview, summary or conclusion section draws on every listed run; any "
    "other section no run supports gets no run ids. Do not write the report itself. "
    f"Give your answer by calling {OUTLINE_TOOL} once."
)
CORRECTION = (
    f"That answer did not fit the outline's shape. Call {OUTLINE_TOOL} once with a title and 1 to {MAX_SECTIONS} "
    "sections, each with a title, run_ids and guidance."
)
REVISE = "Revise the current outline to make the user's changes, keeping the rest of it."
PROBLEMS = "That outline had problems:\n{problems}\nPropose the outline again without them."


def _plain(text: str) -> str:
    return " ".join(text.replace("\x00", "").split())


def normalised(outline: Outline) -> Outline:
    """``outline`` with titles and guidance on one line and each section's run ids once, in order."""
    return Outline(
        title=_plain(outline.title) or outline.title,
        sections=tuple(
            OutlineSection(
                title=_plain(section.title) or section.title,
                run_ids=tuple(dict.fromkeys(section.run_ids)),
                guidance=_plain(section.guidance),
            )
            for section in outline.sections
        ),
    )


def outline_problems(outline: Outline, eligible: Collection[str]) -> list[str]:
    """What is wrong with ``outline`` in fixed wording; empty when nothing is."""
    problems: list[str] = []
    if not _plain(outline.title):
        problems.append("The document title is empty.")
    seen: dict[str, int] = {}
    for number, section in enumerate(outline.sections, 1):
        title = _plain(section.title).casefold()
        if not title:
            problems.append(f"Section {number} has no title.")
        elif title in seen:
            problems.append(f"Sections {seen[title]} and {number} have the same title.")
        else:
            seen[title] = number
        for run_id in section.run_ids:
            if run_id not in eligible:
                problems.append(f"Section {number} names {_plain(run_id)[:_QUOTED_CHARS]}, which is not a listed run.")
    return problems


def outline_prompt(
    request: str,
    runs: Sequence[Evidence],
    *,
    previous: Outline | None = None,
    change: str | None = None,
    problems: Sequence[str] = (),
    artifacts: Mapping[str, DeskArtifact] | None = None,
) -> Prompt:
    lines = [f"Request: {request}", "", "Runs:"]
    lines.extend(value_json(outline_view(run, artifacts)) for run in runs)
    if previous is not None and change is not None:
        lines.extend(["", f"Current outline: {value_json(previous.model_dump(mode='json'))}",
                      f"The user's changes: {change}", REVISE])
    if problems:
        lines.extend(["", PROBLEMS.format(problems="\n".join(f"- {p}" for p in problems))])
    return Prompt(system=SYSTEM, human="\n".join(lines))


def _recorded(outline: Outline, problems: Sequence[str], usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": _plain(outline.title),
        "sections": len(outline.sections),
        "problems": [p[:200] for p in problems[:_MAX_PROBLEMS]],
        **usage,
    }


async def propose_outline(
    env: RunEnv,
    request: str,
    runs: Sequence[Evidence],
    *,
    revision: int,
    previous: Outline | None = None,
    change: str | None = None,
    backoff: Backoff = DEFAULT_BACKOFF,
    artifacts: Mapping[str, DeskArtifact] | None = None,
) -> Outline | str:
    """The checked outline, or the fixed reason none was proposed. Each model call is an ``agent``
    entry of step ``OUTLINE_STEP`` recording ``revision``, 0 for the first proposal."""
    eligible = {run.run_id for run in runs}
    problems: list[str] = []
    for attempt in (1, 2):
        prompt = outline_prompt(
            request, runs, previous=previous, change=change, problems=problems, artifacts=artifacts,
        )
        params = {"revision": revision, "attempt": attempt, "runs": len(runs)}
        try:
            async with env.recorder.step(kind="agent", step=OUTLINE_STEP, params=params) as scope:
                choice = env.model_for("agent_step")
                with llm_step("outline"):
                    asked = await ask_structured(
                        choice, prompt, Outline, CORRECTION, backoff=backoff, label="the outline proposer",
                    )
                usage = usage_view(asked.usage)
                if asked.outcome == "internal_error":
                    raise StepFailure(FailureCategory.INTERNAL_ERROR, OUTLINE_FAILED, result=usage)
                if asked.answer is None:
                    category, _ = MODEL_FAILED if asked.outcome == "model_failed" else MODEL_ANSWER_INVALID
                    raise StepFailure(category, OUTLINE_FAILED, result=usage)
                outline = normalised(Outline.model_validate(asked.answer))
                problems = outline_problems(outline, eligible)
                scope.result = _recorded(outline, problems, usage)
        except StepFailure as failure:
            return failure.reason
        if not problems:
            return outline
    return OUTLINE_INVALID
