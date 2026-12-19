"""The section writer: one no-tool model call that drafts a section from its runs' results.

The writer reads results, never data. It cites numbers only as finding
parts, shows figures and tables only by the ids it is given, and writes a gap
block for evidence the section needs and lacks. Its draft is a proposal; the
host checks it and commits it or refuses it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from tta_backend.harness.capabilities.failures import MODEL_ANSWER_INVALID, MODEL_FAILED
from tta_backend.harness.models import Backoff, DEFAULT_BACKOFF
from tta_backend.harness.run_context import RunEnv
from tta_backend.harness.trace import FailureCategory, StepFailure
from tta_backend.harness.workflows.agent import Prompt, ask_structured, value_json
from tta_backend.harness.writing.draft import Draft
from tta_backend.harness.writing.evidence import Evidence, writer_view
from tta_backend.harness.writing.port import DeskArtifact
from tta_backend.harness.writing.recording import usage_view

WRITE_STEP = "document.write"
WRITER_TOOL = Draft.__name__
_MAX_FAILURES = 20
_FAILURE_CHARS = 300

SYSTEM = (
    "You write one section of a report from results already in this conversation, using only those results.\n"
    "- Cite every number as a finding part, {\"type\": \"finding\", \"run_id\": ..., \"name\": ...}, with a "
    "run id and finding name listed under cite. Never type a number in text, except dates (lists such as "
    "\"June 6, 7 and 8\" too), years, and a standard's own numbers: its level with its unit, said of the "
    "standard, as in \"the 24-hour standard of 35 µg/m³\", and its form, as in \"98th percentile\".\n"
    "- Never write a count from two up as a word or a digit, as in \"three days\" or \"3-day\": cite the count's "
    "finding, or write without the count, as in \"every day\" or \"the episode\".\n"
    "- A number with no finding listed under cite, such as one only in a disclosure, is left out: write the "
    "sentence so it reads whole without it, and never make up a finding name.\n"
    "- End every paragraph with a full stop; after a finding part that ends a sentence, add a text part \".\".\n"
    "- A finding part prints as its value followed by its unit, as in \"10 monitors\" or \"2 days\". Never type "
    "the unit again after it; write the sentence so it reads with the unit.\n"
    "- Keep each statement to the result it comes from, and keep the results' disclosures true: never contradict "
    "one, and never call an exceedance a violation.\n"
    "- Say only what the results say; do not add reasons, benefits or judgements of your own.\n"
    "- Show figures only with figure blocks naming ids listed under a run's figures. Several figures of the "
    "same kind, such as maps for different days, may go in one figure block as panels, at most 12.\n"
    "- Show tables only with table blocks naming an id listed under a run's tables. Never put a table id in a "
    "figure block or a figure id in a table block.\n"
    "- When the section needs evidence the results do not hold, write a gap block saying what is missing and why; "
    "never fill it with general prose.\n"
    "- Do not repeat the section's title; use heading blocks only for subheadings.\n"
    "- Follow the section's guidance, and leave what other sections cover to them.\n"
    f"Give your answer by calling {WRITER_TOOL} once."
)
CORRECTION = (
    f"That answer did not fit the draft's shape. Call {WRITER_TOOL} once with blocks: paragraph (parts of text "
    "and finding), heading, bullets, figure, table or gap."
)
REFUSED = (
    "The document checks refused your last draft:\n{failures}\nWrite the section again so it passes them. "
    "Where a finding was refused, rewrite its sentence so it reads whole without it; do not just drop the part. "
    "Where a typed number or a count in words was refused, cite its finding or write the sentence without it."
)


def writer_prompt(
    document_title: str,
    other_titles: Sequence[str],
    title: str,
    guidance: str,
    runs: Sequence[Evidence],
    failures: Sequence[str] = (),
    artifacts: Mapping[str, DeskArtifact] | None = None,
) -> Prompt:
    described = artifacts or {}
    lines = [
        f"Document: {document_title}",
        f"Other sections: {'; '.join(other_titles) if other_titles else 'none'}",
        f"This section: {title}",
        f"Guidance: {guidance or 'none'}",
        "",
        "Results:",
    ]
    lines.extend(value_json(writer_view(run, described)) for run in runs)
    if failures:
        shown = "\n".join(f"- {' '.join(f.split())[:_FAILURE_CHARS]}" for f in failures[:_MAX_FAILURES])
        lines.extend(["", REFUSED.format(failures=shown)])
    return Prompt(system=SYSTEM, human="\n".join(lines))


async def draft_section(
    env: RunEnv,
    prompt: Prompt,
    *,
    key: str,
    attempt: int,
    run_ids: Sequence[str],
    backoff: Backoff = DEFAULT_BACKOFF,
) -> Draft | None:
    """The writer's draft, or None when no model gave one. The call is an ``agent`` entry of step
    ``WRITE_STEP`` naming the section's key."""
    params = {"section": key, "attempt": attempt, "runs": list(run_ids)}
    try:
        async with env.recorder.step(kind="agent", step=WRITE_STEP, params=params) as scope:
            choice = env.model_for("agent_step")
            asked = await ask_structured(choice, prompt, Draft, CORRECTION, backoff=backoff, label="the section writer")
            usage = usage_view(asked.usage)
            if asked.outcome == "internal_error":
                raise StepFailure(FailureCategory.INTERNAL_ERROR, "The section writer hit an internal error.", result=usage)
            if asked.answer is None:
                category, wording = MODEL_FAILED if asked.outcome == "model_failed" else MODEL_ANSWER_INVALID
                raise StepFailure(category, wording.format(name=f"section {key}"), result=usage)
            draft = Draft.model_validate(asked.answer)
            scope.result = {"blocks": len(draft.blocks), **usage}
    except StepFailure:
        return None
    return draft
