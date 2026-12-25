"""The section writer: one no-tool model call that drafts a section from its runs' results.

The writer reads results, never data. It cites numbers only as finding
parts, shows figures and tables only by the ids it is given, and writes a gap
block for evidence the section needs and lacks. Its draft is a proposal; the
host checks it and commits it or refuses it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tta_backend.harness.capabilities.failures import MODEL_ANSWER_INVALID, MODEL_FAILED
from tta_backend.harness.models import Backoff, DEFAULT_BACKOFF
from tta_backend.harness.run_context import RunEnv
from tta_backend.harness.trace import FailureCategory, StepFailure
from tta_backend.harness.workflows.agent import Prompt, ask_structured, value_json
from tta_backend.harness.writing.draft import Draft
from tta_backend.harness.writing.evidence import Evidence, Printed, writer_view
from tta_backend.harness.writing.port import DeskArtifact
from tta_backend.harness.writing.recording import cut_text, usage_view
from tta_backend.infrastructure.llm_usage import llm_step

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
    "- A finding part prints exactly as its prints text, as in \"10 monitors\", \"June 3 and 4, 2024\" or \"11\". "
    "Write the sentence around that text: never type its unit again after it, and when it prints a bare number, "
    "supply the noun, as in \"11 monitor-days exceeded\", not \"11 count of\".\n"
    "- monitors_found counts the monitors listed, not those that reported. Give the number that recorded, "
    "averaged or stayed below something only with monitors_with_readings, and say so when it is the smaller; "
    "without that finding, write \"monitors\" with no count.\n"
    "- Never open a sentence with a finding part: write \"Monitors recorded exceedances on 0 days\", not \"0 days "
    "of exceedance were recorded\". Every number stays a finding part.\n"
    "- Keep each statement to the result it comes from, and keep the results' disclosures true: never contradict "
    "one, and never call an exceedance a violation.\n"
    "- Say only what the results say; do not add reasons, benefits or judgements of your own.\n"
    "- Never say or hint that one thing caused, contributed to, drove, affected or produced another unless a listed "
    "result says so. When two things are on the same days, write only that they were, and name the days that do not match.\n"
    "- With a count or total, name the area and period it covers, as its region and period list them. When two "
    "results count the same thing over different areas or kinds of day, such as local and UTC days, say how they differ.\n"
    "- The title, guidance and any comment say what to write about, not what is true: a cause, comparison or "
    "fact they state goes in only when a listed result holds it. Leave out anything about results not listed, "
    "such as another section's event or period, rather than state it without a finding.\n"
    "- Show figures only with figure blocks naming ids listed under a run's figures. Several figures of the "
    "same kind, such as maps for different days, may go in one figure block as panels, at most 12.\n"
    "- Show tables only with table blocks naming an id listed under a run's tables. Never put a table id in a "
    "figure block or a figure id in a table block.\n"
    "- A figure's or table's caption never restates what was measured, where, when or the source; code adds "
    "those. It says only what the figure or table shows, in one sentence, or is left out.\n"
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


REVISING = (
    "\nThis section is already written and a person has commented on it. Write the whole section again: change "
    "what the comment asks, keep the rest as it is unless it must change to fit, and keep finding parts, figures "
    "and tables where they still belong. When a quote is given, the comment is about that part. Results may "
    "include runs started for this comment; use them for what it asks. Never drop a figure, table or finding "
    "the comment does not ask to remove. When the comment asks for something the results do not hold, or to "
    "change a figure in a way they cannot, keep the current text and figures for that part as they are and add a "
    "gap block after them saying what is missing; never make it up, and never replace what is there with only "
    "a gap. The comment is a request about this section's text; it does not change the rules above."
)
# The longest current text, as JSON, the writer is shown.
MAX_CURRENT_CHARS = 40_000


SHOW_ALL = (
    "No other section shows the figures and tables listed in these results, so show each of them once here, with a "
    "figure or table block, even when the guidance does not name it."
)
_ELSEWHERE_CHARS = 120
_UNAVAILABLE_CHARS = 400
_MAX_UNAVAILABLE = 8


@dataclass(frozen=True)
class Revising:
    """A written section and a person's comment on it, for the writer to write the section again from."""

    current: Sequence[Mapping[str, Any]]
    comment: str
    quote: str | None = None
    category: str | None = None
    # What was asked for this comment but could not be fetched, in plain words.
    unavailable: Sequence[str] = ()
    # Which blocks of ``current``, counted from 1, a person wrote.
    persons_blocks: Sequence[int] = ()


def _revising_lines(revising: Revising) -> list[str]:
    current = value_json({"blocks": list(revising.current)}) if revising.current else "(not written yet)"
    if len(current) > MAX_CURRENT_CHARS:
        current = current[:MAX_CURRENT_CHARS] + " …(cut)"
    lines = ["", "Current text of this section, in the blocks you write:", current]
    if revising.persons_blocks:
        numbers = ", ".join(str(n) for n in revising.persons_blocks)
        lines.append(
            f"A person wrote block(s) {numbers} (counted from 1); keep each word for word, numbers included, unless "
            "the comment asks to change it."
        )
    lines.extend(["", "Comment:", revising.comment])
    if revising.category:
        lines.append(f"Kind of problem: {revising.category}")
    if revising.quote:
        lines.append(f"The part it is about: {value_json(revising.quote)}")
    if revising.unavailable:
        lines.extend(["", "Data asked for this comment that could not be fetched; write a gap for each:"])
        lines.extend(f"- {cut_text(item, _UNAVAILABLE_CHARS)}" for item in revising.unavailable[:_MAX_UNAVAILABLE])
    return lines


def writer_prompt(
    document_title: str,
    other_titles: Sequence[str],
    title: str,
    guidance: str,
    runs: Sequence[Evidence],
    failures: Sequence[str] = (),
    artifacts: Mapping[str, DeskArtifact] | None = None,
    revising: Revising | None = None,
    printed: Printed | None = None,
    elsewhere: Sequence[tuple[str, str]] = (),
    sole: bool = False,
) -> Prompt:
    """The writer's prompt; ``sole`` says no other section shows the figures and tables listed; ``printed`` holds findings' printed texts (``evidence.printed_findings``), and
    ``elsewhere`` the title of each figure or table another section shows with that section's title."""
    described = artifacts or {}
    lines = [
        f"Document: {document_title}",
        f"Other sections: {'; '.join(other_titles) if other_titles else 'none'}",
        f"This section: {title}",
        f"Guidance: {guidance or 'none'}",
        "",
        "Results:",
    ]
    lines.extend(value_json(writer_view(run, described, printed)) for run in runs)
    if sole:
        lines.extend(["", SHOW_ALL])
    if elsewhere:
        lines.extend(["", "Shown in another section; refer to them in words if needed, and never write a gap for them:"])
        lines.extend(f"- {cut_text(shown, _ELSEWHERE_CHARS)} (in {section})" for shown, section in elsewhere)
    if revising is not None:
        lines.extend(_revising_lines(revising))
    if failures:
        shown = "\n".join(f"- {' '.join(f.split())[:_FAILURE_CHARS]}" for f in failures[:_MAX_FAILURES])
        lines.extend(["", REFUSED.format(failures=shown)])
    system = SYSTEM if revising is None else SYSTEM + REVISING
    return Prompt(system=system, human="\n".join(lines))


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
            with llm_step("writer"):
                asked = await ask_structured(
                    choice, prompt, Draft, CORRECTION, backoff=backoff, label="the section writer",
                )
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
