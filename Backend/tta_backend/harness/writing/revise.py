"""Revising a document the conversation made, from a chat request: every change waits for a person.

``start_revision(context, build_env, request, document_id)`` revises the
document named, or the latest the conversation's runs made when none is. It
raises DocumentRefused before any run starts when there is no desk, the
conversation made no document, or the id named is not one of its documents.

Otherwise one exploratory run, its first entry of step ``REVISE_STEP``,
plans the change with one no-tool model call: up to ``MAX_OPERATIONS``
operations that rewrite, add, remove, move or rename sections. Code checks the
plan, asks again once with its problems and fails the run on a second bad
plan. Then:

- a rewrite has the writer write the section again, from its own runs and any
  finished runs the plan names, and keeps the draft as a suggestion, as a
  comment rewrite does;
- an add creates a hidden section at its place, writes it as a new report's
  section is written, and keeps a pending change that shows it once accepted;
- a remove, move or rename only keeps a pending change.

Rewrites and adds run concurrently, at most ``MAX_PARALLEL_SECTIONS`` at once,
each under a lease released whatever happens. An operation that cannot be made
is listed among the result's gaps and the rest still go ahead; the result's
disclosures say what waits in the document view. No new runs start.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.failures import MODEL_ANSWER_INVALID, MODEL_FAILED
from tta_backend.harness.models import DEFAULT_BACKOFF, Backoff
from tta_backend.harness.results import Gap, Result
from tta_backend.harness.run_context import RunContext, RunEnv
from tta_backend.harness.trace import FailureCategory, Run, StepFailure, new_run_id
from tta_backend.harness.workflows.agent import Prompt, ask_structured, value_json
from tta_backend.harness.workflows.runner import EnvFactory
from tta_backend.harness.writing.evidence import REVISE_STEP, Evidence, eligible_runs, outline_view
from tta_backend.harness.writing.outline import MAX_GUIDANCE_CHARS, MAX_SECTION_RUNS, MAX_TITLE_CHARS
from tta_backend.harness.writing.port import (
    ChangeKind,
    DeskArtifact,
    DeskDocument,
    DeskOutlineSection,
    DeskSection,
    DocumentDesk,
    SectionBusy,
)
from tta_backend.harness.writing.recording import cut_text, usage_view
from tta_backend.harness.writing.rewrite import rewrite_evidence, suggest_rewrite
from tta_backend.harness.writing.run import (
    FLAGGED,
    LEASE_SECONDS,
    MAX_PARALLEL_SECTIONS,
    MAX_REQUEST_CHARS,
    MODE,
    NO_DESK,
    SECTION_GAP,
    SECTION_STAGE,
    DocumentRefused,
    _describe,
    _ended,
    _finish,
    _guarded,
    _release,
    fill_section,
)
from tta_backend.harness.writing.writer import Revising
from tta_backend.infrastructure.llm_usage import charged_to, llm_step

logger = logging.getLogger(__name__)

REVISE_STAGE = "document.revise"
REVISE_PLAN_STEP = "document.revise_plan"
CHANGE_STEP = "document.change"
MAX_OPERATIONS = 10
MAX_INSTRUCTION_CHARS = 1000
_QUOTED_CHARS = 40
_MAX_PROBLEMS = 5
_SAID_TITLE_CHARS = 120

NO_DOCUMENT = (
    "This conversation has not made a document yet, so there is nothing to revise; ask for the report first."
)
NOT_A_DOCUMENT = (
    "That is not a document this conversation made; pass a document id from the session ledger, or leave it out "
    "for the latest."
)
DOCUMENT_GONE = "That document is no longer available, so it was not revised."
PLAN_FAILED = "The language model could not plan the change to the report, so nothing was changed."
PLAN_INVALID = (
    "The planned change did not pass its checks twice, so nothing was changed; ask again, naming the sections "
    "to change."
)
NO_CHANGE = "The request asked for no change the document can make, so nothing was changed."
NOTHING_PROPOSED = 'No change could be proposed to "{document}", so the document is unchanged.'

WAITING = 'Proposed changes to "{document}" wait in the document view for you to accept or reject: {changes}.'
TEXT_ITEM = 'new text for "{title}"'
ADD_ITEM = 'a new section "{title}" after "{after}"'
ADD_FIRST_ITEM = 'a new section "{title}" at the top'
REMOVE_ITEM = 'removing "{title}"'
MOVE_ITEM = 'moving "{title}" after "{after}"'
MOVE_FIRST_ITEM = 'moving "{title}" to the top'
RENAME_ITEM = 'renaming "{title}" to "{new}"'

NEW_SECTION_GAP = 'New section "{title}": {reason}'
NO_RESULTS = (
    "It has no results to write from, so no new text was suggested; run what it needs and ask again, or edit it "
    "by hand."
)
NOT_FINISHED = "None of the results it was written from finished, so no new text was suggested."
BUSY = "It was being written or edited, so no new text was suggested; ask again once that is done."
GONE = "It is no longer in the document, so no new text was suggested."
WRITER_FAILED = "The writer could not be reached, so no new text was suggested."
WRITER_REFUSED = "The writer's text was refused twice by the document checks, so no new text was suggested."
REWRITE_FAILED = "It stopped on an internal error, so no new text was suggested."
CHANGE_FAILED = "The change stopped on an internal error, so it was not proposed."
ADD_BUSY = "The new section was held by someone else, so it was not written or proposed."
ADD_FAILED = "The new section stopped on an internal error, so it was not proposed."


# The plan

_Key = Annotated[str, StringConstraints(strict=True, max_length=_QUOTED_CHARS)]
_RunIds = Annotated[tuple[_Key, ...], Field(max_length=MAX_SECTION_RUNS)]
_AFTER = "The key of the listed section it goes after, or null to put it first."


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RewriteOp(_Op):
    """Write a section's text again."""

    op: Literal["rewrite"]
    key: _Key = Field(description="The section's key.")
    instruction: str = Field(
        min_length=1, max_length=MAX_INSTRUCTION_CHARS, description="What to change in the section's text.",
    )
    run_ids: _RunIds = Field(default=(), description="Ids of listed runs to draw on beside the section's own.")


class AddOp(_Op):
    """A new section."""

    op: Literal["add"]
    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS, description="The new section's heading.")
    guidance: str = Field(default="", max_length=MAX_GUIDANCE_CHARS, description="One short line on what it covers.")
    run_ids: _RunIds = Field(default=(), description="Ids of listed runs it draws on; may be empty.")
    after: _Key | None = Field(default=None, description=_AFTER)


class RemoveOp(_Op):
    op: Literal["remove"]
    key: _Key = Field(description="The section's key.")


class MoveOp(_Op):
    op: Literal["move"]
    key: _Key = Field(description="The section's key.")
    after: _Key | None = Field(default=None, description=_AFTER)


class RenameOp(_Op):
    op: Literal["rename"]
    key: _Key = Field(description="The section's key.")
    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS, description="The section's new heading.")


# A plain union, as the draft's blocks are: each member's ``op`` literal picks out exactly one.
Operation = RewriteOp | AddOp | RemoveOp | MoveOp | RenameOp


class RevisionPlan(BaseModel):
    """The operations that make the request, in order; none when it asks for no change the document can make."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    operations: tuple[Operation, ...] = Field(default=(), max_length=MAX_OPERATIONS)


PLAN_TOOL = RevisionPlan.__name__
SYSTEM = (
    "You plan changes to a report this conversation already wrote, from the user's request. You are given the "
    "document's sections in order, each with its key, title, guidance, the runs it was written from and the start "
    "of its text, and the conversation's finished runs. Return the fewest operations that make the request, at "
    f"most {MAX_OPERATIONS}:\n"
    "- rewrite: write a section's text again; the key, an instruction saying what to change in it, and the ids "
    "of listed runs to draw on beside the section's own, such as new results the request mentions.\n"
    "- add: a new section; its title, one guidance line, the ids of listed runs it draws on, and after: the key "
    "of the section it follows, or null to put it first.\n"
    "- remove: the key of a section to take out.\n"
    "- move: the key, and after: the key of the section it should follow, or null to put it first.\n"
    "- rename: the key and the section's new title.\n"
    "A section that compares with or refers to what other sections cover, such as another event or period, "
    "draws on those sections' runs too: list them in its run ids beside any new ones. Titles and guidance say "
    "what a section covers; never put a cause or claim in them that no listed run holds.\n"
    "Use only keys and run ids from the lists. after always names a listed section, never one this plan adds or "
    "removes. A section takes at most one of each operation, and a removed section takes no other. Leave "
    "sections the request does not touch alone. When the request asks for nothing the document can change, "
    "return no operations. Do not write the report's text yourself. "
    f"Give your answer by calling {PLAN_TOOL} once."
)
CORRECTION = (
    f"That answer did not fit the plan's shape. Call {PLAN_TOOL} once with operations, each an object whose op "
    "is rewrite, add, remove, move or rename, with that operation's fields."
)
PROBLEMS = "That plan had problems:\n{problems}\nPlan the change again without them."


def _plain(text: str) -> str:
    return " ".join(text.replace("\x00", "").split())


def _clean(text: str) -> str:
    """``text`` without NUL characters or lone surrogates, which the store refuses."""
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")


def _quoted(text: str | None) -> str:
    return _plain(text or "")[:_QUOTED_CHARS]


def normalised(plan: RevisionPlan) -> RevisionPlan:
    """``plan`` with its texts on one line and each operation's run ids once, in order."""
    found: list[Operation] = []
    for op in plan.operations:
        if isinstance(op, RewriteOp):
            found.append(RewriteOp(
                op="rewrite", key=op.key.strip(), instruction=_plain(op.instruction) or op.instruction,
                run_ids=tuple(dict.fromkeys(op.run_ids)),
            ))
        elif isinstance(op, AddOp):
            found.append(AddOp(
                op="add", title=_plain(op.title) or op.title, guidance=_plain(op.guidance),
                run_ids=tuple(dict.fromkeys(op.run_ids)), after=op.after.strip() if op.after is not None else None,
            ))
        elif isinstance(op, MoveOp):
            found.append(MoveOp(op="move", key=op.key.strip(), after=op.after.strip() if op.after is not None else None))
        elif isinstance(op, RenameOp):
            found.append(RenameOp(op="rename", key=op.key.strip(), title=_plain(op.title) or op.title))
        else:
            found.append(RemoveOp(op="remove", key=op.key.strip()))
    return RevisionPlan(operations=tuple(found))


def plan_problems(plan: RevisionPlan, document: DeskDocument, eligible: Collection[str]) -> list[str]:
    """What is wrong with ``plan`` in fixed wording; empty when nothing is."""
    sections = {section.key: section for section in document.sections}
    order = [section.key for section in document.sections]
    titles = {_plain(section.title).casefold(): section.key for section in document.sections}
    removed = {op.key for op in plan.operations if isinstance(op, RemoveOp)}
    kinds: dict[str, list[str]] = {}
    new_titles: dict[str, int] = {}
    waiting = {_plain(title).casefold() for title in document.proposed}
    problems: list[str] = []
    for number, op in enumerate(plan.operations, 1):
        key = None if isinstance(op, AddOp) else op.key
        if key is not None:
            if key not in sections:
                problems.append(f"Operation {number} names section {_quoted(key)}, which is not listed.")
                continue
            kinds.setdefault(key, []).append(op.op)
        for run_id in op.run_ids if isinstance(op, RewriteOp | AddOp) else ():
            if run_id not in eligible:
                problems.append(f"Operation {number} names {_quoted(run_id)}, which is not a listed run.")
        if isinstance(op, AddOp | MoveOp) and op.after is not None:
            if op.after not in sections:
                problems.append(
                    f"Operation {number} places it after {_quoted(op.after)}, which is not a listed section; "
                    "use a listed key, or null to put it first."
                )
            elif op.after in removed:
                problems.append(f"Operation {number} places it after section {op.after}, which this plan removes.")
            elif isinstance(op, MoveOp) and op.after == op.key:
                problems.append(f"Operation {number} moves section {op.key} after itself.")
        if isinstance(op, MoveOp) and op.key in sections:
            index = order.index(op.key)
            if op.after == (order[index - 1] if index else None):
                problems.append(f"Operation {number} moves section {op.key} to where it already is.")
        if isinstance(op, AddOp | RenameOp):
            title = _plain(op.title).casefold()
            if not title:
                problems.append(f"Operation {number} has no title.")
            elif isinstance(op, RenameOp) and titles.get(title) == op.key:
                problems.append(f"Operation {number} renames section {op.key} to the title it already has.")
            elif title in titles:
                problems.append(f"Operation {number} gives the title of section {titles[title]}.")
            elif title in waiting:
                problems.append(f"Operation {number} gives the title of a new section already proposed and waiting.")
            elif title in new_titles:
                problems.append(f"Operations {new_titles[title]} and {number} give the same title.")
            else:
                new_titles[title] = number
    for key, said in kinds.items():
        if "remove" in said and len(said) > 1:
            problems.append(f"Section {key} is removed, so it takes no other operation.")
        elif len(said) != len(set(said)):
            problems.append(f"Section {key} has the same operation twice; give it once.")
    return problems


def _section_view(section: DeskOutlineSection) -> dict[str, Any]:
    view: dict[str, Any] = {"key": section.key, "title": section.title}
    if section.guidance:
        view["guidance"] = section.guidance
    view["runs"] = list(section.run_ids)
    view["text"] = section.excerpt or "(not written yet)"
    return view


def plan_prompt(
    request: str,
    document: DeskDocument,
    runs: Sequence[Evidence],
    *,
    problems: Sequence[str] = (),
    artifacts: Mapping[str, DeskArtifact] | None = None,
) -> Prompt:
    lines = [f"Request: {request}", "", f"Document: {document.title}", "Sections, in order:"]
    lines.extend(value_json(_section_view(section)) for section in document.sections)
    if not document.sections:
        lines.append("(none)")
    if document.proposed:
        lines.extend(["", "New sections already proposed, waiting for the user to accept:"])
        lines.extend(value_json(title) for title in document.proposed)
    lines.extend(["", "Runs:"])
    lines.extend(value_json(outline_view(run, artifacts)) for run in runs)
    if not runs:
        lines.append("(none)")
    if problems:
        lines.extend(["", PROBLEMS.format(problems="\n".join(f"- {p}" for p in problems))])
    return Prompt(system=SYSTEM, human="\n".join(lines))


async def propose_plan(
    env: RunEnv,
    request: str,
    document: DeskDocument,
    runs: Sequence[Evidence],
    *,
    artifacts: Mapping[str, DeskArtifact] | None = None,
    backoff: Backoff = DEFAULT_BACKOFF,
) -> RevisionPlan | str:
    """The checked plan, or the fixed reason there is none. Each model call is an ``agent`` entry of step
    ``REVISE_PLAN_STEP``."""
    eligible = {run.run_id for run in runs}
    problems: list[str] = []
    for attempt in (1, 2):
        prompt = plan_prompt(request, document, runs, problems=problems, artifacts=artifacts)
        params = {"attempt": attempt, "runs": len(runs), "sections": len(document.sections)}
        try:
            async with env.recorder.step(kind="agent", step=REVISE_PLAN_STEP, params=params) as scope:
                choice = env.model_for("agent_step")
                with llm_step("revision_plan"):
                    asked = await ask_structured(
                        choice, prompt, RevisionPlan, CORRECTION, backoff=backoff, label="the revision planner",
                    )
                usage = usage_view(asked.usage)
                if asked.outcome == "internal_error":
                    raise StepFailure(FailureCategory.INTERNAL_ERROR, PLAN_FAILED, result=usage)
                if asked.answer is None:
                    category, _ = MODEL_FAILED if asked.outcome == "model_failed" else MODEL_ANSWER_INVALID
                    raise StepFailure(category, PLAN_FAILED, result=usage)
                plan = normalised(RevisionPlan.model_validate(asked.answer))
                problems = plan_problems(plan, document, eligible)
                scope.result = {
                    "operations": [op.op for op in plan.operations],
                    "problems": [p[:200] for p in problems[:_MAX_PROBLEMS]],
                    **usage,
                }
        except StepFailure as failure:
            return failure.reason
        if not plan.operations:
            return NO_CHANGE
        if not problems:
            return plan
    return PLAN_INVALID


# Starting


async def conversation_documents(context: RunContext) -> tuple[str, ...]:
    """The documents the conversation's runs made, in the order the session ledger lists them: by the run that
    first named each."""
    traces, user_id = context.storage.traces, context.identity.user_id
    runs = await traces.list_runs(user_id, context.identity.conversation_id)
    saved = await context.storage.results.for_runs(user_id, [run.id for run in runs])
    found: dict[str, None] = {}
    for run in runs:
        result = saved.get(run.id)
        if result is not None:
            found.update(dict.fromkeys(result.documents))
    return tuple(found)


async def start_revision(
    context: RunContext,
    build_env: EnvFactory,
    request: str,
    document_id: str | None = None,
    *,
    backoff: Backoff = DEFAULT_BACKOFF,
) -> Result:
    """Revise ``document_id``, or the conversation's latest document, as ``request`` asks. Raises
    DocumentRefused before any run starts when there is nothing it may revise."""
    desk = context.documents
    if desk is None:
        raise DocumentRefused(NO_DESK)
    made = await conversation_documents(context)
    document: DeskDocument | None = None
    if document_id is None:
        if not made:
            raise DocumentRefused(NO_DOCUMENT)
        # The latest one still there: an earlier document stands in for one since deleted.
        for candidate in reversed(made):
            document = await desk.document(candidate)
            if document is not None:
                break
    elif document_id not in made:
        raise DocumentRefused(NOT_A_DOCUMENT)
    else:
        document = await desk.document(document_id)
    if document is None:
        raise DocumentRefused(DOCUMENT_GONE)
    runs = await eligible_runs(context)
    run_id = new_run_id()
    identity = context.identity
    await context.storage.traces.start_run(Run(
        id=run_id, user_id=identity.user_id, conversation_id=identity.conversation_id,
        mode=MODE, started=context.clock.now(),
    ))

    async def body() -> Result:
        env = await build_env(context, run_id)
        context.events.progress("Planning changes to the report", stage=REVISE_STAGE, run_id=run_id)
        asked = cut_text(_clean(request), MAX_REQUEST_CHARS)
        params = {"request": asked, "document_id": document.id}
        async with env.recorder.step(kind="agent", step=REVISE_STEP, params=params) as scope:
            scope.result = {"runs": len(runs), "sections": len(document.sections)}
        artifacts = await _describe(desk, runs, "the revision plan", run_id)
        plan = await propose_plan(env, asked, document, runs, artifacts=artifacts, backoff=backoff)
        if isinstance(plan, str):
            return await _finish(context, _ended(run_id, "failed", plan))
        return await _Applying(env, desk, document, runs, asked, backoff).apply(plan)

    with charged_to("document"):
        return await _guarded(context, run_id, body)


# Applying


def _said(title: str) -> str:
    return _plain(title)[:_SAID_TITLE_CHARS]


@dataclass
class _Outcome:
    """What came of one operation: what it left waiting, or why it was not made."""

    waiting: str | None = None
    gap: str | None = None
    flagged: int = 0
    # The pending change's or the suggestion's id, for the trace.
    made: str | None = None
    # A written new section still to be proposed.
    adding: str | None = None


class _Applying:
    def __init__(
        self, env: RunEnv, desk: DocumentDesk, document: DeskDocument, runs: Sequence[Evidence], request: str,
        backoff: Backoff,
    ) -> None:
        self.env = env
        self.desk = desk
        self.document = document
        self.runs = {run.run_id: run for run in runs}
        self.request = request
        self.backoff = backoff
        self.sections = {section.key: section for section in document.sections}

    def _title(self, key: str | None) -> str:
        return _said(self.sections[key].title) if key is not None else ""

    async def apply(self, plan: RevisionPlan) -> Result:
        ops = plan.operations
        outcomes = [_Outcome() for _ in ops]
        renamed = {op.key: op.title for op in ops if isinstance(op, RenameOp)}
        for number, op in enumerate(ops):
            if isinstance(op, RemoveOp | MoveOp | RenameOp):
                outcomes[number] = await self._structural(op)
        placed = await self._place([(number, op) for number, op in enumerate(ops) if isinstance(op, AddOp)], outcomes)
        slots = asyncio.Semaphore(MAX_PARALLEL_SECTIONS)
        new_titles = [op.title for op in ops if isinstance(op, AddOp)]

        async def bounded(number: int, op: Operation) -> None:
            async with slots:
                if isinstance(op, RewriteOp):
                    outcomes[number] = await self._rewrite(op, renamed.get(op.key))
                elif isinstance(op, AddOp) and number in placed:
                    outcomes[number] = await self._add(op, placed[number], new_titles)

        await asyncio.gather(*(bounded(number, op) for number, op in enumerate(ops)))
        for number, op in enumerate(ops):
            adding = outcomes[number].adding
            if isinstance(op, AddOp) and adding is not None:
                outcomes[number] = await self._propose_add(op, adding, outcomes[number])
        for number, (op, outcome) in enumerate(zip(ops, outcomes, strict=True), 1):
            await self._record(number, op, outcome)
        return await self._result(ops, outcomes)

    async def _structural(self, op: RemoveOp | MoveOp | RenameOp) -> _Outcome:
        section = self.sections[op.key]
        after: str | None = None
        title: str | None = None
        if isinstance(op, MoveOp):
            after = self.sections[op.after].id if op.after is not None else None
            waiting = (
                MOVE_ITEM.format(title=_said(section.title), after=self._title(op.after)) if op.after is not None
                else MOVE_FIRST_ITEM.format(title=_said(section.title))
            )
        elif isinstance(op, RenameOp):
            title = op.title
            waiting = RENAME_ITEM.format(title=_said(section.title), new=_said(op.title))
        else:
            waiting = REMOVE_ITEM.format(title=_said(section.title))
        made = await self._propose(op.op, section.id, after=after, title=title)
        if made is None:
            return _Outcome(gap=SECTION_GAP.format(title=_said(section.title), reason=CHANGE_FAILED))
        return _Outcome(waiting=waiting, made=made)

    async def _propose(
        self, kind: ChangeKind, section_id: str, *, after: str | None = None, title: str | None = None,
    ) -> str | None:
        """The pending change's id; None when it could not be kept."""
        try:
            return await self.desk.propose_change(
                self.document.id, kind=kind, section_id=section_id, after=after, title=title,
                run_id=self.env.run_id, request=self.request,
            )
        except Exception as exc:
            # The type name only: an exception's text can carry values or secrets.
            logger.error("a %s change of run %s could not be kept: %s", kind, self.env.run_id, type(exc).__name__)
            return None

    async def _place(self, adds: Sequence[tuple[int, AddOp]], outcomes: list[_Outcome]) -> dict[int, tuple[str, DeskSection]]:
        """Create each added section hidden at its place, in plan order, so keys are not raced for; by operation
        index, its key and section. Adds after the same section follow one another in plan order."""
        placed: dict[int, tuple[str, DeskSection]] = {}
        last: dict[str | None, str] = {}
        for number, op in adds:
            anchor = self.sections[op.after].id if op.after is not None else ""
            try:
                key = await self.desk.next_key(self.document.id)
                section = await self.desk.add_section(
                    self.document.id, key=key, title=op.title, guidance=op.guidance,
                    after=last.get(op.after, anchor), hidden=True,
                )
            except Exception as exc:
                logger.error("a new section of run %s could not be added: %s", self.env.run_id, type(exc).__name__)
                outcomes[number] = _Outcome(gap=NEW_SECTION_GAP.format(title=_said(op.title), reason=ADD_FAILED))
                continue
            last[op.after] = section.id
            placed[number] = (key, section)
        return placed

    async def _rewrite(self, op: RewriteOp, title: str | None) -> _Outcome:
        section = self.sections[op.key]

        def gap(reason: str) -> _Outcome:
            return _Outcome(gap=SECTION_GAP.format(title=_said(section.title), reason=reason))

        if not (section.run_ids or op.run_ids):
            return gap(NO_RESULTS)
        env, desk = self.env, self.desk
        env.context.events.progress(
            f"Rewriting section: {section.title}", stage=SECTION_STAGE,
            detail={"key": section.key, "title": section.title}, run_id=env.run_id,
        )
        try:
            lease = await desk.claim(section.id, run_id=env.run_id, seconds=LEASE_SECONDS)
        except SectionBusy:
            return gap(BUSY)
        except Exception as exc:
            logger.error("section %s of run %s could not be claimed: %s", section.key, env.run_id, type(exc).__name__)
            return gap(REWRITE_FAILED)
        try:
            brief = await desk.brief(section.id)
            if brief is None:
                return gap(GONE)
            chosen, kept = await rewrite_evidence(env.context, brief.run_ids, op.run_ids)
            if not chosen:
                return gap(NOT_FINISHED)
            revising = Revising(current=brief.current, comment=op.instruction, persons_blocks=brief.persons_blocks)
            made = await suggest_rewrite(
                env, desk, brief, section_id=section.id, base_version=lease.version, chosen=chosen, kept=kept,
                revising=revising, comment_id=None, backoff=self.backoff, title=title,
            )
        except Exception as exc:
            logger.error("section %s of run %s hit an internal error: %s", section.key, env.run_id, type(exc).__name__)
            return gap(REWRITE_FAILED)
        finally:
            await _release(desk, section.id, env.run_id)
        if not made.accepted:
            return gap(WRITER_FAILED if made.failed == "writer" else WRITER_REFUSED)
        return _Outcome(
            waiting=TEXT_ITEM.format(title=_said(section.title)), flagged=made.flagged, made=made.revision_id,
        )

    async def _add(self, op: AddOp, placed: tuple[str, DeskSection], new_titles: Sequence[str]) -> _Outcome:
        key, section = placed
        env, desk = self.env, self.desk

        def gap(reason: str) -> _Outcome:
            return _Outcome(gap=NEW_SECTION_GAP.format(title=_said(op.title), reason=reason))

        env.context.events.progress(
            f"Writing new section: {op.title}", stage=SECTION_STAGE,
            detail={"key": key, "title": op.title}, run_id=env.run_id,
        )
        try:
            lease = await desk.claim(section.id, run_id=env.run_id, seconds=LEASE_SECONDS)
        except SectionBusy:
            return gap(ADD_BUSY)
        except Exception as exc:
            logger.error("section %s of run %s could not be claimed: %s", key, env.run_id, type(exc).__name__)
            return gap(ADD_FAILED)
        try:
            others = [s.title for s in self.document.sections] + [t for t in new_titles if t != op.title]
            reason, flagged = await fill_section(
                env, desk, lease, key=key, document_title=self.document.title, title=op.title,
                guidance=op.guidance, others=others, run_ids=op.run_ids, runs=self.runs, backoff=self.backoff,
            )
        except Exception as exc:
            logger.error("section %s of run %s hit an internal error: %s", key, env.run_id, type(exc).__name__)
            return gap(ADD_FAILED)
        finally:
            await _release(desk, section.id, env.run_id)
        # A section left as a gap is still proposed, for a person to write, and its reason listed.
        return _Outcome(
            adding=section.id, flagged=flagged,
            gap=NEW_SECTION_GAP.format(title=_said(op.title), reason=reason) if reason is not None else None,
        )

    async def _propose_add(self, op: AddOp, section_id: str, written: _Outcome) -> _Outcome:
        after = self.sections[op.after].id if op.after is not None else None
        made = await self._propose("add", section_id, after=after)
        if made is None:
            return _Outcome(gap=NEW_SECTION_GAP.format(title=_said(op.title), reason=ADD_FAILED))
        waiting = (
            ADD_ITEM.format(title=_said(op.title), after=self._title(op.after)) if op.after is not None
            else ADD_FIRST_ITEM.format(title=_said(op.title))
        )
        return _Outcome(waiting=waiting, flagged=written.flagged, made=made, gap=written.gap)

    async def _record(self, number: int, op: Operation, outcome: _Outcome) -> None:
        """An ``agent`` entry of step ``CHANGE_STEP`` saying what came of one operation."""
        params: dict[str, Any] = {"operation": number, "op": op.op}
        if isinstance(op, AddOp):
            params["title"] = cut_text(op.title, MAX_TITLE_CHARS)
        else:
            params["section"] = op.key
        async with self.env.recorder.step(kind="agent", step=CHANGE_STEP, params=params) as scope:
            scope.result = {
                "proposed": outcome.waiting is not None,
                "id": outcome.made,
                "gap": cut_text(outcome.gap, 1000) if outcome.gap else None,
            }

    async def _result(self, ops: Sequence[Operation], outcomes: Sequence[_Outcome]) -> Result:
        context, run_id = self.env.context, self.env.run_id
        gaps = tuple(
            Gap(step=f"{REVISE_STAGE}.{number}", reason=outcome.gap)
            for number, outcome in enumerate(outcomes, 1) if outcome.gap is not None
        )
        waiting = [outcome.waiting for outcome in outcomes if outcome.waiting is not None]
        document = _said(self.document.title)
        if not waiting:
            return await _finish(context, Result(
                status="failed", mode=MODE, gaps=gaps, trace_id=run_id,
                reason=NOTHING_PROPOSED.format(document=document),
            ))
        flagged = tuple(
            FLAGGED.format(
                title=_said(op.title) if isinstance(op, AddOp) else self._title(op.key),
                numbers=counted(outcome.flagged, "number"),
            )
            for op, outcome in zip(ops, outcomes, strict=True) if outcome.flagged
        )
        disclosures = (WAITING.format(document=document, changes="; ".join(waiting)), *flagged)
        return await _finish(context, Result(
            status="done", mode=MODE, gaps=gaps, disclosures=disclosures, documents=(self.document.id,),
            trace_id=run_id,
        ))
