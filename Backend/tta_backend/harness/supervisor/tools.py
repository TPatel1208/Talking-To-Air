"""The supervisor's ten tools, built for one turn.

- ``run_workflow(name, inputs)``: a runnable workflow at its latest runnable
  version. Inputs that fail the spec's checks come back with the reason; a
  second such failure for the same workflow in a turn is answered with a
  fixed message saying not to retry it.
- ``resume_run(run_id, answer)``: a waiting workflow run whose jobs the
  turn's ledger shows as ready, failed or unchecked, with no answer; or any
  run the ledger shows waiting on a question it takes an answer to, with the
  answer. Each run is resumed at most once per turn. An answer that does not
  fit comes back with the fixed reason once per run in a turn; after that the
  model is told to ask the user again.
- ``cancel_run(run_id)``: a run the ledger shows paused or waiting, finished
  as cancelled. Its provider jobs are not cancelled.
- ``read_run(run_ids)``: the saved results of up to ``MAX_READ`` of the
  conversation's runs, for what the ledger shows only in short. It runs nothing.
- ``explore(tasks)``: at most ``MAX_TASKS`` exploration tasks, run together.
- ``write_document(request)``: a document run written from the
  conversation's results. Refused when the context has no document desk or
  nothing in the conversation can be written up.
- ``revise_document(request, document_id)``: a revision of a document the
  conversation made, the latest when no id is given; its changes wait for the
  user to accept them in the document view. Refused when there is no desk or
  no such document. A turn makes at most one write_document or
  revise_document run.
- ``resolve_area``, ``search_datasets``, ``check_availability``: lookups
  through ``invoke``. A turn's lookups share one exploratory run, started on
  the first and closed with ``close`` at the end of the turn.

A workflow run or a lookup that needs a connector whose service is down
(``context.reachable``) is refused before any run starts, in fixed wording;
the connector is kept in ``unavailable`` for the answer to name. An
exploration task still runs, without the capabilities that need it, and its
result discloses the source it went without.

Every result reaches the model as ``result_view``; a lookup as the small JSON
specialists see. Refusals use fixed wording. An unexpected exception is
logged by type and the model gets a fixed internal-error message.

Tool schemas hold only keywords every provider accepts: references are
inlined, a nullable field is the field's own type, and a field that takes
several shapes has no type and says the shapes in its description.
"""
from __future__ import annotations

import asyncio
import copy
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphBubbleUp
from pydantic import ValidationError

from tta_backend.harness.capabilities.definition import Capability
from tta_backend.harness.capabilities.instruments import instrument_refusal, mentioned
from tta_backend.harness.capabilities.invoke import invoke
from tta_backend.harness.capabilities.registry import CapabilityRegistry
from tta_backend.harness.context.ledger import Ledger, LedgerOpenRun
from tta_backend.harness.knowledge import NoteCatalogue
from tta_backend.harness.models import Backoff
from tta_backend.harness.results import Mode, Result
from tta_backend.harness.results_store import ResultNotFound
from tta_backend.harness.run_context import RunContext, RunEnv, report_finished
from tta_backend.harness.specialists.explore import explore, resume_exploration
from tta_backend.harness.specialists.selection import selectable
from tta_backend.harness.specialists.task import ExploreLimits, ExploreTask
from tta_backend.harness.specialists.tools import failure_view, retry_helps, tool_schema
from tta_backend.harness.specialists.tools import result_view as capability_view
from tta_backend.harness.supervisor.answer import dumps, result_view, unavailable_wording, view_of
from tta_backend.harness.trace import FailureCategory, Run, RunClosed, RunNotFound, StepFailure, new_run_id
from tta_backend.harness.workflows.compile import NotRunnable
from tta_backend.harness.workflows.inputs import input_step_id
from tta_backend.harness.workflows.loader import UnknownWorkflow, WorkflowCatalogue
from tta_backend.harness.workflows.answers import answerable
from tta_backend.harness.workflows.runner import (
    INTERNAL_REASON,
    AnswerNotTaken,
    BadAnswer,
    EnvFactory,
    RunNotResumable,
    WorkflowRunner,
    cancel_paused,
)
from tta_backend.harness.writing.revise import start_revision
from tta_backend.harness.writing.run import DocumentRefused, resume_document, start_document

logger = logging.getLogger(__name__)

TOOL_NAMES = (
    "run_workflow", "resume_run", "cancel_run", "read_run", "explore", "write_document", "revise_document", "resolve_area",
    "search_datasets", "check_availability",
)
LOOKUPS = {
    "resolve_area": "sources.areas.resolve",
    "search_datasets": "sources.satellite.search",
    "check_availability": "sources.satellite.check_availability",
}
MAX_TASKS = 4
# Job states a waiting workflow run may be resumed in: ready collects the
# jobs, failed submits again, unknown collects them or waits again.
RESUMABLE = frozenset({"ready", "failed", "unknown"})

UNKNOWN_WORKFLOW = "There is no runnable workflow by that name; use a name from the index, or explore instead."
NOT_RUNNABLE = "That workflow cannot run: {reason}."
STOP_RETRYING = (
    "This workflow's inputs failed its checks twice in this turn. Do not run it again this turn: "
    "explore instead, or answer and ask the user for what is missing."
)
NOT_READY = (
    "Only a workflow run the session ledger shows as waiting, with its retrieval jobs not still running, "
    "can be resumed; this one cannot be resumed now."
)
ASKED_THIS_TURN = (
    "This run asked its question just now, and only the user can answer it, in their next message. "
    "Do not answer for them or call resume_run for it again this turn. Finish any other work the user asked for, "
    "then end with a short lead-in to the question."
)
ANSWER_NEEDED = (
    "This run is waiting for the user's answer to its question: call resume_run with their answer, "
    "or ask the user if they have not answered."
)
NOT_ASKING = (
    "resume_run takes an answer only for a run the session ledger shows waiting on a question; "
    "this one is not."
)
BAD_ANSWER = "{reason} Give the user's answer in that form, or ask the user."
ASK_AGAIN = (
    "That answer did not fit the question again. Do not try another answer this turn: "
    "ask the user the question again."
)
NOT_CANCELLABLE = (
    "Only a run the session ledger shows as waiting, on the user or on its data, can be cancelled; "
    "this one cannot be cancelled now."
)
MAX_READ = 12
NO_SUCH_RUN = "This conversation has no saved result for that run id; use one from the session ledger."
READ_RUNS = f"read_run takes run_ids, a list of 1 to {MAX_READ} run ids from the session ledger."
DOCUMENT_REQUEST = "write_document takes the user's request for the document, in their words."
REVISE_REQUEST = "revise_document takes the user's request for the change, in their words."
DOCUMENT_ID = (
    "revise_document's document_id is a document id from the session ledger, or left out for the latest document."
)
ONE_DOCUMENT = "A report was already started or revised this turn; answer from its result."
TOO_MANY_TASKS = f"An explore call takes 1 to {MAX_TASKS} tasks; split the work or drop a task."
SPLIT_PLACE = (
    "'{place}' is one part of a place the user joined with '+'. Pass the whole place exactly as the user "
    "wrote it; code resolves each part and asks the user about any part it cannot find."
)
_QUOTED_PLACE_CHARS = 80


GATHERING_LEFT_OUT = frozenset({"write_document", "revise_document", "cancel_run"})


def part_of_combined_place(place: str, message: str) -> bool:
    """Whether ``place`` is one side of a '+' the user wrote, such as 'NY' or
    'Wakanda' in 'NY + Wakanda': a part passed alone would skip the check
    that refuses the whole combined place when a part cannot be found."""
    words = place.split()
    if not words or "+" in place or "+" not in message:
        return False
    text = r"\s+".join(re.escape(word) for word in words)
    joined = re.compile(rf"(?<!\w){text}\s*\+|\+\s*{text}(?!\w)", re.IGNORECASE)
    return joined.search(message) is not None
BAD_TASK = "Task {number}: {problems}."
INTERNAL = "The tool stopped on an internal error. Do not retry it; answer with what you have."

RUN_WORKFLOW_DESCRIPTION = (
    "Start a workflow from the index by name; code picks its version. Give inputs in the index's input "
    "formats: a quantity from the listed ones, and dates as ISO dates or {start, end} ranges worked out from "
    "today's date in the session ledger message. Write places as the user wrote them: never expand, correct "
    "or normalise a place. An area input takes a handle from the session ledger or the place in the user's words."
)
RESUME_DESCRIPTION = (
    "Continue a run the session ledger shows as waiting, as its advice for that run says; "
    "not one whose jobs are still running. For a run waiting on a question, give the user's answer as answer; "
    "a run that asked in this turn waits for the user's next message."
)
CANCEL_DESCRIPTION = (
    "Cancel a run the session ledger shows waiting on the user or on its data, when the user says to drop it."
)
READ_RUN_DESCRIPTION = (
    "Read the saved findings, handles and interpretation of earlier runs, when the session ledger shows them only "
    "in short and the answer needs their values. Pass every run needed in one call. Runs nothing."
)
ANSWER_FIELD = (
    "Only for a run waiting on a question: the user's answer. One of the options for pick_one; a list of "
    "options for pick_many; the edited list of items for confirm_list; the user's words for text."
)
EXPLORE_DESCRIPTION = (
    f"Run 1 to {MAX_TASKS} exploration tasks in parallel, each its own exploratory run. Give each task an "
    "objective and a bundle, and any handles from the session ledger. Pass places, the variable and dates "
    "exactly as the user wrote them; do not expand, correct or normalise them, code resolves places."
)
WRITE_DOCUMENT_DESCRIPTION = (
    "Start a report written from finished results in this conversation. Code proposes an outline and asks the "
    "user to confirm or change it; no new data is retrieved, so when no result covers the request, run what it "
    "needs first and call this once those runs finish."
)
REQUEST_FIELD = "The user's request for the document, in their words, including any sections they named."
REVISE_DOCUMENT_DESCRIPTION = (
    "Change a report this conversation already wrote: rewrite, add, remove, move or rename its sections. Each "
    "change waits in the document view for the user to accept or reject. No new data is retrieved, so when the "
    "change needs results the conversation does not have, run what it needs first and call this once those runs "
    "finish."
)
REVISE_REQUEST_FIELD = "The user's request for the change, in their words, including any sections they named."
DOCUMENT_ID_FIELD = (
    "Only when the user names a document other than the latest: its id from the session ledger's documents. "
    "Left out, the latest document is revised."
)
TASK_FIELDS = {
    "objective": "What the task must establish, in one or two sentences.",
    "bundle": "analyse retrieves and computes, investigate works on existing handles, find-data learns what data exists.",
    "handles": "Handle ids from the session ledger the task may use.",
    "places": "Places exactly as the user wrote them, never expanded or corrected.",
    "variable": "The variable or pollutant as the user wrote it.",
    "dates": "The dates or period as the user wrote them.",
    "sources": (
        "For analyse: name every source the objective needs, so the task starts with their tools alone. "
        "It can add others itself; leave this out only when you cannot tell."
    ),
}
LOOKUP_NOTES = {
    "resolve_area": " Pass the place exactly as the user wrote it; the area handle it returns can be passed on.",
    "search_datasets": "",
    "check_availability": " Takes an area handle from resolve_area or the session ledger.",
}

# Keywords some providers refuse, dropped from every schema.
_DROPPED = frozenset({"$defs", "additionalProperties", "title", "discriminator", "$schema"})


# Schemas


def _shape(branch: Mapping[str, Any]) -> str:
    kind = branch.get("type")
    if kind == "string":
        return "an ISO date" if branch.get("format") == "date" else "text"
    if kind == "array":
        items = branch.get("items")
        if isinstance(items, Mapping) and items.get("type") == "string":
            return "a list of ISO dates" if items.get("format") == "date" else "a list of texts"
        return "a list of values"
    if kind == "object":
        names = ", ".join(branch.get("properties") or {})
        return f"an object with {names}" if names else "an object"
    return str(kind or "a value")


def provider_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """``schema`` with references inlined and only keywords providers accept.

    A nullable field becomes its own type, left out of ``required`` as it
    already is. A field taking several shapes loses its type and names the
    shapes in its description; the capability's own validation still checks it.
    """
    defs: Mapping[str, Any] = schema.get("$defs") or {}

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, Mapping):
            return node
        if "$ref" in node:
            target = defs[str(node["$ref"]).rsplit("/", 1)[-1]]
            return walk({**target, **{k: v for k, v in node.items() if k != "$ref"}})
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _DROPPED or (key == "default" and value is None):
                continue
            if key == "properties":
                out[key] = {name: walk(prop) for name, prop in value.items()}
            elif key == "const":
                out["enum"] = [value]
            else:
                out[key] = walk(value)
        branches = out.pop("anyOf", None) or out.pop("oneOf", None)
        if branches is None:
            return out
        real = [b for b in branches if b.get("type") != "null"]
        if len(real) == 1:
            return {**real[0], **out}
        shapes = "; ".join(_shape(b) for b in real)
        said = out.get("description", "").rstrip()
        out["description"] = f"{said} One of: {shapes}.".strip()
        return out

    flat: dict[str, Any] = walk(copy.deepcopy(dict(schema)))
    flat.pop("description", None)
    return flat


def _task_schema(capabilities: CapabilityRegistry) -> dict[str, Any]:
    schema = provider_schema(ExploreTask.model_json_schema())
    for name, said in TASK_FIELDS.items():
        schema["properties"][name]["description"] = said
    schema["properties"]["sources"]["items"] = {"type": "string", "enum": list(selectable(capabilities))}
    return schema


def tool_schemas(workflow_names: Sequence[str], capabilities: CapabilityRegistry) -> dict[str, dict[str, Any]]:
    """Each tool's argument schema; the same arguments always give the same schemas."""
    name: dict[str, Any] = {"type": "string", "description": "A workflow name from the index."}
    if workflow_names:
        name["enum"] = list(workflow_names)
    schemas: dict[str, dict[str, Any]] = {
        "run_workflow": {
            "type": "object",
            "properties": {
                "name": name,
                "inputs": {"type": "object", "description": "The workflow's inputs by name, as the index lists them."},
            },
            "required": ["name", "inputs"],
        },
        "resume_run": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "A run id from the session ledger."},
                "answer": {"description": ANSWER_FIELD},
            },
            "required": ["run_id"],
        },
        "cancel_run": {
            "type": "object",
            "properties": {"run_id": {"type": "string", "description": "A run id from the session ledger."}},
            "required": ["run_id"],
        },
        "read_run": {
            "type": "object",
            "properties": {"run_ids": {
                "type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_READ,
                "description": "Run ids from the session ledger.",
            }},
            "required": ["run_ids"],
        },
        "explore": {
            "type": "object",
            "properties": {"tasks": {"type": "array", "items": _task_schema(capabilities), "minItems": 1, "maxItems": MAX_TASKS}},
            "required": ["tasks"],
        },
        "write_document": {
            "type": "object",
            "properties": {"request": {"type": "string", "description": REQUEST_FIELD}},
            "required": ["request"],
        },
        "revise_document": {
            "type": "object",
            "properties": {
                "request": {"type": "string", "description": REVISE_REQUEST_FIELD},
                "document_id": {"type": "string", "description": DOCUMENT_ID_FIELD},
            },
            "required": ["request"],
        },
    }
    for tool, capability in LOOKUPS.items():
        schemas[tool] = provider_schema(tool_schema(capabilities.get(capability)))
    return schemas


def latest_runnable(catalogue: WorkflowCatalogue) -> dict[str, int]:
    """Each workflow with a runnable version, mapped to its latest runnable version."""
    found: dict[str, int] = {}
    for workflow in catalogue.names():
        for version in sorted(catalogue.versions(workflow), reverse=True):
            if catalogue.get(workflow, version).not_runnable_reason is None:
                found[workflow] = version
                break
    return found


# One turn's tools


def _problems(error: ValidationError) -> str:
    # Only declared field names reach the wording; an unknown key is never echoed.
    said = []
    for item in error.errors():
        head = item["loc"][0] if item["loc"] else None
        field = head if isinstance(head, str) and head in ExploreTask.model_fields else "an unexpected field"
        said.append(f"{field}: {item['msg']}")
    return "; ".join(dict.fromkeys(said))


def _refused(reason: str) -> str:
    return dumps({"status": "refused", "reason": reason})


class TurnTools:
    """The tools for one turn and what they produced: results in the order
    they came back, and the turn's lookup run."""

    def __init__(
        self,
        *,
        context: RunContext,
        build_env: EnvFactory,
        ledger: Ledger,
        runner: WorkflowRunner,
        workflows: Mapping[str, int],
        capabilities: CapabilityRegistry,
        notes: NoteCatalogue,
        schemas: Mapping[str, dict[str, Any]],
        explore_limits: ExploreLimits | None,
        backoff: Backoff,
        message: str = "",
        gathering: bool = False,
    ) -> None:
        self.context = context
        # A turn that only fetches data for the app has no write_document, revise_document or cancel_run.
        self._gathering = gathering
        # The user's message this turn, which places passed to the tools are checked against.
        self._message = message
        self._build_env = build_env
        self._ledger = ledger
        self._runner = runner
        self._workflows = workflows
        self._capabilities = capabilities
        self._notes = notes
        self._schemas = schemas
        self._explore_limits = explore_limits
        self._backoff = backoff
        self.results: list[Result] = []
        # Results of earlier runs read back this turn; not results of the turn.
        self.recalled: list[Result] = []
        # How often the model tried to answer a question asked this turn, which only the user can.
        self.self_answers = 0
        # Every run the turn's tools made, a refused input failure's included, in order.
        self.run_ids: list[str] = []
        # Connectors whose service was down when work needing them was refused, in order.
        self.unavailable: list[str] = []
        self._input_failures: Counter[str] = Counter()
        self._resumed: set[str] = set()
        # Answers that did not fit, by run, this turn.
        self._bad_answers: Counter[str] = Counter()
        self._document_started = False
        self._lookup_env: RunEnv | None = None
        self._lookup_lock = asyncio.Lock()
        self.lookup_handles: list[str] = []
        self.lookup_disclosures: list[str] = []

    @property
    def lookup_run_id(self) -> str | None:
        return None if self._lookup_env is None else self._lookup_env.run_id

    def tools(self) -> list[BaseTool]:
        bodies: dict[str, Callable[..., Awaitable[str]]] = {
            "run_workflow": self.run_workflow,
            "resume_run": self.resume_run,
            "cancel_run": self.cancel_run,
            "read_run": self.read_run,
            "explore": self.explore,
            "write_document": self.write_document,
            "revise_document": self.revise_document,
        }
        descriptions = {
            "run_workflow": RUN_WORKFLOW_DESCRIPTION,
            "resume_run": RESUME_DESCRIPTION,
            "cancel_run": CANCEL_DESCRIPTION,
            "read_run": READ_RUN_DESCRIPTION,
            "explore": EXPLORE_DESCRIPTION,
            "write_document": WRITE_DOCUMENT_DESCRIPTION,
            "revise_document": REVISE_DOCUMENT_DESCRIPTION,
        }
        for tool, name in LOOKUPS.items():
            capability = self._capabilities.get(name)
            bodies[tool] = self._lookup(capability)
            descriptions[tool] = capability.description + LOOKUP_NOTES[tool]
        return [
            StructuredTool.from_function(
                coroutine=self._guarded(tool, bodies[tool]),
                name=tool,
                description=descriptions[tool],
                args_schema=self._schemas[tool],
            )
            for tool in TOOL_NAMES
            if not (self._gathering and tool in GATHERING_LEFT_OUT)
        ]

    def _guarded(self, tool: str, body: Callable[..., Awaitable[str]]) -> Callable[..., Awaitable[str]]:
        async def run(**args: Any) -> str:
            try:
                return await body(**args)
            except (asyncio.CancelledError, GraphBubbleUp):
                raise
            except Exception as exc:
                # The type name only: an exception's text can carry values or secrets.
                logger.error("supervisor tool %s hit an internal error: %s", tool, type(exc).__name__)
                return _refused(INTERNAL)

        return run

    # run_workflow and resume_run

    async def _input_failure(self, result: Result) -> bool:
        """Whether the run ended on its inputs before any step ran: a bad
        input, or required inputs missing."""
        if result.status == "needs_input":
            return result.question is not None and result.question.get("kind") == "inputs"
        if result.status != "failed" or result.reason == INTERNAL_REASON:
            return False
        entries = await self.context.storage.traces.entries(self.context.identity.user_id, result.trace_id)
        if any(not (entry.step or "").startswith(input_step_id("")) for entry in entries):
            return False
        failed = [entry for entry in entries if entry.status == "failed"]
        return all(entry.failure_category == FailureCategory.BAD_INPUT for entry in failed)

    def _produced(self, result: Result) -> None:
        self.results.append(result)
        self.run_ids.append(result.trace_id)

    def _split(self, places: Sequence[Any]) -> str | None:
        """The refusal for the first place that is one part of a combined place, or None."""
        for place in places:
            if isinstance(place, str) and part_of_combined_place(place, self._message):
                quoted = " ".join(place.split())[:_QUOTED_PLACE_CHARS]
                return SPLIT_PLACE.format(place=quoted)
        return None

    def _down(self, needed: Iterable[str | None]) -> str | None:
        """The refusal when a connector in ``needed`` is unreachable, or None; the connector is noted."""
        down = sorted({c for c in needed if c is not None and not self.context.reachable(c)})
        if not down:
            return None
        self.unavailable.extend(c for c in down if c not in self.unavailable)
        return _refused(" ".join(unavailable_wording(c) for c in down))

    def _input_refusal(self, name: str, reason: str) -> str:
        self._input_failures[name] += 1
        return _refused(STOP_RETRYING if self._input_failures[name] >= 2 else reason)

    async def run_workflow(self, name: Any = None, inputs: Any = None, **extra: Any) -> str:
        if not isinstance(name, str) or name not in self._workflows:
            return _refused(UNKNOWN_WORKFLOW)
        if self._input_failures[name] >= 2:
            return _refused(STOP_RETRYING)
        if inputs is None:
            inputs = {}
        if not isinstance(inputs, Mapping) or extra:
            return self._input_refusal(name, "inputs is an object of the workflow's inputs by name.")
        spec = self._runner.spec(name, self._workflows[name])
        down = self._down(spec.required_connectors(self._capabilities, inputs))
        if down is not None:
            return down
        split = self._split([inputs.get(key) for key, declared in spec.inputs.items() if declared.type == "area"])
        if split is not None:
            return self._input_refusal(name, split)
        if "named" in spec.inputs:
            unnamed = instrument_refusal(inputs.get("named"), inputs.get("quantity"), self._message)
            if unnamed is not None:
                return self._input_refusal(name, unnamed)
        try:
            result = await self._runner.start(self.context, self._build_env, name, self._workflows[name], inputs)
        except UnknownWorkflow:
            return self._input_refusal(name, UNKNOWN_WORKFLOW)
        except NotRunnable as refused:
            return self._input_refusal(name, NOT_RUNNABLE.format(reason=refused.reason))
        if await self._input_failure(result):
            self.run_ids.append(result.trace_id)
            return self._input_refusal(name, result.reason or UNKNOWN_WORKFLOW)
        self._produced(result)
        return result_view(result)

    async def resume_run(self, run_id: Any = None, answer: Any = None, **extra: Any) -> str:
        open_run = next((run for run in self._ledger.open_runs if run.run_id == run_id), None)
        if any(r.trace_id == run_id and r.status == "needs_input" for r in self.results):
            self.self_answers += 1
            return _refused(ASKED_THIS_TURN)
        if extra or open_run is None or open_run.run_id in self._resumed:
            return _refused(NOT_READY)
        if open_run.status == "needs_input" and answerable(open_run.question, open_run.run_id):
            return await self._answer(open_run, answer)
        if not (open_run.workflow or open_run.document):
            return _refused(NOT_READY)
        if answer is not None:
            return _refused(NOT_ASKING)
        if open_run.status != "waiting" or open_run.job_state not in RESUMABLE:
            return _refused(NOT_READY)
        self._resumed.add(open_run.run_id)
        env = await self._build_env(self.context, open_run.run_id)
        try:
            result = await self._runner.resume(env)
        except (RunNotResumable, RunNotFound, AnswerNotTaken):
            return _refused(NOT_READY)
        self._produced(result)
        return result_view(result)

    async def _answer(self, open_run: LedgerOpenRun, answer: Any) -> str:
        """Resume a run waiting on a question with the model's reading of the user's answer, checked in code."""
        run_id = open_run.run_id
        if answer is None:
            return _refused(ANSWER_NEEDED)
        if self._bad_answers[run_id] >= 2:
            return _refused(ASK_AGAIN)
        try:
            if open_run.document:
                result = await resume_document(self.context, self._build_env, run_id, answer, backoff=self._backoff)
            elif not open_run.workflow:
                result = await resume_exploration(
                    self.context, self._build_env, run_id, answer, registry=self._capabilities, notes=self._notes,
                    limits=self._explore_limits, backoff=self._backoff,
                )
            else:
                result = await self._runner.resume(await self._build_env(self.context, run_id), answer)
        except BadAnswer as bad:
            self._bad_answers[run_id] += 1
            return _refused(ASK_AGAIN if self._bad_answers[run_id] >= 2 else BAD_ANSWER.format(reason=bad.reason))
        except AnswerNotTaken as refused:
            return _refused(refused.reason)
        except (RunNotResumable, RunNotFound):
            return _refused(NOT_READY)
        self._resumed.add(run_id)
        self._produced(result)
        return result_view(result)

    def answered(self, result: Result) -> None:
        """A run the app's question control resumed in code before the model ran: it is one of
        the turn's results and is not resumed again this turn."""
        self._resumed.add(result.trace_id)
        self._produced(result)

    async def cancel_run(self, run_id: Any = None, **extra: Any) -> str:
        open_run = next((run for run in self._ledger.open_runs if run.run_id == run_id), None)
        if extra or open_run is None or open_run.status not in ("needs_input", "waiting"):
            return _refused(NOT_CANCELLABLE)
        try:
            run = await self.context.storage.traces.get_run(self.context.identity.user_id, open_run.run_id)
            result = await cancel_paused(self.context, self._runner, self._build_env, run)
        except (RunNotResumable, RunNotFound, RunClosed):
            return _refused(NOT_CANCELLABLE)
        self._resumed.add(open_run.run_id)
        self._produced(result)
        return result_view(result)

    async def read_run(self, run_ids: Any = None, **extra: Any) -> str:
        if (
            extra or not isinstance(run_ids, list) or not 1 <= len(run_ids) <= MAX_READ
            or not all(isinstance(run_id, str) for run_id in run_ids)
        ):
            return _refused(READ_RUNS)
        views = []
        for run_id in dict.fromkeys(run_ids):
            result = await self._saved(run_id)
            if result is None:
                views.append({"run_id": run_id, "status": "refused", "reason": NO_SUCH_RUN})
                continue
            if all(known.trace_id != run_id for known in (*self.results, *self.recalled)):
                self.recalled.append(result)
            views.append(self._recalled_view(result))
        return dumps({"results": views})

    async def _saved(self, run_id: str) -> Result | None:
        """The saved result of a run of this conversation, or None."""
        identity, storage = self.context.identity, self.context.storage
        try:
            run = await storage.traces.get_run(identity.user_id, run_id)
            if run.conversation_id != identity.conversation_id:
                return None
            return await storage.results.get(identity.user_id, run_id)
        except (RunNotFound, ResultNotFound):
            return None

    def _recalled_view(self, result: Result) -> dict[str, Any]:
        """A result as the model sees it, with what the ledger knows of each handle beside its id."""
        known: dict[str, dict[str, Any]] = {
            handle.id: {
                "id": handle.id, "kind": handle.kind, "summary": handle.summary,
                **({"evicted": True} if handle.evicted else {}),
            }
            for handle in self._ledger.handles if handle.known
        }
        known.update({area.handle: {"id": area.handle, "kind": "area", "summary": area.name} for area in self._ledger.areas})
        view = view_of(result)
        if "handles" in view:
            view["handles"] = [known.get(handle, {"id": handle}) for handle in view["handles"]]
        return view

    # write_document and revise_document

    async def write_document(self, request: Any = None, **extra: Any) -> str:
        if extra or not isinstance(request, str) or not request.strip():
            return _refused(DOCUMENT_REQUEST)
        if self._document_started:
            return _refused(ONE_DOCUMENT)
        try:
            result = await start_document(self.context, self._build_env, request, backoff=self._backoff)
        except DocumentRefused as refused:
            return _refused(refused.reason)
        self._document_started = True
        self._produced(result)
        return result_view(result)

    async def revise_document(self, request: Any = None, document_id: Any = None, **extra: Any) -> str:
        if extra or not isinstance(request, str) or not request.strip():
            return _refused(REVISE_REQUEST)
        if isinstance(document_id, str) and not document_id.strip():
            document_id = None
        if document_id is not None and not isinstance(document_id, str):
            return _refused(DOCUMENT_ID)
        if self._document_started:
            return _refused(ONE_DOCUMENT)
        try:
            result = await start_revision(
                self.context, self._build_env, request, document_id.strip() if document_id else None,
                backoff=self._backoff,
            )
        except DocumentRefused as refused:
            return _refused(refused.reason)
        self._document_started = True
        self._produced(result)
        return result_view(result)

    # explore

    async def explore(self, tasks: Any = None, **extra: Any) -> str:
        if extra or not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_TASKS:
            return _refused(TOO_MANY_TASKS)
        checked: list[ExploreTask] = []
        problems: list[str] = []
        for number, raw in enumerate(tasks, 1):
            try:
                checked.append(ExploreTask.model_validate(raw))
            except ValidationError as error:
                problems.append(BAD_TASK.format(number=number, problems=_problems(error)))
        if problems:
            return _refused(" ".join(problems) + " Nothing was run.")
        split = self._split([place for task in checked for place in task.places])
        if split is not None:
            return _refused(split + " Nothing was run.")
        results = await explore(
            self.context, self._build_env, checked, registry=self._capabilities, notes=self._notes,
            limits=self._explore_limits, backoff=self._backoff, instruments=mentioned(self._message),
        )
        for result in results:
            self._produced(result)
        return dumps({"results": [view_of(result) for result in results]})

    # Lookups

    async def lookup_env(self) -> RunEnv:
        """The turn's lookup run, started on first use with mode exploratory."""
        async with self._lookup_lock:
            if self._lookup_env is None:
                identity = self.context.identity
                run_id = new_run_id()
                await self.context.storage.traces.start_run(Run(
                    id=run_id, user_id=identity.user_id, conversation_id=identity.conversation_id,
                    mode=Mode.exploratory(), started=self.context.clock.now(),
                ))
                self._lookup_env = await self._build_env(self.context, run_id)
            return self._lookup_env

    def _lookup(self, capability: Capability[Any]) -> Callable[..., Awaitable[str]]:
        async def run(**params: Any) -> str:
            split = self._split([params.get("place")])
            if split is not None:
                return _refused(split)
            down = self._down([capability.connector] if capability.connector_required else [])
            if down is not None:
                return down
            env = await self.lookup_env()
            try:
                result = await invoke(env, capability, params)
            except StepFailure as failure:
                return dumps(failure_view(failure, retry_helps(capability, failure.category)))
            if result.handle is not None and result.handle not in self.lookup_handles:
                self.lookup_handles.append(result.handle)
            self.lookup_disclosures.extend(d for d in result.disclosures if d not in self.lookup_disclosures)
            view = capability_view(result)
            if result.question is not None:
                # The supervisor asks the user itself, so it is shown the question.
                view["question"] = result.question.model_dump(mode="json")
            return dumps(view)

        return run

    def lookup_result(self) -> Result | None:
        """The lookup run's result, once the run is started."""
        if self._lookup_env is None:
            return None
        return Result(
            status="done", mode=Mode.exploratory(), handles=tuple(self.lookup_handles),
            disclosures=tuple(self.lookup_disclosures), trace_id=self._lookup_env.run_id,
        )

    async def close(self) -> Result | None:
        """Save the lookup run's result, then finish the run as done. Failures
        are logged, never raised, so the turn's answer is kept."""
        result = self.lookup_result()
        if result is None:
            return None
        user_id = self.context.identity.user_id
        try:
            await self.context.storage.results.put(user_id, result)
        except Exception as exc:
            logger.error("the result of lookup run %s could not be saved: %s", result.trace_id, type(exc).__name__)
        try:
            await self.context.storage.traces.finish_run(user_id, result.trace_id, "done", self.context.clock.now())
        except Exception as exc:
            logger.error("lookup run %s could not be finished: %s", result.trace_id, type(exc).__name__)
        report_finished(self.context.events, result.trace_id, result.status)
        return result
