"""The supervisor: one agent per conversation that reads the ledger, delegates and writes the answer.

A host builds one ``Supervisor`` at startup and calls ``turn`` per message.
Each turn:

0. cancels the conversation's runs left paused past their expiry and, when
   the message came with an answer from the app's question control, or a
   request to continue a run whose retrieval jobs are finished,
   checks it and resumes its run in code, before any model call. The model
   then finds the message followed by a ``resume_run`` call that already
   finished, with its result, so it writes only the prose. An answer or
   continue that does not fit is answered without a model call: the fixed
   reason, then the question again when the run still waits on one;
1. checks the jobs waiting runs are on and builds the session ledger, rendered once;
2. runs the agent on the message. Its checkpoint thread is
   ``supervisor/{user}/{conversation}``, so no two users share one. The
   ledger is put just before the newest user message on every model call
   and never written to the checkpoint;
3. streams a preview through ``events.text`` when the host has it: the
   model's text line by line as it is produced, the sources line before the
   first line that comes once a result exists, then code's parts in one
   final chunk. Narration before a tool call may stream too;
4. builds ``Turn.text`` from the sources line of all the turn's results,
   the prose of the final model message (the one that calls no tool) and
   code's parts. Narration is never part of it.

Middleware, outermost first::

    [state keeper, *resilience_middleware(choice), blank answers, meter, guard, unfinished calls, ledger]

The guard counts one model call per model turn. The last call the limit
allows, any call once the tool-call limit is spent, and any call after the
model tried twice to answer a question only the user can, is made with
tool_choice "none"; further tool calls are refused. It sits inside retry and
fallback, so the error it records last is the one that leaves the agent
when every model failed. Blank answers asks the model once more, in the
request only, when it answered with neither text nor a tool call; a turn
still without prose says so in fixed wording. Unfinished calls answers, in the request only, a
tool call an interrupted turn left without a result.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    hook_config,
)
from langchain.agents.middleware.types import ExtendedModelResponse, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from tta_backend.harness.capabilities.registry import CapabilityRegistry
from tta_backend.harness.context.ledger import Ledger, build_ledger, render_ledger
from tta_backend.harness.specialists.explore import resume_exploration
from tta_backend.harness.specialists.prompt import date_preamble
from tta_backend.harness.jobs import JobState, check_waiting
from tta_backend.harness.knowledge import NoteCatalogue
from tta_backend.harness.models import (
    CACHE_BOUNDARY,
    DEFAULT_BACKOFF,
    Backoff,
    ModelChoice,
    Models,
    UsageMeter,
    resilience_middleware,
    system_message,
)
from tta_backend.harness.results import Result
from tta_backend.harness.run_context import NO_MODEL_REASON, EarthdataSession, Identity, RunContext
from tta_backend.harness.specialists.task import ExploreLimits
from tta_backend.harness.supervisor.answer import (
    ProseCleaner,
    appended,
    clean_prose,
    data_sources,
    findings_text,
    result_view,
    sources_line,
    unmatched_numbers,
)
from tta_backend.harness.supervisor.index import supervisor_index
from tta_backend.harness.supervisor.prompt import supervisor_prompt
from tta_backend.harness.supervisor.state import SUMMARY_SOURCE, StateKeeper
from tta_backend.harness.supervisor.tools import TurnTools, latest_runnable, tool_schemas
from tta_backend.harness.trace import RunNotFound
from tta_backend.harness.workflows.loader import WorkflowCatalogue
from tta_backend.harness.workflows.runner import (
    AnswerNotTaken,
    BadAnswer,
    EnvFactory,
    RunNotResumable,
    WorkflowRunner,
    cancel_paused,
    expire_paused,
)
from tta_backend.harness.writing.evidence import is_document_run
from tta_backend.harness.writing.run import resume_document
from tta_backend.infrastructure.llm_usage import llm_step

logger = logging.getLogger(__name__)

AGENT_NAME = "supervisor"
# Marks the injected ledger message, which is never part of the saved state.
LEDGER_SOURCE = "ledger"
NUDGE_SOURCE = "blank_answer"
# Tries at answering a question only the user can, after which the turn gets no more tools.
MAX_SELF_ANSWERS = 2
# The trace step of the numbers check, an ``agent`` entry on the turn's lookup run.
NUMBERS_STEP = "supervisor.numbers_check"

LIMIT_WORDING = "This answer stopped at the limit of {limit} model calls for one turn; it reports only what had finished."
FAILED_WORDING = "The language model could not be reached, so this answer was not finished; what had already run is kept."
INTERNAL_WORDING = "The answer stopped on an internal error; what had already run is kept."
BLANK_WORDING = "No answer was written for this message. Send it again, or ask it another way."
BLANK_WITH_FINDINGS = (
    "The model wrote no answer for this message. This is what its steps found, which may not cover everything you asked:"
)
WRITE_NOW = "Your last reply was empty. Write the answer to the user's message now, saying plainly what could not be done."
UNFINISHED_CALL = "This call did not finish."
TOOL_LIMIT = "The limit of {limit} tool calls for this turn is reached, so this call was not run. Answer from what you have."
# An answer from the app's question control for a question no longer waiting.
ANSWER_GONE = "That question is no longer waiting for an answer, so nothing was resumed."
# A continue from the app for a run that is not waiting on a retrieval, or whose jobs are not finished.
CONTINUE_GONE = "That run is not waiting on a retrieval, so nothing was resumed."
CONTINUE_UNCHECKED = (
    "The status of that run's retrieval could not be checked just now, so it was not continued; try again shortly."
)
CONTINUE_NOT_READY = "The retrieval that run waits on is not finished yet, so it was not continued."
APP_ANSWER_CALL = "resume_run"

# The most follow-ups a turn suggests, after merging its results' in order.
MAX_FOLLOWUPS = 3

TurnStatus = Literal["answered", "limit", "failed"]


@dataclass(frozen=True, kw_only=True)
class SupervisorLimits:
    """Per-turn budgets and the history sizes past which context is cut down."""

    model_calls: int = 6
    tool_calls: int = 8
    # Nothing else edits older messages: any change to them makes the prompt cache miss from there on.
    # Sizes of the saved messages alone. The gap between the two is what the
    # conversation can grow by before older messages are replaced again, which
    # resets the prompt cache.
    summarise_above_tokens: int = 20_000
    keep_tokens: int = 6_000

    def __post_init__(self) -> None:
        if self.model_calls < 1 or self.tool_calls < 1:
            raise ValueError("model_calls and tool_calls are at least 1")
        if min(self.summarise_above_tokens, self.keep_tokens) < 1:
            raise ValueError("token thresholds and keep_tokens are at least 1")
        if self.keep_tokens >= self.summarise_above_tokens:
            raise ValueError("keep_tokens is below summarise_above_tokens")


@dataclass(frozen=True, kw_only=True)
class Turn:
    """One turn as the user sees it, with what it produced and what it used."""

    # Prose and the code-appended parts, as the user sees them.
    text: str
    # Every result the turn's tools produced, in the order they came back.
    results: tuple[Result, ...]
    # Those results' runs, then the turn's lookup run, if any.
    run_ids: tuple[str, ...]
    # Results of earlier runs the model read back, which the turn did not produce.
    recalled: tuple[Result, ...] = ()
    followups: tuple[str, ...]
    # Connectors whose service was down when work needing them was refused.
    unavailable: tuple[str, ...] = ()
    # The first needs_input question, if any.
    question: dict[str, Any] | None
    # For a question with options: run_id, prompt and options for the app's picker, and the
    # question's step, kind and text when the run waits on it.
    variable_choice: dict[str, Any] | None
    status: TurnStatus
    model_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int


@dataclass(frozen=True, kw_only=True)
class AppAnswer:
    """An answer the app's question control sent with the message: the run and step it answers and the value."""

    run_id: str
    step: str
    value: Any


def asked_question(results: Sequence[Result]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The first needs_input question among ``results``, and the picker's view of it when it has options."""
    asking = next((r for r in results if r.status == "needs_input" and r.question), None)
    if asking is None or asking.question is None:
        return None, None
    question = asking.question
    options = question.get("options")
    if not isinstance(options, list) or not options:
        return question, None
    choice: dict[str, Any] = {"run_id": asking.trace_id, "prompt": question.get("prompt"), "options": list(options)}
    for name in ("step", "kind", "question"):
        if name in question:
            choice[name] = question[name]
    return question, choice


@dataclass(frozen=True, kw_only=True)
class ResumeRequest:
    """A request from the app to continue the waiting run ``run_id`` once its retrieval jobs are finished."""

    run_id: str


def answered_call(answer: AppAnswer | ResumeRequest, result: Result) -> list[AnyMessage]:
    """The ``resume_run`` call a request from the app made in code, and its result, as the model sees them."""
    call_id = f"app_answer_{uuid.uuid4().hex[:16]}"
    args = {"run_id": answer.run_id}
    if isinstance(answer, AppAnswer):
        args["answer"] = answer.value
    call = {"name": APP_ANSWER_CALL, "args": args, "id": call_id, "type": "tool_call"}
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=result_view(result), tool_call_id=call_id, name=APP_ANSWER_CALL),
    ]


def thread_id(identity: Identity) -> str:
    """The checkpoint thread of a user's conversation; the parts are escaped so two users never meet."""
    return f"supervisor/{quote(identity.user_id, safe='')}/{quote(identity.conversation_id, safe='')}"


# Middleware


def turn_context(context: RunContext, ledger: Ledger) -> str:
    """The per-turn message: today's date, which relative dates in workflow
    inputs are worked out from, then the ledger. It sits after the cached prefix."""
    return f"{date_preamble(context.clock.today())}\n\n{render_ledger(ledger)}"


# Human messages the app wrote, not the user.
_NOT_THE_USER = frozenset({SUMMARY_SOURCE, NUDGE_SOURCE})


def _with_ledger(messages: Sequence[AnyMessage], ledger: HumanMessage) -> list[AnyMessage]:
    """``messages`` with ``ledger`` just before the newest user message."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage) and message.additional_kwargs.get("lc_source") not in _NOT_THE_USER:
            return [*messages[:index], ledger, *messages[index:]]
    return [*messages, ledger]


class LedgerMiddleware(AgentMiddleware[Any, Any, Any]):
    """Puts the rendered ledger before the newest user message of each model
    call. It changes only the request, so the saved state never holds it, and
    marks where the part of the prompt that stays the same between turns ends."""

    def __init__(self, rendered: str) -> None:
        super().__init__()
        self._message = HumanMessage(content=rendered, additional_kwargs={"lc_source": LEDGER_SOURCE, CACHE_BOUNDARY: True})

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        return handler(request.override(messages=_with_ledger(request.messages, self._message)))

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ) -> ModelResponse[Any]:
        return await handler(request.override(messages=_with_ledger(request.messages, self._message)))


def _answer_only(message: Any) -> Any:
    if not isinstance(message, AIMessage) or not message.tool_calls:
        return message
    content = message.content
    if isinstance(content, list):
        content = [block for block in content if not (isinstance(block, dict) and block.get("type") == "tool_use")]
    return message.model_copy(update={"tool_calls": [], "invalid_tool_calls": [], "content": content})


def _without_tool_calls(response: Any) -> Any:
    if isinstance(response, ExtendedModelResponse):
        return ExtendedModelResponse(
            model_response=_without_tool_calls(response.model_response), command=response.command
        )
    if isinstance(response, ModelResponse):
        return ModelResponse(
            result=[_answer_only(m) for m in response.result], structured_response=response.structured_response
        )
    if isinstance(response, AIMessage):
        return _answer_only(response)
    return response


class TurnGuard(AgentMiddleware[Any, Any, Any]):
    """The turn's model-call and tool-call limits; build one per turn.

    The last model call the limit allows, and any call once the tool calls
    are spent, is made with tool_choice "none" and answered from its text
    alone, and so is any call once ``answer_now`` says so. ``limited`` is set
    when the last allowed call still wanted tools.
    """

    def __init__(self, limits: SupervisorLimits, answer_now: Callable[[], bool] = lambda: False) -> None:
        super().__init__()
        self._limits = limits
        self._answer_now = answer_now
        self.model_turns = 0
        self.tool_calls = 0
        self.limited = False
        self.last_model_error: BaseException | None = None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self.model_turns >= self._limits.model_calls:
            self.limited = True
            return {"jump_to": "end"}
        self.model_turns += 1
        return None

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ) -> ModelResponse[Any]:
        last_call = self.model_turns >= self._limits.model_calls
        answer_now = last_call or self.tool_calls >= self._limits.tool_calls or self._answer_now()
        if answer_now:
            request = request.override(tool_choice="none")
        try:
            response = await handler(request)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            self.last_model_error = exc
            raise
        if not answer_now:
            return response
        if last_call and _wants_tools(response):
            self.limited = True
        # A model that calls tools anyway is answered from its text alone.
        return _without_tool_calls(response)  # type: ignore[no-any-return]

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        if self.tool_calls >= self._limits.tool_calls:
            call = request.tool_call
            return ToolMessage(
                content=TOOL_LIMIT.format(limit=self._limits.tool_calls), tool_call_id=call["id"], name=call["name"],
            )
        self.tool_calls += 1
        return await handler(request)


def _response_messages(response: Any) -> list[Any]:
    if isinstance(response, ExtendedModelResponse):
        response = response.model_response
    return list(response.result) if isinstance(response, ModelResponse) else [response]


def _wants_tools(response: Any) -> bool:
    return any(isinstance(m, AIMessage) and m.tool_calls for m in _response_messages(response))


def _blank(response: Any) -> bool:
    return not any(isinstance(m, AIMessage) and (m.tool_calls or m.text.strip()) for m in _response_messages(response))


class BlankAnswers(AgentMiddleware[Any, Any, Any]):
    """Asks the model once more when it answered with neither text nor a tool call,
    unless the turn is at its model-call limit."""

    def __init__(self, guard: TurnGuard, limit: int) -> None:
        super().__init__()
        self._guard = guard
        self._limit = limit

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ) -> ModelResponse[Any]:
        response = await handler(request)
        if self._guard.model_turns >= self._limit or not _blank(response):
            return response
        self._guard.model_turns += 1
        logger.warning("the supervisor model answered with nothing; asking once more")
        nudge = HumanMessage(content=WRITE_NOW, additional_kwargs={"lc_source": NUDGE_SOURCE})
        return await handler(request.override(messages=[*request.messages, nudge]))


def _answered(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """``messages`` with a fixed-wording result after each tool call that has none."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    out: list[AnyMessage] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        out.append(message)
        index += 1
        if not isinstance(message, AIMessage) or not message.tool_calls:
            continue
        missing = [call for call in message.tool_calls if call.get("id") not in answered]
        if not missing:
            continue
        # After the results the call did get, so each call's results stay together.
        while index < len(messages) and isinstance(messages[index], ToolMessage):
            out.append(messages[index])
            index += 1
        out.extend(
            ToolMessage(content=UNFINISHED_CALL, tool_call_id=str(call.get("id")), name=call.get("name"))
            for call in missing
        )
    return out


class UnfinishedCalls(AgentMiddleware[Any, Any, Any]):
    """Answers, in the request only, any tool call a cancelled or failed turn
    left without a result, since providers refuse such a history. The saved
    state keeps the call as it was."""

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        return handler(request.override(messages=_answered(request.messages)))

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ) -> ModelResponse[Any]:
        return await handler(request.override(messages=_answered(request.messages)))


# Streaming the answer


def _from_supervisor_model(chunk: Any, metadata: dict[str, Any]) -> bool:
    """Whether a streamed message is the supervisor's own model output, not a nested agent's."""
    return (
        isinstance(chunk, AIMessage)
        and metadata.get("langgraph_node") == "model"
        and metadata.get("lc_agent_name") == AGENT_NAME
        and "|" not in str(metadata.get("langgraph_checkpoint_ns") or "")
    )


class _Message:
    def __init__(self) -> None:
        self.buffer = ""
        self.tools = False
        self.emitted = False


class AnswerStream:
    """Writes the answer through ``events.text`` as it is produced.

    The model's text goes out a line at a time, cleaned by ``ProseCleaner``;
    a message stops going out once a tool call shows up in it, so narration
    before a tool call may already have gone. The sources line goes just
    before the first prose line that comes once a result exists. ``finish``
    sends the sources line if it has not gone, then code's parts, as one chunk.

    What streams is a preview: the turn's text is built from its final
    message alone, by ``turn_text``.
    """

    def __init__(
        self, context: RunContext, sources: Callable[[], Awaitable[list[str]]], has_results: Callable[[], bool]
    ) -> None:
        self.chunks: list[str] = []
        self._context = context
        self._sources = sources
        self._has_results = has_results
        self._cleaner = ProseCleaner()
        self._opened = False
        self._messages: dict[tuple[Any, str], _Message] = {}
        self._current: tuple[Any, str] | None = None
        self._count = 0

    def _emit(self, content: str) -> None:
        self.chunks.append(content)
        write = getattr(self._context.events, "text", None)
        if callable(write):
            try:
                write(content)
            except Exception as exc:
                logger.warning("the host could not take streamed text: %s", type(exc).__name__)

    async def _open(self) -> bool:
        """Sends the sources line once; whether it was sent now."""
        if self._opened:
            return False
        self._opened = True
        line = sources_line(await self._sources())
        if line is None:
            return False
        self._emit(("\n\n" if self.chunks else "") + line)
        return True

    async def _line(self, message: _Message, line: str) -> None:
        out = self._cleaner.line(line)
        if not out:
            return
        if self._has_results() and await self._open():
            # The prose after the sources line starts a new paragraph.
            out = "\n\n" + out.lstrip("\n")
        message.emitted = True
        self._emit(out)

    async def _flush(self, key: tuple[Any, str] | None) -> None:
        message = self._messages.get(key) if key is not None else None
        if message is None or message.tools or not message.buffer:
            return
        line, message.buffer = message.buffer, ""
        await self._line(message, line)

    async def feed(self, chunk: AIMessage, metadata: dict[str, Any]) -> None:
        # Keyed by graph step as well as id, so no two steps' messages merge;
        # a chunk without an id continues the message in hand of its step.
        step = metadata.get("langgraph_step")
        if chunk.id is None and self._current is not None and self._current[0] == step:
            key = self._current
        else:
            key = (step, chunk.id or f"unnamed-{self._count}")
        if key != self._current:
            if self._current is not None and self._current[0] == step and step is not None:
                # A new message in the same model step: the one in hand was an attempt that failed.
                self._messages[self._current].buffer = ""
            else:
                await self._flush(self._current)
            self._current = key
            self._count += 1
            self._cleaner.paragraph()
        message = self._messages.setdefault(key, _Message())
        if chunk.tool_calls or getattr(chunk, "tool_call_chunks", None):
            message.tools, message.buffer = True, ""
        if message.tools:
            return
        message.buffer += chunk.text
        while "\n" in message.buffer:
            line, message.buffer = message.buffer.split("\n", 1)
            await self._line(message, line)

    async def end(self) -> None:
        """The stream has ended: the last message's final line goes out."""
        await self._flush(self._current)
        self._current = None

    async def ensure(self, final: AIMessage) -> None:
        """Sends the final answer when the stream did not, as when its tool calls were dropped."""
        if any(key[1] == final.id and message.emitted for key, message in self._messages.items()):
            return
        message = _Message()
        self._cleaner.paragraph()
        for line in final.text.split("\n"):
            await self._line(message, line)

    async def finish(self, tail: str) -> None:
        await self._open()
        if tail:
            self._emit(("\n\n" if self.chunks else "") + tail)


def final_message(messages: Sequence[AnyMessage]) -> AIMessage | None:
    """The turn's answer: the last message, when it is the model's, calls no tool and follows the user's message."""
    if not messages:
        return None
    last = messages[-1]
    if not isinstance(last, AIMessage) or last.tool_calls:
        return None
    newest = max(
        (i for i, m in enumerate(messages)
         if isinstance(m, HumanMessage) and m.additional_kwargs.get("lc_source") != SUMMARY_SOURCE),
        default=-1,
    )
    return last if newest < len(messages) - 1 else None


def turn_text(
    sources: Sequence[str], prose: str, wording: str | None, results: Sequence[Result],
    unavailable: Sequence[str] = (),
) -> str:
    """The turn as the user sees it: the sources line, the final message's prose, then code's parts."""
    parts = (sources_line(sources), clean_prose(prose), wording, appended(results, unavailable))
    return "\n\n".join(part for part in parts if part)


# The supervisor


class Supervisor:
    """Builds and runs the supervisor agent for each turn; one is shared by every request."""

    def __init__(
        self,
        *,
        capabilities: CapabilityRegistry,
        catalogue: WorkflowCatalogue,
        runner: WorkflowRunner,
        notes: NoteCatalogue,
        checkpointer: BaseCheckpointSaver[Any],
        models: Models,
        limits: SupervisorLimits | None = None,
        explore_limits: ExploreLimits | None = None,
        backoff: Backoff = DEFAULT_BACKOFF,
    ) -> None:
        self._capabilities = capabilities
        self._runner = runner
        self._notes = notes
        self._checkpointer = checkpointer
        self._models = models
        self._limits = limits or SupervisorLimits()
        self._explore_limits = explore_limits
        self._backoff = backoff
        self._workflows = latest_runnable(catalogue)
        # Built once, so the cached prefix is the same on every call.
        self._prompt = supervisor_prompt(supervisor_index(catalogue, capabilities))
        self._schemas = tool_schemas(sorted(self._workflows), capabilities)

    @property
    def prompt(self) -> str:
        return self._prompt

    def config(self, identity: Identity, thread: str | None = None) -> RunnableConfig:
        # Each model turn passes a few graph steps; this leaves room for every one the limits allow.
        key = thread_id(identity) if thread is None else f"{thread_id(identity)}/{quote(thread, safe='')}"
        return {
            "configurable": {"thread_id": key},
            "recursion_limit": 10 * (self._limits.model_calls + 2),
        }

    def _agent(self, choice: ModelChoice, tools: TurnTools, guard: TurnGuard, meter: UsageMeter, ledger: str) -> Any:
        summary = self._models.for_role("agent_step") or choice
        limits = self._limits
        middleware: list[AgentMiddleware[Any, Any, Any]] = [
            StateKeeper(
                summary.model, above_tokens=limits.summarise_above_tokens, keep_tokens=limits.keep_tokens,
            ),
            *resilience_middleware(choice, backoff=self._backoff),
            BlankAnswers(guard, limits.model_calls),
            meter,
            guard,
            UnfinishedCalls(),
            LedgerMiddleware(ledger),
        ]
        return create_agent(
            choice.model,
            tools=tools.tools(),
            system_prompt=system_message(self._prompt, choice),
            middleware=middleware,
            checkpointer=self._checkpointer,
            name=AGENT_NAME,
        )

    async def turn(
        self,
        context: RunContext,
        build_env: EnvFactory,
        earthdata: EarthdataSession,
        message: str,
        answer: AppAnswer | None = None,
        resume: ResumeRequest | None = None,
        *,
        thread: str | None = None,
        gathering: bool = False,
    ) -> Turn:
        """Answer ``message`` in the context's conversation; ``answer`` is one the app's question
        control sent with it, and ``resume`` the app's request to continue a run whose jobs are
        finished. Code checks either and resumes its run before any model call.

        ``thread`` names a message history of its own within the conversation, apart from the chat's,
        for work the app asks for outside chat. A ``gathering`` turn only fetches data for such work: it has no
        write_document, revise_document or cancel_run, so it neither writes or revises a report nor drops a run the chat holds."""
        if answer is not None and resume is not None:
            raise ValueError("a turn takes an answer or a resume, not both")
        await self.expire(context, build_env)
        request = answer or resume
        answered: Result | None = None
        if answer is not None:
            resumed = await self._resume_answered(context, build_env, answer)
            if isinstance(resumed, str):
                return await self._refused(context, answer.run_id, resumed)
            answered = resumed
        elif resume is not None:
            continued = await self._continue(context, build_env, resume, await self.job_states(context, earthdata))
            if isinstance(continued, str):
                return await self._refused(context, resume.run_id, continued)
            answered = continued
        # After any resume, so a run that paused again on a new job is not shown as ready.
        job_states = await self.job_states(context, earthdata) or {}
        ledger = await build_ledger(context, job_states=job_states)
        tools = TurnTools(
            context=context, build_env=build_env, ledger=ledger, runner=self._runner, workflows=self._workflows,
            capabilities=self._capabilities, notes=self._notes, schemas=self._schemas,
            explore_limits=self._explore_limits, backoff=self._backoff, message=message, gathering=gathering,
        )
        opening: list[AnyMessage] = [HumanMessage(content=message)]
        if request is not None and answered is not None:
            tools.answered(answered)
            opening.extend(answered_call(request, answered))
        user_id = context.identity.user_id

        async def sources() -> list[str]:
            return await data_sources(context.storage.handles, user_id, [*tools.results, *tools.recalled])

        stream = AnswerStream(context, sources, lambda: bool(tools.results or tools.recalled))
        guard = TurnGuard(self._limits, lambda: tools.self_answers >= MAX_SELF_ANSWERS)
        choice = self._models.for_role("supervisor")
        meter = UsageMeter(choice) if choice is not None else None
        status: TurnStatus = "answered"
        wording: str | None = None
        prose = ""
        try:
            if choice is None or meter is None:
                status, wording = "failed", NO_MODEL_REASON.format(role="supervisor")
            else:
                with llm_step("supervisor"):
                    status, wording, prose = await self._run(
                        self._agent(choice, tools, guard, meter, turn_context(context, ledger)), context, stream,
                        guard, opening, thread,
                    )
        except asyncio.CancelledError:
            await asyncio.shield(tools.close())
            raise
        if wording is None and not clean_prose(prose).strip() and not any(r.question for r in tools.results):
            found = findings_text([*tools.results, *tools.recalled])
            wording = f"{BLANK_WITH_FINDINGS}\n\n{found}" if found else BLANK_WORDING
        unmatched = unmatched_numbers(prose, [*tools.results, *tools.recalled], message)
        if unmatched:
            await self._record_numbers(tools, unmatched)
        lookup = await tools.close()
        # An earlier run's notes and gaps belong with its values; its question or failure was told in its own turn.
        recalled = [r.model_copy(update={"question": None, "reason": None}) for r in tools.recalled]
        shown = [*tools.results, *recalled, *([lookup] if lookup is not None else [])]
        tail = "\n\n".join(part for part in (wording, appended(shown, tools.unavailable)) if part)
        await stream.finish(tail)
        text = turn_text(await sources(), prose, wording, shown, tools.unavailable)
        return self._turn(text, tools, guard, meter, status, lookup)

    async def _run(
        self, agent: Any, context: RunContext, stream: AnswerStream, guard: TurnGuard, opening: list[AnyMessage],
        thread: str | None = None,
    ) -> tuple[TurnStatus, str | None, str]:
        """How the turn ended, any fixed wording for that, and the final message's prose.
        ``opening`` is the user's message, and the call an answer from the app made, if any."""
        config = self.config(context.identity, thread)
        status: TurnStatus = "answered"
        wording: str | None = None
        try:
            async for chunk, metadata in agent.astream({"messages": opening}, config, stream_mode="messages"):
                if _from_supervisor_model(chunk, metadata):
                    await stream.feed(chunk, metadata)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            # The type name only: provider errors can carry request details.
            if exc is guard.last_model_error:
                logger.warning("every supervisor model failed: %s", type(exc).__name__)
                status, wording = "failed", FAILED_WORDING
            else:
                logger.error("the supervisor turn hit an internal error: %s", type(exc).__name__)
                status, wording = "failed", INTERNAL_WORDING
        await stream.end()
        final = None
        try:
            snapshot = await agent.aget_state(config)
            final = final_message((snapshot.values or {}).get("messages") or [])
        except Exception as exc:
            logger.error("the supervisor's saved state could not be read: %s", type(exc).__name__)
        if final is not None and status == "answered":
            await stream.ensure(final)
        if status == "answered" and guard.limited:
            status, wording = "limit", LIMIT_WORDING.format(limit=self._limits.model_calls)
        return status, wording, final.text if final is not None and status != "failed" else ""

    async def expire(self, context: RunContext, build_env: EnvFactory) -> None:
        """Cancel the conversation's runs paused past their expiry."""
        try:
            await expire_paused(context, self._runner, build_env)
        except Exception as exc:
            # Runs left paused stay listed; the caller goes on.
            logger.warning("paused runs could not be expired: %s", type(exc).__name__)

    async def job_states(self, context: RunContext, earthdata: EarthdataSession) -> dict[str, JobState] | None:
        """The state of the jobs each of the conversation's waiting runs is on, without waiting on them;
        None when they could not be checked."""
        try:
            return await check_waiting(context, earthdata)
        except Exception as exc:
            # Unchecked jobs show as unknown; the caller goes on.
            logger.warning("the jobs of waiting runs could not be checked: %s", type(exc).__name__)
            return None

    async def continue_ready(self, context: RunContext, build_env: EnvFactory, run_id: str) -> Result | None:
        """Resume the conversation's waiting run ``run_id``, whose jobs the caller found ready, without a
        model call; None when it is not this conversation's or no longer resumable."""
        identity = context.identity
        try:
            run = await context.storage.traces.get_run(identity.user_id, run_id)
            if run.conversation_id != identity.conversation_id:
                return None
            return await self._runner.resume(await build_env(context, run_id))
        except (AnswerNotTaken, RunNotResumable, RunNotFound):
            return None

    async def answer_run(self, context: RunContext, build_env: EnvFactory, answer: AppAnswer) -> Result | str:
        """Resume ``answer``'s run with it, without a model call, or the fixed reason it was not taken."""
        return await self._resume_answered(context, build_env, answer)

    async def cancel_paused_run(self, context: RunContext, build_env: EnvFactory, run_id: str) -> Result:
        """Cancel the conversation's paused run ``run_id`` without a model call; provider jobs are not cancelled.
        Raises RunNotFound for a run that is not this conversation's, and RunNotResumable or RunClosed
        for one that is not paused."""
        identity = context.identity
        run = await context.storage.traces.get_run(identity.user_id, run_id)
        if run.conversation_id != identity.conversation_id:
            raise RunNotFound(run_id)
        return await cancel_paused(context, self._runner, build_env, run)

    async def _continue(
        self, context: RunContext, build_env: EnvFactory, resume: ResumeRequest, states: dict[str, JobState] | None,
    ) -> Result | str:
        """The result of resuming a waiting run whose jobs are finished, or the fixed reason it was not."""
        if states is None:
            return CONTINUE_UNCHECKED
        state = states.get(resume.run_id)
        if state is None:
            return CONTINUE_GONE
        if state != "ready":
            return CONTINUE_NOT_READY
        try:
            return await self._runner.resume(await build_env(context, resume.run_id))
        except (AnswerNotTaken, RunNotResumable, RunNotFound):
            return CONTINUE_GONE

    async def _resume_answered(self, context: RunContext, build_env: EnvFactory, answer: AppAnswer) -> Result | str:
        """The result of resuming ``answer``'s run with it, or the fixed reason it was not resumed."""
        identity = context.identity
        try:
            run = await context.storage.traces.get_run(identity.user_id, answer.run_id)
            if run.conversation_id != identity.conversation_id:
                raise RunNotFound(answer.run_id)
            if await is_document_run(context, run.id):
                return await resume_document(
                    context, build_env, run.id, answer.value, step=answer.step, backoff=self._backoff,
                )
            if run.mode.workflow is None:
                return await resume_exploration(
                    context, build_env, run.id, answer.value, step=answer.step, registry=self._capabilities,
                    notes=self._notes, limits=self._explore_limits, backoff=self._backoff,
                )
            return await self._runner.resume(await build_env(context, run.id), answer.value, step=answer.step)
        except BadAnswer as bad:
            return bad.reason
        except (AnswerNotTaken, RunNotResumable, RunNotFound):
            return ANSWER_GONE

    async def _refused(self, context: RunContext, run_id: str, reason: str) -> Turn:
        """The turn for a request from the app that was not taken, written without a model call:
        the fixed reason, then the question again while the run still waits on one."""
        identity = context.identity
        shown: list[Result] = []
        try:
            run = await context.storage.traces.get_run(identity.user_id, run_id)
            saved = await context.storage.results.get(identity.user_id, run_id)
            if run.conversation_id == identity.conversation_id and run.status == "needs_input" == saved.status:
                shown.append(saved)
        except Exception:
            # Missing, another conversation's, or a store that cannot be read: the reason alone is said.
            shown = []
        text = "\n\n".join(part for part in (reason, appended(shown)) if part)

        async def no_sources() -> list[str]:
            return []

        await AnswerStream(context, no_sources, lambda: False).finish(text)
        question, variable_choice = asked_question(shown)
        return Turn(
            text=text, results=tuple(shown), run_ids=tuple(r.trace_id for r in shown), followups=(),
            question=question, variable_choice=variable_choice, status="answered", model_calls=0, tool_calls=0,
            input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_creation_tokens=0,
        )

    async def _record_numbers(self, tools: TurnTools, unmatched: list[str]) -> None:
        """One trace entry on the lookup run naming the prose's unmatched numbers; never blocks the answer."""
        try:
            env = await tools.lookup_env()
            async with env.recorder.step(kind="agent", step=NUMBERS_STEP, params={"checked": "answer prose"}) as scope:
                scope.result = {"unmatched": unmatched}
        except Exception as exc:
            logger.warning("the numbers check could not be recorded: %s", type(exc).__name__)

    def _turn(
        self,
        text: str,
        tools: TurnTools,
        guard: TurnGuard,
        meter: UsageMeter | None,
        status: TurnStatus,
        lookup: Result | None,
    ) -> Turn:
        results = tuple(tools.results)
        question, variable_choice = asked_question(results)
        run_ids = list(tools.run_ids)
        if lookup is not None:
            run_ids.append(lookup.trace_id)
        usage = meter.usage() if meter is not None else None
        return Turn(
            text=text,
            results=results,
            recalled=tuple(tools.recalled),
            run_ids=tuple(dict.fromkeys(run_ids)),
            followups=tuple(dict.fromkeys(f for r in results for f in r.followups))[:MAX_FOLLOWUPS],
            unavailable=tuple(tools.unavailable),
            question=question,
            variable_choice=variable_choice,
            status=status,
            model_calls=usage.model_calls if usage else 0,
            tool_calls=guard.tool_calls,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            cache_read_tokens=usage.cache_read_tokens if usage else 0,
            cache_creation_tokens=usage.cache_creation_tokens if usage else 0,
        )
