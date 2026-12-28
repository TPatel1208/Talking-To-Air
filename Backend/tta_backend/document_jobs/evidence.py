"""Evidence steps: one workflow run each, started, checked and continued until it settles.

A step's ``inputs`` are ``{"workflow": name, "version": n, "inputs": {...}}``.
Its runs belong to the document's own conversation. A claimed step is carried
as far as it goes without holding its slot through a download: a retrieval is
waited on for ``RETRIEVAL_WAIT_SECONDS``, then the run is saved as waiting and
the step is given back to be checked later.

What to do is read from the step's run, never from memory. The run's id is
saved on the step before the run starts, so whatever stopped the last worker:

- no such run: it is started under that id;
- the run is ``running``: its worker is gone, so it is cancelled and a new run
  started, which reuses the downloads already requested;
- the run is paused: it is checked, answered or left as any paused run;
- the run finished: its saved result settles the step;
- the run failed because a source was down, before anything was saved to resume:
  a new run is started. The step waits first, as for a download, and gives up
  after as long.

A run is started at most ``MAX_STARTS`` times when workers die or runs are
lost, one ended by an internal error included, whether the runner's own or a
capability's. The store counts a death as it hands the lapsed step on; a run
lost any other way is counted here, as the next one starts. A run lost under
the claim that carried it is replaced only after ``RESTART_AFTER``, by a later
claim, so that a short fault does not use up every start. A death
that found the run paused only interrupted a check, so it is not counted once
the step has been left again. A step handed back by a shutdown is claimed from
``pending``, which is how its cancelled run is known to be nobody's fault.

A run that asks a question the step holds an answer to is given it, so a run
started again asks a person nothing twice. When the provider refuses the
user's credential during a download, the run stays as it is and the step asks
for the connector; the run goes on once another credential is there.
"""
from __future__ import annotations

import datetime
import hashlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from tta_backend.document_jobs.model import (
    Claim,
    DocumentJobStore,
    StepOutcome,
    document_conversation,
    question_key,
)
from tta_backend.domain.errors import CATEGORY_EULA_NOT_ACCEPTED
from tta_backend.harness.capabilities.failures import NOT_CONNECTED, SOURCE_CATEGORIES
from tta_backend.harness.jobs import CredentialRefusal, JobState, begun_jobs, check_run, last_progress
from tta_backend.harness.results import Result
from tta_backend.harness.run_context import RunContext, RunEnv
from tta_backend.harness.specialists.explore import with_wait
from tta_backend.harness.specialists.task import ExploreLimits
from tta_backend.harness.trace import FailureCategory, Run, RunClosed, RunNotFound, TraceEntry, new_run_id
from tta_backend.harness.workflows.answers import answerable
from tta_backend.harness.workflows.compile import CANCELLED, CANCELLED_REASON, NotRunnable
from tta_backend.harness.workflows.loader import UnknownWorkflow
from tta_backend.harness.workflows.runner import (
    FAILED,
    INTERNAL_REASON,
    AnswerRequired,
    BadAnswer,
    EnvFactory,
    NotAsking,
    RunNotResumable,
    WorkflowRunner,
    cancel_paused,
)
from tta_backend.infrastructure.llm_usage import charged_to
from tta_backend.services.harness_chat import CONNECT_LINKED, HarnessChat, TurnPorts, question_payload
from tta_backend.utils.streaming import get_call_budget, user_id_context

logger = logging.getLogger(__name__)

MAX_STARTS = 3
RETRIEVAL_WAIT_SECONDS = 20.0
FIRST_CHECK = datetime.timedelta(seconds=15)
LONGEST_CHECK = datetime.timedelta(minutes=5)
CONNECT_CHECK = datetime.timedelta(minutes=5)
# How long a lost run is left before the next is started, by how many were lost before it.
RESTART_AFTER = (datetime.timedelta(seconds=30), datetime.timedelta(minutes=2))
GIVE_UP_AFTER = datetime.timedelta(days=3)

BAD_INPUTS = "This step does not name a workflow, its version and its inputs, so nothing was run."
NO_WORKFLOW = "The workflow {name} v{version} is not available, so this evidence was not collected."
TOO_MANY = f"This step stopped unexpectedly {MAX_STARTS} times, so it was not started again."
GAVE_UP = "The data was still not available after three days, so this step stopped waiting for it."
NO_REASON = "The workflow stopped without giving a reason."
CONNECT = "This step needs the {name} connector. Connect it in Settings -> Connectors."
# The one connector whose downloads a run can wait on.
DOWNLOADS = "earthdata"

_PAUSED = frozenset({"needs_input", "waiting"})


@dataclass(frozen=True)
class EvidenceRequest:
    """The workflow run an evidence step asks for."""

    workflow: str
    version: int
    inputs: dict[str, Any]


def evidence_request(inputs: Mapping[str, Any]) -> EvidenceRequest | None:
    """What an evidence step's ``inputs`` ask for; None when they have the wrong shape."""
    if set(inputs) != {"workflow", "version", "inputs"}:
        return None
    name, version, given = inputs["workflow"], inputs["version"], inputs["inputs"]
    if not isinstance(name, str) or not name.strip():
        return None
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        return None
    return EvidenceRequest(name, version, dict(given)) if isinstance(given, Mapping) else None


def check_interval(waited: datetime.timedelta) -> datetime.timedelta:
    """How long until a step that has waited for ``waited`` is checked again."""
    return min(max(waited / 4, FIRST_CHECK), LONGEST_CHECK)


async def cancel_run(context: RunContext, runner: WorkflowRunner, build_env: EnvFactory, run_id: str) -> bool:
    """Finish the user's run as cancelled unless it is missing or has finished; whether this cancelled it.
    A run whose workflow is no longer loaded is cancelled too. Provider jobs are not cancelled."""
    traces, user_id = context.storage.traces, context.identity.user_id
    try:
        run = await traces.get_run(user_id, run_id)
        try:
            if run.status in _PAUSED:
                await cancel_paused(context, runner, build_env, run)
            elif run.status == "running":
                await runner.cancel(await build_env(context, run_id))
            else:
                return False
        except (UnknownWorkflow, NotRunnable):
            await traces.finish_run(user_id, run_id, CANCELLED, context.clock.now())
            await context.storage.results.put(
                user_id, Result(status=CANCELLED, mode=run.mode, trace_id=run_id, reason=CANCELLED_REASON),
            )
    except (RunNotFound, RunClosed, RunNotResumable):
        return False
    return True


def _credential_mark(run_id: str, secret: str) -> str:
    """Tells a refused credential from the one that replaces it, without keeping either."""
    return hashlib.sha256(f"{run_id}:{secret}".encode("utf-8", "backslashreplace")).hexdigest()[:16]


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


class EvidenceSteps:
    """The worker's handler for evidence steps: carries one claimed step and says how to leave it."""

    def __init__(
        self, chat: HarnessChat, store: DocumentJobStore, *, now: Callable[[], datetime.datetime] = _utcnow,
        retrieval_wait_seconds: float = RETRIEVAL_WAIT_SECONDS,
    ) -> None:
        if chat.runner is None:
            raise ValueError("evidence steps need a chat host with a workflow runner")
        self.chat = chat
        self.runner = chat.runner
        self.store = store
        self.now = now
        self._limits = ExploreLimits(retrieval_wait_seconds=retrieval_wait_seconds)

    async def __call__(self, claim: Claim) -> StepOutcome:
        user_id = claim.step.user_id
        context, ports = self.chat.quiet_context(document_conversation(claim.step.document_id), user_id)

        async def build_env(context: RunContext, run_id: str) -> RunEnv:
            return with_wait(await ports.build_env(context, run_id), self._limits)

        with user_id_context(user_id), charged_to("document_job"):
            # Set here so the tasks a run starts share one budget, as in a chat turn.
            get_call_budget()
            return await _Carrying(self, claim, context, ports, build_env).carry()


class _Carrying:
    """One claimed step being carried as far as it goes."""

    def __init__(
        self, steps: EvidenceSteps, claim: Claim, context: RunContext, ports: TurnPorts, build_env: EnvFactory,
    ) -> None:
        self._chat, self._runner, self._store, self._now = steps.chat, steps.runner, steps.store, steps.now
        self._claim = claim
        # As last saved; ``set_run`` replaces it.
        self._step = claim.step
        self._context = context
        self._earthdata = ports.earthdata
        self._build_env = build_env
        self._user_id = context.identity.user_id
        # Whether losing the run the step was claimed with is already counted (its worker died) or never
        # is (a shutdown handed it back). Every run lost after that one counts.
        self._excused = claim.was in ("running", "pending")
        # The questions, by run and key, given their saved answer under this claim. One asked again goes to
        # the person.
        self._given: set[tuple[str, str]] = set()
        # Whether the death this claim counted only interrupted a check of a paused run.
        self._harmless = False

    async def carry(self) -> StepOutcome:
        outcome = await self._carry()
        if self._harmless and outcome.status in ("waiting", "asking"):
            return replace(outcome, excused=True)
        return outcome

    def _attempts(self) -> int:
        return self._step.attempts - self._harmless

    async def _carry(self) -> StepOutcome:
        step = self._step
        try:
            run = None if step.run_id is None else await self._find(step.run_id)
        except Exception:
            if step.attempts >= MAX_STARTS:
                return await self._stop_trying()
            raise
        self._harmless = self._claim.was == "running" and run is not None and run.status in _PAUSED
        if self._attempts() >= MAX_STARTS:
            return await self._stop_trying()
        request = evidence_request(step.inputs)
        if request is None:
            return await self._gap(BAD_INPUTS)
        self._request = request
        if step.run_id is None:
            return await self._begin()
        if run is None:
            # Saved again to check the claim: a step cancelled since it was claimed must not start its run.
            self._step = await self._store.set_run(self._claim, step.run_id, now=self._now())
            return await self._start(step.run_id)
        return await self._carry_on(run)

    async def _stop_trying(self) -> StepOutcome:
        """Done if the last run finished, else a gap. An error here must not bring the step back again."""
        run_id = self._step.run_id
        try:
            run = None if run_id is None else await self._find(run_id)
            if run is not None and run.status == "done" and await self._saved(run) is not None:
                return StepOutcome(status="done")
            await self._cancel_run()
        except Exception as exc:
            # The type name only: an exception's text can carry values or secrets.
            logger.warning("run %s of a step given up on could not be ended: %s", run_id, type(exc).__name__)
        return StepOutcome(status="gap", reason=TOO_MANY)

    # Reading and ending runs

    async def _find(self, run_id: str) -> Run | None:
        try:
            return await self._context.storage.traces.get_run(self._user_id, run_id)
        except RunNotFound:
            return None

    async def _saved(self, run: Run) -> Result | None:
        """The run's result; None when none that can be read was saved for the status it is in."""
        result = await self._read(run.id)
        return result if result is not None and result.status == run.status else None

    async def _read(self, run_id: str) -> Result | None:
        try:
            return (await self._context.storage.results.for_runs(self._user_id, [run_id])).get(run_id)
        except ValueError:
            # Reading it again would fail the same way, so the run counts as having saved none.
            logger.warning("the saved result of run %s could not be read", run_id)
            return None

    async def _cancel_run(self) -> bool:
        """Cancel the step's run if it has one that has not finished."""
        run_id = self._step.run_id
        return run_id is not None and await cancel_run(self._context, self._runner, self._build_env, run_id)

    async def _gap(self, reason: str) -> StepOutcome:
        """A gap the step's run did not itself end in, so the run is cancelled."""
        await self._cancel_run()
        return StepOutcome(status="gap", reason=reason)

    def _unavailable(self) -> str | None:
        """Why the step's workflow cannot run; None when it can."""
        name, version = self._request.workflow, self._request.version
        try:
            self._runner.spec(name, version)
        except UnknownWorkflow:
            return NO_WORKFLOW.format(name=name, version=version)
        except NotRunnable as refused:
            return str(refused)
        return None

    # Starting

    async def _begin(self, *, unexpected: bool = False) -> StepOutcome:
        """Start a new run, its id saved on the step first."""
        unavailable = self._unavailable()
        if unavailable is not None:
            return StepOutcome(status="gap", reason=unavailable)
        run_id = new_run_id()
        self._step = await self._store.set_run(self._claim, run_id, unexpected=unexpected, now=self._now())
        return await self._start(run_id)

    async def _start(self, run_id: str) -> StepOutcome:
        self._excused = False
        unavailable = self._unavailable()
        if unavailable is not None:
            return StepOutcome(status="gap", reason=unavailable)
        asked = self._request
        result = await self._runner.start(
            self._context, self._build_env, asked.workflow, asked.version, asked.inputs, run_id=run_id,
        )
        return await self._settle(result)

    async def _restart(self, reason: str = TOO_MANY) -> StepOutcome:
        """Start a new run in place of one that was lost; a gap for ``reason`` when too many have been."""
        lost, self._excused = not self._excused, False
        if self._attempts() + lost >= MAX_STARTS:
            return await self._gap(reason)
        await self._cancel_run()
        return await self._begin(unexpected=lost)

    async def _lost(self, result: Result, found: bool, reason: str = TOO_MANY) -> StepOutcome:
        """Replace the run that ended as ``result``: now if it ended before this claim, else after a delay."""
        if found:
            if result.status == FAILED and self._claim.was != "running":
                # It failed by itself, whether or not a shutdown handed the step back since.
                self._excused = False
            return await self._restart(reason)
        # The attempt this claim counted stands, whatever it interrupted.
        self._harmless = False
        if self._step.attempts + 1 >= MAX_STARTS:
            return await self._gap(reason)
        return StepOutcome(status="waiting", next_check_at=self._now() + RESTART_AFTER[self._step.attempts])

    # Going on with a run

    async def _carry_on(self, run: Run) -> StepOutcome:
        if run.status == "running":
            if await self._cancel_run():
                return await self._restart()
            # It ended as it was being cancelled.
            run = await self._context.storage.traces.get_run(self._user_id, run.id)
        if run.status == CANCELLED:
            return await self._restart()
        if run.status == "waiting":
            return await self._check(run.id)
        result = await self._saved(run)
        if result is None:
            return await self._restart()
        return await self._settle(result, found=True)

    async def _check(self, run_id: str) -> StepOutcome:
        """Resume the waiting run when that can move it on; otherwise leave it waiting."""
        refused = (self._step.question or {}).get("refused")
        if refused is not None:
            secret = await self._context.credentials.secret(DOWNLOADS)
            if not secret or _credential_mark(run_id, secret) == refused:
                # The provider is not asked again with the credential it refused.
                return self._ask_to_connect(DOWNLOADS, self._step.reason or CONNECT.format(name=DOWNLOADS), refused)
        state: JobState | CredentialRefusal | None = "unknown"
        try:
            state = await check_run(self._context, self._earthdata, run_id)
        except Exception as exc:
            # The type name only: an exception's text can carry values or secrets.
            logger.warning("the jobs of run %s could not be checked: %s", run_id, type(exc).__name__)
        if state == "unknown":
            connector = await self._missing_connector()
            if connector is not None:
                return self._ask_to_connect(connector, CONNECT.format(name=connector))
        elif state in ("token_expired", "token_invalid", "eula_not_accepted"):
            return await self._refused(run_id, state)
        # Resuming a run whose download failed requests it again, which is not done past the time to give up.
        if state in ("running", "unknown") or (state == "failed" and (await self._waited(run_id))[0] > GIVE_UP_AFTER):
            return await self._wait(run_id)
        return await self._resume(run_id)

    async def _refused(self, run_id: str, refusal: CredentialRefusal) -> StepOutcome:
        """Ask for the connector whose credential the provider refused, leaving the run waiting."""
        reason = SOURCE_CATEGORIES[refusal][1].format(name="This step", connector=DOWNLOADS)
        secret = await self._context.credentials.secret(DOWNLOADS)
        if not secret:
            return self._ask_to_connect(DOWNLOADS, reason)
        if refusal == CATEGORY_EULA_NOT_ACCEPTED:
            # Accepting a license leaves the credential as it was, so only the person can say it is done.
            return StepOutcome(status="asking", question={"kind": "connect", "connector": DOWNLOADS}, reason=reason)
        return self._ask_to_connect(DOWNLOADS, reason, _credential_mark(run_id, secret))

    async def _ask(self, result: Result) -> StepOutcome:
        """Give the run the answer the step holds to its question, or ask the person."""
        question = question_payload(result.question)
        assert question is not None
        key, run_id = question_key(question), result.trace_id
        if key in self._step.answers and (run_id, key) not in self._given:
            self._given.add((run_id, key))
            try:
                return await self._resume(run_id, self._step.answers[key], str(question.get("step")))
            except (BadAnswer, AnswerRequired) as refused:
                return StepOutcome(status="asking", question=question, reason=refused.reason)
        # No reason: one beside a question says why the last answer was refused.
        return StepOutcome(status="asking", question=question)

    async def _resume(self, run_id: str, answer: Any = None, asked: str | None = None) -> StepOutcome:
        self._excused = False
        unavailable = self._unavailable()
        if unavailable is not None:
            return await self._gap(unavailable)
        try:
            result = await self._runner.resume(await self._build_env(self._context, run_id), answer, step=asked)
        except (NotAsking, RunNotResumable, RunNotFound):
            # Nothing saved to go on from.
            return await self._restart()
        return await self._settle(result)

    async def _waited(self, run_id: str) -> tuple[datetime.timedelta, bool]:
        """How long the step has waited for what the run is on now, and whether that is a new wait: the run
        has collected a download, or submitted its first, since the step began to wait, which no run it replaced
        had done. What was done before a person asked for the step again does not count."""
        since = self._step.waiting_since
        if since is None:
            return datetime.timedelta(0), False
        traces = self._context.storage.traces
        entries, earlier = await traces.entries(self._user_id, run_id), list[TraceEntry]()
        progress = last_progress(entries)
        # Newest first: the run just before usually did the same, and then no other is read.
        for past in reversed(self._step.past_run_ids):
            if progress is None or progress <= since:
                break
            run = await self._find(past)
            if run is not None and self._step.retried_at is not None and run.started < self._step.retried_at:
                break
            if run is not None:
                earlier.extend(await traces.entries(self._user_id, past))
                progress = last_progress(entries, earlier)
        if progress is not None and progress > since:
            return max(self._now() - progress, datetime.timedelta(0)), True
        return self._now() - since, False

    async def _wait(self, run_id: str) -> StepOutcome:
        waited, new = await self._waited(run_id)
        if waited > GIVE_UP_AFTER:
            return await self._gap(GAVE_UP)
        return StepOutcome(status="waiting", next_check_at=self._now() + check_interval(waited), new_wait=new)

    # Settling

    async def _settle(self, result: Result, *, found: bool = False) -> StepOutcome:
        """How ``result`` leaves the step. ``found``: read back from a run that ended before this claim."""
        if result.status == "done":
            if not found:
                await self._keep(result)
            return StepOutcome(status="done")
        if result.status == "waiting":
            return await self._wait(result.trace_id)
        if result.status == CANCELLED or (result.status == FAILED and result.reason == INTERNAL_REASON):
            return await self._lost(result, found)
        if result.status == FAILED:
            category = await self._failed_for(result)
            if category == FailureCategory.INTERNAL_ERROR:
                return await self._lost(result, found, result.reason or TOO_MANY)
            if category == FailureCategory.SOURCE_UNAVAILABLE:
                # Nothing of the run can be resumed. One that ended before this claim has been waited on.
                return await self._begin() if found else await self._wait(result.trace_id)
        if answerable(result.question, result.trace_id):
            return await self._ask(result)
        connector = await self._chat.stopped_connector(self._user_id, result)
        if connector is not None:
            return await self._connect(connector, result, found)
        # A run left asking about its inputs takes no answer, so it is cancelled.
        return await self._gap(result.reason or NO_REASON)

    async def _failed_for(self, result: Result) -> FailureCategory | None:
        """The category of the failure that ended the run; None when the trace does not say, or when the
        provider failed downloads it had accepted, which is no outage."""
        entries = await self._context.storage.traces.entries(self._user_id, result.trace_id)
        for entry in sorted(entries, key=lambda e: e.seq, reverse=True):
            if entry.status == "failed" and entry.reason == result.reason:
                category = entry.failure_category
                if category == FailureCategory.SOURCE_UNAVAILABLE and begun_jobs(
                    e for e in entries if e.step == entry.step
                ):
                    return None
                return category
        return None

    async def _keep(self, result: Result) -> None:
        """Save a finished run's result if the run could not: a done step's evidence is read from it."""
        saved = await self._read(result.trace_id)
        if saved is None or saved.status != result.status:
            await self._context.storage.results.put(self._user_id, result)

    async def _connect(self, connector: str, result: Result, found: bool) -> StepOutcome:
        """Ask for the connector ``result`` stopped for, or start again once it is there."""
        reason = result.reason or CONNECT.format(name=connector)
        if not await self._context.credentials.secret(connector):
            return self._ask_to_connect(connector, reason)
        if result.status == "needs_input" or await self._was_missing(connector, result.trace_id):
            # The run stopped for want of it, and it is there now.
            if not found:
                return self._ask_to_connect(connector, reason)
            await self._cancel_run()
            return await self._begin()
        # The source refused the one the user has, so trying again is a person's decision.
        return StepOutcome(status="asking", question={"kind": "connect", "connector": connector}, reason=reason)

    async def _was_missing(self, connector: str, run_id: str) -> bool:
        """Whether the run stopped because the connector was not connected, rather than refused."""
        return any(
            entry.status == "failed"
            and entry.reason == NOT_CONNECTED[1].format(name=entry.capability, connector=connector)
            for entry in await self._context.storage.traces.entries(self._user_id, run_id)
        )

    def _ask_to_connect(self, connector: str, reason: str, refused: str | None = None) -> StepOutcome:
        """Ask for the connector and look again later. ``refused`` marks the credential that will not do."""
        question = {"kind": "connect", "connector": connector}
        if refused is not None:
            question["refused"] = refused
        return StepOutcome(
            status="asking", question=question, reason=reason, next_check_at=self._now() + CONNECT_CHECK,
        )

    async def _missing_connector(self) -> str | None:
        """A connector the step's workflow needs that the user no longer has."""
        capabilities = self._chat.capabilities
        if capabilities is None or self._unavailable() is not None:
            return None
        spec = self._runner.spec(self._request.workflow, self._request.version)
        for name in sorted(spec.required_connectors(capabilities, self._request.inputs) & CONNECT_LINKED):
            if not await self._context.credentials.secret(name):
                return name
        return None


__all__ = [
    "BAD_INPUTS", "CONNECT_CHECK", "FIRST_CHECK", "GAVE_UP", "GIVE_UP_AFTER", "LONGEST_CHECK", "MAX_STARTS",
    "NO_WORKFLOW", "RESTART_AFTER", "TOO_MANY", "EvidenceRequest", "EvidenceSteps", "cancel_run", "check_interval", "evidence_request",
]
