"""A document job engine on memory stores: the real chat host, workflow runner, checkpoints and job store,
a scripted earthdata service, and a clock a test moves."""
from __future__ import annotations

import asyncio
import copy
import datetime
from collections.abc import Collection
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from tests.test_harness_grids import NJ
from tests.test_harness_sources_satellite import NO2, FakeService
from tta_backend.datasets.registry import load_registry
from tta_backend.document_jobs.evidence import EvidenceSteps
from tta_backend.document_jobs.model import Claim, JobStep, NewStep, StepOutcome, document_conversation
from tta_backend.document_jobs.store import InMemoryDocumentJobStore
from tta_backend.harness import jobs as retrieval_jobs
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.handles import HandleRecord
from tta_backend.harness.storage import Stores, memory_stores
from tta_backend.harness.testing import FakePlaces, FakeToolError, StaticCredentials, env_factory
from tta_backend.harness.trace import Run
from tta_backend.harness.workflows import RetrySettings, WorkflowRunner
from tta_backend.harness.workflows.loader import WorkflowCatalogue, load_specs
from tta_backend.services.chart_service import ChartService
from tta_backend.services.harness_chat import HarnessChat, TurnPorts

USER = "user-a"
DOCUMENT = "doc_1"
CONVERSATION = document_conversation(DOCUMENT)
START = datetime.datetime(2026, 1, 1, 12, tzinfo=datetime.UTC)
CLAIM = datetime.timedelta(minutes=2)
INPUTS = {"quantity": NO2, "area": "New Jersey", "dates": {"start": "2024-06-01", "end": "2024-06-03"}}
CREDENTIALS = {"earthdata": "edl-document-job-secret-51aa"}


class MovingClock:
    def __init__(self) -> None:
        self.time = START

    def now(self) -> datetime.datetime:
        return self.time

    def today(self) -> datetime.date:
        return self.time.date()

    def advance(self, **by: float) -> None:
        self.time += datetime.timedelta(**by)


def spec(name: str, steps: list[dict[str, Any]], outputs: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name, "version": 1, "status": "draft", "description": f"The {name} workflow.",
        "examples": [f"Run {name}."], "inputs": inputs, "steps": steps, "outputs": outputs,
    }


FETCH_INPUTS = {
    "quantity": {"type": "quantity", "ask": "Which quantity?"},
    "area": {"type": "area", "ask": "Which area?"},
    "dates": {"type": "date_range", "ask": "Which dates?"},
}
FETCH_STEP: dict[str, Any] = {
    "id": "data", "use": "sources.satellite.get_data",
    "with": {"quantity": "$quantity", "area": "$area", "dates": "$dates", "date_role": "range"},
}


def ask(step_id: str, **extra: Any) -> dict[str, Any]:
    return {"id": step_id, "ask": {"kind": "text", "question": f"What is the {step_id}?"}, **extra}


SPECS: dict[str, dict[str, Any]] = {
    "fetch": {
        **spec("fetch", [FETCH_STEP], {"data": ["$data"]}, FETCH_INPUTS), "products": {"quantity": "registry_default"},
    },
    # Its second answer is a place.
    "ask-twice": spec("ask-twice", [
        ask("first"), ask("second", after=["first"]),
        {"id": "area", "use": "sources.areas.resolve", "with": {"place": "$second"}},
    ], {"data": ["$area"]}, {}),
    # Its second download begins once the first is collected.
    "fetch-twice": {
        **spec("fetch-twice", [FETCH_STEP, {
            **FETCH_STEP, "id": "more", "after": ["data"],
            "with": {
                **FETCH_STEP["with"], "product": "$data.product", "dates": {"start": "2024-07-01", "end": "2024-07-02"},
            },
        }], {"data": ["$data", "$more"]}, FETCH_INPUTS),
        "products": {"quantity": "registry_default"},
    },
}


class Provider(FakeService):
    """The scripted service, whose downloads all have the state ``state`` and whose submits or status calls
    fail while ``down`` or ``status_error`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.state = "ready"
        # The state of single downloads, by job handle.
        self.states: dict[str, str] = {}
        self.down: str | None = None
        self.status_error: Exception | None = None
        self.places_down = False
        self.checks = 0

    def submit(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.down is not None:
            raise FakeToolError(self.down)
        return super().submit(args)

    def status(self, args: dict[str, Any]) -> dict[str, Any]:
        self.checks += 1
        if self.status_error is not None:
            raise self.status_error
        ready = super().status(args)
        state = self.states.get(args["job_handle"], self.state)
        return ready if state == "ready" else {"job_handle": args["job_handle"], "status": state}


class Places(FakePlaces):
    """The place lookup, which fails while the provider's ``places_down`` is set."""

    def __init__(self, provider: Provider) -> None:
        super().__init__({"new jersey": NJ})
        self._provider = provider

    async def resolve(self, wording: str) -> Any:
        if self._provider.places_down:
            raise FakeToolError("provider_unavailable")
        return await super().resolve(wording)


class Engine:
    """Everything that outlives a process, and ``chat``, the host of the process now running."""

    def __init__(self, root: str, specs: dict[str, dict[str, Any]] | None = None) -> None:
        self.root = root
        self.clock = MovingClock()
        self.stores: Stores = memory_stores()
        self.saver = InMemorySaver()
        self.store = InMemoryDocumentJobStore()
        self.provider = Provider()
        self.credentials = StaticCredentials(CREDENTIALS)
        self.capabilities = build_registry()
        self.specs = copy.deepcopy(specs or SPECS)
        self.retry = RetrySettings(retries=1, backoff=lambda n: 0.0, sleep=self._no_sleep)
        self.chat = self.new_chat()

    async def _no_sleep(self, seconds: float) -> None:
        return None

    def retry_as_deployed(self) -> None:
        """Retry as the app does, its waits moving the clock."""

        async def sleep(seconds: float) -> None:
            self.clock.advance(seconds=seconds)

        self.retry = RetrySettings(sleep=sleep)
        self.chat = self.new_chat()

    def catalogue(self) -> WorkflowCatalogue:
        return load_specs(self.specs, self.capabilities, load_registry())

    def new_chat(self, stores: Stores | None = None) -> HarnessChat:
        """The host of a new process, on ``stores`` when a test watches or breaks them."""
        catalogue = self.catalogue()
        earthdata = self.provider.earthdata()

        async def open_retrieval(user_id: str, record: HandleRecord) -> Any:
            return self.provider.files[record.id]

        runner = WorkflowRunner(self.capabilities, catalogue, self.saver, retry=self.retry)

        def ports(user_id: str, report_job: Any) -> TurnPorts:
            return TurnPorts(
                build_env=env_factory(
                    self.root, earthdata=earthdata, open_retrieval=open_retrieval, places=Places(self.provider),
                ),
                earthdata=earthdata,
            )

        return HarnessChat(
            supervisor=object(),  # type: ignore[arg-type]
            stores=stores or self.stores, ports=ports, credentials=lambda user_id: self.credentials,
            chart_service=ChartService(), chat_turn_timeout_seconds=60.0, long_request_seconds=999.0, clock=self.clock,
            capabilities=self.capabilities, catalogue=catalogue, runner=runner,
        )

    def handler(self, chat: HarnessChat | None = None, store: Any = None) -> EvidenceSteps:
        return EvidenceSteps(
            chat or self.chat, store or self.store, now=self.clock.now, retrieval_wait_seconds=0.02,
        )

    # The job

    async def create(self, workflow: str = "fetch", inputs: Any = None, *, step_inputs: Any = None) -> str:
        given = step_inputs if step_inputs is not None else evidence(workflow, inputs)
        job = await self.store.create_job(
            USER, DOCUMENT, [NewStep(key="only", kind="evidence", inputs=given)], outline="test", outline_version=1,
            now=self.clock.now(),
        )
        self.job_id = job.id
        return job.id

    async def step(self) -> JobStep:
        [step] = await self.store.steps(USER, self.job_id)
        return step

    async def claim(self, kinds: Collection[Any] = ("evidence",)) -> Claim:
        claim = await self.store.claim(
            kinds=kinds, now=self.clock.now(), until=self.clock.now() + CLAIM, max_jobs_per_user=2,
        )
        assert claim is not None, "nothing was ready"
        return claim

    async def carry(self, claim: Claim | None = None) -> tuple[StepOutcome, JobStep]:
        """Claim the step, carry it and save how it was left, as the worker does."""
        claim = claim or await self.claim()
        outcome = await self.handler()(claim)
        return outcome, await self.store.leave(claim, outcome, now=self.clock.now())

    async def due(self) -> None:
        """Move the clock to the step's next check."""
        at = (await self.step()).next_check_at
        assert at is not None, "the step has no next check"
        self.clock.time = max(self.clock.time, at)

    def lapse(self) -> None:
        """Let a dead worker's claim run out, with what its process held in memory gone."""
        retrieval_jobs._LOCKS.clear()
        self.clock.advance(minutes=2, seconds=1)

    # The runs

    async def runs(self) -> list[Run]:
        return await self.stores.traces.list_runs(USER, CONVERSATION)

    async def run_status(self, run_id: str | None) -> str:
        assert run_id is not None
        return (await self.stores.traces.get_run(USER, run_id)).status

    async def start_run(self, run_id: str, workflow: str = "fetch") -> None:
        """A run its worker started and left running."""
        await self.stores.traces.start_run(Run(
            id=run_id, user_id=USER, conversation_id=CONVERSATION, mode=self.catalogue().get(workflow, 1).mode(),
            started=self.clock.now(),
        ))


def evidence(workflow: str = "fetch", inputs: Any = None) -> dict[str, Any]:
    if inputs is None:
        inputs = INPUTS if workflow.startswith("fetch") else {}
    return {"workflow": workflow, "version": 1, "inputs": inputs}


class Dying:
    """``target`` with its writes counted by ``death``, whose process stops for good after one of them."""

    def __init__(self, target: Any, death: Death, *writes: str) -> None:
        self._target, self._death, self._writes = target, death, writes

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._target, name)
        if name not in self._writes:
            return method

        async def write(*args: Any, **kwargs: Any) -> Any:
            await self._death.before()
            result = await method(*args, **kwargs)
            await self._death.after(name)
            return result

        return write


class Death:
    """Stops a process right after its ``at``-th write: that call never returns, no later write happens,
    and nothing is cleaned up. ``over`` ends what is left of it once a test has looked."""

    def __init__(self, at: int) -> None:
        self.at = at
        self.writes: list[str] = []
        self.died = asyncio.Event()
        self.over = asyncio.Event()

    async def _dead(self) -> None:
        await self.over.wait()
        raise RuntimeError("the process has died")

    async def before(self) -> None:
        if self.died.is_set():
            await self._dead()

    async def after(self, name: str) -> None:
        self.writes.append(name)
        if len(self.writes) == self.at:
            self.died.set()
            await self._dead()
