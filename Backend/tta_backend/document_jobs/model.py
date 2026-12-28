"""Document jobs: a plan of many short steps saved in Postgres, and the store that holds it.

A job belongs to one document and one user. A worker claims one step at a
time, for a limited period it renews while it works, and every write it makes
to the step names its claim, so a worker that lost its claim cannot overwrite
the one that replaced it. A worker holds nothing that matters: any worker can
pick up any step from what is saved here and in the step's run.

Every read and change a person makes takes the requesting user; another
user's job behaves exactly as a missing one. The worker's own calls name a
claim instead.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import secrets
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from tta_backend.document_jobs.values import as_json, clean_json

# Whether a job needs a person is read from its steps, not from its status.
JobStatus = Literal["running", "paused", "done", "cancelled"]
UNFINISHED_JOB: frozenset[str] = frozenset({"running", "paused"})

StepKind = Literal["evidence", "confirm", "section", "closing", "staff"]
# waiting: on a download or an unavailable source; asking: on a person.
StepStatus = Literal["pending", "running", "waiting", "asking", "done", "gap", "cancelled"]
# What a step that depends on this one waits for.
SETTLED_STEP: frozenset[str] = frozenset({"done", "gap"})
UNFINISHED_STEP: frozenset[str] = frozenset({"pending", "running", "waiting", "asking"})
# The statuses a person may turn into a gap, and those they may run again.
SKIPPABLE_STEP: frozenset[str] = frozenset({"pending", "waiting", "asking"})
RETRYABLE_STEP: frozenset[str] = frozenset({"done", "gap", "asking"})

JOB_ID_PATTERN = re.compile(r"^job_[0-9a-f]{32}$")
STEP_ID_PATTERN = re.compile(r"^stp_[0-9a-f]{32}$")
MAX_STEPS = 500
MAX_KEY_CHARS = 200
MAX_REASON_CHARS = 1000


def new_job_id() -> str:
    return f"job_{secrets.token_hex(16)}"


def new_step_id() -> str:
    return f"stp_{secrets.token_hex(16)}"


def new_claim_token() -> str:
    return secrets.token_hex(16)


def question_key(question: Mapping[str, Any]) -> str:
    """What identifies a question whichever run asks it: its content as saved, without the run's id."""
    content = clean_json(as_json({key: value for key, value in question.items() if key != "run_id"}))
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def document_conversation(document_id: str) -> str:
    """The conversation a document's job runs belong to, apart from every chat."""
    return f"document/{document_id}"


class JobNotFound(Exception):
    """A missing job or step, or another user's."""


class JobExists(Exception):
    """The document already has a job that has not finished."""


class JobClosed(Exception):
    """The job or step is in a status that does not allow the change."""

    def __init__(self, status: str) -> None:
        super().__init__(f"it is {status}")
        self.status = status


class ClaimLost(Exception):
    """The step is no longer held under this claim, so nothing was written."""


class InvalidPlan(ValueError):
    """The steps do not make a plan: a repeated key, or a dependency that is not an earlier step."""


@dataclass(frozen=True, kw_only=True)
class NewStep:
    """A step as a plan gives it. ``depends_on`` names the keys of earlier steps in the plan."""

    key: str
    kind: StepKind
    inputs: Mapping[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    section_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class DocumentJob:
    id: str
    document_id: str
    user_id: str
    outline: str
    outline_version: int
    status: JobStatus
    reason: str | None = None
    created_at: datetime.datetime
    updated_at: datetime.datetime


@dataclass(frozen=True, kw_only=True)
class JobStep:
    id: str
    job_id: str
    # Its job's.
    document_id: str
    user_id: str
    position: int
    key: str
    kind: StepKind
    status: StepStatus
    inputs: dict[str, Any]
    depends_on: tuple[str, ...] = ()
    section_id: str | None = None
    # The section's version when a section step began.
    base_version: int | None = None
    # Saved before the run is started, so a started run is never lost.
    run_id: str | None = None
    past_run_ids: tuple[str, ...] = ()
    # While asking: what the person is asked.
    question: dict[str, Any] | None = None
    # A person's answers by ``question_key``, kept so a run started again is given them without asking twice.
    answers: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    # Times the step was taken over from a worker that died, or its run ended without the step ending it.
    attempts: int = 0
    # When a pending, waiting or asking step may next be claimed; for asking, None means only a person moves it.
    next_check_at: datetime.datetime | None = None
    waiting_since: datetime.datetime | None = None
    claim_token: str | None = None
    claimed_until: datetime.datetime | None = None
    # When a worker last took it, kept after it is left.
    claimed_at: datetime.datetime | None = None
    # When a worker first took it: equal to ``claimed_at`` while it has been taken only once.
    first_claimed_at: datetime.datetime | None = None
    # When a person last asked for it to be done again.
    retried_at: datetime.datetime | None = None
    created_at: datetime.datetime
    updated_at: datetime.datetime


@dataclass(frozen=True, kw_only=True)
class Claim:
    """A step held by one worker; ``step`` is as saved with the claim, so its status is ``running``."""

    step: JobStep
    token: str
    # The status it was claimed from; ``running`` means its last worker died.
    was: StepStatus


@dataclass(frozen=True, kw_only=True)
class StepOutcome:
    """How a worker leaves a step, giving up its claim.

    ``pending`` hands the step back at once, as a shutdown does. ``waiting``
    needs ``next_check_at``; ``new_wait`` says it is on something else than before,
    so the wait counts from now. ``excused`` takes back the attempt the claim
    itself counted, and nothing when it counted none. ``asking`` needs ``question``, and takes
    ``next_check_at`` only when a worker can settle it without the person's
    answer, such as a connector they may have connected since.
    """

    status: Literal["pending", "waiting", "asking", "done", "gap"]
    reason: str | None = None
    question: Mapping[str, Any] | None = None
    next_check_at: datetime.datetime | None = None
    new_wait: bool = False
    # The death it was claimed after cost it nothing, so it is not counted among its attempts.
    excused: bool = False

    def __post_init__(self) -> None:
        if self.new_wait and self.status != "waiting":
            raise ValueError("only a waiting step starts a new wait")
        if self.status == "waiting" and self.next_check_at is None:
            raise ValueError("a waiting step needs next_check_at")
        if (self.status == "asking") != (self.question is not None):
            raise ValueError("a question goes with an asking step, and only with one")
        if self.status == "gap" and not self.reason:
            raise ValueError("a gap needs its reason")
        if self.status in ("done", "gap") and self.next_check_at is not None:
            raise ValueError("a settled step is not checked again")


def check_plan(steps: Sequence[NewStep]) -> None:
    """Raise InvalidPlan unless keys are unique and each dependency is an earlier step."""
    if not steps:
        raise InvalidPlan("a plan needs a step")
    if len(steps) > MAX_STEPS:
        raise InvalidPlan(f"a plan has at most {MAX_STEPS} steps")
    seen: set[str] = set()
    for step in steps:
        if not step.key.strip() or len(step.key) > MAX_KEY_CHARS or "\x00" in step.key:
            raise InvalidPlan("a step needs a short key")
        if step.key in seen:
            raise InvalidPlan(f"two steps have the key {step.key!r}")
        for needed in step.depends_on:
            if needed not in seen:
                raise InvalidPlan(f"step {step.key!r} depends on {needed!r}, which is not an earlier step")
        seen.add(step.key)


class DocumentJobStore(Protocol):
    """Jobs and their steps. ``now`` is always the caller's clock.

    Times are timezone-aware. Within one job, whatever changes the job's own
    status locks the job before its steps, so two changes never deadlock.
    """

    # What a person does. Each raises JobNotFound for a missing job or step and for another user's alike.

    async def create_job(
        self, user_id: str, document_id: str, steps: Sequence[NewStep], *, outline: str, outline_version: int,
        now: datetime.datetime,
    ) -> DocumentJob:
        """Save a running job with its steps pending, in one transaction. Raises JobNotFound when the document is
        not the user's, JobExists when it has an unfinished job, and InvalidPlan."""
        ...

    async def get_job(self, user_id: str, job_id: str) -> DocumentJob: ...

    async def latest_job(self, user_id: str, document_id: str) -> DocumentJob | None:
        """The document's unfinished job, else its newest; None when it has none."""
        ...

    async def steps(self, user_id: str, job_id: str) -> list[JobStep]:
        """The job's steps in plan order."""
        ...

    async def pause_job(self, user_id: str, job_id: str, *, reason: str | None, now: datetime.datetime) -> DocumentJob:
        """Pause a running job: nothing more of it is claimed, and steps being worked on go on. Raises JobClosed."""
        ...

    async def resume_job(self, user_id: str, job_id: str, *, now: datetime.datetime) -> DocumentJob:
        """Set a paused job running. Its waiting steps are checked at once and their wait counts from ``now``.
        Raises JobClosed."""
        ...

    async def cancel_job(self, user_id: str, job_id: str, *, now: datetime.datetime) -> list[JobStep]:
        """Cancel an unfinished job and every unfinished step, taking them from their workers; the steps cancelled,
        as they were before. Raises JobClosed."""
        ...

    async def answer_step(
        self, user_id: str, job_id: str, step_id: str, value: Any, *, run_id: str, asked: str, now: datetime.datetime,
    ) -> JobStep:
        """Keep the answer to the question an asking step's run ``run_id`` waits on, whose ``question_key`` is
        ``asked``, and make the step pending. Raises JobClosed when the job is finished or the step is not
        asking that question of that run, as when it was answered and the run then asked another, and ValueError for a value that cannot be kept as JSON."""
        ...

    async def retry_step(self, user_id: str, job_id: str, step_id: str, *, now: datetime.datetime) -> JobStep:
        """Make a RETRYABLE_STEP pending with a clean start: its run moves to ``past_run_ids`` and its attempts,
        question, answers, reason and wait are cleared. A done job is running again. Raises JobClosed for
        a cancelled job or a step in another status, and JobExists when the document has another unfinished job."""
        ...

    async def skip_step(self, user_id: str, job_id: str, step_id: str, *, reason: str, now: datetime.datetime) -> JobStep:
        """Turn a SKIPPABLE_STEP of an unfinished job into a gap, finishing the job if it was the last. Raises JobClosed."""
        ...

    # What a worker does.

    async def claim(
        self, *, kinds: Collection[str], now: datetime.datetime, until: datetime.datetime, max_jobs_per_user: int,
    ) -> Claim | None:
        """Take one ready step of ``kinds``, or None.

        Ready steps are those of a running job, among its user's ``max_jobs_per_user`` oldest running ones that can
        move on, that are

        - pending, with every step they depend on in SETTLED_STEP and ``next_check_at`` unset or passed;
        - waiting or asking, with ``next_check_at`` set and passed;
        - running, with ``claimed_until`` passed; taking one adds one to its attempts.

        A job can move on when it has a step that is running, waiting, or pending with every step it depends on
        settled; one held up only by people takes no other job's place, and its own steps may still be claimed.
        So that no one's job holds up another's, a step goes to the user with the fewest steps running, then to the
        one least recently given one. A user's steps alternate, so that neither kind holds back the other: after
        a step claimed for the first time comes one claimed before, otherwise one never claimed, and either when
        there is no other. Among those, the one ready longest goes first. Two callers never get the same step.
        """
        ...

    async def renew(self, claim: Claim, *, until: datetime.datetime) -> None:
        """Hold the claim until ``until``. Raises ClaimLost."""
        ...

    async def set_run(self, claim: Claim, run_id: str, *, unexpected: bool = False, now: datetime.datetime) -> JobStep:
        """Save the id of the run the step is about to start, moving one it had to ``past_run_ids``;
        ``unexpected`` adds one to its attempts. The id the step already has changes nothing else, so saving it
        again checks the claim. Raises ClaimLost."""
        ...

    async def leave(self, claim: Claim, outcome: StepOutcome, *, now: datetime.datetime) -> JobStep:
        """Save how the step was left and give up the claim, finishing its job when every step is settled.

        ``waiting_since`` is kept while the step goes on waiting, set when it starts to or for a ``new_wait``, and
        cleared by any other outcome except ``pending``. ``asking`` drops any answer kept to that same question,
        which was refused. Raises ClaimLost.
        """
        ...


__all__ = [
    "JOB_ID_PATTERN", "MAX_KEY_CHARS", "MAX_REASON_CHARS", "MAX_STEPS", "RETRYABLE_STEP", "SETTLED_STEP",
    "SKIPPABLE_STEP", "STEP_ID_PATTERN", "UNFINISHED_JOB", "UNFINISHED_STEP", "Claim", "ClaimLost", "DocumentJob",
    "DocumentJobStore", "InvalidPlan", "JobClosed", "JobExists", "JobNotFound", "JobStatus", "JobStep", "NewStep",
    "StepKind", "StepOutcome", "StepStatus", "check_plan", "document_conversation", "new_claim_token", "new_job_id",
    "new_step_id", "question_key",
]
