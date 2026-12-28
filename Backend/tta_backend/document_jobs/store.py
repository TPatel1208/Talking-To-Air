"""Document job storage: an in-memory store and a Postgres store with the same behaviour.

How a step or job changes is written once, as functions from the old value to
the new one, and both stores save what they return. The Postgres store reads
the row it changes with FOR UPDATE, so the value a change starts from is the
one it replaces.

Locks are taken job first, then step. A claim, a renewal and a step left
unsettled lock only the step; a step left settled locks its job too, so the
last two steps of a job are settled in turn and the second finishes the job.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime
from collections.abc import Collection, Sequence
from typing import Any, Protocol, get_args

import psycopg
import psycopg.errors
from psycopg.types.json import Jsonb

from tta_backend.document_jobs.model import (
    MAX_REASON_CHARS,
    RETRYABLE_STEP,
    SETTLED_STEP,
    SKIPPABLE_STEP,
    UNFINISHED_JOB,
    UNFINISHED_STEP,
    Claim,
    ClaimLost,
    DocumentJob,
    InvalidPlan,
    JobClosed,
    JobExists,
    JobNotFound,
    JobStatus,
    JobStep,
    NewStep,
    StepKind,
    StepOutcome,
    StepStatus,
    check_plan,
    new_claim_token,
    new_job_id,
    new_step_id,
    question_key,
)
from tta_backend.document_jobs.values import as_json, clean_json, clean_text
from tta_backend.documents.model import DocumentNotFound
from tta_backend.harness.database import Connect

_KINDS = frozenset(get_args(StepKind))

def _storable(*values: str) -> bool:
    """Whether Postgres can hold every one of ``values``: no NUL and no lone surrogate."""
    return all(clean_text(value) == value for value in values)


def _strict_json(data: Any) -> Any:
    """As as_json, refusing text Postgres cannot hold rather than changing it."""
    copied = as_json(data)
    cleaned = clean_json(copied)
    # Numbers compare by value, so only changed text differs.
    if cleaned != copied:
        raise ValueError("no string in a job may contain NUL or a lone surrogate")
    return cleaned


def _reason(text: str | None) -> str | None:
    return None if text is None else clean_text(text)[:MAX_REASON_CHARS]


def _new_job(
    user_id: str, document_id: str, steps: Sequence[NewStep], outline: str, outline_version: int,
    now: datetime.datetime,
) -> tuple[DocumentJob, list[JobStep]]:
    """The job and its steps as first saved. Raises InvalidPlan."""
    check_plan(steps)
    if not _storable(outline):
        raise ValueError("an outline's name may not contain NUL or a lone surrogate")
    job = DocumentJob(
        id=new_job_id(), document_id=document_id, user_id=user_id, outline=outline, outline_version=outline_version,
        status="running", created_at=now, updated_at=now,
    )
    saved: list[JobStep] = []
    for position, step in enumerate(steps):
        if step.kind not in _KINDS:
            raise InvalidPlan(f"step {step.key!r} has the unknown kind {step.kind!r}")
        if not _storable(step.key, step.section_id or ""):
            raise InvalidPlan(f"step {step.key!r} has text that cannot be saved")
        try:
            inputs = _strict_json(dict(step.inputs))
        except ValueError as error:
            raise InvalidPlan(f"step {step.key!r} has inputs that cannot be saved: {error}") from None
        saved.append(JobStep(
            id=new_step_id(), job_id=job.id, document_id=document_id, user_id=user_id, position=position,
            key=step.key, kind=step.kind, status="pending", inputs=inputs, depends_on=tuple(step.depends_on),
            section_id=step.section_id, created_at=now, updated_at=now,
        ))
    return job, saved


def _paused(job: DocumentJob, reason: str | None, now: datetime.datetime) -> DocumentJob:
    if job.status != "running":
        raise JobClosed(job.status)
    return dataclasses.replace(job, status="paused", reason=_reason(reason), updated_at=now)


def _with_status(job: DocumentJob, status: JobStatus, now: datetime.datetime) -> DocumentJob:
    """The job in ``status``, without the reason it was paused for."""
    return dataclasses.replace(job, status=status, reason=None, updated_at=now)


def _resumed(step: JobStep, now: datetime.datetime) -> JobStep:
    """The step after its job resumes: a wait under way counts from ``now``, one a worker is checking included."""
    if step.status not in UNFINISHED_STEP or (step.status != "waiting" and step.waiting_since is None):
        return step
    return dataclasses.replace(
        step, waiting_since=now, next_check_at=now if step.status == "waiting" else step.next_check_at, updated_at=now,
    )


def _ended(step: JobStep, status: StepStatus, reason: str | None, now: datetime.datetime) -> JobStep:
    """The step gone to ``status`` with nothing left to ask, wait for or claim."""
    return dataclasses.replace(
        step, status=status, reason=_reason(reason), question=None, next_check_at=None,
        waiting_since=None, claim_token=None, claimed_until=None, updated_at=now,
    )


def _skipped(step: JobStep, reason: str, now: datetime.datetime) -> JobStep:
    if step.status not in SKIPPABLE_STEP:
        raise JobClosed(step.status)
    return _ended(step, "gap", reason, now)


def _retried(step: JobStep, now: datetime.datetime) -> JobStep:
    if step.status not in RETRYABLE_STEP:
        raise JobClosed(step.status)
    return dataclasses.replace(
        _ended(step, "pending", None, now), run_id=None, past_run_ids=_past_runs(step, None), attempts=0, answers={},
        base_version=None, retried_at=now,
    )


def _past_runs(step: JobStep, run_id: str | None) -> tuple[str, ...]:
    """The step's past runs once ``run_id`` replaces the one it has."""
    if step.run_id is None or step.run_id == run_id:
        return step.past_run_ids
    return (*step.past_run_ids, step.run_id)


def _answered(step: JobStep, run_id: str, asked: str, value: Any, now: datetime.datetime) -> JobStep:
    if (
        step.status != "asking" or step.run_id != run_id
        or step.question is None or question_key(step.question) != asked
    ):
        raise JobClosed(step.status)
    return dataclasses.replace(_ended(step, "pending", None, now), answers={**step.answers, asked: value})


def _claimed(step: JobStep, now: datetime.datetime, until: datetime.datetime) -> Claim:
    token = new_claim_token()
    held = dataclasses.replace(
        step, status="running", claim_token=token, claimed_until=until, claimed_at=now,
        first_claimed_at=step.first_claimed_at or now, next_check_at=None,
        attempts=step.attempts + (step.status == "running"), updated_at=now,
    )
    return Claim(step=held, token=token, was=step.status)


def _with_run(step: JobStep, run_id: str, unexpected: bool, now: datetime.datetime) -> JobStep:
    return dataclasses.replace(
        step, run_id=run_id, past_run_ids=_past_runs(step, run_id),
        attempts=step.attempts + unexpected, updated_at=now,
    )


def _left(step: JobStep, claim: Claim, outcome: StepOutcome, now: datetime.datetime) -> JobStep:
    waiting_since = None
    if outcome.status == "waiting":
        waiting_since = now if outcome.new_wait else step.waiting_since or now
    elif outcome.status == "pending":
        waiting_since = step.waiting_since
    question, answers = None, step.answers
    if outcome.question is not None:
        question = clean_json(as_json(dict(outcome.question)))
        # Asked again, so the answer it had was refused.
        refused = question_key(question)
        answers = {key: value for key, value in answers.items() if key != refused}
    return dataclasses.replace(
        _ended(step, outcome.status, outcome.reason, now), waiting_since=waiting_since, question=question,
        answers=answers, next_check_at=outcome.next_check_at,
        attempts=max(step.attempts - (outcome.excused and claim.was == "running"), 0),
    )


def _check_skip_reason(reason: str) -> None:
    if not clean_text(reason).strip():
        raise ValueError("a gap needs its reason")


class Documents(Protocol):
    """The part of a document store that says whose a document is."""

    async def get_document(self, user_id: str, document_id: str) -> Any: ...


class InMemoryDocumentJobStore:
    """``documents`` is asked whose a document is; without it, every document is the asking user's."""

    def __init__(self, documents: Documents | None = None) -> None:
        self._documents = documents
        # Jobs in the order they were added; each job's steps by id, in plan order.
        self._jobs: dict[str, DocumentJob] = {}
        self._steps: dict[str, dict[str, JobStep]] = {}

    def _job(self, user_id: str, job_id: str) -> DocumentJob:
        job = self._jobs.get(job_id)
        if job is None or job.user_id != user_id:
            raise JobNotFound(job_id)
        return job

    def _step(self, job: DocumentJob, step_id: str) -> JobStep:
        step = self._steps[job.id].get(step_id)
        if step is None:
            raise JobNotFound(step_id)
        return step

    def _held(self, claim: Claim) -> JobStep:
        step = self._steps.get(claim.step.job_id, {}).get(claim.step.id)
        if step is None or step.status != "running" or step.claim_token != claim.token:
            raise ClaimLost(claim.step.id)
        return step

    def _save(self, step: JobStep) -> JobStep:
        self._steps[step.job_id][step.id] = step
        return copy.deepcopy(step)

    def _unfinished(self, document_id: str) -> bool:
        return any(j.document_id == document_id and j.status in UNFINISHED_JOB for j in self._jobs.values())

    def _finish_if_settled(self, job: DocumentJob, now: datetime.datetime) -> None:
        if job.status in UNFINISHED_JOB and all(s.status in SETTLED_STEP for s in self._steps[job.id].values()):
            self._jobs[job.id] = _with_status(job, "done", now)

    async def create_job(
        self, user_id: str, document_id: str, steps: Sequence[NewStep], *, outline: str, outline_version: int,
        now: datetime.datetime,
    ) -> DocumentJob:
        job, saved = _new_job(user_id, document_id, steps, outline, outline_version, now)
        if self._documents is not None:
            try:
                await self._documents.get_document(user_id, document_id)
            except DocumentNotFound:
                raise JobNotFound(document_id) from None
        if self._unfinished(document_id):
            raise JobExists(document_id)
        self._jobs[job.id] = job
        self._steps[job.id] = {step.id: step for step in saved}
        return job

    async def get_job(self, user_id: str, job_id: str) -> DocumentJob:
        return self._job(user_id, job_id)

    async def latest_job(self, user_id: str, document_id: str) -> DocumentJob | None:
        mine = [j for j in self._jobs.values() if j.document_id == document_id and j.user_id == user_id]
        # The last of equals: an unfinished job is newer than any finished one.
        return max(reversed(mine), key=lambda j: j.status in UNFINISHED_JOB, default=None)

    async def steps(self, user_id: str, job_id: str) -> list[JobStep]:
        job = self._job(user_id, job_id)
        return [copy.deepcopy(step) for step in self._steps[job.id].values()]

    async def pause_job(self, user_id: str, job_id: str, *, reason: str | None, now: datetime.datetime) -> DocumentJob:
        job = _paused(self._job(user_id, job_id), reason, now)
        self._jobs[job_id] = job
        return job

    async def resume_job(self, user_id: str, job_id: str, *, now: datetime.datetime) -> DocumentJob:
        job = self._job(user_id, job_id)
        if job.status != "paused":
            raise JobClosed(job.status)
        job = self._jobs[job_id] = _with_status(job, "running", now)
        for step in list(self._steps[job_id].values()):
            self._save(_resumed(step, now))
        return job

    async def cancel_job(self, user_id: str, job_id: str, *, now: datetime.datetime) -> list[JobStep]:
        job = self._job(user_id, job_id)
        if job.status not in UNFINISHED_JOB:
            raise JobClosed(job.status)
        self._jobs[job_id] = _with_status(job, "cancelled", now)
        before = [step for step in self._steps[job_id].values() if step.status in UNFINISHED_STEP]
        for step in before:
            self._save(_ended(step, "cancelled", None, now))
        return copy.deepcopy(before)

    async def answer_step(
        self, user_id: str, job_id: str, step_id: str, value: Any, *, run_id: str, asked: str, now: datetime.datetime,
    ) -> JobStep:
        kept = _strict_json(value)
        job = self._job(user_id, job_id)
        step = self._step(job, step_id)
        if job.status not in UNFINISHED_JOB:
            raise JobClosed(job.status)
        return self._save(_answered(step, run_id, asked, kept, now))

    async def retry_step(self, user_id: str, job_id: str, step_id: str, *, now: datetime.datetime) -> JobStep:
        job = self._job(user_id, job_id)
        step = self._step(job, step_id)
        if job.status == "cancelled":
            raise JobClosed(job.status)
        retried = _retried(step, now)
        if job.status == "done":
            if self._unfinished(job.document_id):
                raise JobExists(job.document_id)
            self._jobs[job_id] = _with_status(job, "running", now)
        return self._save(retried)

    async def skip_step(self, user_id: str, job_id: str, step_id: str, *, reason: str, now: datetime.datetime) -> JobStep:
        _check_skip_reason(reason)
        job = self._job(user_id, job_id)
        step = self._step(job, step_id)
        if job.status not in UNFINISHED_JOB:
            raise JobClosed(job.status)
        skipped = self._save(_skipped(step, reason, now))
        self._finish_if_settled(job, now)
        return skipped

    def _ready_at(self, step: JobStep, now: datetime.datetime) -> datetime.datetime | None:
        """When the step became ready to claim; None when it is not."""
        if step.status == "running":
            at = step.claimed_until
        elif step.status in ("waiting", "asking"):
            at = step.next_check_at
        elif step.status == "pending":
            needed = [s for s in self._steps[step.job_id].values() if s.key in step.depends_on]
            if any(s.status not in SETTLED_STEP for s in needed):
                return None
            if step.next_check_at is not None and step.next_check_at > now:
                return None
            return max(step.updated_at, step.next_check_at or step.updated_at, *(s.updated_at for s in needed))
        else:
            return None
        return at if at is not None and at <= now else None

    def _can_move_on(self, job: DocumentJob) -> bool:
        """Whether something other than a person can move the job on."""
        steps = self._steps[job.id].values()
        settled = {s.key for s in steps if s.status in SETTLED_STEP}
        return any(
            s.status in ("running", "waiting") or (s.status == "pending" and settled.issuperset(s.depends_on))
            for s in steps
        )

    async def claim(
        self, *, kinds: Collection[str], now: datetime.datetime, until: datetime.datetime, max_jobs_per_user: int,
    ) -> Claim | None:
        taken: dict[str, int] = {}
        ready: list[tuple[datetime.datetime, JobStep]] = []
        never = datetime.datetime.min.replace(tzinfo=datetime.UTC)
        # By user: the steps being worked on, when any was last claimed, and when one was last claimed for the first time.
        working: dict[str, int] = {}
        served: dict[str, datetime.datetime] = {}
        began: dict[str, datetime.datetime] = {}
        for step in (s for steps in self._steps.values() for s in steps.values()):
            if step.status == "running" and step.claimed_until is not None and step.claimed_until > now:
                working[step.user_id] = working.get(step.user_id, 0) + 1
            served[step.user_id] = max(served.get(step.user_id, never), step.claimed_at or never)
            began[step.user_id] = max(began.get(step.user_id, never), step.first_claimed_at or never)
        for job in sorted((j for j in self._jobs.values() if j.status == "running"), key=lambda j: j.created_at):
            if self._can_move_on(job):
                taken[job.user_id] = taken.get(job.user_id, 0) + 1
                if taken[job.user_id] > max_jobs_per_user:
                    continue
            for step in self._steps[job.id].values():
                at = self._ready_at(step, now) if step.kind in kinds else None
                if at is not None:
                    ready.append((at, step))
        if not ready:
            return None

        def turn(found: tuple[datetime.datetime, JobStep]) -> tuple[int, datetime.datetime, bool, datetime.datetime]:
            at, step = found
            user, fresh = step.user_id, step.first_claimed_at is None
            return working.get(user, 0), served[user], fresh == (began[user] == served[user]), at

        # min keeps the first of equals: the oldest job's earliest step.
        claim = _claimed(min(ready, key=turn)[1], now, until)
        return dataclasses.replace(claim, step=self._save(claim.step))

    async def renew(self, claim: Claim, *, until: datetime.datetime) -> None:
        self._save(dataclasses.replace(self._held(claim), claimed_until=until))

    async def set_run(self, claim: Claim, run_id: str, *, unexpected: bool = False, now: datetime.datetime) -> JobStep:
        if not _storable(run_id):
            raise ValueError("a run id may not contain NUL or a lone surrogate")
        return self._save(_with_run(self._held(claim), run_id, unexpected, now))

    async def leave(self, claim: Claim, outcome: StepOutcome, *, now: datetime.datetime) -> JobStep:
        left = self._save(_left(self._held(claim), claim, outcome, now))
        self._finish_if_settled(self._jobs[left.job_id], now)
        return left


def _sql_list(values: Collection[str]) -> str:
    return ", ".join(f"'{value}'" for value in sorted(values))


_TABLES = (
    f"""
    CREATE TABLE IF NOT EXISTS document_jobs (
        id TEXT PRIMARY KEY,
        seq BIGSERIAL,
        document_id TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        outline TEXT NOT NULL,
        outline_version INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (status IN ({_sql_list(get_args(JobStatus))})),
        reason TEXT,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS document_jobs_by_document ON document_jobs (document_id, seq)",
    # At most one unfinished job per document, whatever reaches the table.
    f"""
    CREATE UNIQUE INDEX IF NOT EXISTS document_jobs_one_unfinished ON document_jobs (document_id)
    WHERE status IN ({_sql_list(UNFINISHED_JOB)})
    """,
    """
    CREATE INDEX IF NOT EXISTS document_jobs_running ON document_jobs (user_id, created_at, seq)
    WHERE status = 'running'
    """,
    f"""
    CREATE TABLE IF NOT EXISTS document_job_steps (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL REFERENCES document_jobs (id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        key TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ({_sql_list(_KINDS)})),
        status TEXT NOT NULL CHECK (status IN ({_sql_list(get_args(StepStatus))})),
        inputs JSONB NOT NULL,
        depends_on TEXT[] NOT NULL DEFAULT '{{}}',
        section_id TEXT,
        base_version INTEGER,
        run_id TEXT,
        past_run_ids TEXT[] NOT NULL DEFAULT '{{}}',
        question JSONB,
        answers JSONB NOT NULL DEFAULT '{{}}',
        reason TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        next_check_at TIMESTAMPTZ,
        waiting_since TIMESTAMPTZ,
        claim_token TEXT,
        claimed_until TIMESTAMPTZ,
        claimed_at TIMESTAMPTZ,
        first_claimed_at TIMESTAMPTZ,
        retried_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        UNIQUE (job_id, key)
    )
    """,
    # What a claim reads: the unfinished steps of the running jobs.
    f"""
    CREATE INDEX IF NOT EXISTS document_job_steps_unfinished ON document_job_steps (job_id)
    WHERE status IN ({_sql_list(UNFINISHED_STEP)})
    """,
    # Whose turn it is: the steps being worked on, and when each user's jobs were last given one.
    "CREATE INDEX IF NOT EXISTS document_job_steps_running ON document_job_steps (job_id) WHERE status = 'running'",
    """
    CREATE INDEX IF NOT EXISTS document_job_steps_claimed
    ON document_job_steps (job_id, claimed_at DESC, first_claimed_at DESC)
    WHERE claimed_at IS NOT NULL
    """,
    "CREATE INDEX IF NOT EXISTS document_jobs_by_user ON document_jobs (user_id)",
)


async def ensure_tables(connect: Connect) -> None:
    """Create the job tables. The documents table must exist."""
    # Each statement commits by itself: holding one's table lock while waiting for the next could deadlock with a
    # worker of another process.
    for statement in _TABLES:
        async with connect() as conn:
            await conn.execute(statement)


_Conn = psycopg.AsyncConnection[Any]

_JOB_COLUMNS = "id, document_id, user_id, outline, outline_version, status, reason, created_at, updated_at"
_STEP_COLUMNS = (
    "s.id, s.job_id, j.document_id, j.user_id, s.position, s.key, s.kind, s.status, s.inputs, s.depends_on, "
    "s.section_id, s.base_version, s.run_id, s.past_run_ids, s.question, s.answers, s.reason, s.attempts, "
    "s.next_check_at, s.waiting_since, s.claim_token, s.claimed_until, s.claimed_at, s.first_claimed_at, "
    "s.retried_at, s.created_at, s.updated_at"
)

# A job held up only by people is ``open`` whatever its place, and takes nobody else's. The subqueries that decide it
# each stop at the first row that settles the matter. None of its pending steps can be ready, so they are passed over.
# ``needed`` is worked out for a step of any status, since one may become pending between being read and being
# locked. Its LIMIT keeps each dependency a lookup by key: joined freely, a table without statistics yet gets a plan
# that rereads the whole job for every step.
# ``turns`` puts the users in order. Claims made at the same moment read it alike, so two may go to one user; the next
# claim sees both.
# A pending step is ready from the latest of its last change, its next_check_at and its dependencies settling.
_CLAIMABLE = f"""
    WITH open_jobs AS MATERIALIZED (
        SELECT id, document_id, user_id, created_at, seq, moves FROM (
            SELECT id, document_id, user_id, created_at, seq, moves,
                   row_number() OVER (PARTITION BY user_id, moves ORDER BY created_at, seq) AS nth
            FROM (
                SELECT w.*, coalesce((
                    SELECT true FROM document_job_steps a
                    WHERE a.job_id = w.id AND a.status IN ('running', 'waiting') LIMIT 1
                ), (
                    SELECT true FROM document_job_steps p
                    WHERE p.job_id = w.id AND p.status = 'pending' AND (
                        SELECT true FROM unnest(p.depends_on) AS k(key)
                        WHERE (
                            SELECT d.status FROM document_job_steps d WHERE d.job_id = p.job_id AND d.key = k.key
                        ) NOT IN ({_sql_list(SETTLED_STEP)}) LIMIT 1
                    ) IS NULL LIMIT 1
                ), false) AS moves
                FROM document_jobs w WHERE w.status = 'running'
            ) running
        ) ranked WHERE nth <= %(max_jobs)s OR NOT moves
    ), turns AS MATERIALIZED (
        SELECT u.user_id, last.served, last.began = last.served AS began_last, (
            SELECT count(*) FROM document_jobs w CROSS JOIN LATERAL (
                SELECT 1 FROM document_job_steps r
                WHERE r.job_id = w.id AND r.status = 'running' AND r.claimed_until > %(now)s OFFSET 0
            ) held WHERE w.user_id = u.user_id
        ) AS working
        FROM (SELECT DISTINCT user_id FROM open_jobs) u CROSS JOIN LATERAL (
            SELECT max(newest.claimed_at) AS served, max(newest.first_claimed_at) AS began
            FROM document_jobs w CROSS JOIN LATERAL (
                SELECT c.claimed_at, c.first_claimed_at FROM document_job_steps c
                WHERE c.job_id = w.id AND c.claimed_at IS NOT NULL
                ORDER BY c.claimed_at DESC, c.first_claimed_at DESC LIMIT 1
            ) newest WHERE w.user_id = u.user_id
        ) last
    )
    SELECT {_STEP_COLUMNS}
    FROM open_jobs j JOIN turns t ON t.user_id = j.user_id JOIN document_job_steps s ON s.job_id = j.id
    CROSS JOIN LATERAL (
        SELECT coalesce(bool_and(d.status IN ({_sql_list(SETTLED_STEP)})), true) AS settled, max(d.updated_at) AS since
        FROM unnest(s.depends_on) AS k(key) CROSS JOIN LATERAL (
            SELECT status, updated_at FROM document_job_steps WHERE job_id = s.job_id AND key = k.key LIMIT 1
        ) d
    ) needed
    WHERE s.status IN ({_sql_list(UNFINISHED_STEP)}) AND s.kind = ANY(%(kinds)s::text[])
      AND (j.moves OR s.status <> 'pending')
      AND (s.next_check_at IS NULL OR s.next_check_at <= %(now)s)
      AND (s.claimed_until IS NULL OR s.claimed_until <= %(now)s)
      AND CASE s.status
          WHEN 'pending' THEN needed.settled
          WHEN 'running' THEN s.claimed_until IS NOT NULL
          ELSE s.next_check_at IS NOT NULL
      END
    ORDER BY t.working, t.served NULLS FIRST,
        (s.first_claimed_at IS NULL) = t.began_last,
        CASE s.status
        WHEN 'pending' THEN greatest(s.updated_at, s.next_check_at, needed.since)
        WHEN 'running' THEN s.claimed_until
        ELSE s.next_check_at
    END, j.created_at, j.seq, s.position
    LIMIT 1
    FOR UPDATE OF s SKIP LOCKED
"""


def _job_from_row(row: Sequence[Any]) -> DocumentJob:
    return DocumentJob(
        id=row[0], document_id=row[1], user_id=row[2], outline=row[3], outline_version=row[4], status=row[5],
        reason=row[6], created_at=row[7], updated_at=row[8],
    )


def _step_from_row(row: Sequence[Any]) -> JobStep:
    return JobStep(
        id=row[0], job_id=row[1], document_id=row[2], user_id=row[3], position=row[4], key=row[5], kind=row[6],
        status=row[7], inputs=row[8], depends_on=tuple(row[9]), section_id=row[10], base_version=row[11],
        run_id=row[12], past_run_ids=tuple(row[13]), question=row[14], answers=row[15], reason=row[16],
        attempts=row[17], next_check_at=row[18], waiting_since=row[19], claim_token=row[20], claimed_until=row[21],
        claimed_at=row[22], first_claimed_at=row[23], retried_at=row[24], created_at=row[25],
        updated_at=row[26],
    )


def _jsonb(value: dict[str, Any] | None) -> Jsonb | None:
    return None if value is None else Jsonb(value)


async def _save_job(conn: _Conn, job: DocumentJob) -> None:
    await conn.execute(
        "UPDATE document_jobs SET status = %s, reason = %s, updated_at = %s WHERE id = %s",
        (job.status, job.reason, job.updated_at, job.id),
    )


async def _save_steps(conn: _Conn, steps: Sequence[JobStep]) -> None:
    """Save what can change of steps this transaction has locked."""
    if not steps:
        return
    async with conn.cursor() as cur:
        await cur.executemany(
            """
            UPDATE document_job_steps SET status = %s, base_version = %s, run_id = %s, past_run_ids = %s::text[],
                question = %s, answers = %s, reason = %s, attempts = %s, next_check_at = %s, waiting_since = %s,
                claim_token = %s, claimed_until = %s, claimed_at = %s,
                first_claimed_at = %s, retried_at = %s, updated_at = %s
            WHERE id = %s
            """,
            [
                (
                    s.status, s.base_version, s.run_id, list(s.past_run_ids), _jsonb(s.question), Jsonb(s.answers),
                    s.reason, s.attempts, s.next_check_at, s.waiting_since, s.claim_token, s.claimed_until,
                    s.claimed_at, s.first_claimed_at, s.retried_at, s.updated_at, s.id,
                )
                for s in steps
            ],
        )


async def _lock_job(conn: _Conn, user_id: str, job_id: str) -> DocumentJob:
    if not _storable(user_id, job_id):
        raise JobNotFound(job_id)
    cur = await conn.execute(
        f"SELECT {_JOB_COLUMNS} FROM document_jobs WHERE id = %s AND user_id = %s FOR UPDATE", (job_id, user_id),
    )
    row = await cur.fetchone()
    if row is None:
        raise JobNotFound(job_id)
    return _job_from_row(row)


async def _lock_step(conn: _Conn, job: DocumentJob, step_id: str) -> JobStep:
    """Lock a step of a job already locked."""
    if not _storable(step_id):
        raise JobNotFound(step_id)
    cur = await conn.execute(
        f"""
        SELECT {_STEP_COLUMNS} FROM document_job_steps s JOIN document_jobs j ON j.id = s.job_id
        WHERE s.id = %s AND s.job_id = %s FOR UPDATE OF s
        """,
        (step_id, job.id),
    )
    row = await cur.fetchone()
    if row is None:
        raise JobNotFound(step_id)
    return _step_from_row(row)


async def _lock_unfinished_steps(conn: _Conn, job: DocumentJob) -> list[JobStep]:
    """Lock the unfinished steps of a job already locked, waiting for any being claimed or left."""
    cur = await conn.execute(
        f"""
        SELECT {_STEP_COLUMNS} FROM document_job_steps s JOIN document_jobs j ON j.id = s.job_id
        WHERE s.job_id = %s AND s.status IN ({_sql_list(UNFINISHED_STEP)})
        ORDER BY s.position FOR UPDATE OF s
        """,
        (job.id,),
    )
    return [_step_from_row(row) for row in await cur.fetchall()]


async def _lock_held(conn: _Conn, claim: Claim) -> JobStep:
    """Lock the step if it is still held under the claim. After waiting for another writer, Postgres checks the
    conditions again on the row as that writer left it, so a claim taken over in the meantime is seen."""
    cur = await conn.execute(
        f"""
        SELECT {_STEP_COLUMNS} FROM document_job_steps s JOIN document_jobs j ON j.id = s.job_id
        WHERE s.id = %s AND s.claim_token = %s AND s.status = 'running' FOR UPDATE OF s
        """,
        (claim.step.id, claim.token),
    )
    row = await cur.fetchone()
    if row is None:
        raise ClaimLost(claim.step.id)
    return _step_from_row(row)


async def _finish_if_settled(conn: _Conn, job: DocumentJob, now: datetime.datetime) -> None:
    """Set a job already locked done when no step is left; every change that settles a step holds that lock."""
    if job.status not in UNFINISHED_JOB:
        return
    cur = await conn.execute(
        f"SELECT 1 FROM document_job_steps WHERE job_id = %s AND status IN ({_sql_list(UNFINISHED_STEP)}) LIMIT 1",
        (job.id,),
    )
    if await cur.fetchone() is None:
        await _save_job(conn, _with_status(job, "done", now))


class PostgresDocumentJobStore:
    def __init__(self, connect: Connect) -> None:
        self._connect = connect

    async def create_job(
        self, user_id: str, document_id: str, steps: Sequence[NewStep], *, outline: str, outline_version: int,
        now: datetime.datetime,
    ) -> DocumentJob:
        job, saved = _new_job(user_id, document_id, steps, outline, outline_version, now)
        if not _storable(user_id, document_id):
            raise JobNotFound(document_id)
        async with self._connect() as conn:
            # The lock keeps the document from being deleted before the job naming it is saved.
            cur = await conn.execute(
                "SELECT 1 FROM documents WHERE id = %s AND user_id = %s FOR KEY SHARE", (document_id, user_id),
            )
            if await cur.fetchone() is None:
                raise JobNotFound(document_id)
            try:
                await conn.execute(
                    """
                    INSERT INTO document_jobs
                        (id, document_id, user_id, outline, outline_version, status, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (job.id, document_id, user_id, outline, outline_version, job.status, now, now),
                )
            except psycopg.errors.UniqueViolation:
                raise JobExists(document_id) from None
            async with conn.cursor() as many:
                await many.executemany(
                    """
                    INSERT INTO document_job_steps
                        (id, job_id, position, key, kind, status, inputs, depends_on, section_id, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::text[], %s, %s, %s)
                    """,
                    [
                        (
                            s.id, job.id, s.position, s.key, s.kind, s.status, Jsonb(s.inputs), list(s.depends_on),
                            s.section_id, now, now,
                        )
                        for s in saved
                    ],
                )
        return job

    async def get_job(self, user_id: str, job_id: str) -> DocumentJob:
        if not _storable(user_id, job_id):
            raise JobNotFound(job_id)
        async with self._connect() as conn:
            cur = await conn.execute(
                f"SELECT {_JOB_COLUMNS} FROM document_jobs WHERE id = %s AND user_id = %s", (job_id, user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise JobNotFound(job_id)
        return _job_from_row(row)

    async def latest_job(self, user_id: str, document_id: str) -> DocumentJob | None:
        if not _storable(user_id, document_id):
            return None
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_JOB_COLUMNS} FROM document_jobs WHERE document_id = %s AND user_id = %s
                ORDER BY status IN ({_sql_list(UNFINISHED_JOB)}) DESC, seq DESC LIMIT 1
                """,
                (document_id, user_id),
            )
            row = await cur.fetchone()
        return None if row is None else _job_from_row(row)

    async def steps(self, user_id: str, job_id: str) -> list[JobStep]:
        if not _storable(user_id, job_id):
            raise JobNotFound(job_id)
        async with self._connect() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_STEP_COLUMNS} FROM document_job_steps s JOIN document_jobs j ON j.id = s.job_id
                WHERE j.id = %s AND j.user_id = %s ORDER BY s.position
                """,
                (job_id, user_id),
            )
            rows = await cur.fetchall()
        # A job always has a step, so none means no such job.
        if not rows:
            raise JobNotFound(job_id)
        return [_step_from_row(row) for row in rows]

    async def pause_job(self, user_id: str, job_id: str, *, reason: str | None, now: datetime.datetime) -> DocumentJob:
        async with self._connect() as conn:
            job = _paused(await _lock_job(conn, user_id, job_id), reason, now)
            await _save_job(conn, job)
        return job

    async def resume_job(self, user_id: str, job_id: str, *, now: datetime.datetime) -> DocumentJob:
        async with self._connect() as conn:
            job = await _lock_job(conn, user_id, job_id)
            if job.status != "paused":
                raise JobClosed(job.status)
            job = _with_status(job, "running", now)
            await _save_job(conn, job)
            steps = [(step, _resumed(step, now)) for step in await _lock_unfinished_steps(conn, job)]
            await _save_steps(conn, [after for before, after in steps if after is not before])
        return job

    async def cancel_job(self, user_id: str, job_id: str, *, now: datetime.datetime) -> list[JobStep]:
        async with self._connect() as conn:
            job = await _lock_job(conn, user_id, job_id)
            if job.status not in UNFINISHED_JOB:
                raise JobClosed(job.status)
            await _save_job(conn, _with_status(job, "cancelled", now))
            before = await _lock_unfinished_steps(conn, job)
            await _save_steps(conn, [_ended(step, "cancelled", None, now) for step in before])
        return before

    async def answer_step(
        self, user_id: str, job_id: str, step_id: str, value: Any, *, run_id: str, asked: str, now: datetime.datetime,
    ) -> JobStep:
        kept = _strict_json(value)
        async with self._connect() as conn:
            job = await _lock_job(conn, user_id, job_id)
            step = await _lock_step(conn, job, step_id)
            if job.status not in UNFINISHED_JOB:
                raise JobClosed(job.status)
            answered = _answered(step, run_id, asked, kept, now)
            await _save_steps(conn, [answered])
        return answered

    async def retry_step(self, user_id: str, job_id: str, step_id: str, *, now: datetime.datetime) -> JobStep:
        async with self._connect() as conn:
            job = await _lock_job(conn, user_id, job_id)
            step = await _lock_step(conn, job, step_id)
            if job.status == "cancelled":
                raise JobClosed(job.status)
            retried = _retried(step, now)
            if job.status == "done":
                try:
                    await _save_job(conn, _with_status(job, "running", now))
                except psycopg.errors.UniqueViolation:
                    raise JobExists(job.document_id) from None
            await _save_steps(conn, [retried])
        return retried

    async def skip_step(self, user_id: str, job_id: str, step_id: str, *, reason: str, now: datetime.datetime) -> JobStep:
        _check_skip_reason(reason)
        async with self._connect() as conn:
            job = await _lock_job(conn, user_id, job_id)
            step = await _lock_step(conn, job, step_id)
            if job.status not in UNFINISHED_JOB:
                raise JobClosed(job.status)
            skipped = _skipped(step, reason, now)
            await _save_steps(conn, [skipped])
            await _finish_if_settled(conn, job, now)
        return skipped

    async def claim(
        self, *, kinds: Collection[str], now: datetime.datetime, until: datetime.datetime, max_jobs_per_user: int,
    ) -> Claim | None:
        wanted = {"kinds": list(kinds), "now": now, "max_jobs": max_jobs_per_user}
        async with self._connect() as conn:
            while True:
                cur = await conn.execute(_CLAIMABLE, wanted)
                row = await cur.fetchone()
                if row is None:
                    return None
                claim = _claimed(_step_from_row(row), now, until)
                # The step was read again when it was locked, but its job was not: it may have been paused since.
                cur = await conn.execute("SELECT status FROM document_jobs WHERE id = %s", (claim.step.job_id,))
                job = await cur.fetchone()
                if job is not None and job[0] == "running":
                    await _save_steps(conn, [claim.step])
                    return claim

    async def renew(self, claim: Claim, *, until: datetime.datetime) -> None:
        async with self._connect() as conn:
            cur = await conn.execute(
                """
                UPDATE document_job_steps SET claimed_until = %s
                WHERE id = %s AND claim_token = %s AND status = 'running'
                """,
                (until, claim.step.id, claim.token),
            )
            if cur.rowcount != 1:
                raise ClaimLost(claim.step.id)

    async def set_run(self, claim: Claim, run_id: str, *, unexpected: bool = False, now: datetime.datetime) -> JobStep:
        if not _storable(run_id):
            raise ValueError("a run id may not contain NUL or a lone surrogate")
        async with self._connect() as conn:
            step = _with_run(await _lock_held(conn, claim), run_id, unexpected, now)
            await _save_steps(conn, [step])
        return step

    async def leave(self, claim: Claim, outcome: StepOutcome, *, now: datetime.datetime) -> JobStep:
        async with self._connect() as conn:
            job = None
            if outcome.status in SETTLED_STEP:
                try:
                    job = await _lock_job(conn, claim.step.user_id, claim.step.job_id)
                except JobNotFound:
                    raise ClaimLost(claim.step.id) from None
            step = _left(await _lock_held(conn, claim), claim, outcome, now)
            await _save_steps(conn, [step])
            if job is not None:
                await _finish_if_settled(conn, job, now)
        return step


__all__ = ["Documents", "InMemoryDocumentJobStore", "PostgresDocumentJobStore", "ensure_tables"]
