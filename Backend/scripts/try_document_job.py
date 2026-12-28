"""
Create a small document job by hand and watch the running app carry it out. It downloads real satellite data.

Run it in the backend container:
    python scripts/try_document_job.py start
    python scripts/try_document_job.py watch
    python scripts/try_document_job.py remove

``watch`` can be stopped and run again at any time: the app does the work, and this only reads it.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tta_backend.document_jobs.model import UNFINISHED_JOB, DocumentJob, JobStep, NewStep
from tta_backend.document_jobs.store import PostgresDocumentJobStore
from tta_backend.documents.store import PostgresDocumentStore
from tta_backend.utils.db import close_db_pool, init_db_pool, pg_connection

TITLE = "Document job test"
OUTLINE = "try-document-job"
_ABOUT = {"quantity": "no2_tropospheric_column", "area": "New Jersey"}
FIRST_DAY = datetime.date(2024, 7, 3)


def _evidence(key: str, workflow: str, version: int, *after: str, **inputs: Any) -> NewStep:
    return NewStep(
        key=key, kind="evidence", depends_on=after,
        inputs={"workflow": workflow, "version": version, "inputs": {**_ABOUT, **inputs}},
    )


def steps_for(first_day: datetime.date) -> tuple[NewStep, ...]:
    """Two maps that can be made together, then a comparison of the two days that waits for both."""
    first, second = (
        {"start": day.isoformat(), "end": day.isoformat()} for day in (first_day, first_day + datetime.timedelta(days=1))
    )
    return (
        _evidence("map-first-day", "map", 4, dates=first),
        _evidence("map-second-day", "map", 4, dates=second),
        _evidence("compare-days", "period-comparison", 2, "map-first-day", "map-second-day", first=first, second=second),
    )


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


async def _the_user() -> str:
    async with pg_connection() as conn:
        rows = await (await conn.execute("SELECT DISTINCT user_id FROM documents LIMIT 2")).fetchall()
    if len(rows) != 1:
        raise SystemExit("Name the user the job is for with --user: the documents here are not all one user's.")
    return str(rows[0][0])


async def _newest(store: PostgresDocumentJobStore, user_id: str) -> DocumentJob:
    async with pg_connection() as conn:
        row = await (await conn.execute(
            "SELECT id FROM document_jobs WHERE user_id = %s AND outline = %s ORDER BY seq DESC LIMIT 1",
            (user_id, OUTLINE),
        )).fetchone()
    if row is None:
        raise SystemExit("There is no test job. Make one with: start")
    return await store.get_job(user_id, row[0])


def _line(step: JobStep) -> str:
    parts = [f"{step.key:<14} {step.status:<8}"]
    if step.attempts:
        parts.append(f"picked up again {step.attempts}x")
    if step.status == "waiting" and step.next_check_at is not None:
        parts.append(f"next check {step.next_check_at:%H:%M:%S} UTC")
    if step.reason:
        parts.append(step.reason)
    if step.question is not None:
        parts.append(f"asks: {step.question.get('question') or step.question}")
    return "  ".join(parts)


async def start(store: PostgresDocumentJobStore, user_id: str, first_day: datetime.date) -> None:
    steps = steps_for(first_day)
    document = await PostgresDocumentStore(pg_connection).create_document(user_id, TITLE)
    job = await store.create_job(user_id, document.id, steps, outline=OUTLINE, outline_version=1, now=_now())
    print(f"Created {job.id} with {len(steps)} steps. The app starts on it within a few seconds.")


async def watch(store: PostgresDocumentJobStore, user_id: str, minutes: float) -> None:
    job_id = (await _newest(store, user_id)).id
    shown: dict[str, str] = {}
    until = time.monotonic() + minutes * 60
    while True:
        # Before the steps, so a job read as finished has every step settled.
        job = await store.get_job(user_id, job_id)
        steps = await store.steps(user_id, job_id)
        for step in steps:
            line = _line(step)
            if shown.get(step.id) != line:
                shown[step.id] = line
                print(f"{_now():%H:%M:%S}  {line}", flush=True)
        if job.status not in UNFINISHED_JOB:
            gaps = sum(step.status == "gap" for step in steps)
            print(f"The job is {job.status}" + (f", with {gaps} of {len(steps)} steps left as gaps." if gaps else "."))
            return
        if time.monotonic() >= until:
            print("Still going. Run watch again to keep looking.")
            return
        await asyncio.sleep(1)


async def remove(store: PostgresDocumentJobStore, user_id: str) -> None:
    job = await _newest(store, user_id)
    if job.status in UNFINISHED_JOB:
        await store.cancel_job(user_id, job.id, now=_now())
    async with pg_connection() as conn:
        # The job and its steps go with the document.
        await conn.execute(
            "DELETE FROM documents WHERE id = %s AND user_id = %s AND title = %s", (job.document_id, user_id, TITLE),
        )
    print(f"Removed {job.id} and its test document.")


async def run(args: argparse.Namespace) -> None:
    await init_db_pool()
    try:
        store = PostgresDocumentJobStore(pg_connection)
        user_id = args.user or await _the_user()
        if args.command == "start":
            await start(store, user_id, args.first_day)
        elif args.command == "watch":
            await watch(store, user_id, args.minutes)
        else:
            await remove(store, user_id)
    finally:
        await close_db_pool()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a small document job and watch the app carry it out.")
    parser.add_argument("command", choices=["start", "watch", "remove"])
    parser.add_argument("--user", help="the user id the job is for; by default the only one with documents")
    parser.add_argument(
        "--first-day", type=datetime.date.fromisoformat, default=FIRST_DAY,
        help="start: the first of the two days, as 2024-07-03; data already downloaded is not downloaded again",
    )
    parser.add_argument("--minutes", type=float, default=30, help="how long watch keeps looking")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
