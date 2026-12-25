"""Document runs on scripted models and an in-memory desk: evidence, the outline, revising, writing and gaps."""
from __future__ import annotations

import asyncio
import datetime
import re
import tempfile
import time
import unittest
from collections.abc import Mapping, Sequence
from typing import Any, cast

from langchain_core.messages import BaseMessage, HumanMessage

from tta_backend.harness.models import NO_BACKOFF, ModelChoice, NamedModel
from tta_backend.harness.results import Finding, Gap, Mode, Result
from tta_backend.harness.run_context import RunContext
from tta_backend.harness.testing import (
    RecordingEvents,
    ScriptedChatModel,
    ScriptedModels,
    env_factory,
    make_run_context,
    tool_call,
)
from tta_backend.harness.trace import Run, StepRecorder, new_run_id
from tta_backend.harness.workflows.answers import answerable
from tta_backend.harness.workflows.runner import (
    EXPIRED_REASON,
    AnswerRequired,
    BadAnswer,
    NotAsking,
    RunNotResumable,
    cancel_paused,
    expire_paused,
)
from tta_backend.harness.writing.draft import Draft
from tta_backend.harness.writing.evidence import DOCUMENT_STEP, eligible_runs
from tta_backend.harness.writing.outline import OUTLINE_FAILED, OUTLINE_INVALID, OUTLINE_STEP, outline_prompt
from tta_backend.harness.handles.model import Descriptor, HandleRecord, InlineScalar, new_handle_id
from tta_backend.harness.writing.evidence import Evidence, outline_view, printed_findings, writer_view
from tta_backend.harness.writing.port import (
    DeskArtifact,
    DeskBrief,
    DeskDocument,
    DeskSection,
    Proposed,
    SectionBusy,
)
from tta_backend.harness.writing.run import (
    BAD_REPLY,
    CHECK_STEP,
    LEASE_SECONDS,
    MAX_PARALLEL_SECTIONS,
    NO_DESK,
    NO_RUNS_REASON,
    NOT_FINISHED_REASON,
    NOTHING_TO_WRITE,
    OUTLINE_PROMPT,
    RESULTS_MISSING,
    REVISION_LIMIT,
    SECTION_BUSY,
    SECTION_FAILED,
    SECTION_GAP,
    SECTION_STAGE,
    STAFF_TEXT,
    WRITE_IT,
    WRITER_FAILED,
    WRITER_REFUSED,
    WRITER_TEXT,
    DocumentRefused,
    resume_document,
    start_document,
)
from tta_backend.harness.writing.writer import WRITE_STEP, writer_prompt

SECTION = re.compile(r"^This section: (.*)$", re.MULTILINE)
REFUSAL = "numbers: a number appears in text"
RUN = "run_" + "1" * 32


class TickingClock:
    """A clock a millisecond later on each reading, so runs started in turn sort in turn."""

    def __init__(self, start: datetime.datetime) -> None:
        self.moment = start

    def today(self) -> datetime.date:
        return self.moment.date()

    def now(self) -> datetime.datetime:
        self.moment += datetime.timedelta(milliseconds=1)
        return self.moment


class FakeDesk:
    """A document desk in memory that records every call. ``refuse[key]`` proposals or suggestions of a section
    are refused, ``busy`` keys cannot be claimed, ``broken`` keys raise on propose or suggest. ``documents`` are
    what a revision reads; section ids are ``{document_id}-{key}``."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.titles: dict[str, str] = {}
        self.leases: dict[str, str] = {}
        self.refuse: dict[str, int] = {}
        self.failures: tuple[str, ...] = (REFUSAL,)
        self.busy: set[str] = set()
        self.broken: set[str] = set()
        self.drafts: dict[str, Draft] = {}
        self.active = 0
        self.most_active = 0
        self.artifacts: dict[str, DeskArtifact] = {}
        self.describe_error: Exception | None = None
        # Per section key, the typed numbers a flagging proposal reports marked; and each proposal's flag_numbers.
        self.flags: dict[str, int] = {}
        self.flagging: list[bool] = []
        self.documents: dict[str, DeskDocument] = {}
        # Per document, every section key made, excluded ones included.
        self.keys: dict[str, list[str]] = {}
        # Per section id, where add_section placed it and whether it is hidden.
        self.placed: dict[str, tuple[str | None, bool]] = {}
        self.change_error: Exception | None = None

    @staticmethod
    def key(section_id: str) -> str:
        return section_id.rsplit("-", 1)[1]

    async def create(self, title: str) -> str:
        document_id = f"doc_{len(self.titles) + 1}"
        self.titles[document_id] = title
        self.calls.append(("create", title))
        return document_id

    async def add_section(
        self, document_id: str, *, key: str, title: str, guidance: str = "", after: str | None = None,
        hidden: bool = False,
    ) -> DeskSection:
        self.calls.append(("add_section", document_id, key, title, guidance))
        self.keys.setdefault(document_id, []).append(key)
        self.placed[f"{document_id}-{key}"] = (after, hidden)
        return DeskSection(id=f"{document_id}-{key}", version=1)

    async def next_key(self, document_id: str) -> str:
        known = self.documents.get(document_id)
        made = [*(s.key for s in known.sections), *self.keys.get(document_id, [])] if known else self.keys.get(document_id, [])
        return f"s{len(set(made)) + 1}"

    async def document(self, document_id: str) -> DeskDocument | None:
        self.calls.append(("document", document_id))
        return self.documents.get(document_id)

    async def propose_change(
        self, document_id: str, *, kind: Any, section_id: str, after: str | None = None, title: str | None = None,
        run_id: str, request: str,
    ) -> str:
        self.calls.append(("propose_change", document_id, kind, section_id, after, title, run_id, request))
        if self.change_error is not None:
            raise self.change_error
        return f"chg_{len(self.made('propose_change'))}"

    async def brief(self, section_id: str) -> DeskBrief | None:
        self.calls.append(("brief", section_id))
        for document in self.documents.values():
            for section in document.sections:
                if section.id == section_id:
                    current = (
                        ({"type": "paragraph", "parts": [{"type": "text", "text": section.excerpt}]},)
                        if section.excerpt else ()
                    )
                    return DeskBrief(
                        document_id=document.id, document_title=document.title, key=section.key, title=section.title,
                        guidance=section.guidance,
                        other_titles=tuple(s.title for s in document.sections if s.id != section_id),
                        version=2, run_ids=section.run_ids, current=current,
                    )
        return None

    async def suggest(
        self, section_id: str, draft: Draft, *, base_version: int, run_id: str, run_ids: Sequence[str],
        comment_id: str | None, flag_numbers: bool = False,
    ) -> Proposed:
        self.calls.append(("suggest", section_id, base_version, run_id, tuple(run_ids), comment_id))
        self.flagging.append(flag_numbers)
        await asyncio.sleep(0)
        key = self.key(section_id)
        if key in self.broken:
            raise RuntimeError("the store is down")
        if self.refuse.get(key, 0) > 0:
            self.refuse[key] -= 1
            return Proposed(accepted=False, failures=self.failures)
        self.drafts[section_id] = draft
        return Proposed(
            accepted=True, flagged=self.flags.get(key, 0) if flag_numbers else 0,
            revision_id=f"rev_{len(self.made('suggest'))}",
        )

    async def claim(self, section_id: str, *, run_id: str, seconds: float) -> DeskSection:
        self.calls.append(("claim", section_id, run_id, seconds))
        if self.key(section_id) in self.busy:
            raise SectionBusy(section_id)
        self.leases[section_id] = run_id
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        await asyncio.sleep(0.01)
        return DeskSection(id=section_id, version=2)

    async def release(self, section_id: str, *, run_id: str) -> None:
        self.calls.append(("release", section_id, run_id))
        if self.leases.get(section_id) == run_id:
            del self.leases[section_id]
            self.active -= 1

    async def propose(
        self, section_id: str, draft: Draft, *, base_version: int, run_id: str, run_ids: Sequence[str],
        flag_numbers: bool = False,
    ) -> Proposed:
        self.calls.append(("propose", section_id, base_version, run_id, tuple(run_ids)))
        self.flagging.append(flag_numbers)
        await asyncio.sleep(0)
        key = self.key(section_id)
        if key in self.broken:
            raise RuntimeError("the store is down")
        if self.refuse.get(key, 0) > 0:
            self.refuse[key] -= 1
            return Proposed(accepted=False, failures=self.failures)
        self.drafts[section_id] = draft
        return Proposed(accepted=True, flagged=self.flags.get(key, 0) if flag_numbers else 0)

    async def gap(
        self, section_id: str, *, missing: str, reason: str, run_id: str, run_ids: Sequence[str],
    ) -> Proposed:
        self.calls.append(("gap", section_id, missing, reason, run_id, tuple(run_ids)))
        return Proposed(accepted=True)

    async def title(self, document_id: str) -> str | None:
        return self.titles.get(document_id)

    async def describe(self, artifact_ids: Sequence[str]) -> Mapping[str, DeskArtifact]:
        self.calls.append(("describe", tuple(artifact_ids)))
        if self.describe_error is not None:
            raise self.describe_error
        return {i: self.artifacts[i] for i in artifact_ids if i in self.artifacts}

    def made(self, kind: str) -> list[tuple[Any, ...]]:
        return [call for call in self.calls if call[0] == kind]

    def writes(self) -> list[tuple[Any, ...]]:
        """Every call but describe, which only reads."""
        return [call for call in self.calls if call[0] != "describe"]


class Responder(ScriptedChatModel):
    """A scripted model whose every turn comes from ``respond(messages)``, for calls made together."""

    respond: Any = None

    def _turn(self, messages: list[BaseMessage], kwargs: dict[str, Any]) -> Any:
        self.script = [self.respond(messages)]
        self.position = 0
        return super()._turn(messages, kwargs)


def human(messages: Sequence[BaseMessage]) -> str:
    return next(m.text for m in messages if isinstance(m, HumanMessage))


def outline_call(title: str, *sections: tuple[str, Sequence[str], str]) -> Any:
    return tool_call("Outline", {
        "title": title,
        "sections": [{"title": t, "run_ids": list(runs), "guidance": g} for t, runs, g in sections],
    })


def draft_call(run_id: str | None = None, name: str = "max ozone") -> Any:
    parts: list[dict[str, Any]] = [{"type": "text", "text": "Ozone peaked at "}]
    if run_id is not None:
        parts.append({"type": "finding", "run_id": run_id, "name": name})
    return tool_call("Draft", {"blocks": [{"type": "paragraph", "parts": parts}]})


async def seed(
    context: RunContext,
    *,
    status: str = "done",
    findings: int = 1,
    charts: Sequence[str] = (),
    gaps: Sequence[str] = (),
    reason: str | None = None,
    parent: str | None = None,
    document: bool = False,
    saved: bool = True,
) -> str:
    """A finished run in the context's conversation with its saved result."""
    identity, traces = context.identity, context.storage.traces
    run_id = new_run_id()
    await traces.start_run(Run(
        id=run_id, user_id=identity.user_id, conversation_id=identity.conversation_id, mode=Mode.exploratory(),
        started=context.clock.now(), parent_run_id=parent,
    ))
    if document:
        recorder = StepRecorder(traces, identity.user_id, run_id, now=context.clock.now, monotonic=time.monotonic)
        async with recorder.step(kind="agent", step=DOCUMENT_STEP, params={"request": "Write it up."}):
            pass
    if saved:
        result = Result(
            status=cast(Any, status), mode=Mode.exploratory(), trace_id=run_id,
            findings=tuple(
                Finding(name="max ozone" if i == 0 else f"finding {i}", value=71 + i, unit="ppb",
                        region="New Jersey", period="June 2024", source_handle="h_source")
                for i in range(findings)
            ),
            charts=tuple(charts), gaps=tuple(Gap(step="s", reason=g) for g in gaps),
            reason=None if status == "done" else (reason or f"It ended {status}."),
        )
        await context.storage.results.put(identity.user_id, result)
    await traces.finish_run(identity.user_id, run_id, cast(Any, status), context.clock.now())
    return run_id


class WritingCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.desk = FakeDesk()
        self.events = RecordingEvents()
        self.clock = TickingClock(datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC))
        self.context = make_run_context(documents=self.desk, events=self.events, clock=self.clock)
        self.outlines: list[Any] = []
        self.drafts: dict[str, list[Any]] = {}
        self.model = Responder(respond=self.respond)
        self.build = env_factory(self.root, models=ScriptedModels({"agent_step": ModelChoice(NamedModel(self.model, "fake:writer"))}))

    def respond(self, messages: list[BaseMessage]) -> Any:
        found = SECTION.search(human(messages))
        if found is None:
            return self.outlines.pop(0)
        queue = self.drafts.get(found.group(1))
        return queue.pop(0) if queue else draft_call()

    async def start(self, request: str = "Write this up as a report.") -> Result:
        return await start_document(self.context, self.build, request, backoff=NO_BACKOFF)

    async def resume(self, run_id: str, answer: Any, **kw: Any) -> Result:
        return await resume_document(self.context, self.build, run_id, answer, backoff=NO_BACKOFF, **kw)

    async def entries(self, run_id: str) -> list[Any]:
        return await self.context.storage.traces.entries(self.context.identity.user_id, run_id)

    async def status(self, run_id: str) -> str:
        return (await self.context.storage.traces.get_run(self.context.identity.user_id, run_id)).status

    async def paused(self, *sections: tuple[str, Sequence[str], str], title: str = "Ozone report") -> Result:
        self.outlines.append(outline_call(title, *sections))
        result = await self.start()
        self.assertEqual(result.status, "needs_input", result.reason)
        return result

    def finished(self) -> list[str]:
        return [e["detail"]["status"] for e in self.events.progress_events if e["stage"] == "finished"]


class EvidenceTests(WritingCase):
    async def test_only_finished_top_level_runs_with_something_to_write_count(self):
        done = await seed(self.context)
        incomplete = await seed(self.context, status="incomplete")
        thin = await seed(self.context, status="insufficient_evidence", findings=0, gaps=["No monitors reported."])
        failed = await seed(self.context, status="failed", findings=0, gaps=["The retrieval failed."])
        charted = await seed(self.context, findings=0, charts=["chart_1"])
        await seed(self.context, status="cancelled")
        await seed(self.context, status="needs_input")
        await seed(self.context, parent=done)
        await seed(self.context, findings=0)
        await seed(self.context, document=True)
        await seed(self.context, saved=False)
        other = make_run_context(conversation_id="conv-2", stores=self.context.storage, clock=self.clock)
        await seed(other)

        found = await eligible_runs(self.context)
        self.assertEqual([e.run_id for e in found], [done, incomplete, thin, failed, charted])
        self.assertEqual([e.status for e in found], ["done", "incomplete", "insufficient_evidence", "failed", "done"])
        self.assertEqual(found[0].mode_label, "Exploratory")


class StartTests(WritingCase):
    async def test_the_outline_is_proposed_and_the_run_pauses_on_it(self):
        first = await seed(self.context)
        second = await seed(self.context, findings=0, charts=["chart_1"])
        self.outlines.append(outline_call(
            "Ozone report", ("Summary", [first, second, first], "Lead with the peak."), ("Maps", [second], ""),
        ))
        result = await self.start()

        self.assertEqual(result.status, "needs_input", result.reason)
        self.assertEqual(result.mode, Mode.exploratory())
        self.assertIsNone(result.reason)
        run_id = result.trace_id
        self.assertEqual(result.question, {
            "run_id": run_id, "step": OUTLINE_STEP, "kind": "pick_one", "question": OUTLINE_PROMPT,
            "prompt": OUTLINE_PROMPT, "options": [WRITE_IT],
            "outline": {"title": "Ozone report", "sections": [
                {"title": "Summary", "run_ids": [first, second], "guidance": "Lead with the peak."},
                {"title": "Maps", "run_ids": [second], "guidance": ""},
            ]},
        })
        self.assertTrue(answerable(result.question, run_id))
        self.assertEqual(await self.status(run_id), "needs_input")
        saved = await self.context.storage.results.get(self.context.identity.user_id, run_id)
        self.assertEqual(saved, result)

        [request, outline] = await self.entries(run_id)
        self.assertEqual((request.kind, request.step, request.params), ("agent", DOCUMENT_STEP, {"request": "Write this up as a report."}))
        self.assertEqual((outline.kind, outline.step, outline.status), ("agent", OUTLINE_STEP, "done"))
        self.assertEqual(outline.params, {"revision": 0, "attempt": 1, "runs": 2})
        self.assertEqual(outline.result["title"], "Ozone report")
        self.assertEqual(self.model.tools_offered, [["Outline"]])
        sent = human(self.model.received[0])
        self.assertIn("Request: Write this up as a report.", sent)
        self.assertIn(f'"run_id": "{first}"', sent)
        self.assertIn('"name": "max ozone", "value": 71, "unit": "ppb"', sent)
        self.assertEqual(self.finished(), ["needs_input"])
        self.assertEqual(self.desk.writes(), [])

    async def test_a_long_request_is_cut_to_a_thousand_characters(self):
        run = await seed(self.context)
        self.outlines.append(outline_call("Report", ("Summary", [run], "")))
        result = await self.start("x" * 1500)
        [request, _] = await self.entries(result.trace_id)
        self.assertEqual(request.params["request"], "x" * 1000)

    async def test_an_outline_with_problems_is_asked_again_once_with_them(self):
        run = await seed(self.context)
        stranger = "run_" + "f" * 32
        self.outlines.extend([
            outline_call("Report", ("Summary", [stranger], ""), ("summary", [run], "")),
            outline_call("Report", ("Summary", [run], "")),
        ])
        result = await self.start()

        self.assertEqual(result.status, "needs_input", result.reason)
        again = human(self.model.received[1])
        self.assertIn(f"Section 1 names {stranger}, which is not a listed run.", again)
        self.assertIn("Sections 1 and 2 have the same title.", again)
        attempts = [e.params["attempt"] for e in await self.entries(result.trace_id) if e.step == OUTLINE_STEP]
        self.assertEqual(attempts, [1, 2])

    async def test_a_second_outline_with_problems_fails_the_run(self):
        run = await seed(self.context)
        bad = outline_call("Report", ("Summary", [run], ""), ("Summary", [run], ""))
        self.outlines.extend([bad, bad])
        result = await self.start()
        self.assertEqual((result.status, result.reason), ("failed", OUTLINE_INVALID))
        self.assertEqual(await self.status(result.trace_id), "failed")
        self.assertEqual(self.finished(), ["failed"])

    async def test_models_that_fail_fail_the_run_with_fixed_wording(self):
        await seed(self.context)
        self.outlines.append(RuntimeError("provider down"))
        result = await self.start()
        self.assertEqual((result.status, result.reason), ("failed", OUTLINE_FAILED))
        [_, outline] = await self.entries(result.trace_id)
        self.assertEqual((outline.status, outline.failure_category), ("failed", "model_failure"))

    async def test_without_a_desk_nothing_starts(self):
        await seed(self.context)
        self.context = make_run_context(stores=self.context.storage, clock=self.clock)
        with self.assertRaises(DocumentRefused) as refused:
            await self.start()
        self.assertEqual(refused.exception.reason, NO_DESK)
        self.assertEqual(self.model.calls, 0)

    async def test_with_nothing_to_draw_on_nothing_starts(self):
        await seed(self.context, findings=0)
        with self.assertRaises(DocumentRefused) as refused:
            await self.start()
        self.assertEqual(refused.exception.reason, NOTHING_TO_WRITE)
        runs = await self.context.storage.traces.list_runs("user-a", "conv-1")
        self.assertEqual(len(runs), 1)


class ReplyTests(WritingCase):
    async def test_changes_go_back_to_the_proposer_with_the_current_outline(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        self.outlines.append(outline_call("Ozone report", ("Summary", [run], ""), ("Monitors", [run], "")))
        result = await self.resume(paused.trace_id, "Add a section on monitors.")

        self.assertEqual(result.status, "needs_input", result.reason)
        self.assertEqual([s["title"] for s in result.question["outline"]["sections"]], ["Summary", "Monitors"])
        sent = human(self.model.received[1])
        self.assertIn('Current outline: {"title": "Ozone report"', sent)
        self.assertIn("The user's changes: Add a section on monitors.", sent)
        self.assertIn("Request: Write this up as a report.", sent)
        revisions = [e.params["revision"] for e in await self.entries(paused.trace_id) if e.step == OUTLINE_STEP]
        self.assertEqual(revisions, [0, 1])
        self.assertEqual(self.desk.writes(), [])

    async def test_after_three_revisions_a_change_ends_the_run(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        for number in range(3):
            self.outlines.append(outline_call("Ozone report", ("Summary", [run], f"Take {number}.")))
            result = await self.resume(paused.trace_id, f"Change {number}.")
            self.assertEqual(result.status, "needs_input", result.reason)
        result = await self.resume(paused.trace_id, "One more change.")
        self.assertEqual((result.status, result.reason), ("failed", REVISION_LIMIT))
        self.assertEqual(self.model.calls, 4)
        self.assertEqual(await self.status(paused.trace_id), "failed")

    async def test_a_reply_that_is_not_text_is_a_bad_answer_and_nothing_is_resumed(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        for reply in (7, "   ", ["Write it"], "x" * 1001):
            with self.subTest(reply=reply), self.assertRaises(BadAnswer) as bad:
                await self.resume(paused.trace_id, reply)
            self.assertEqual(bad.exception.reason, BAD_REPLY)
        self.assertEqual(await self.status(paused.trace_id), "needs_input")

    async def test_other_replies_are_refused_as_for_a_workflow_run(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        with self.assertRaises(AnswerRequired):
            await self.resume(paused.trace_id, None)
        with self.assertRaises(NotAsking):
            await self.resume(paused.trace_id, WRITE_IT, step="days")
        with self.assertRaises(RunNotResumable):
            await self.resume(run, WRITE_IT)

    async def test_a_paused_document_run_is_cancelled_and_expired_like_any_paused_run(self):
        run = await seed(self.context)
        cancelled = await self.paused(("Summary", [run], ""))
        record = await self.context.storage.traces.get_run("user-a", cancelled.trace_id)
        result = await cancel_paused(self.context, cast(Any, None), self.build, record)
        self.assertEqual((result.status, result.question), ("cancelled", None))
        with self.assertRaises(NotAsking):
            await self.resume(cancelled.trace_id, WRITE_IT)

        expired = await self.paused(("Summary", [run], ""))
        self.clock.moment += datetime.timedelta(days=31)
        self.assertEqual(await expire_paused(self.context, cast(Any, None), self.build), (expired.trace_id,))
        saved = await self.context.storage.results.get("user-a", expired.trace_id)
        self.assertEqual((saved.status, saved.reason), ("cancelled", EXPIRED_REASON))
        self.assertEqual(self.desk.writes(), [])


class WriteTests(WritingCase):
    def assert_leases_paired(self) -> None:
        claims = [call[1] for call in self.desk.made("claim") if self.desk.key(call[1]) not in self.desk.busy]
        releases = [call[1] for call in self.desk.made("release")]
        self.assertEqual(sorted(claims), sorted(releases))
        for section_id in claims:
            order = [call[0] for call in self.desk.calls if len(call) > 1 and call[1] == section_id]
            self.assertEqual(order[0], "claim")
            self.assertEqual(order[-1], "release")
        self.assertEqual(self.desk.leases, {})

    async def test_write_it_writes_every_section_and_returns_the_document(self):
        first = await seed(self.context)
        second = await seed(self.context, findings=0, charts=["chart_1"])
        self.desk.artifacts["chart_1"] = DeskArtifact("chart_1", "figure", "heatmap", "NO2 map")
        paused = await self.paused(("Summary", [first, second], "Lead with the peak."), ("Maps", [second], "Show the map."))
        run_id = paused.trace_id
        self.drafts["Summary"] = [draft_call(first)]
        result = await self.resume(run_id, "  write   IT ")

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual((result.documents, result.gaps, result.mode), (("doc_1",), (), Mode.exploratory()))
        self.assertEqual(await self.status(run_id), "done")
        self.assertEqual(self.desk.writes()[:3], [
            ("create", "Ozone report"),
            ("add_section", "doc_1", "s1", "Summary", "Lead with the peak."),
            ("add_section", "doc_1", "s2", "Maps", "Show the map."),
        ])
        self.assertEqual(sorted(self.desk.made("claim")), [
            ("claim", "doc_1-s1", run_id, LEASE_SECONDS), ("claim", "doc_1-s2", run_id, LEASE_SECONDS),
        ])
        self.assertEqual(sorted(self.desk.made("propose")), [
            ("propose", "doc_1-s1", 2, run_id, (first, second)), ("propose", "doc_1-s2", 2, run_id, (second,)),
        ])
        self.assertEqual(self.desk.made("gap"), [])
        self.assert_leases_paired()
        cited = self.desk.drafts["doc_1-s1"].blocks[0]
        self.assertEqual(cited.parts[1].run_id, first)

        writer_calls = {SECTION.search(human(m)).group(1): human(m) for m in self.model.received[1:]}
        summary = writer_calls["Summary"]
        self.assertIn("Document: Ozone report", summary)
        self.assertIn("Other sections: Maps", summary)
        self.assertIn("Guidance: Lead with the peak.", summary)
        self.assertIn(f'"cite": {{"run_id": "{first}", "name": "max ozone"}}', summary)
        self.assertIn('"figures": [{"id": "chart_1", "kind": "heatmap", "title": "NO2 map"}]', writer_calls["Maps"])
        self.assertNotIn("chart_ids", writer_calls["Maps"])
        self.assertNotIn('"figures"', summary)
        self.assertIn("- NO2 map (in Maps)", summary)
        self.assertNotIn("Shown in another section", writer_calls["Maps"])
        self.assertIn("so show each of them once here", writer_calls["Maps"])
        self.assertNotIn("so show each of them once here", summary)
        # Once for the outline, once to place the figures, then once for each section.
        self.assertEqual(
            sorted(self.desk.made("describe")), [("describe", ("chart_1",))] * 4,
        )
        self.assertEqual(self.model.tools_offered[1:], [["Draft"], ["Draft"]])
        self.assertEqual(self.model.charges, [("document", "outline"), ("document", "writer"), ("document", "writer")])

        lines = [e for e in self.events.progress_events if e["stage"] == SECTION_STAGE]
        self.assertEqual(sorted(e["detail"]["key"] for e in lines), ["s1", "s2"])
        self.assertTrue(all(e["run_id"] == run_id for e in lines))
        self.assertEqual(self.finished(), ["needs_input", "done"])
        written = sorted(e.params["section"] for e in await self.entries(run_id) if e.step == WRITE_STEP)
        self.assertEqual(written, ["s1", "s2"])

    async def test_a_desk_that_cannot_describe_still_gets_the_section_written(self):
        run = await seed(self.context, charts=["chart_1"])
        self.desk.describe_error = RuntimeError("the store is down")
        paused = await self.paused(("Maps", [run], ""))
        self.drafts["Maps"] = [draft_call(run)]
        with self.assertLogs("tta_backend.harness.writing.run", level="WARNING"):
            result = await self.resume(paused.trace_id, WRITE_IT)
        self.assertEqual((result.status, result.gaps), ("done", ()))
        self.assertEqual(len(self.desk.made("propose")), 1)
        # Once for the outline, once to place the figures, once for the section.
        self.assertEqual(len(self.desk.made("describe")), 3)
        sent = human(self.model.received[-1])
        self.assertNotIn('"figures"', sent)
        self.assertNotIn('"tables"', sent)

    async def test_the_writer_reads_what_each_finding_prints_even_when_its_handles_cannot_be_read(self):
        run = await seed(self.context)
        paused = await self.paused(("Ozone", [run], ""))
        self.drafts["Ozone"] = [draft_call(run)]

        async def down(user_id: str, handle_id: str) -> Any:
            raise RuntimeError("the registry is down")

        self.context.storage.handles.get = down  # type: ignore[method-assign]
        with self.assertLogs("tta_backend.harness.writing.run", level="WARNING"):
            result = await self.resume(paused.trace_id, WRITE_IT)
        self.assertEqual((result.status, result.gaps), ("done", ()))
        self.assertIn('"name": "max ozone"}, "value": 71, "unit": "ppb", "period": "June 2024", "region": "New Jersey", '
                      '"prints": "71 ppb"', human(self.model.received[-1]))

    async def test_at_most_three_sections_are_written_at_once(self):
        run = await seed(self.context)
        paused = await self.paused(*((f"Part {n}", [run], "") for n in range(1, 6)))
        result = await self.resume(paused.trace_id, WRITE_IT)
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(self.desk.most_active, MAX_PARALLEL_SECTIONS)
        self.assertEqual([call[2] for call in self.desk.made("add_section")], ["s1", "s2", "s3", "s4", "s5"])
        self.assertEqual(len(self.desk.made("propose")), 5)
        self.assert_leases_paired()

    async def test_a_refused_draft_is_written_again_with_the_failures(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        self.desk.refuse["s1"] = 1
        result = await self.resume(paused.trace_id, WRITE_IT)

        self.assertEqual((result.status, result.gaps), ("done", ()))
        self.assertEqual(len(self.desk.made("propose")), 2)
        retry = human(self.model.received[-1])
        self.assertIn(f"The document checks refused your last draft:\n- {REFUSAL}", retry)
        entries = await self.entries(paused.trace_id)
        self.assertEqual([e.params["attempt"] for e in entries if e.step == WRITE_STEP], [1, 2])
        [check] = [e for e in entries if e.step == CHECK_STEP]
        self.assertEqual((check.kind, check.status, check.params), ("agent", "done", {"section": "s1", "attempt": 1}))
        self.assertEqual(check.result, {"accepted": False, "count": 1, "failures": [REFUSAL]})
        self.assert_leases_paired()

    async def test_the_last_attempt_keeps_typed_numbers_marked_and_says_so(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        self.desk.refuse["s1"] = 1
        self.desk.flags["s1"] = 2
        result = await self.resume(paused.trace_id, WRITE_IT)

        self.assertEqual((result.status, result.gaps), ("done", ()))
        self.assertEqual(self.desk.flagging, [False, True])
        self.assertEqual(result.disclosures, (
            'Section "Summary" has 2 numbers the writer typed rather than citing a finding; they are highlighted in the '
            "document for a person to check against the results.",
        ))
        checks = [e for e in await self.entries(paused.trace_id) if e.step == CHECK_STEP]
        self.assertEqual([(c.params["attempt"], c.result.get("accepted")) for c in checks], [(1, False), (2, True)])
        self.assertEqual(checks[1].result, {"accepted": True, "flagged": 2})

    async def test_a_first_draft_taken_is_not_flagged(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        self.desk.flags["s1"] = 2
        result = await self.resume(paused.trace_id, WRITE_IT)

        self.assertEqual((self.desk.flagging, result.disclosures), ([False], ()))

    async def test_a_refusal_with_many_long_failures_is_recorded_as_far_as_it_fits(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))
        many = tuple(f"failure {n}: " + "é" * 400 for n in range(25))
        self.desk.refuse["s1"] = 1
        self.desk.failures = many
        await self.resume(paused.trace_id, WRITE_IT)

        [check] = [e for e in await self.entries(paused.trace_id) if e.step == CHECK_STEP]
        self.assertEqual(check.result["count"], 25)
        self.assertTrue(1 <= len(check.result["failures"]) <= 10)
        self.assertTrue(all(len(f) <= 300 for f in check.result["failures"]))

    async def test_sections_that_cannot_be_written_become_gaps(self):
        done = await seed(self.context)
        failed = await seed(self.context, status="failed", findings=0, gaps=["No data."], reason="The retrieval failed.")
        thin = await seed(self.context, status="insufficient_evidence", findings=0, gaps=["Too few monitors."], reason=None)
        paused = await self.paused(
            ("Background", [], ""), ("Failed", [failed, thin], ""), ("Writer down", [done], ""), ("Refused", [done], ""),
        )
        run_id = paused.trace_id
        self.drafts["Writer down"] = [RuntimeError("provider down")]
        self.desk.refuse["s4"] = 2
        result = await self.resume(run_id, WRITE_IT)

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(result.documents, ("doc_1",))
        not_finished = NOT_FINISHED_REASON.format(reasons="The retrieval failed.; It ended insufficient_evidence.")
        expected = {
            "doc_1-s1": (STAFF_TEXT, NO_RUNS_REASON, ()),
            "doc_1-s2": (RESULTS_MISSING, not_finished, (failed, thin)),
            "doc_1-s3": (WRITER_TEXT, WRITER_FAILED.format(runs=done), (done,)),
            "doc_1-s4": (WRITER_TEXT, WRITER_REFUSED.format(runs=done), (done,)),
        }
        gaps = {call[1]: (call[2], call[3], call[5]) for call in self.desk.made("gap")}
        self.assertEqual(gaps, expected)
        self.assertTrue(all(call[4] == run_id for call in self.desk.made("gap")))
        titles = ["Background", "Failed", "Writer down", "Refused"]
        self.assertEqual(result.gaps, tuple(
            Gap(step=f"{SECTION_STAGE}.s{n}", reason=SECTION_GAP.format(title=title, reason=expected[f"doc_1-s{n}"][1]))
            for n, title in enumerate(titles, 1)
        ))
        self.assertEqual(len([c for c in self.desk.made("propose") if c[1] == "doc_1-s4"]), 2)
        self.assertEqual([c for c in self.desk.made("propose") if c[1] in ("doc_1-s1", "doc_1-s2", "doc_1-s3")], [])
        self.assert_leases_paired()

    async def test_a_failing_section_releases_its_lease_and_a_busy_one_is_skipped(self):
        run = await seed(self.context)
        paused = await self.paused(("Broken", [run], ""), ("Busy", [run], ""), ("Fine", [run], ""))
        self.desk.broken.add("s1")
        self.desk.busy.add("s2")
        result = await self.resume(paused.trace_id, WRITE_IT)

        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual([g.reason for g in result.gaps], [
            SECTION_GAP.format(title="Broken", reason=SECTION_FAILED),
            SECTION_GAP.format(title="Busy", reason=SECTION_BUSY),
        ])
        self.assertIn(("release", "doc_1-s1", paused.trace_id), self.desk.calls)
        self.assertNotIn(("release", "doc_1-s2", paused.trace_id), self.desk.calls)
        self.assertIn("doc_1-s3", self.desk.drafts)
        self.assert_leases_paired()

    async def test_a_desk_that_fails_to_create_the_document_fails_the_run(self):
        run = await seed(self.context)
        paused = await self.paused(("Summary", [run], ""))

        async def broken(title: str) -> str:
            raise RuntimeError("the store is down")

        self.desk.create = broken
        result = await self.resume(paused.trace_id, WRITE_IT)
        self.assertEqual(result.status, "failed")
        self.assertEqual(await self.status(paused.trace_id), "failed")
        self.assertEqual(self.finished(), ["needs_input", "failed"])


class PrintedFindingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_finding_prints_at_the_reporting_decimals_its_handles_name(self):
        context = make_run_context()
        user_id = context.identity.user_id
        now = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        source = HandleRecord(
            id=new_handle_id("scalar"), kind="scalar", origin="derived", user_id=user_id, conversation_id="conv-1",
            descriptor=Descriptor(summary="Ozone maximum", quantity="Ozone concentration", unit="ppm", product="EPA AQS"),
            operation="operations.reduce", created_at=now, payload=InlineScalar(value=0.0709),
        )
        await context.storage.handles.mint(source)
        result = Result(status="done", mode=Mode.exploratory(), trace_id=RUN, findings=(
            Finding(name="peak", value=0.0709, unit="ppm", source_handle=source.id),
            Finding(name="gone", value=0.0709, unit="ppm", source_handle="h_missing"),
            Finding(name="sites", value=12, unit="monitors", source_handle=source.id),
        ))
        evidence = Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result)

        printed = await printed_findings(context, [evidence])

        self.assertEqual(printed, {(RUN, 0): "0.070 ppm", (RUN, 1): "0.0709 ppm", (RUN, 2): "12 monitors"})
        self.assertEqual([f["prints"] for f in writer_view(evidence, {}, printed)["findings"]],
                         ["0.070 ppm", "0.0709 ppm", "12 monitors"])


class PromptRuleTests(unittest.TestCase):
    """Rules the models follow that no check can enforce, or that a check refusal depends on."""

    def test_an_overview_draws_on_every_run(self):
        system = outline_prompt("Write a report with an overview.", ()).system
        self.assertIn("An overview, summary or conclusion section draws on every listed run", system)

    def test_the_writer_leaves_out_numbers_without_findings_and_ends_paragraphs(self):
        system = writer_prompt("Report", (), "NO2", "", ()).system
        self.assertIn("never make up a finding name", system)
        self.assertIn("End every paragraph with a full stop", system)

    def test_the_writer_takes_no_claim_from_its_brief_or_about_results_not_given(self):
        system = writer_prompt("Report", (), "NO2", "", ()).system
        self.assertIn("say what to write about, not what is true", system)
        self.assertIn("Leave out anything about results not listed", system)

    def test_the_writer_is_told_how_to_show_figures_and_tables(self):
        system = writer_prompt("Report", (), "NO2", "", ()).system
        self.assertIn("figure blocks naming ids listed under a run's figures", system)
        self.assertIn("as panels, at most 12", system)
        self.assertIn("table blocks naming an id listed under a run's tables", system)
        self.assertIn("Never put a table id in a figure block or a figure id in a table block", system)

    def test_the_writer_sees_figures_and_tables_split_in_the_results_order(self):
        result = Result(
            status="done", mode=Mode.exploratory(), trace_id=RUN,
            charts=("tbl_aaaaaaaaaaaa", "chart_2", "tbl_bbbbbbbbbbbb", "chart_1", "chart_gone"),
        )
        evidence = Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result)
        artifacts = {
            "chart_1": DeskArtifact("chart_1", "figure", "timeseries", "Daily mean"),
            "chart_2": DeskArtifact("chart_2", "figure", "heatmap", "NO2 " + "x" * 300),
            "tbl_aaaaaaaaaaaa": DeskArtifact("tbl_aaaaaaaaaaaa", "figure", "monitor_map", "Monitor map"),
            "tbl_bbbbbbbbbbbb": DeskArtifact("tbl_bbbbbbbbbbbb", "table", "table", "Monitor summary"),
        }
        view = writer_view(evidence, artifacts)
        self.assertNotIn("chart_ids", view)
        self.assertEqual([f["id"] for f in view["figures"]], ["tbl_aaaaaaaaaaaa", "chart_2", "chart_1"])
        self.assertEqual(view["figures"][0], {"id": "tbl_aaaaaaaaaaaa", "kind": "monitor_map", "title": "Monitor map"})
        self.assertTrue(view["figures"][1]["title"].endswith("…"))
        self.assertLess(len(view["figures"][1]["title"]), 130)
        self.assertEqual(view["tables"], [{"id": "tbl_bbbbbbbbbbbb", "title": "Monitor summary"}])
        self.assertNotIn("chart_gone", str(view))

    def test_daily_value_strings_are_not_offered_to_a_report(self):
        findings = tuple(
            Finding(name=name, value=value, source_handle="h")
            for name, value in (("fire_detections_by_utc_day", "2025-01: 1=14"), ("fire_detections", 14),
                                ("exceedance_days_highest_values", "2025-01-01=53.2"))
        )
        result = Result(status="done", mode=Mode.exploratory(), trace_id=RUN, findings=findings)
        evidence = Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result)
        view = writer_view(evidence, {}, {(RUN, 1): "14 fires"})
        self.assertEqual([(f["cite"]["name"], f["prints"]) for f in view["findings"]], [("fire_detections", "14 fires")])
        self.assertEqual([f["name"] for f in outline_view(evidence)["findings"]], ["fire_detections"])

    def test_the_writer_is_told_not_to_hint_at_causes_and_to_name_areas(self):
        system = writer_prompt("Report", (), "NO2", "", ()).system
        self.assertIn("Never say or hint that one thing caused, contributed to", system)
        self.assertIn("name the area and period it covers", system)

    def test_a_run_with_nothing_described_has_no_figures_or_tables_keys(self):
        result = Result(status="done", mode=Mode.exploratory(), trace_id=RUN, charts=("chart_1",))
        view = writer_view(Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result), {})
        self.assertNotIn("figures", view)
        self.assertNotIn("tables", view)

    def test_the_prompt_carries_the_described_artifacts(self):
        result = Result(status="done", mode=Mode.exploratory(), trace_id=RUN, charts=("chart_1",))
        evidence = Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result)
        artifacts = {"chart_1": DeskArtifact("chart_1", "figure", "timeseries", "Daily mean")}
        prompt = writer_prompt("Report", (), "NO2", "", (evidence,), artifacts=artifacts)
        self.assertIn('"figures": [{"id": "chart_1", "kind": "timeseries", "title": "Daily mean"}]', prompt.human)

    def test_the_outline_sees_each_runs_figures_and_tables_by_kind_and_title(self):
        result = Result(status="done", mode=Mode.exploratory(), trace_id=RUN,
                        charts=("chart_1", "tbl_bbbbbbbbbbbb", "chart_gone"))
        evidence = Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result)
        artifacts = {
            "chart_1": DeskArtifact("chart_1", "figure", "timeseries", "Daily mean"),
            "tbl_bbbbbbbbbbbb": DeskArtifact("tbl_bbbbbbbbbbbb", "table", "table", "Monitor summary"),
        }

        view = outline_view(evidence, artifacts)
        prompt = outline_prompt("Report with a table.", (evidence,), artifacts=artifacts)

        self.assertEqual(view["figures"], [{"kind": "timeseries", "title": "Daily mean"}])
        self.assertEqual(view["tables"], [{"title": "Monitor summary"}])
        self.assertNotIn("charts", view)
        self.assertIn('"tables": [{"title": "Monitor summary"}]', prompt.human)
        self.assertIn("never fold a requested table or figure into another section", prompt.system)

    def test_the_outline_counts_charts_when_nothing_was_described(self):
        result = Result(status="done", mode=Mode.exploratory(), trace_id=RUN, charts=("chart_1", "chart_2"))
        evidence = Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result)

        view = outline_view(evidence, {})

        self.assertEqual(view["charts"], 2)
        self.assertNotIn("figures", view)

    def test_the_writer_is_told_a_finding_prints_as_its_prints_text(self):
        system = writer_prompt("Report", (), "NO2", "", ()).system
        self.assertIn("A finding part prints exactly as its prints text", system)
        self.assertIn("never type its unit again after it", system)
        self.assertIn("supply the noun, as in \"11 monitor-days exceeded\", not \"11 count of\"", system)
        self.assertNotIn("prints as its value followed by its unit", system)

    def test_the_writer_never_opens_a_sentence_with_a_finding(self):
        system = writer_prompt("Report", (), "NO2", "", ()).system
        self.assertIn("Never open a sentence with a finding part", system)
        self.assertIn("Every number stays a finding part", system)

    def test_the_writer_keeps_captions_to_what_the_figure_shows(self):
        system = writer_prompt("Report", (), "NO2", "", ()).system
        self.assertIn("caption never restates what was measured, where, when or the source; code adds those", system)
        self.assertIn("in one sentence, or is left out", system)

    def test_each_finding_the_writer_reads_says_what_it_prints(self):
        result = Result(status="done", mode=Mode.exploratory(), trace_id=RUN, findings=(
            Finding(name="days", value="2024-06-03, 2024-06-04, 2024-06-26", unit="date", source_handle="h_1"),
            Finding(name="exceedances", value=11, unit="count", source_handle="h_1"),
            Finding(name="area", value=138940.5, unit="km2", source_handle="h_1"),
            Finding(name="peak", value=0.0709, unit="ppm", source_handle="h_1"),
        ))
        evidence = Evidence(run_id=RUN, mode_label="exploratory", status="done", result=result)

        view = writer_view(evidence, {})
        exact = writer_view(evidence, {}, {(RUN, 3): "0.070 ppm"})

        self.assertEqual([f["prints"] for f in view["findings"]],
                         ["June 3, 4 and 26, 2024", "11", "138,941 km²", "0.0709 ppm"])
        self.assertEqual(view["findings"][1], {
            "cite": {"run_id": RUN, "name": "exceedances"}, "value": 11, "unit": "count", "prints": "11",
        })
        self.assertEqual(exact["findings"][3]["prints"], "0.070 ppm")
        prompt = writer_prompt("Report", (), "NO2", "", (evidence,), printed={(RUN, 3): "0.070 ppm"})
        self.assertIn('"prints": "0.070 ppm"', prompt.human)
        self.assertNotIn("prints", str(outline_view(evidence)))

    def test_a_refused_draft_is_told_to_rewrite_the_sentence(self):
        prompt = writer_prompt("Report", (), "NO2", "", (), failures=["references: no finding named 'x'."])
        self.assertIn("rewrite its sentence so it reads whole without it", prompt.human)
        self.assertNotIn("rewrite its sentence", writer_prompt("Report", (), "NO2", "", ()).human)


if __name__ == "__main__":
    unittest.main()
