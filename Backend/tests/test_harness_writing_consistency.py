"""The consistency reviewer: its prompt, a scripted model's answer recorded as a step, and the checks on what it returns."""
from __future__ import annotations

import datetime
import tempfile
import unittest
from typing import Any

from langchain_core.messages import SystemMessage

from tests.test_harness_writing_run import human
from tta_backend.harness.models import NO_BACKOFF, ModelChoice, NamedModel
from tta_backend.harness.results import Mode
from tta_backend.harness.testing import ScriptedChatModel, ScriptedModels, env_factory, make_run_context, tool_call
from tta_backend.harness.trace import Run, new_run_id
from tta_backend.harness.writing.consistency import (
    CHANGED_NOTE,
    HELD_NOTE,
    MAX_CONFLICTS,
    MAX_OPEN,
    PERSONS_NOTE,
    REVIEW_STEP,
    SYSTEM,
    UNSURE_NOTE,
    WITHIN_UNSURE_NOTE,
    Conflict,
    Conflicts,
    Decision,
    Found,
    OpenConflict,
    ReviewedSection,
    checked,
    decide,
    find_conflicts,
    fingerprint,
    kept,
    locate,
    normalised,
    review_prompt,
    sort_out,
)

USER = "user-a"
START = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


def sections(*, intro_changed: bool = True, results_changed: bool = True, persons: frozenset[int] = frozenset()) -> list[ReviewedSection]:
    return [
        ReviewedSection(
            key="intro", title="Introduction", changed=intro_changed,
            blocks=("Smoke reached New Jersey on June 7.", "The  episode lasted\nthree days."),
        ),
        ReviewedSection(
            key="results", title="Results", changed=results_changed,
            blocks=("Smoke reached New Jersey on June 6.", "PM2.5 exceeded the standard."),
            persons=persons,
        ),
    ]


def conflict_args(**overrides: Any) -> dict[str, Any]:
    """A conflict as the model sends it, unchecked."""
    values = {
        "section": "intro", "quote": "on June 7", "other_section": "results", "other_quote": "on June 6",
        "reason": "The two sections give different arrival dates.", "fix": "section", "same_subject": True,
        "certain": True,
    }
    return {**values, **overrides}


def conflict(**overrides: Any) -> Conflict:
    return Conflict(**conflict_args(**overrides))


def answer(*conflicts: Conflict) -> Conflicts:
    return Conflicts(conflicts=conflicts)


class PromptTests(unittest.TestCase):
    def test_the_prompt_gives_the_title_each_sections_key_title_flag_and_numbered_blocks(self):
        prompt = review_prompt("Smoke report", [
            *sections(results_changed=False), ReviewedSection(key="empty", title="Empty", changed=True, blocks=()),
        ])
        self.assertEqual(prompt.system, SYSTEM)
        self.assertTrue(prompt.human.startswith("Document: Smoke report\n"))
        self.assertIn(
            'Section key: "intro"\nTitle: Introduction\nChanged since the last review: yes\n'
            "[1] Smoke reached New Jersey on June 7.\n[2] The  episode lasted\nthree days.",
            prompt.human,
        )
        self.assertIn('Section key: "results"\nTitle: Results\nChanged since the last review: no\n[1] Smoke', prompt.human)
        self.assertIn('Section key: "empty"\nTitle: Empty\nChanged since the last review: yes\n(no text)', prompt.human)
        self.assertNotIn("Already raised", prompt.human)

    def test_conflicts_still_open_are_listed_last_up_to_the_limit(self):
        still_open = [OpenConflict(key="intro", quote='on "June" 7', other_key="results", other_quote="on June 6")] * (
            MAX_OPEN + 3
        )
        prompt = review_prompt("Smoke report", sections(), still_open)
        listed = prompt.human.split("\n\nAlready raised, with comments still open:\n")[1].split("\n")
        self.assertEqual(len(listed), MAX_OPEN)
        self.assertEqual(listed[0], '- "intro" says "on \\"June\\" 7"; "results" says "on June 6"')

    def test_the_rules_say_what_to_look_for_and_what_to_leave(self):
        for wording in (
            "cannot both be true", "dates, event names, sites, pollutants, whether something exceeded a standard",
            "counts, method wording", "conclusion that no longer matches a finding",
            "Do not judge whether the science is right", "Do not report wording or style", "word for word",
            "Prefer the side not changed since the last review, unless the findings show the changed side is wrong",
            '"unsure" when you cannot tell', f"at most {MAX_CONFLICTS}", "calling Conflicts once",
            'Do not report a disagreement listed under "Already raised", even quoted differently',
            "in two different sections, or within one section", "give its key as both, quoting each statement separately",
            "two quotes that share words are one statement, not a conflict",
            "Statements about different dates, periods, places or events do not conflict",
            "a date inside a stated range does not conflict with that range",
            "If your reason would say they may not conflict, leave the pair out",
            "same_subject: true only when both statements are about the same date or period",
            "certain: true only when the two definitely cannot both be true", "A pair with either false is not a conflict",
        ):
            self.assertIn(wording, SYSTEM)


class AnswerTests(unittest.TestCase):
    def test_more_conflicts_than_allowed_keep_the_first_ones(self):
        many = [conflict_args(reason=f"Reason {n}.") for n in range(MAX_CONFLICTS + 3)]
        parsed = Conflicts.model_validate({"conflicts": many})
        self.assertEqual([c.reason for c in parsed.conflicts], [f"Reason {n}." for n in range(MAX_CONFLICTS)])

    def test_an_unknown_fix_or_an_empty_quote_does_not_fit(self):
        with self.assertRaises(ValueError):
            Conflicts.model_validate({"conflicts": [conflict_args(fix="both")]})
        with self.assertRaises(ValueError):
            Conflicts.model_validate({"conflicts": [conflict_args(quote="")]})

    def test_no_conflicts_is_an_empty_list(self):
        self.assertEqual(Conflicts.model_validate({"conflicts": []}).conflicts, ())


class FindConflictsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = ScriptedChatModel()
        self.context = make_run_context()
        self.build = env_factory(tmp.name, models=ScriptedModels({"agent_step": ModelChoice(NamedModel(self.model, "fake:reviewer"))}))
        self.run_id = new_run_id()
        await self.context.storage.traces.start_run(Run(
            id=self.run_id, user_id=USER, conversation_id="conv-1", mode=Mode.exploratory(), started=START,
        ))
        self.env = await self.build(self.context, self.run_id)

    async def entries(self) -> list[Any]:
        return await self.context.storage.traces.entries(USER, self.run_id)

    async def test_the_answer_is_parsed_and_the_call_recorded_as_a_review_step(self):
        self.model.script = [tool_call("Conflicts", {"conflicts": [conflict_args()]}, usage=(120, 30))]
        found = await find_conflicts(self.env, "Smoke report", sections(results_changed=False), backoff=NO_BACKOFF)

        assert found is not None
        self.assertEqual(found.answer.conflicts, (conflict(),))
        self.assertEqual([f.quote for f in found.kept], ["on June 7"])
        [sent] = self.model.received
        self.assertEqual(self.model.charges, [("unknown", "reviewer")])
        self.assertEqual(next(m.text for m in sent if isinstance(m, SystemMessage)), SYSTEM)
        self.assertIn("[1] Smoke reached New Jersey on June 6.", human(sent))
        [entry] = await self.entries()
        self.assertEqual((entry.kind, entry.step, entry.status), ("agent", REVIEW_STEP, "done"))
        self.assertEqual(entry.params, {"sections": ["intro", "results"], "changed": ["intro"], "open": 0})
        self.assertEqual((entry.result["conflicts"], entry.result["kept"]), (1, 1))
        self.assertEqual(entry.result["answer"], [{**conflict_args(), "outcome": "kept"}])
        self.assertEqual((entry.result["input_tokens"], entry.result["output_tokens"]), (120, 30))

    async def test_every_conflict_given_is_recorded_with_why_any_was_left_out(self):
        raised = fingerprint("intro", "on June 7", "results", "on June 6")
        given = [
            conflict_args(), conflict_args(quote="on June 8"), conflict_args(section="methods"),
            conflict_args(quote="Smoke reached", reason="Odd\x00 one."),
        ]
        self.model.script = [tool_call("Conflicts", {"conflicts": given})]
        found = await find_conflicts(self.env, "Smoke report", sections(), raised={raised}, backoff=NO_BACKOFF)

        assert found is not None
        self.assertEqual([f.quote for f in found.kept], ["Smoke reached"])
        self.assertEqual(found.left_out, {0: "raised_before", 1: "quote_not_found", 2: "unknown_section"})
        [entry] = await self.entries()
        self.assertEqual((entry.result["conflicts"], entry.result["kept"]), (4, 1))
        self.assertEqual(
            [(c["quote"], c["outcome"]) for c in entry.result["answer"]],
            [("on June 7", "raised_before"), ("on June 8", "quote_not_found"), ("on June 7", "unknown_section"),
             ("Smoke reached", "kept")],
        )
        self.assertEqual(entry.result["answer"][3]["reason"], "Odd one.")

    async def test_no_model_answering_gives_none_and_a_failed_step(self):
        self.model.script = [RuntimeError("provider down")] * 6
        self.assertIsNone(await find_conflicts(self.env, "Smoke report", sections(), backoff=NO_BACKOFF))
        [entry] = await self.entries()
        self.assertEqual((entry.step, entry.status), (REVIEW_STEP, "failed"))

    async def test_an_answer_that_never_fits_gives_none(self):
        bad = tool_call("Conflicts", {"conflicts": [conflict_args(fix="both")]})
        self.model.script = [bad, bad, bad, bad]
        self.assertIsNone(await find_conflicts(self.env, "Smoke report", sections(), backoff=NO_BACKOFF))
        [entry] = await self.entries()
        self.assertEqual(entry.status, "failed")


class CheckTests(unittest.TestCase):
    def test_whitespace_runs_are_one_space(self):
        self.assertEqual(normalised("  The \n episode\tlasted  "), "The episode lasted")

    def test_a_quote_is_found_in_one_block_whitespace_normalised(self):
        blocks = sections()[0].blocks
        self.assertEqual(locate(blocks, "on June 7"), 0)
        self.assertEqual(locate(blocks, "episode lasted three days"), 1)
        self.assertIsNone(locate(blocks, "June 7. The episode"))
        self.assertIsNone(locate(blocks, "June 8"))
        self.assertIsNone(locate(blocks, "   "))

    def test_a_good_conflict_is_kept_with_its_blocks_and_normalised_quotes(self):
        [found] = checked(answer(conflict(quote="The episode  lasted three days", other_quote="exceeded the standard")), sections())
        self.assertEqual((found.section, found.quote, found.block), ("intro", "The episode lasted three days", 1))
        self.assertEqual((found.other_section, found.other_quote, found.other_block), ("results", "exceeded the standard", 1))
        self.assertEqual(found.fingerprint, fingerprint("intro", "The episode lasted three days", "results", "exceeded the standard"))

    def test_a_reason_loses_what_a_document_cannot_store(self):
        [found] = checked(answer(conflict(reason="Different\x00 dates.")), sections())
        self.assertEqual(found.reason, "Different dates.")

    def test_bad_keys_the_same_statement_twice_and_quotes_not_found_are_dropped(self):
        dropped = [
            conflict(section="methods"),
            conflict(other_section="methods"),
            conflict(other_section="intro", other_quote="on June 7"),
            conflict(quote="on June 8"),
            conflict(other_quote="on June 8"),
            conflict(quote="June 7. The episode"),
        ]
        self.assertEqual(checked(answer(*dropped), sections()), [])

    def test_a_repeat_within_one_answer_is_dropped_either_way_round(self):
        first = conflict()
        swapped = conflict(
            section="results", quote="on  June 6", other_section="intro", other_quote="on June 7", fix="other_section",
        )
        found = checked(answer(first, swapped, conflict(quote="New Jersey on June 7")), sections())
        self.assertEqual([f.quote for f in found], ["on June 7", "New Jersey on June 7"])

    def test_the_fingerprint_is_the_same_whichever_side_is_first(self):
        one = fingerprint("intro", "on June 7", "results", "on  June\n6")
        self.assertEqual(one, fingerprint("results", "on June 6", "intro", "on June 7"))
        self.assertNotEqual(one, fingerprint("intro", "on June 7", "results", "on June 5"))
        self.assertEqual(len(one), 64)

    def test_two_statements_in_one_section_are_kept(self):
        [found] = checked(answer(conflict(other_section="intro", other_quote="lasted three days")), sections())
        self.assertTrue(found.within)
        self.assertEqual((found.section, found.block, found.other_section, found.other_block), ("intro", 0, "intro", 1))
        # The same statement, or one inside the other, is not two.
        self.assertEqual(checked(answer(conflict(other_section="intro", other_quote="June 7")), sections()), [])

    def test_two_quotes_overlapping_in_one_block_of_a_section_are_one_statement(self):
        overlapping = conflict(quote="reached New Jersey on June 7", other_section="intro", other_quote="Smoke reached New Jersey")
        found, left_out = sort_out(answer(overlapping), sections())
        self.assertEqual((found, left_out), ([], {0: "same_statement"}))
        # Apart in one block, they are two statements.
        apart = conflict(quote="on June 7", other_section="intro", other_quote="Smoke reached")
        [kept_one] = checked(answer(apart), sections())
        self.assertEqual((kept_one.block, kept_one.other_block), (0, 0))
        # The same words in two sections are not one statement.
        self.assertEqual(len(checked(answer(conflict(quote="Smoke reached", other_quote="Smoke reached")), sections())), 1)

    def test_a_live_answer_quoting_one_sentence_twice_is_left_out(self):
        plumes = ReviewedSection(key="s4", title="Smoke Plume Extent", changed=False, blocks=(
            "NOAA HMS satellite data for June 7, 2023 show smoke plumes over New Jersey. The analysis detected 6 plumes "
            "over the state, comprising light:2, medium:2, heavy:2 of light, medium, and heavy density.",
        ))
        given = conflict(
            section="s4", quote="The analysis detected 6 plumes over the state, comprising light:2, medium:2, heavy:2",
            other_section="s4",
            other_quote="NOAA HMS satellite data for June 7, 2023 show smoke plumes over New Jersey. The analysis detected 6 plumes over the state",
            fix="unsure",
        )
        self.assertEqual(sort_out(answer(given), [plumes]), ([], {0: "same_statement"}))

    def test_a_pair_the_reviewer_says_is_about_different_things_or_may_both_be_true_is_left_out(self):
        given = answer(conflict(same_subject=False), conflict(quote="Smoke reached", certain=False), conflict(quote="New Jersey"))
        found, left_out = sort_out(given, sections())
        self.assertEqual([f.quote for f in found], ["New Jersey"])
        self.assertEqual(left_out, {0: "not_a_conflict", 1: "not_a_conflict"})

    def test_an_earlier_pair_quoted_differently_counts_as_raised_before(self):
        earlier = OpenConflict(key="intro", quote="New Jersey on June 7.", other_key="results", other_quote="on June 6")
        again = [
            conflict(quote="on June 7", other_quote="Jersey on June 6"),
            conflict(section="results", quote="reached New Jersey on June 6", other_section="intro", other_quote="June 7"),
        ]
        found, left_out = sort_out(answer(*again), sections(), raised_pairs=[earlier])
        self.assertEqual((found, left_out), ([], {0: "raised_before", 1: "raised_before"}))
        # A quote elsewhere on either side is a new pair.
        other = conflict(quote="Smoke reached", other_quote="on June 6")
        self.assertEqual(len(sort_out(answer(other), sections(), raised_pairs=[earlier])[0]), 1)
        # The same sections the other way round only match when each side's quote overlaps its own.
        mixed = conflict(section="results", quote="on June 6", other_section="intro", other_quote="The episode")
        self.assertEqual(len(sort_out(answer(mixed), sections(), raised_pairs=[earlier])[0]), 1)

    def test_an_earlier_pair_within_one_section_quoted_differently_counts_as_raised_before(self):
        earlier = OpenConflict(key="intro", quote="on June 7", other_key="intro", other_quote="lasted three days")
        again = conflict(quote="episode lasted", other_section="intro", other_quote="New Jersey on June 7")
        self.assertEqual(sort_out(answer(again), sections(), raised_pairs=[earlier]), ([], {0: "raised_before"}))

    def test_a_live_answer_re_raising_a_pair_without_its_full_stop_is_left_out(self):
        exceed = ReviewedSection(key="s6", title="Exceedance", changed=False, blocks=(
            "During July 16–20, 2026, 3 days saw exceedances of the 24-hour standard. In total, 23 monitor-days recorded "
            "concentrations above the standard. The highest value recorded was 95.8 ug/m3.",
        ))
        readings = ReviewedSection(key="s1", title="Readings", changed=False, blocks=(
            "The mean PM2.5 concentration across the measurement locations was 100.0 ug/m3, with the highest single "
            "reading reaching 187.1 ug/m3.",
        ))
        earlier = OpenConflict(key="s6", quote=exceed.blocks[0], other_key="s1", other_quote=readings.blocks[0][:-1])
        again = conflict(
            section="s6", quote=exceed.blocks[0][:-1], other_section="s1", other_quote=readings.blocks[0][:-1], fix="unsure",
        )
        self.assertEqual(sort_out(answer(again), [exceed, readings], raised_pairs=[earlier]), ([], {0: "raised_before"}))

    def test_sorting_out_says_why_each_one_left_out_was(self):
        given = answer(
            conflict(section="methods"), conflict(quote="on June 8"), conflict(other_section="intro", other_quote="on June 7"),
            conflict(), conflict(), conflict(quote="Smoke reached"), conflict(quote="New Jersey"),
        )
        found, left_out = sort_out(given, sections(), {fingerprint("intro", "Smoke reached", "results", "on June 6")}, limit=1)
        self.assertEqual([f.quote for f in found], ["on June 7"])
        self.assertEqual(left_out, {
            0: "unknown_section", 1: "quote_not_found", 2: "same_statement", 4: "repeat", 5: "raised_before", 6: "over_limit",
        })

    def test_conflicts_raised_before_are_skipped_and_at_most_five_kept_in_order(self):
        found = [
            Found(section="intro", quote=f"q{n}", block=0, other_section="results", other_quote="o", other_block=0,
                  reason="r", fix="section", fingerprint=f"f{n}")
            for n in range(8)
        ]
        self.assertEqual([f.fingerprint for f in kept(found, {"f0", "f2"})], ["f1", "f3", "f4", "f5", "f6"])
        self.assertEqual([f.fingerprint for f in kept(found, set(), limit=2)], ["f0", "f1"])


class DecideTests(unittest.TestCase):
    def found(self, fix: str = "section", **kwargs: Any) -> Found:
        [one] = checked(answer(conflict(fix=fix, **kwargs)), sections())
        return one

    def test_unsure_comments_on_both_without_a_fix(self):
        self.assertEqual(
            decide(self.found("unsure"), sections()),
            Decision(targets=("intro", "results"), fix=False, note=UNSURE_NOTE),
        )

    def test_a_target_changed_since_the_last_review_when_the_other_was_not_gets_no_fix(self):
        self.assertEqual(
            decide(self.found("section"), sections(results_changed=False)),
            Decision(targets=("intro",), fix=False, note=CHANGED_NOTE),
        )
        self.assertEqual(
            decide(self.found("other_section"), sections(intro_changed=False)),
            Decision(targets=("results",), fix=False, note=CHANGED_NOTE),
        )

    def test_both_changed_or_neither_drafts_a_fix_on_the_target(self):
        self.assertEqual(decide(self.found("section"), sections()), Decision(targets=("intro",), fix=True))
        neither = sections(intro_changed=False, results_changed=False)
        self.assertEqual(decide(self.found("other_section"), neither), Decision(targets=("results",), fix=True))

    def test_an_unchanged_target_beside_a_changed_side_drafts_a_fix(self):
        self.assertEqual(
            decide(self.found("other_section"), sections(results_changed=False)),
            Decision(targets=("results",), fix=True),
        )

    def test_a_quote_in_a_block_a_person_wrote_gets_no_fix(self):
        persons = sections(persons=frozenset({0}))
        self.assertEqual(
            decide(self.found("other_section"), persons),
            Decision(targets=("results",), fix=False, note=PERSONS_NOTE),
        )
        # The person's block is another one than the quote's.
        other_block = sections(persons=frozenset({1}))
        self.assertEqual(decide(self.found("other_section"), other_block), Decision(targets=("results",), fix=True))
        # A person's block on the side not changed does not stop a fix on the target.
        self.assertEqual(decide(self.found("section"), persons), Decision(targets=("intro",), fix=True))

    def test_two_statements_in_one_section_get_one_comment_there_whether_or_not_it_changed(self):
        within = self.found(other_section="intro", other_quote="lasted three days")
        for changed in (True, False):
            self.assertEqual(decide(within, sections(intro_changed=changed)), Decision(targets=("intro",), fix=True))
        unsure = self.found("unsure", other_section="intro", other_quote="lasted three days")
        self.assertEqual(decide(unsure, sections()), Decision(targets=("intro",), fix=False, note=WITHIN_UNSURE_NOTE))
        self.assertEqual(
            decide(within, sections(), held={"intro"}), Decision(targets=("intro",), fix=False, note=HELD_NOTE),
        )

    def test_within_one_section_a_person_s_block_stops_a_fix_only_on_the_statement_to_change(self):
        intro = ReviewedSection(
            key="intro", title="Introduction", changed=True,
            blocks=("Smoke reached New Jersey on June 7.", "The  episode lasted\nthree days."), persons=frozenset({1}),
        )
        others = [intro, sections()[1]]
        first = self.found("section", other_section="intro", other_quote="lasted three days")
        second = self.found("other_section", other_section="intro", other_quote="lasted three days")
        self.assertEqual(decide(first, others), Decision(targets=("intro",), fix=True))
        self.assertEqual(decide(second, others), Decision(targets=("intro",), fix=False, note=PERSONS_NOTE))
        self.assertEqual(second.sides("intro"), ("lasted three days", "on June 7", "intro"))

    def test_a_target_locked_or_leased_gets_no_fix(self):
        self.assertEqual(
            decide(self.found("section"), sections(), held={"intro"}),
            Decision(targets=("intro",), fix=False, note=HELD_NOTE),
        )
        self.assertEqual(decide(self.found("section"), sections(), held={"results"}), Decision(targets=("intro",), fix=True))

    def test_sections_may_be_given_by_key(self):
        by_key = {s.key: s for s in sections(results_changed=False)}
        self.assertEqual(decide(self.found("section"), by_key).note, CHANGED_NOTE)

    def test_the_found_conflict_reads_from_either_side(self):
        found = self.found()
        self.assertEqual((found.quote_of("results"), found.block_of("results"), found.other_of("results")),
                         ("on June 6", 0, "intro"))


if __name__ == "__main__":
    unittest.main()
