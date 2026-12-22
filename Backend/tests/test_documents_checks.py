"""The checks a proposed revision passes, each rule accepted and refused."""
import secrets
import unittest
from collections.abc import Mapping, Sequence
from unittest.mock import patch

from tests.test_artifact_store import FakeArtifactRepository
from tta_backend.documents.checks import (
    ALLOWED_NUMERIC_NAMES,
    CheckFailure,
    UNFINISHED,
    StoreReferenceReader,
    check_revision,
    ends_sentence,
    number_words,
    drop_repeated_units,
    flag_typed_numbers,
    flagged_numbers,
    is_unverified,
    repeats_unit,
    strip_flags,
    typed_numbers,
)
from tta_backend.documents.model import Section
from tta_backend.documents.nodes import (
    BulletList,
    ExternalFigure,
    ExternalFigureAttrs,
    FigureAttrs,
    FigureRef,
    FindingAttrs,
    FindingRef,
    GapAttrs,
    GapNode,
    Heading,
    HeadingAttrs,
    ListItem,
    MarkNode,
    Paragraph,
    ParagraphAttrs,
    SectionAttrs,
    SectionBody,
    SectionRef,
    TableAttrs,
    TableRef,
    Text,
)
from tta_backend.harness.results import Finding, Mode, ModeKind, Result, ResultStatus
from tta_backend.harness.results_store import InMemoryResultStore
from tta_backend.harness.storage import memory_stores
from tta_backend.services.artifact_store import ArtifactStore

USER = "user-a"
OTHER = "user-b"
CHART = "chart-ozone"
TABLE = "tbl_0123456789ab"
# What render.monitor_map stores with a map table.
MAP_METADATA = {"has_coordinates": True, "colouring": {"method": "aqi_category", "pollutant": "o3"}}
EDITED = "Only a person can mark a paragraph as edited; this one is not in the section's current text."


def run_id() -> str:
    return f"run_{secrets.token_hex(16)}"


def result(
    run: str, *, mode: ModeKind = "validated", status: ResultStatus = "done",
    findings: Sequence[str] = ("peak ozone",), charts: Sequence[str] = (CHART, TABLE),
) -> Result:
    built = {
        "validated": Mode.validated("monitor-readings", 1),
        "draft": Mode.draft("monitor-readings", 1),
        "exploratory": Mode.exploratory(),
    }[mode]
    return Result(
        status=status,
        mode=built,
        findings=tuple(Finding(name=name, value=81, unit="ppb", source_handle="h_1") for name in findings),
        charts=tuple(charts),
        trace_id=run,
        reason=None if status == "done" else "The run stopped.",
    )


def section(min_mode: ModeKind = "draft") -> Section:
    return Section(
        id="sec_" + "0" * 32, document_id="doc_" + "0" * 32, key="monitoring/hourly",
        position=0, title="Hourly", status="empty", min_mode=min_mode,
    )


class FakeReader:
    """Results, charts and tables keyed by owner, read as the real stores read them."""

    def __init__(self) -> None:
        self._results: dict[tuple[str, str], Result] = {}
        self._charts: dict[str, str] = {}
        self._tables: dict[str, str] = {}
        self._table_metadata: dict[str, dict] = {}

    def add(self, owner: str, res: Result) -> Result:
        self._results[(owner, res.trace_id)] = res
        for artifact_id in res.charts:
            (self._tables if artifact_id.startswith("tbl_") else self._charts).setdefault(artifact_id, owner)
        return res

    def own_chart(self, chart_id: str, owner: str) -> None:
        self._charts[chart_id] = owner

    def own_table(self, table_id: str, owner: str, metadata: dict | None = None) -> None:
        self._tables[table_id] = owner
        if metadata is not None:
            self._table_metadata[table_id] = metadata

    def forget(self, artifact_id: str) -> None:
        self._charts.pop(artifact_id, None)
        self._tables.pop(artifact_id, None)

    async def results(self, user_id: str, run_ids: Sequence[str]) -> Mapping[str, Result]:
        return {r: self._results[(user_id, r)] for r in run_ids if (user_id, r) in self._results}

    async def charts(self, user_id: str, chart_ids: Sequence[str]) -> dict[str, dict]:
        return {c: {"type": "timeseries", "title": c} for c in chart_ids if self._charts.get(c) == user_id}

    async def tables(self, user_id: str, table_ids: Sequence[str]) -> dict[str, dict]:
        return {
            t: {"title": t, "metadata": self._table_metadata.get(t, {})}
            for t in table_ids if self._tables.get(t) == user_id
        }


def para(*nodes, edited: bool = False) -> Paragraph:
    return Paragraph(attrs=ParagraphAttrs(edited=edited), content=tuple(nodes))


def text(value: str, *marks: str) -> Text:
    return Text(text=value, marks=tuple(MarkNode(type=m) for m in marks))  # type: ignore[arg-type]


def finding(run: str, name: str = "peak ozone") -> FindingRef:
    return FindingRef(attrs=FindingAttrs(run_id=run, name=name))


def figure(*charts: str, caption: str | None = None) -> FigureRef:
    return FigureRef(attrs=FigureAttrs(charts=charts, caption=caption))


def table(table_id: str = TABLE, caption: str | None = None) -> TableRef:
    return TableRef(attrs=TableAttrs(table=table_id, caption=caption))


def body(*blocks) -> SectionBody:
    return SectionBody(content=tuple(blocks))


class ChecksBase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.reader = FakeReader()
        self.run = run_id()
        self.reader.add(USER, result(self.run))

    async def check(
        self, revision: SectionBody, *, author="writer", run_ids=None, min_mode: ModeKind = "draft",
        keys=("monitoring/hourly", "overview/introduction"), current: SectionBody | None = None,
    ) -> list[CheckFailure]:
        return await check_revision(
            revision, user_id=USER, author_kind=author,
            run_ids=[self.run] if run_ids is None else run_ids,
            section=section(min_mode), document_keys=set(keys), reader=self.reader, current=current,
        )

    def assert_one(self, failures: list[CheckFailure], check: str, message: str, path: str | None = None):
        self.assertEqual([(f.check, f.message) for f in failures], [(check, message)])
        if path is not None:
            self.assertEqual(failures[0].path, path)


class NumberWordTests(ChecksBase):
    async def test_counts_from_two_up_written_as_words_are_refused(self):
        failures = await self.check(body(para(text("Of these, five monitors lie outside; Two days exceeded."))))
        self.assertEqual([(f.check, f.message) for f in failures], [
            ("numbers", "'five', in \"Of these, five monitors lie outside; Two…\", is a count written as a word; "
                        "a count must be a finding reference."),
            ("numbers", "'Two', in \"…five monitors lie outside; Two days exceeded.\", is a count written as a "
                        "word; a count must be a finding reference."),
        ])

    async def test_one_and_words_holding_a_count_are_left(self):
        for line in ("One monitor recorded no readings.", "Readings were often higher.",
                     "Tender notes.", "The network expanded twofold."):
            with self.subTest(line=line):
                self.assertEqual(number_words(line), [])

    async def test_compounds_and_scales_are_caught(self):
        self.assertEqual(number_words("twenty-one sites, hundreds of readings, a dozen days"),
                         ["twenty", "hundreds", "dozen"])

    async def test_captions_are_checked_and_a_person_may_write_them(self):
        caption = figure(CHART, caption="Readings at three monitors.")
        self.assertEqual([f.check for f in await self.check(body(caption))], ["numbers"])
        self.assertEqual(await self.check(body(para(text("Three monitors."))), author="user"), [])


class UnfinishedParagraphTests(ChecksBase):
    async def test_a_model_paragraph_without_a_last_mark_is_refused(self):
        for author in ("writer", "reviewer"):
            for nodes in (
                (text("The map displays the time mean of the grid from"),),
                (text("Ozone peaked at "), finding(self.run)),
                (text("Ozone peaked at "), finding(self.run), text(" ")),
            ):
                with self.subTest(author=author, nodes=nodes):
                    self.assert_one(await self.check(body(para(*nodes)), author=author), "shape", UNFINISHED, "/content/0")

    async def test_finished_paragraphs_are_accepted(self):
        for ending in (".", "!", "?", ":", "…", ".)", ".”", ". "):
            with self.subTest(ending=ending):
                revision = body(para(text("Ozone peaked at "), finding(self.run), text(ending)))
                self.assertEqual(await self.check(revision), [])

    async def test_every_unfinished_paragraph_is_reported(self):
        failures = await self.check(body(para(text("Ozone rose.")), para(text("PM2.5 fell")), para(text("NO2 rose"))))
        self.assertEqual([f.path for f in failures], ["/content/1", "/content/2"])

    async def test_list_items_headings_and_empty_paragraphs_need_no_last_mark(self):
        revision = body(
            Heading(attrs=HeadingAttrs(level=2), content=(text("Ozone"),)),
            BulletList(content=(ListItem(content=(para(text("Peak: "), finding(self.run)),)),)),
            para(text("Ozone rose.")),
            para(),
        )
        self.assertEqual(await self.check(revision), [])

    async def test_a_person_may_leave_one_unfinished(self):
        self.assertEqual(await self.check(body(para(text("Draft in progress"))), author="user"), [])

    async def test_a_carried_through_person_s_paragraph_is_not_checked(self):
        theirs = para(text("Staff to finish this"), edited=True)
        self.assertEqual(await self.check(body(theirs, para(text("Ozone rose."))), current=body(theirs)), [])

    def test_ends_sentence(self):
        self.assertTrue(ends_sentence(para()))
        self.assertTrue(ends_sentence(para(text("Done."))))
        self.assertFalse(ends_sentence(para(text("Done. "), finding(run_id()))))
        self.assertFalse(ends_sentence(para(text("grid from"))))


class RepeatedUnitTests(ChecksBase):
    def setUp(self) -> None:
        super().setUp()
        self.counts = run_id()
        self.reader.add(USER, Result(
            status="done", mode=Mode.draft("monitor-readings", 4), trace_id=self.counts, charts=(),
            findings=(
                Finding(name="monitors_found", value=10, unit="monitors", source_handle="h_1"),
                Finding(name="exceedance_days", value=2, unit="days", source_handle="h_1"),
                Finding(name="monitor_days_exceeding", value=20, unit="monitor-days", source_handle="h_1"),
                Finding(name="reading_mean", value=70.7, unit="ug/m3", source_handle="h_1"),
                Finding(name="note", value="smoke", source_handle="h_1"),
                Finding(name="exceedance_count", value=11, unit="count", source_handle="h_1"),
                Finding(name="smoke_area", value=138940.5, unit="km2", source_handle="h_1"),
                Finding(name="exceedance_dates", value="2024-06-03, 2024-06-04", unit="date", source_handle="h_1"),
            ),
        ))

    async def written(self, name: str, after: str, author: str = "writer") -> list[CheckFailure]:
        revision = body(para(text("It saw "), finding(self.counts, name), text(after)))
        return await self.check(revision, run_ids=[self.counts], author=author)

    async def test_a_unit_typed_again_after_its_reference_is_refused(self):
        for name, after, unit in (
            ("exceedance_days", " days during the period.", "days"),
            ("monitors_found", " PM2.5 monitors and more.", "monitors"),
            ("monitor_days_exceeding", " individual monitor-day readings.", "monitor-days"),
            ("reading_mean", " µg/m³ on average.", "µg/m³"),
        ):
            with self.subTest(after=after):
                self.assert_one(
                    await self.written(name, after), "references",
                    f"Finding {name!r} prints with its unit, {unit!r}; the words after it, "
                    f"\"{after.strip()}\", repeat the unit.",
                    "/content/0/content/1",
                )

    async def test_the_unit_further_on_or_none_typed_is_accepted(self):
        for name, after in (
            ("monitors_found", " across the state, more than the other monitors."),
            ("exceedance_days", ", above the standard."),
            ("note", " notes in the notes."),
            # A count or date unit prints nothing, so the words after it may name what was counted.
            ("exceedance_count", " counts of monitor-days exceeded."),
            ("exceedance_dates", " dates, both above the standard."),
        ):
            with self.subTest(after=after):
                self.assertEqual(await self.written(name, after), [])

    async def test_a_person_may_repeat_it(self):
        self.assertEqual(await self.written("exceedance_days", " days.", author="user"), [])

    async def repaired(self, after: str) -> list[str]:
        revision = body(para(text("It saw "), finding(self.counts, "monitors_found"), text(after)), para(text("Done.")))
        fixed = await drop_repeated_units(revision, user_id=USER, run_ids=[self.counts], reader=self.reader)
        return [n.text if isinstance(n, Text) else n.attrs.name for n in fixed.content[0].content]

    async def test_a_unit_typed_right_after_its_reference_is_taken_out(self):
        self.assertEqual(await self.repaired(" monitors spread across the state."),
                         ["It saw ", "monitors_found", " spread across the state."])
        self.assertEqual(await self.repaired(" monitors, more than before."),
                         ["It saw ", "monitors_found", ", more than before."])
        self.assertEqual(await self.repaired(" monitors"), ["It saw ", "monitors_found"])

    async def test_a_count_units_noun_is_kept_and_a_printed_superscript_unit_is_taken_out(self):
        revision = body(
            para(text("It saw "), finding(self.counts, "exceedance_count"), text(" counts of exceedance.")),
            para(text("Smoke covered "), finding(self.counts, "smoke_area"), text(" km2 of the state.")),
        )
        fixed = await drop_repeated_units(revision, user_id=USER, run_ids=[self.counts], reader=self.reader)
        self.assertEqual([n.text if isinstance(n, Text) else n.attrs.name for n in fixed.content[0].content],
                         ["It saw ", "exceedance_count", " counts of exceedance."])
        self.assertEqual([n.text if isinstance(n, Text) else n.attrs.name for n in fixed.content[1].content],
                         ["Smoke covered ", "smoke_area", " of the state."])

    async def test_a_unit_further_on_or_a_person_s_paragraph_is_left(self):
        self.assertEqual(await self.repaired(" PM2.5 monitors and more."),
                         ["It saw ", "monitors_found", " PM2.5 monitors and more."])
        theirs = body(para(text("It saw "), finding(self.counts, "monitors_found"), text(" monitors."), edited=True))
        fixed = await drop_repeated_units(theirs, user_id=USER, run_ids=[self.counts], reader=self.reader)
        self.assertEqual(fixed, theirs)

    def test_units_compare_loosely(self):
        self.assertTrue(repeats_unit("monitors", "monitor readings"))
        self.assertTrue(repeats_unit("ug/m3", "(μg/m³)"))
        self.assertTrue(repeats_unit("km²", "km2 of smoke"))
        self.assertFalse(repeats_unit("ppm", "parts per million"))


class FlaggedNumberTests(ChecksBase):
    @staticmethod
    def parts(revision: SectionBody) -> list[tuple[str, bool]]:
        return [(n.text, is_unverified(n)) for n in revision.content[0].content if isinstance(n, Text)]

    def test_typed_numbers_and_count_words_are_marked_and_the_rest_left(self):
        flagged = flag_typed_numbers(body(para(text("Mean of 49.8 µg/m³ at five sites on June 6 to 8."))))

        self.assertEqual(self.parts(flagged), [
            ("Mean of ", False), ("49.8", True), (" µg/m³ at ", False), ("five", True), (" sites on June 6 to 8.", False),
        ])
        self.assertEqual(flagged_numbers(flagged), 2)

    def test_a_number_split_across_marked_nodes_is_marked_in_each(self):
        flagged = flag_typed_numbers(body(para(text("Reached 1"), text("23", "bold"), text(" ppb."))))

        self.assertEqual(self.parts(flagged), [("Reached ", False), ("1", True), ("23", True), (" ppb.", False)])
        self.assertEqual(flagged.content[0].content[2].marks[0].type, "bold")
        self.assertEqual(flagged_numbers(flagged), 1)

    def test_a_person_s_paragraph_is_not_marked_and_a_model_s_marks_are_stripped(self):
        theirs = para(text("Staff counted 4."), edited=True)
        self.assertEqual(flag_typed_numbers(body(theirs)), body(theirs))
        own = body(para(text("Reached 85", "unverified"), text(" ppb.")))
        self.assertEqual(self.parts(strip_flags(own)), [("Reached 85", False), (" ppb.", False)])

    async def test_marked_numbers_pass_the_check_and_unmarked_ones_do_not(self):
        marked = flag_typed_numbers(body(para(text("Ozone reached 85 ppb at three sites."))))
        self.assertEqual(await self.check(marked), [])
        self.assertEqual([f.check for f in await self.check(body(para(text("Ozone reached 85 ppb."))))], ["numbers"])


class CleanRevisionTests(ChecksBase):
    async def test_a_body_of_every_reference_passes(self):
        revision = body(
            Heading(attrs=HeadingAttrs(level=2), content=(text("Ozone on June 1, 2024"),)),
            para(text("Ozone peaked at "), finding(self.run), text(" in the 8-hour mean; see "),
                 SectionRef(attrs=SectionAttrs(key="overview/introduction")), text(".")),
            figure(CHART, caption="Hourly ozone at the monitors of concern."),
            table(),
            GapNode(attrs=GapAttrs(missing="Q/d", reason="No workflow computes it yet.")),
        )
        self.assertEqual(await self.check(revision), [])


class ShapeTests(ChecksBase):
    async def test_an_empty_body_is_refused(self):
        self.assert_one(await self.check(body(), run_ids=[]), "shape", "The section body is empty.")

    async def test_a_body_of_empty_paragraphs_is_refused(self):
        self.assert_one(await self.check(body(para(), para()), run_ids=[]), "shape", "The section body is empty.")

    async def test_a_gap_alone_is_content(self):
        self.assertEqual(await self.check(SectionBody.gap("Q/d", "No workflow."), run_ids=[]), [])


class FindingReferenceTests(ChecksBase):
    async def test_a_finding_from_a_run_the_revision_does_not_name_is_refused(self):
        stranger = self.reader.add(USER, result(run_id())).trace_id
        failures = await self.check(body(para(text("Peak "), finding(stranger), text("."))))
        self.assert_one(
            failures, "references",
            f"Finding 'peak ozone' is from run {stranger}, which this revision does not name.",
            "/content/0/content/1",
        )

    async def test_another_users_result_reads_as_a_missing_one(self):
        theirs = self.reader.add(OTHER, result(run_id())).trace_id
        missing = run_id()
        for run in (theirs, missing):
            with self.subTest(run=run):
                failures = await self.check(body(para(finding(run), text("."))), run_ids=[run])
                self.assert_one(failures, "ownership", f"Run {run} has no result you can read.")

    async def test_a_named_run_without_a_result_is_refused_even_unreferenced(self):
        missing = run_id()
        failures = await self.check(body(para(text("Ozone rose."))), run_ids=[self.run, missing])
        self.assert_one(failures, "ownership", f"Run {missing} has no result you can read.")

    async def test_a_name_with_no_finding_is_refused(self):
        failures = await self.check(body(para(finding(self.run, "mean ozone"), text("."))))
        self.assert_one(failures, "references", f"Run {self.run} has no finding named 'mean ozone'.")

    async def test_a_name_matching_two_findings_is_refused(self):
        twice = self.reader.add(USER, result(run_id(), findings=("peak", "peak"))).trace_id
        failures = await self.check(body(para(finding(twice, "peak"), text("."))), run_ids=[twice])
        self.assert_one(
            failures, "references", f"Run {twice} has 2 findings named 'peak'; a reference must pick out one.",
        )

    async def test_names_match_exactly(self):
        failures = await self.check(body(para(finding(self.run, "Peak ozone"), text("."))))
        self.assertEqual([f.check for f in failures], ["references"])

    async def test_a_finding_inside_a_list_is_checked(self):
        listed = BulletList(content=(ListItem(content=(para(finding(self.run, "absent")),)),))
        failures = await self.check(body(listed))
        self.assert_one(
            failures, "references", f"Run {self.run} has no finding named 'absent'.", "/content/0/content/0/content/0/content/0",
        )


class FigureAndTableReferenceTests(ChecksBase):
    async def test_a_chart_not_in_the_revisions_results_is_refused(self):
        other_run = self.reader.add(USER, result(run_id(), charts=("chart-elsewhere",))).trace_id
        failures = await self.check(body(figure("chart-elsewhere")))
        self.assert_one(failures, "references", "Chart chart-elsewhere was not made by this revision's runs.", "/content/0")
        self.assertEqual(await self.check(body(figure("chart-elsewhere")), run_ids=[self.run, other_run]), [])

    async def test_every_panel_of_a_figure_is_checked(self):
        failures = await self.check(body(figure(CHART, "chart-x", "chart-y")))
        self.assertEqual(
            [f.message for f in failures],
            ["Chart chart-x was not made by this revision's runs.", "Chart chart-y was not made by this revision's runs."],
        )

    async def test_a_plain_table_in_a_figure_is_refused(self):
        self.assert_one(
            await self.check(body(figure(TABLE))), "references",
            f"{TABLE} is a table, not a map; a figure refers to charts and map tables.", "/content/0",
        )

    async def test_a_map_table_in_a_figure_passes_beside_a_chart(self):
        self.reader.own_table(TABLE, USER, MAP_METADATA)
        self.assertEqual(await self.check(body(figure(CHART, TABLE))), [])

    async def test_a_map_table_the_user_cannot_read_is_refused(self):
        self.reader.own_table(TABLE, OTHER, MAP_METADATA)
        self.assert_one(await self.check(body(figure(TABLE))), "ownership", f"Table {TABLE} cannot be read.")

    async def test_a_table_in_a_figure_not_made_by_the_runs_is_refused(self):
        failures = await self.check(body(figure("tbl_ffffffffffff")))
        self.assert_one(failures, "references", "Table tbl_ffffffffffff was not made by this revision's runs.")

    async def test_a_chart_the_user_cannot_read_is_refused_alike_missing_or_theirs(self):
        self.reader.own_chart(CHART, OTHER)
        self.assert_one(await self.check(body(figure(CHART))), "ownership", f"Chart {CHART} cannot be read.", "/content/0")
        self.reader.forget(CHART)
        self.assert_one(await self.check(body(figure(CHART))), "ownership", f"Chart {CHART} cannot be read.")

    async def test_a_table_ref_to_a_non_table_id_is_refused(self):
        self.assert_one(await self.check(body(table(CHART))), "references", f"{CHART} is not a table.")

    async def test_a_table_not_in_the_revisions_results_is_refused(self):
        failures = await self.check(body(table("tbl_ffffffffffff")))
        self.assert_one(failures, "references", "Table tbl_ffffffffffff was not made by this revision's runs.")

    async def test_a_table_the_user_cannot_read_is_refused_alike_missing_or_theirs(self):
        self.reader.own_table(TABLE, OTHER)
        self.assert_one(await self.check(body(table())), "ownership", f"Table {TABLE} cannot be read.")
        self.reader.forget(TABLE)
        self.assert_one(await self.check(body(table())), "ownership", f"Table {TABLE} cannot be read.")


class SectionReferenceTests(ChecksBase):
    async def test_a_key_the_document_has_passes_and_one_it_lacks_is_refused(self):
        known = body(para(text("See "), SectionRef(attrs=SectionAttrs(key="overview/introduction")), text(".")))
        self.assertEqual(await self.check(known), [])
        unknown = body(para(text("See "), SectionRef(attrs=SectionAttrs(key="overview/missing")), text(".")))
        self.assert_one(await self.check(unknown), "references", "The document has no section 'overview/missing'.")


class ExternalFigureTests(ChecksBase):
    def external(self) -> SectionBody:
        return body(ExternalFigure(attrs=ExternalFigureAttrs(asset="upload-1", source="NOAA HMS")))

    async def test_a_model_may_not_add_one(self):
        for author in ("writer", "reviewer"):
            with self.subTest(author=author):
                self.assert_one(
                    await self.check(self.external(), author=author, run_ids=[]),
                    "references", "An external figure can only be added by a person.",
                )

    async def test_a_person_may(self):
        self.assertEqual(await self.check(self.external(), author="user", run_ids=[]), [])


REACHED_85 = "'85', in \"Ozone reached 85 ppb.\", is a number typed as text; a value must be a finding reference."


class NumberTests(ChecksBase):
    async def test_a_refusal_quotes_the_word_it_refused_not_an_earlier_match(self):
        failures = await self.check(body(para(text("Since 2018 the site logged 8 days."))))
        self.assert_one(
            failures, "numbers",
            "'8', in \"Since 2018 the site logged 8 days.\", is a number typed as text; a value must be a finding "
            "reference.",
        )
        long = "Readings in 2018 and later showed the same pattern across the region; then 8 monitors failed."
        [failure] = await self.check(body(para(text(long))))
        self.assertIn('"…across the region; then 8 monitors failed."', failure.message)

    async def test_a_typed_value_is_refused_and_quoted(self):
        failures = await self.check(body(para(text("Ozone reached 85 ppb."))))
        self.assert_one(
            failures, "numbers", REACHED_85, "/content/0",
        )

    async def test_every_typed_value_is_reported(self):
        failures = await self.check(body(para(text("3 monitors saw 85 ppb, 12% above 2023."))))
        self.assertEqual([f.message.split(", in ")[0] for f in failures], ["'3'", "'85'", "'12%'"])

    async def test_a_number_split_by_marks_is_still_one_token(self):
        failures = await self.check(body(para(text("Ozone reached 8", "bold"), text("5 ppb."))))
        self.assertEqual([f.message.split(", in ")[0] for f in failures], ["'85'"])

    async def test_a_person_may_type_numbers(self):
        self.assertEqual(await self.check(body(para(text("Ozone reached 85 ppb."))), author="user"), [])

    async def test_a_reviewer_may_not(self):
        failures = await self.check(body(para(text("Ozone reached 85 ppb."))), author="reviewer")
        self.assertEqual([f.check for f in failures], ["numbers"])

    async def test_a_carried_through_edited_paragraph_is_not_checked_but_its_references_are(self):
        edited = para(text("Ozone reached 85 ppb, "), finding(self.run, "absent"), edited=True)
        failures = await self.check(body(edited, para(text("Ozone rose."))), current=body(edited))
        self.assertEqual([f.check for f in failures], ["references"])

    async def test_a_carried_through_paragraph_inside_a_list_is_accepted(self):
        edited = para(text("Staff counted 4 monitors."), edited=True)
        listed = BulletList(content=(ListItem(content=(edited,)),))
        self.assertEqual(await self.check(body(para(text("Ozone rose.")), listed), current=body(listed)), [])

    async def test_a_model_may_not_mark_a_paragraph_edited(self):
        for author in ("writer", "reviewer"):
            with self.subTest(author=author):
                failures = await self.check(body(para(text("Ozone reached 85 ppb."), edited=True)), author=author)
                self.assertEqual([(f.check, f.message, f.path) for f in failures], [
                    ("shape", EDITED, "/content/0"),
                    ("numbers", REACHED_85, "/content/0"),
                ])

    async def test_a_person_s_paragraph_changed_by_a_model_is_refused(self):
        theirs = para(text("Staff counted 4 monitors."), edited=True)
        changed = para(text("Staff counted 5 monitors."), edited=True)
        failures = await self.check(body(changed), current=body(theirs))
        self.assertEqual([f.check for f in failures], ["shape", "numbers"])

    async def test_an_unedited_copy_of_a_person_s_paragraph_is_not_carried(self):
        theirs = para(text("Staff counted 4 monitors."), edited=True)
        failures = await self.check(body(para(text("Staff counted 4 monitors."))), current=body(theirs))
        self.assertEqual([f.check for f in failures], ["numbers"])

    async def test_a_person_may_mark_a_paragraph_edited(self):
        self.assertEqual(await self.check(body(para(text("Ozone reached 85 ppb."), edited=True)), author="user"), [])

    async def test_gap_text_is_checked_for_a_model(self):
        gap = SectionBody.gap("Data for 3 monitors", "The run returned 0 rows on June 1, 2024.")
        failures = await self.check(gap, run_ids=[])
        self.assertEqual([(f.message.split(", in ")[0], f.path) for f in failures], [("'3'", "/content/0"), ("'0'", "/content/0")])
        self.assertEqual(await self.check(gap, run_ids=[], author="user"), [])

    async def test_headings_and_list_paragraphs_are_checked(self):
        revision = body(
            Heading(attrs=HeadingAttrs(level=2), content=(text("Top 5 days"),)),
            BulletList(content=(ListItem(content=(para(text("Day 6 was worst.")),)),)),
        )
        failures = await self.check(revision)
        self.assertEqual([(f.message.split(", in ")[0], f.path) for f in failures], [
            ("'5'", "/content/0"), ("'6'", "/content/1/content/0/content/0"),
        ])

    async def test_captions_are_checked(self):
        failures = await self.check(body(figure(CHART, caption="Ozone above 70 ppb."), table(caption="Top 10 days.")))
        self.assertEqual([(f.message.split(", in ")[0], f.path) for f in failures], [("'70'", "/content/0"), ("'10'", "/content/1")])

    async def test_section_numbers_must_be_section_references(self):
        self.assertEqual([f.check for f in await self.check(body(para(text("See Section 6.4."))))], ["numbers"])


class TypedNumbersTests(unittest.TestCase):
    def test_allowed_tokens(self):
        allowed = [
            "Ozone peaked on 2024-06-01.",
            "Hourly data from 2024-06-01T14:00Z on.",
            "On June 1, 2024 and June 2.",
            "From June 1-3, 2024.",
            "From June 30–July 2, 2024.",
            "On June 6, 7 and 8, the smoke thickened.",
            "On June 6, 7, and 8, 2023.",
            "On June 6 and 7, and June 6 through 8.",
            "From June 6 to 8, 2023, smoke covered the state.",
            "Above the 24-hour standard of 35 µg/m³.",
            "A 35 ug/m3 standard, and a 9.0 µg/m3 annual standard.",
            "The NAAQS level of 0.070 ppm, or 70 ppb.",
            "The standard of 35 was met; the NAAQS is 0.070.",
            "From June 6, 7 and 8, 2023, to June 9.",
            "The 98th percentile, averaged over 3 years, gives the 3-year design value.",
            "On 1 June 2024 and 2 June.",
            "On Sept. 3rd.",
            "In 2023, and through the 1990s.",
            "Between 1900 and 2100.",
            "At 14:00 and 9:30.",
            "Measured in µg/m³ and ug/m3.",
            *(f"The {name} rose." for name in ALLOWED_NUMERIC_NAMES),
            "The pm2.5 and o3 rose.",
            "No digits at all.",
        ]
        for line in allowed:
            with self.subTest(line=line):
                self.assertEqual(typed_numbers(line), [])

    def test_refused_tokens(self):
        refused = {
            "Ozone reached 85 ppb.": ["85"],
            "It rose 12%.": ["12%"],
            "The 4-hour mean.": ["4-hour"],
            "The PM2.55 mean.": ["PM2.55"],
            "In 1899 and 2101.": ["1899", "2101"],
            "A value of 1950.5.": ["1950.5"],
            "On 2024-13-01.": ["2024-13-01"],
            "On June 32.": ["32"],
            "On 6/1/2024.": ["6/1/2024"],
            "At 25:00.": ["25:00"],
            "A value of 2,024.": ["2,024"],
            "A value of ²⁵ ppb.": ["²⁵"],
            "A value of １２ ppb.": ["１２"],
            "A value of ½.": ["½"],
            "See Section 6.4.": ["6.4"],
            "Monitor 08-031-0026 read high.": ["08-031-0026"],
            "Ozone reached 75 ppb.": ["75"],
            "Values hit 120 while the standard is 35 ug/m3.": ["120"],
            "The standard of 36.": ["36"],
            "The 97th percentile.": ["97th"],
            "On June 6, 7 and 40.": ["7", "40"],
            "On June 6, 12 monitors exceeded it.": ["12"],
            "From June 6 to 8 monitors failed.": ["8"],
            "On June 6 and 12 sites reported.": ["12"],
            "Jun 6, 10 ppb.": ["10"],
            "The PM2.5 level was 35 at the monitor.": ["35"],
            "The limit at 9 monitors.": ["9"],
            "The level reached 35 µg/m³ at Newark.": ["35"],
        }
        for line, tokens in refused.items():
            with self.subTest(line=line):
                self.assertEqual(typed_numbers(line), tokens)


class ModeTests(ChecksBase):
    async def test_modes_at_or_above_the_sections_are_accepted(self):
        cases = [
            ("validated", "validated", True), ("validated", "draft", True), ("validated", "exploratory", True),
            ("draft", "draft", True), ("draft", "exploratory", True), ("exploratory", "exploratory", True),
            ("draft", "validated", False), ("exploratory", "draft", False), ("exploratory", "validated", False),
        ]
        for kind, min_mode, ok in cases:
            with self.subTest(kind=kind, min_mode=min_mode):
                run = self.reader.add(USER, result(run_id(), mode=kind)).trace_id  # type: ignore[arg-type]
                failures = await self.check(body(para(finding(run), text("."))), run_ids=[run], min_mode=min_mode)  # type: ignore[arg-type]
                if ok:
                    self.assertEqual(failures, [])
                else:
                    self.assert_one(
                        failures, "mode",
                        f"Run {run} is {kind}; this section accepts only {min_mode} results or better.",
                        "/content/0/content/0",
                    )

    async def test_mode_applies_to_figures_and_tables_too(self):
        run = self.reader.add(USER, result(run_id(), mode="exploratory")).trace_id
        failures = await self.check(body(figure(CHART), table()), run_ids=[run])
        self.assertEqual([(f.check, f.path) for f in failures], [("mode", "/content/0")])

    async def test_an_unreferenced_low_result_is_not_refused(self):
        low = self.reader.add(USER, result(run_id(), mode="exploratory", charts=())).trace_id
        self.assertEqual(await self.check(body(para(finding(self.run), text("."))), run_ids=[self.run, low]), [])

    async def test_a_chart_in_a_good_and_a_low_result_takes_the_good_one(self):
        low = self.reader.add(USER, result(run_id(), mode="exploratory")).trace_id
        self.assertEqual(await self.check(body(figure(CHART)), run_ids=[low, self.run]), [])

    async def test_a_result_that_did_not_finish_is_refused(self):
        for status in ("failed", "insufficient_evidence", "incomplete", "needs_input"):
            with self.subTest(status=status):
                run = self.reader.add(USER, result(run_id(), status=status)).trace_id  # type: ignore[arg-type]
                failures = await self.check(body(para(finding(run), text("."))), run_ids=[run])
                self.assert_one(
                    failures, "mode", f"Run {run} ended {status}; only a finished run's result can be referred to.",
                )

    async def test_a_result_is_reported_once_however_often_it_is_referred_to(self):
        run = self.reader.add(USER, result(run_id(), mode="exploratory")).trace_id
        twice = body(para(finding(run), text(".")), para(finding(run), text(".")), figure(CHART))
        failures = await self.check(twice, run_ids=[run])
        self.assertEqual([f.check for f in failures], ["mode"])


class CollectsEveryFailureTests(ChecksBase):
    async def test_failures_of_every_kind_are_returned_together(self):
        low = self.reader.add(USER, result(run_id(), mode="exploratory", findings=("low",), charts=())).trace_id
        self.reader.own_chart(CHART, OTHER)
        revision = body(
            para(text("Ozone reached 85 ppb; "), finding(low, "low"), finding(self.run, "absent"),
                 SectionRef(attrs=SectionAttrs(key="nowhere")), text(".")),
            figure(CHART),
            ExternalFigure(attrs=ExternalFigureAttrs(asset="upload-1", source="NOAA")),
        )
        failures = await self.check(revision, run_ids=[self.run, low])
        self.assertEqual(sorted({f.check for f in failures}), ["mode", "numbers", "ownership", "references"])
        self.assertEqual(len(failures), 6)


class FakeCharts:
    def __init__(self, owned: dict[str, str]) -> None:
        self.owned = owned

    async def get_owned_charts(self, chart_ids: list[str], user_id: str) -> dict[str, dict]:
        return {c: {"chart_id": c} for c in chart_ids if self.owned.get(c) == user_id}


class StoreReferenceReaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_it_reads_results_charts_and_tables_per_user(self):
        stores = memory_stores()
        run = run_id()
        await stores.results.put(USER, result(run))
        repo = FakeArtifactRepository()
        artifacts = ArtifactStore()
        mine = artifacts.put_table("Mine", ["a"], [{"a": 1}])
        theirs = artifacts.put_table("Theirs", ["a"], [{"a": 2}])
        with patch("tta_backend.services.artifact_store.artifact_repository", repo):
            await artifacts.claim(mine.id, USER, "thread-1")
            await artifacts.claim(theirs.id, OTHER, "thread-2")
            reader = StoreReferenceReader.from_stores(
                stores, FakeCharts({CHART: USER, "chart-b": OTHER}), artifacts,  # type: ignore[arg-type]
            )
            self.assertEqual(set(await reader.results(USER, [run, run_id()])), {run})
            self.assertEqual(await reader.results(OTHER, [run]), {})
            self.assertEqual(set(await reader.charts(USER, [CHART, "chart-b", "chart-c"])), {CHART})
            tables = await reader.tables(USER, [mine.id, theirs.id, "tbl_000000000000"])
            self.assertEqual(set(tables), {mine.id})
            self.assertEqual(tables[mine.id]["title"], "Mine")

    async def test_it_reads_through_a_bare_result_store(self):
        results = InMemoryResultStore()
        run = run_id()
        await results.put(USER, result(run))
        reader = StoreReferenceReader(results, FakeCharts({}), ArtifactStore())  # type: ignore[arg-type]
        self.assertEqual(list(await reader.results(USER, [run])), [run])


if __name__ == "__main__":
    unittest.main()
