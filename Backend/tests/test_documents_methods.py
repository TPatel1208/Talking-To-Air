"""The references and methods appendix a Word export ends with, over recorded workflow runs.

The citations are NASA catalogue records as ``cite_dataset`` returns them, read on 2026-12-23.
"""
from __future__ import annotations

import asyncio
import datetime
import io
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

from docx import Document as open_docx
from docx.enum.section import WD_ORIENT

from tests.documents_fixture import OwnedCharts, run_recorded
from tests.test_documents_print_fixture import TEMPO_CITATION, catalogue
from tests.test_documents_render_docx import finding, para, revision, section, text
from tests.test_harness_workflow_packs_run import JUNE, NO2, SMOKE_DATE, PackRun
from tta_backend.datasets.qa_flags import QA_NOT_APPLIED, QA_VERIFIED
from tta_backend.datasets.registry import load_registry
from tta_backend.documents import methods
from tta_backend.documents.methods import Methods, StoresMethods, Uses, document_methods, reader_text
from tta_backend.documents.model import Document
from tta_backend.documents.nodes import FigureAttrs, FigureRef, SectionBody
from tta_backend.documents.references import FIXED_REFERENCES, reference_text
from tta_backend.documents.render_docx import StoresReader, render_docx
from tta_backend.documents.view import methods_view
from tta_backend.harness.capabilities.sources import airnow, airnow_weather, ember, fires, hrrr, imagery, monitors, noaa_stations, satellite, smoke, spc
from tta_backend.harness.results import Mode, Result
from tta_backend.harness.testing import FakeEarthdata
from tta_backend.harness.trace import NewEntry, Run, new_run_id

DAY = datetime.date(2026, 12, 23)
OMI = {
    "doi": "10.5067/Aura/OMI/DATA3005",
    "collection_citations": [{
        "Creator": "Pepijn Veefkind", "Title": "OMI/Aura Ozone (O3) DOAS Total Column L3 1 day 0.25 degree x 0.25 degree V3",
        "SeriesName": "OMDOAO3e", "ReleaseDate": "2012-03-12T00:00:00.000Z", "ReleasePlace": "Greenbelt, MD, USA",
        "Publisher": "Goddard Earth Sciences Data and Information Services Center (GES DISC)", "Version": "003",
    }],
}
NO_CREATOR = {
    "doi": "10.5067/IS-40e/TEMPO/HCHO_L3.003",
    "collection_citations": [{
        "Title": "TEMPO gridded formaldehyde total column V03 (PROVISIONAL)", "ReleaseDate": "2024-05-20T00:00:00.000Z",
    }],
}
# A near-real-time collection: no DOI and no citation in the catalogue.
UNCITED: dict[str, Any] = {"doi": None, "doi_authority": None, "collection_citations": []}


class ReferenceTextTests(unittest.TestCase):
    def test_a_catalogue_record_gives_the_whole_reference(self):
        self.assertEqual(
            reference_text("OMI_O3", OMI, [DAY]),
            "Pepijn Veefkind (2012). OMI/Aura Ozone (O3) DOAS Total Column L3 1 day 0.25 degree x 0.25 degree V3 "
            "(OMDOAO3e). Version 003. Goddard Earth Sciences Data and Information Services Center (GES DISC). "
            "https://doi.org/10.5067/Aura/OMI/DATA3005. Accessed December 23, 2026.",
        )

    def test_a_record_without_a_creator_is_credited_to_the_provider(self):
        self.assertEqual(
            reference_text("TEMPO_HCHO_V03", NO_CREATOR, []),
            "NASA LARC (2024). TEMPO gridded formaldehyde total column V03 (PROVISIONAL) (TEMPO_HCHO_L3). "
            "https://doi.org/10.5067/IS-40e/TEMPO/HCHO_L3.003.",
        )

    def test_a_collection_the_catalogue_has_no_citation_for_is_cited_from_the_registry_with_no_doi(self):
        for citation in (None, UNCITED):
            shown = reference_text("AERDA_AOD_NRT", citation, [])
            self.assertTrue(shown.startswith("NASA ASIPS. NRT VIIRS/MODIS combined AOD"), shown)
            self.assertTrue(shown.endswith("NASA Earthdata collection C3573648328-ASIPS."), shown)
            self.assertNotIn("doi", shown)

    def test_a_version_is_left_out_only_where_the_title_gives_it(self):
        def shown(title: str) -> str:
            return reference_text("OMI_O3", {"collection_citations": [{"Title": title, "Version": "1"}]}, [])

        self.assertIn("Version 1.", shown("Merged aerosol, 1 degree"))
        self.assertIn("Version 1.", shown("Merged aerosol V10"))
        for title in ("Merged aerosol V1", "Merged aerosol, version 1"):
            self.assertEqual(shown(title).lower().count("version 1"), title.count("version 1"))

    def test_every_product_a_source_records_has_a_reference(self):
        self.assertEqual({
            airnow.PRODUCT, airnow_weather.PRODUCT, monitors.PRODUCT, smoke.PRODUCT, noaa_stations.PRODUCT, hrrr.PRODUCT,
            fires.PRODUCT, ember.PRODUCT, imagery.PRODUCT, spc.PRODUCT,
        }, set(FIXED_REFERENCES))
        for product in (*FIXED_REFERENCES, *load_registry()):
            self.assertGreater(len(reference_text(product, None, [])), len(product) + 20)

    def test_a_doi_given_as_a_link_is_not_linked_twice(self):
        for doi in ("https://doi.org/10.5067/X", "doi:10.5067/X", "10.5067/X"):
            self.assertIn(" https://doi.org/10.5067/X.", reference_text("OMI_O3", {"doi": doi}, []))


class ReaderTextTests(unittest.TestCase):
    def test_dates_rules_and_keys_are_worded_for_a_reader(self):
        self.assertEqual(
            reader_text("AirNow daily values of o3 from 2026-11-25 to 2026-11-25 were read."),
            "AirNow daily values of O3 on November 25, 2026 were read.",
        )
        self.assertEqual(
            reader_text("TEMPO_NO2 was retrieved over Ohio for 2024-06-01, chosen by rule user_named."),
            "NASA LARC TEMPO TEMPO_NO2_L3 was retrieved over Ohio for June 1, 2024, chosen because it was named in the request.",
        )

    def test_what_is_not_a_date_a_rule_or_a_key_is_kept(self):
        for kept in ("Site 34-013-0017 on 2024-13-45.", "At 2024-06-01T12:00.", "chosen by rule mystery"):
            self.assertEqual(reader_text(kept), kept)


class ScreeningTests(unittest.TestCase):
    """Data is said to be screened only where a step recorded that its quality mask ran."""

    def detail(self, *statuses: str, point: bool = False) -> str:
        def record(**masking: Any) -> Any:
            return SimpleNamespace(descriptor=SimpleNamespace(masking={"variable": "no2", **masking}))

        entries = [SimpleNamespace(kind="use", status="done", result={
            "handle": "obs_1", "product": "P",
            "values": {"masking": {"variable": "no2", "quality_flag": "qf", "qa_status": status}},
        }) for status in statuses]
        records = [record(quality_flag="qf"), *([record(quality_flag=None, point_sample=True)] if point else [])]
        return methods._source_detail("P", records, methods._screening(entries))  # type: ignore[arg-type]

    def test_screening_is_what_the_steps_recorded(self):
        self.assertEqual(self.detail(QA_VERIFIED), "Variable no2, screened with the quality flag qf.")
        self.assertEqual(self.detail(QA_NOT_APPLIED), "Variable no2.")
        self.assertEqual(self.detail(), "Variable no2.")
        some = "Variable no2. Some of its data was screened with the quality flag qf, and some was not."
        self.assertEqual(self.detail(QA_VERIFIED, QA_NOT_APPLIED), some)
        self.assertEqual(self.detail(QA_VERIFIED, point=True), some)


class DocumentMethodsTests(PackRun):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.user = self.f.context.identity.user_id

    async def satellite(self) -> Result:
        result = await self.f.start({"quantity": NO2, "area": "New Jersey", "dates": JUNE}, name="map")
        self.assertEqual(result.status, "done", result.reason)
        return result

    async def found(self, runs: dict[str, list[str]], earthdata: FakeEarthdata | None, user: str | None = None) -> Methods:
        return await document_methods(
            Uses(runs=runs), user_id=user or self.user, reader=StoresMethods(self.f.stores, earthdata),
        )

    async def test_a_satellite_run_is_cited_from_the_catalogue_and_its_steps_told(self):
        run = await self.satellite()
        found = await self.found({run.trace_id: ["Figure 1"]}, catalogue())
        [reference] = found.references
        self.assertIn(f"https://doi.org/{TEMPO_CITATION['doi']}. Accessed ", reference)
        [source] = found.sources
        self.assertEqual((source.name, source.number), ("NASA LARC TEMPO TEMPO_NO2_L3", 1))
        self.assertIn("screened with the quality flag main_data_quality_flag", source.detail)
        [analysis] = found.analyses
        self.assertEqual(analysis.title, "NO2 tropospheric column, New Jersey, June 1–3, 2024")
        self.assertEqual(analysis.used, ("Figure 1",))
        # The retrieval alone: the drawing step and an area found under its own name are left out.
        [step] = analysis.steps
        self.assertIn("was retrieved over New Jersey", step)
        self.assertEqual((found.without_doi, found.unexplained), ((), ()))

    async def test_a_data_service_that_does_not_answer_leaves_a_reference_and_says_the_doi_is_missing(self):
        run = await self.satellite()

        def broken(args: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("down")

        for earthdata in (None, FakeEarthdata({"get_provenance": broken})):
            found = await self.found({run.trace_id: ["Figure 1"]}, earthdata)
            self.assertIn("NASA Earthdata collection C3685896708-LARC_CLOUD.", found.references[0])
            self.assertEqual(found.without_doi, ("NASA LARC TEMPO TEMPO_NO2_L3",))

    async def test_a_lookup_that_hangs_is_given_up(self):
        run = await self.satellite()

        class Hanging:
            async def call(self, tool: str, arguments: dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
                await asyncio.Event().wait()
                return {}

        with mock.patch("tta_backend.documents.methods.CITATION_SECONDS", 0.05):
            found = await self.found({run.trace_id: ["Figure 1"]}, Hanging())  # type: ignore[arg-type]
        self.assertEqual(len(found.without_doi), 1)

    async def test_a_run_that_is_gone_or_another_users_is_named_by_what_it_is_behind(self):
        run = await self.satellite()
        for found in (
            await self.found({new_run_id(): ["Figure 2"]}, catalogue()),
            await self.found({run.trace_id: ["Figure 2"]}, catalogue(), user="user-b"),
        ):
            self.assertEqual((found.unexplained, found.analyses, found.references), (("Figure 2",), (), ()))

    async def test_airnow_is_credited_to_the_agencies_and_marked_preliminary(self):
        runs = await run_recorded(self)
        found = await document_methods(
            Uses(runs={runs.ozone.trace_id: ["Figure 1"], runs.pm25.trace_id: ["Figure 2"]}),
            user_id=runs.user_id, reader=StoresMethods(runs.stores, None),
        )
        [reference] = found.references
        self.assertTrue(reference.startswith(FIXED_REFERENCES["AirNow"]))
        self.assertIn("(preliminary)", reference)
        # A note both analyses' data carry is given once.
        self.assertTrue(any("not for regulatory use" in n for n in found.notes))
        self.assertFalse([n for a in found.analyses for n in a.notes if "not for regulatory use" in n])
        self.assertEqual(found.without_doi, ())

    async def redrawn(self, run: Result) -> str:
        """A later exploratory run that only draws the earlier run's data again."""
        now, run_id = self.f.context.clock.now(), new_run_id()
        await self.f.stores.traces.start_run(Run(
            id=run_id, user_id=self.user, conversation_id=self.f.context.identity.conversation_id,
            mode=Mode.exploratory(), started=now,
        ))
        await self.f.stores.traces.append(self.user, NewEntry(
            run_id=run_id, kind="use", status="done", started=now, seconds=1.0, capability="render.map",
            params={"grid": run.handles[0]}, result={"status": "done", "charts": ["chart-again"], "method": "Drawn."},
        ))
        await self.f.stores.traces.finish_run(self.user, run_id, "done", now)
        await self.f.stores.results.put(self.user, Result(
            status="done", mode=Mode.exploratory(), trace_id=run_id, handles=run.handles, charts=("chart-again",),
        ))
        return run_id

    async def test_a_run_that_draws_an_earlier_runs_data_names_its_analysis_or_gives_its_steps(self):
        run = await self.satellite()
        again = await self.redrawn(run)
        both = await self.found({run.trace_id: ["Figure 1"], again: ["Figure 2"]}, catalogue())
        self.assertEqual([(a.builds_on, len(a.steps)) for a in both.analyses], [((), 1), ((1,), 0)])
        [alone] = (await self.found({again: ["Figure 2"]}, catalogue())).analyses
        self.assertEqual((alone.builds_on, alone.steps), ((), both.analyses[0].steps))

    async def test_notes_on_picking_and_sizing_a_product_are_left_out(self):
        job = {"product": "TEMPO_NO2", "rule": "highest_rank", "unsized_granules": 3,
               "skipped": [{"product": "OMI_NO2", "reason": "wrong_quantity", "detail": "measures something else"}]}
        said = satellite._choice_disclosures(job, load_registry()["TEMPO_NO2"])
        self.assertEqual(len(said), 3)
        for note in (*said, "'New Jersey' was resolved to New Jersey (U.S. state)."):
            self.assertIsNotNone(methods._NOT_NOTES.match(note), note)

    async def render(self, body: SectionBody, run_ids: tuple[str, ...] = (), *, cited: bool = True) -> Any:
        now = datetime.datetime(2026, 6, 1, tzinfo=datetime.UTC)
        document = Document(id="doc_" + "0" * 32, user_id=self.user, title="Report", created_at=now, updated_at=now)
        sec = section("intro", "Introduction", 0)
        data = await render_docx(
            document, [sec], {sec.id: revision(sec, body, run_ids)}, user_id=self.user,
            reader=StoresReader(self.f.stores, OwnedCharts(self.f.artifacts, self.user)),
            methods=StoresMethods(self.f.stores, catalogue()) if cited else None,
        )
        return open_docx(io.BytesIO(data))

    async def test_without_daily_values_the_methods_are_appendix_a_in_the_same_pages(self):
        run = await self.satellite()
        doc = await self.render(SectionBody(content=(FigureRef(attrs=FigureAttrs(charts=run.charts)),)))
        texts = [p.text for p in doc.paragraphs]
        self.assertIn("Appendix A. Methods", texts)
        self.assertEqual([s.orientation for s in doc.sections], [WD_ORIENT.PORTRAIT])
        self.assertTrue(any(t.startswith("Used for Figure 1. ") for t in texts), texts)

    async def test_the_view_gives_the_references_and_methods_the_word_file_prints(self):
        run = await self.satellite()
        body = SectionBody(content=(FigureRef(attrs=FigureAttrs(charts=run.charts)),))
        sec = section("intro", "Introduction", 0)

        async def viewed(earthdata: FakeEarthdata | None, body: SectionBody) -> dict[str, Any]:
            return await methods_view(
                [sec], {sec.id: revision(sec, body)}, user_id=self.user,
                reader=StoresReader(self.f.stores, OwnedCharts(self.f.artifacts, self.user)),
                methods=StoresMethods(self.f.stores, earthdata),
            )

        shown = await viewed(catalogue(), body)
        lines = [shown["references"]["title"], *(f"[{r['number']}]\t{r['text']}" for r in shown["references"]["items"]),
                 shown["methods"]["title"]]
        for block in shown["methods"]["blocks"]:
            inlines = [item[0] for item in block["items"]] if block["type"] == "list" else [block["content"]]
            lines.extend(nodes[0]["text"] for nodes in inlines)
        texts = [p.text for p in (await self.render(body)).paragraphs]
        start = len(texts) - 1 - texts[::-1].index("References")
        self.assertEqual(lines, [t for t in texts[start:] if t])
        self.assertIsNone(shown["references"]["notice"])

        self.assertIn("Refresh the document", (await viewed(None, body))["references"]["notice"])
        by_hand = await viewed(catalogue(), SectionBody(content=(para(text("By hand.")),)))
        self.assertEqual(by_hand, {"references": None, "methods": None})

    async def test_only_the_runs_behind_what_prints_are_described(self):
        smoke_run = await self.f.start({"date": SMOKE_DATE, "area": "New Jersey"}, name="smoke-map")
        run = await self.satellite()
        both = (smoke_run.trace_id, run.trace_id)
        referring = await self.render(SectionBody(content=(para(finding(both[0], smoke_run.findings[0].name)),)), both)
        texts = [p.text for p in referring.paragraphs]
        self.assertEqual(len([t for t in texts if t.startswith("[")]), 1)
        self.assertTrue(any(t.startswith("Used for the text of Section 1. ") for t in texts))
        # A section that refers to nothing was still written from its runs.
        texts = [p.text for p in (await self.render(SectionBody(content=(para(text("In short.")),)), both)).paragraphs]
        self.assertEqual(len([t for t in texts if t.startswith("[")]), 2)

    async def test_a_document_drawing_on_no_run_has_no_references_or_methods(self):
        doc = await self.render(SectionBody(content=(para(text("By hand.")),)))
        self.assertFalse([p.text for p in doc.paragraphs if "References" in p.text or "Methods" in p.text])
