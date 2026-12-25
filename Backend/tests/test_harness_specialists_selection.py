"""Which source tools an analyse task is shown, and that every other one stays within reach."""
import itertools
import json
import tempfile
import unittest
from types import SimpleNamespace as Record
from typing import Any

from tests.test_harness_specialists import (
    NOTES,
    ExploreCase,
    LabelParams,
    Model,
    call_on_area,
    choice_of,
    final,
    results,
    task,
)
from tests.test_harness_specialists_catalogue import CatalogueWorld
from tta_backend.harness.capabilities import Capability, CapabilityResult, Group
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.models import NO_BACKOFF
from tta_backend.harness.specialists import (
    ANSWER_TOOL,
    ExploreLimits,
    ExploreTask,
    get_bundle,
    resume_exploration,
    tool_name,
    tool_schema,
)
from tta_backend.harness.specialists.prompt import system_prompt
from tta_backend.harness.specialists.selection import (
    ADD_SOURCES,
    COMPANIONS,
    NARROWED_NOTE,
    SourceSelection,
    is_source,
    selectable,
    starting_sources,
)
from tta_backend.harness.specialists.tools import capability_tools
from tta_backend.harness.storage import memory_stores
from tta_backend.harness.supervisor.tools import tool_schemas
from tta_backend.harness.testing import ScriptedModels, tool_call

REGISTRY = build_registry()
ANALYSE = get_bundle("analyse").capabilities(REGISTRY)
EVERY = {tool_name(c) for c in ANALYSE}
SOURCES = selectable(REGISTRY)

# What finished explorations of each sort called, with the sources their objective names.
WORKFLOWS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "model against station wind": (("sources.hrrr", "sources.noaa_stations"), (
        "sources.areas.resolve", "sources.noaa_stations.find", "sources.noaa_stations.hourly",
        "sources.hrrr.point_series", "operations.line_summary", "operations.statistic", "operations.difference",
        "render.timeseries", "render.table")),
    "area mean weather": (("sources.hrrr",), (
        "sources.hrrr.get_map", "operations.regional_series", "operations.wind_from_components",
        "operations.wind_series_from_components", "operations.mean_wind", "operations.aggregate_time",
        "operations.statistic", "render.map", "render.table", "render.timeseries")),
    "reanalysis map": (("sources.merra2",), (
        "sources.merra2.get_data", "operations.aggregate_time", "operations.statistic", "render.map")),
    "smoke with monitors": (("sources.smoke", "sources.monitors"), (
        "sources.smoke.get_extent", "sources.monitors.find", "render.polygon_map")),
    "fires with smoke": (("sources.fires", "sources.smoke"), (
        "sources.areas.resolve", "sources.fires.detections", "sources.smoke.get_extent", "render.polygon_map")),
    "modelled fire ozone at monitors": (("sources.ember", "sources.monitors"), (
        "sources.areas.resolve", "sources.monitors.find", "sources.monitors.exceedance_days", "sources.ember.at_monitors",
        "sources.ember.fire_ozone_map", "render.map", "render.table")),
    "satellite map": (("sources.satellite",), (
        "sources.satellite.get_data", "sources.satellite.check_availability", "operations.statistic", "render.map")),
    "satellite against monitors": (("sources.satellite", "sources.monitors"), (
        "sources.satellite.get_data", "sources.monitors.find", "sources.monitors.readings",
        "operations.pair_with_monitors", "render.table")),
    "point series": (("sources.satellite",), ("sources.satellite.get_point_series", "render.timeseries")),
    "vertical profile": (("sources.satellite",), (
        "sources.satellite.get_data", "operations.vertical_profile", "render.profile")),
    "recent ground readings, named as EPA": (("sources.monitors",), (
        "sources.monitors.daily_summary", "sources.monitors.exceedance_days", "sources.airnow.find",
        "sources.airnow.daily", "sources.airnow.hourly")),
    "forecast": (("sources.airnow",), ("sources.airnow.forecast",)),
    "weather at monitors": (("sources.airnow_weather",), (
        "sources.airnow_weather.find", "sources.airnow_weather.hourly", "operations.mean_wind", "render.timeseries")),
    "weather with no source chosen": (("sources.weather",), ("sources.weather.list_sources",)),
}


def selection_for(*named: str) -> SourceSelection:
    start = starting_sources(REGISTRY, "analyse", named)
    assert start is not None
    tools = capability_tools(ANALYSE, None)  # type: ignore[arg-type]  # none of them is called
    return SourceSelection([(REGISTRY.group(c.group), t) for c, t in zip(ANALYSE, tools, strict=True)], start)


def names(tools: Any) -> list[str]:
    return [tool.name for tool in tools]


class CoverageTests(unittest.TestCase):
    def test_every_way_to_name_up_to_two_sources_leaves_every_tool_within_reach(self):
        for named in itertools.chain(itertools.combinations(SOURCES, 1), itertools.combinations(SOURCES, 2)):
            with self.subTest(named=named):
                selection = selection_for(*named)
                shown = set(names(selection.shown()))
                self.assertEqual({t for t in EVERY if not is_source(self.group_of(t))} - shown, set())
                self.assertEqual({t for t in EVERY if self.group_of(t) in named} - shown, set())
                self.assertEqual(set(names(selection.registered)), EVERY | {ADD_SOURCES})
                selection._add(list(SOURCES))
                self.assertEqual(set(names(selection.shown())), EVERY | {ADD_SOURCES})

    @staticmethod
    def group_of(tool: str) -> str:
        return next(c.group for c in ANALYSE if tool_name(c) == tool)

    def test_each_sort_of_exploration_starts_with_every_tool_it_uses(self):
        for name, (named, used) in WORKFLOWS.items():
            with self.subTest(workflow=name):
                shown = names(selection_for(*named).shown())
                self.assertEqual([c for c in used if c.replace(".", "__") not in shown], [])

    def test_naming_every_source_needs_no_way_to_add_one(self):
        self.assertEqual(set(names(selection_for(*SOURCES).registered)), EVERY)

    def test_only_an_analyse_task_naming_sources_that_exist_is_narrowed(self):
        self.assertIsNone(starting_sources(REGISTRY, "analyse", ()))
        self.assertIsNone(starting_sources(REGISTRY, "analyse", ("sources.satellite", "sources.nope")))
        self.assertIsNone(starting_sources(REGISTRY, "investigate", ("sources.satellite",)))
        self.assertIsNone(starting_sources(REGISTRY, "find-data", ("sources.satellite",)))

    def test_companions_are_sources_a_task_can_name(self):
        self.assertLessEqual({*COMPANIONS, *itertools.chain(*COMPANIONS.values())}, set(SOURCES))

    def test_the_supervisor_is_offered_the_sources_that_exist(self):
        field = tool_schemas((), REGISTRY)["explore"]["properties"]["tasks"]["items"]["properties"]["sources"]
        self.assertEqual(field["items"], {"type": "string", "enum": list(SOURCES)})
        self.assertNotIn("sources", tool_schemas((), REGISTRY)["explore"]["properties"]["tasks"]["items"]["required"])


class PrefixTests(unittest.TestCase):
    @staticmethod
    def prefix(selection: SourceSelection) -> str:
        tools = [{"name": t.name, "description": t.description, "schema": t.args_schema} for t in selection.shown()]
        return json.dumps(tools) + system_prompt(selection.shown_groups(), (), about_tools=NARROWED_NOTE)

    def test_the_same_sources_in_any_order_give_the_same_opening(self):
        one = self.prefix(selection_for("sources.satellite", "sources.hrrr"))
        self.assertEqual(one, self.prefix(selection_for("sources.hrrr", "sources.satellite")))

    def test_added_tools_go_after_the_ones_already_shown(self):
        selection = selection_for("sources.satellite")
        before = names(selection.shown())
        selection._add(["sources.smoke"])
        self.assertEqual(names(selection.shown()), [*before, "sources__smoke__get_extent"])

    def test_one_source_opens_with_well_under_two_thirds_of_the_whole_bundle(self):
        whole = len(json.dumps([
            {"name": tool_name(c), "description": c.description, "schema": tool_schema(c)} for c in ANALYSE
        ])) + len(system_prompt(get_bundle("analyse").groups(REGISTRY), ()))
        for name in SOURCES:
            with self.subTest(source=name):
                self.assertLess(len(self.prefix(selection_for(name))), 0.65 * whole)


class RunTests(unittest.IsolatedAsyncioTestCase):
    """Narrowed tasks run by a scripted model over the real catalogue."""

    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.world = CatalogueWorld(tmp.name, memory_stores())

    async def run_task(self, *script: Any, sources: tuple[str, ...], limits: ExploreLimits | None = None) -> Any:
        [result] = await self.world.explore(
            ExploreTask(objective="Look.", bundle="analyse", places=("New Jersey",), sources=sources),
            script=list(script), limits=limits,
        )
        return result

    async def test_an_added_source_comes_with_its_notes_and_is_shown_from_the_next_call(self):
        result = await self.run_task(
            tool_call(ADD_SOURCES, {"sources": ["sources.weather"]}),
            tool_call("sources__weather__list_sources", {}),
            final(), sources=("sources.smoke",),
        )
        self.assertEqual(result.status, "done", result.reason)
        first, second, third = self.world.model.tools_offered
        self.assertNotIn("sources__weather__list_sources", first)
        self.assertEqual(first[-1], ANSWER_TOOL)
        self.assertEqual(second, [*first[:-1], "sources__weather__list_sources", ANSWER_TOOL])
        self.assertEqual(third, second)
        added, listed = results(self.world.model.received[2])
        self.assertEqual(added["tools"], ["sources__weather__list_sources"])
        self.assertEqual(added["notes"], {"sources.weather": REGISTRY.group("sources.weather").notes})
        self.assertEqual(listed["status"], "done")

    async def test_a_tool_that_was_not_shown_still_runs(self):
        result = await self.run_task(
            tool_call("sources__weather__list_sources", {}), final(), sources=("sources.smoke",),
        )
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual(results(self.world.model.received[1])[0]["status"], "done")

    async def test_adding_what_does_not_exist_is_refused_and_the_task_goes_on(self):
        result = await self.run_task(
            tool_call(ADD_SOURCES, {"sources": ["sources.nope"]}), tool_call(ADD_SOURCES, {}), final(),
            sources=("sources.smoke",),
        )
        self.assertEqual(result.status, "done", result.reason)
        self.assertEqual([r["status"] for r in results(self.world.model.received[2])], ["refused", "refused"])

    async def test_adding_sources_does_not_use_up_a_capability_call(self):
        result = await self.run_task(
            tool_call(ADD_SOURCES, {"sources": ["sources.weather"]}),
            tool_call("sources__weather__list_sources", {}), final(),
            sources=("sources.smoke",), limits=ExploreLimits(tool_calls=1),
        )
        self.assertEqual(result.status, "done", result.reason)

    async def test_a_reprompt_still_offers_the_answer_alone(self):
        await self.run_task(final(" "), final("Done."), sources=("sources.smoke",))
        self.assertEqual(self.world.model.tools_offered[1], [ANSWER_TOOL])

    async def test_a_task_naming_no_source_or_an_unknown_one_has_the_whole_bundle(self):
        for sources in ((), ("sources.nope",)):
            with self.subTest(sources=sources):
                await self.run_task(final(), sources=sources)
                [offered] = self.world.model.tools_offered
                self.assertEqual(set(offered), EVERY | {ANSWER_TOOL})


class ResumedSelectionTests(ExploreCase):
    """A narrowed run paused in a source it was not started with, over the fake capabilities."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.registry.add_group(Group("sources.other", "Another source.", notes="Other notes."))

        async def look(call: Any) -> CapabilityResult:
            return CapabilityResult(status="done", summary={"looked": True})

        self.registry.register(Capability(
            name="sources.other.look", description="Look.", params=LabelParams, output_kind=None, label="Looking",
            method="Looked.", retrieves=False, retry_safe=True, run=look,
        ))

    async def test_a_resumed_run_starts_with_the_source_it_paused_in(self):
        [asked] = await self.go(task(places=("NJ",), sources=("sources.other",)), script=[
            tool_call(ADD_SOURCES, {"sources": ["sources.fake"]}), call_on_area("sources__fake__sized", product="A"),
        ])
        self.assertEqual(asked.status, "needs_input", asked.reason)
        self.assertNotIn("sources__fake__sized", self.model.tools_offered[0])
        self.model = Model(script=[final()])
        result = await resume_exploration(
            self.context, self.build_env(ScriptedModels({"explore": choice_of(self.model)})), asked.trace_id,
            "confirm", registry=self.registry, notes=NOTES, backoff=NO_BACKOFF,
        )
        self.assertEqual(result.status, "done", result.reason)
        self.assertIn("sources__fake__sized", self.model.tools_offered[0])
        self.assertIn("sources__other__look", self.model.tools_offered[0])


class PointsHandleTests(unittest.TestCase):
    def test_the_source_that_found_given_points_is_shown(self):
        points = Record(kind="points", operation="sources.noaa_stations.find")
        grid = Record(kind="grid", operation="sources.satellite.get_data")
        gone = Record(kind="points", operation="sources.gone.find")
        start = starting_sources(REGISTRY, "analyse", ("sources.smoke",), [points, grid, gone])  # type: ignore[list-item]
        self.assertEqual(start, {"sources.smoke", "sources.noaa_stations", "sources.weather"})


if __name__ == "__main__":
    unittest.main()
