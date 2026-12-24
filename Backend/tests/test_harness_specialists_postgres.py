"""One exploration task end to end against the real Postgres stores: the trace and the handles it leaves."""
import dataclasses
import tempfile

from tests.postgres_helpers import PostgresTestCase, isolated_schema
from tests.test_harness_grids import NJ
from tests.test_harness_sources_satellite import NO2
from tests.test_harness_specialists import Model, call_on_area, choice_of, final
from tests.test_harness_specialists_catalogue import NOTES, OBJECTIVE, CatalogueWorld, satellite_script
from tta_backend.harness.models import NO_BACKOFF
from tta_backend.harness.specialists import ExploreTask, resume_exploration
from tta_backend.harness.storage import ensure_tables, postgres_stores
from tta_backend.harness.testing import FakePlaces, ScriptedModels, env_factory
from tta_backend.harness.trace import RunNotFound
from tta_backend.harness.workflows.runner import RunNotResumable


class ExplorePostgresTests(PostgresTestCase):
    async def test_an_analyse_task_records_its_run_entries_and_handles(self):
        with tempfile.TemporaryDirectory() as root:
            async with isolated_schema() as connect:
                await ensure_tables(connect)
                stores = postgres_stores(connect)
                world = CatalogueWorld(root, stores)
                [result] = await world.explore(
                    ExploreTask(objective=OBJECTIVE, bundle="analyse", places=("New Jersey",)),
                    script=satellite_script(),
                )
                self.assertEqual(result.status, "done", result.reason)

                run = await stores.traces.get_run("user-a", result.trace_id)
                self.assertEqual((run.status, run.mode.kind), ("done", "exploratory"))
                entries = await stores.traces.entries("user-a", result.trace_id)
                [entry] = [e for e in entries if e.kind == "explore"]
                self.assertEqual(entry.params["inputs"], {"handles": [], "places": ["New Jersey"]})
                self.assertEqual(
                    {k: entry.result[k] for k in ("status", "model", "model_calls", "tool_calls")},
                    {"status": "done", "model": "fake:explore", "model_calls": 4, "tool_calls": 3},
                )
                children = [e for e in entries if e.kind == "use"]
                self.assertTrue(children and all(e.parent_seq == entry.seq for e in children))
                self.assertEqual([e.capability for e in children if e.status == "done"], [
                    "sources.areas.resolve", "sources.satellite.get_data", "operations.statistic", "render.map",
                ])

                area, grid, scalar = result.handles
                stat = await stores.handles.get("user-a", scalar)
                self.assertEqual((stat.run_id, stat.operation), (result.trace_id, "operations.statistic"))
                self.assertEqual(stat.parents, (grid,))
                self.assertEqual(result.findings[0].value, stat.payload.value)
                self.assertEqual((await stores.handles.get("user-a", area)).run_id, result.trace_id)
                # Another user sees none of it.
                self.assertEqual(await stores.traces.list_runs("user-b", "conv-1"), [])

    async def test_a_size_question_is_answered_from_the_stored_run_and_retrieved_once(self):
        with tempfile.TemporaryDirectory() as root:
            async with isolated_schema() as connect:
                await ensure_tables(connect)
                world = CatalogueWorld(root, postgres_stores(connect))
                # A month of files the provider gives no size for, so the retrieval asks.
                world.service.estimated_bytes = None
                month = {"start": "2024-06-01", "end": "2024-06-30"}
                [asked] = await world.explore(
                    ExploreTask(objective=OBJECTIVE, bundle="analyse", places=("New Jersey",)),
                    script=[call_on_area("sources__satellite__get_data", quantity=NO2, dates=month, date_role="range")],
                )
                self.assertEqual(asked.status, "needs_input", asked.reason)
                self.assertIn("of unknown size", asked.question["prompt"])
                self.assertEqual(len(world.service.jobs), 0)

                # A later turn, in a new process: only what the stores hold is left.
                stores = postgres_stores(connect)
                context = dataclasses.replace(world.context, storage=stores)
                build = env_factory(
                    root, earthdata=world.earthdata, open_retrieval=world.open_retrieval,
                    places=FakePlaces({"new jersey": NJ}),
                    models=ScriptedModels({"explore": choice_of(Model(script=[final("NO2 was retrieved.")]))}),
                )

                async def resume(who):
                    return await resume_exploration(
                        who, build, asked.trace_id, "confirm", registry=world.registry, notes=NOTES, backoff=NO_BACKOFF,
                    )

                other = dataclasses.replace(context, identity=dataclasses.replace(context.identity, user_id="user-b"))
                with self.assertRaises(RunNotFound):
                    await resume(other)
                result = await resume(context)
                self.assertEqual((result.trace_id, result.status), (asked.trace_id, "done"), result.reason)
                self.assertEqual(len(world.service.jobs), 1)
                self.assertEqual((await stores.traces.get_run("user-a", asked.trace_id)).status, "done")
                self.assertEqual(await stores.results.get("user-a", asked.trace_id), result)
                self.assertTrue(any(h.startswith("obs_") for h in result.handles))
                with self.assertRaises(RunNotResumable):
                    await resume(context)
