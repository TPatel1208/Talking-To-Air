"""The listing an agent compares the weather sources by."""
import json
import tempfile
import unittest

from tests.test_harness_operations import make_run_context, make_run_env
from tta_backend.domain.weather.variables import VARIABLES
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.capabilities.sources import weather
from tta_backend.harness.trace import MAX_JSON_BYTES


class ListSourcesTests(unittest.IsolatedAsyncioTestCase):
    async def _listed(self, params: dict[str, str]) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as tmp:
            env = await make_run_env(tmp, context=make_run_context())
            return dict((await invoke(env, weather.list_sources, params)).values)

    async def test_every_source_is_listed_with_its_facts(self) -> None:
        listed = await self._listed({})
        self.assertEqual([s["product"] for s in listed["sources"]], [s.product for s in weather.SOURCES])  # type: ignore[index, attr-defined]
        self.assertEqual(set(listed["variables"]), set(VARIABLES))  # type: ignore[call-overload]
        for key, text in listed["variables"].items():  # type: ignore[attr-defined]
            having = [s.group.removeprefix("sources.") for s in weather.SOURCES if key in s.variables]
            self.assertTrue(text.endswith(": " + ", ".join(having)))

    async def test_the_listing_leaves_room_under_the_result_limit(self) -> None:
        self.assertLess(len(json.dumps(await self._listed({}))), MAX_JSON_BYTES - 100)

    async def test_each_variable_lists_only_the_sources_that_have_it(self) -> None:
        for variable in VARIABLES:
            with self.subTest(variable):
                found = [s["product"] for s in (await self._listed({"variable": variable}))["sources"]]  # type: ignore[attr-defined]
                self.assertEqual(found, [s.product for s in weather.SOURCES if variable in s.variables])
                self.assertTrue(found)

    def test_every_listed_group_is_registered(self) -> None:
        groups = {g.name for g in build_registry().groups()}
        self.assertLessEqual({s.group for s in weather.SOURCES}, groups)


if __name__ == "__main__":
    unittest.main()
