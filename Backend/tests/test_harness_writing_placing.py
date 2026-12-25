"""Each figure and table of a new report is given to one section."""
import unittest

from tta_backend.harness.results import Mode, Result
from tta_backend.harness.writing.evidence import Evidence
from tta_backend.harness.writing.outline import OutlineSection
from tta_backend.harness.writing.placing import place
from tta_backend.harness.writing.port import DeskArtifact

ARTIFACTS = {
    "tbl_days": DeskArtifact("tbl_days", "table", "table", "Fire detections and highest PM2.5 reading by local day"),
    "month": DeskArtifact("month", "figure", "polygon_map", "NASA FIRMS active fires, 2025-01-01 to 2025-01-31"),
    "day": DeskArtifact("day", "figure", "polygon_map", "NASA FIRMS active fires, 2025-01-08"),
}


def run(run_id: str, *charts: str) -> Evidence:
    result = Result(status="done", mode=Mode.exploratory(), trace_id="run_" + "0" * 32, charts=charts)
    return Evidence(run_id=run_id, mode_label="exploratory", status="done", result=result)


RUNS = {"a": run("a", "tbl_days", "month"), "b": run("b", "day")}


def section(title: str, *run_ids: str, guidance: str = "") -> OutlineSection:
    return OutlineSection(title=title, run_ids=run_ids, guidance=guidance)


class PlaceTests(unittest.TestCase):
    def test_a_report_of_two_runs_shows_each_once_where_it_belongs(self):
        sections = [
            section("Overview", "a", "b"), section("Day-by-Day Fire Detections vs PM2.5 Levels", "a", guidance="Show the table."),
            section("Fire Map for January 8, 2025", "b"), section("Key Findings", "a"),
        ]
        self.assertEqual(place(sections, RUNS, ARTIFACTS), {"tbl_days": 1, "month": 1, "day": 2})

    def test_a_section_titled_for_the_kind_comes_first(self):
        sections = [section("Findings", "a"), section("Map and table", "a", "b")]
        self.assertEqual(place(sections, RUNS, ARTIFACTS), {"tbl_days": 1, "month": 1, "day": 1})

    def test_guidance_that_asks_for_a_map_beats_drawing_on_fewer_runs(self):
        sections = [section("Overview", "a", "b", guidance="Show the map."), section("Key Findings", "a")]
        self.assertEqual(place(sections, RUNS, ARTIFACTS), {"tbl_days": 1, "month": 0, "day": 0})

    def test_a_run_no_section_draws_on_is_not_placed(self):
        self.assertEqual(place([section("Only b", "b")], RUNS, ARTIFACTS), {"day": 0})

    def test_what_the_desk_did_not_describe_is_not_placed(self):
        self.assertEqual(place([section("All", "a", "b")], RUNS, {}), {})


if __name__ == "__main__":
    unittest.main()
