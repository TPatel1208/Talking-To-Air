import unittest

from pydantic import ValidationError


class BuildArtifactReferenceRankedTests(unittest.TestCase):
    def test_builds_a_ranked_artifact(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "c1", "type": "ranked", "title": "Ozone", "variable": "ozone", "units": "ppm",
            "values": [0.09, 0.05], "dates": ["2023-06-07", "2023-06-01"],
            "highlighted": [{"date": "2023-06-07", "value": 0.09, "position": 1}],
            "reference": {"label": "99th percentile", "value": 0.08}, "metadata": {"source_handles": ["series_1"]},
        }
        ref = build_artifact_reference(payload)
        self.assertEqual((ref.type, ref.metadata["day_count"], ref.metadata["event_days"]), ("ranked", 2, ["2023-06-07"]))
        self.assertEqual(ref.metadata["reference"], {"label": "99th percentile", "value": 0.08})
        with self.assertRaises(ValidationError):
            build_artifact_reference({**payload, "values": []})


class BuildArtifactReferenceMapTests(unittest.TestCase):
    def test_builds_a_map_artifact_from_a_heatmap_payload(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "map_abc123",
            "type": "heatmap",
            "title": "TEMPO NO2 over New Jersey",
            "variable": "TEMPO_NO2",
            "units": "mol/m^2",
            "vmin": 0.0,
            "vmax": 1.0,
            "bounds": [-75.0, 39.0, -73.0, 41.0],
            "metadata": {"source_handles": ["obs_1"]},
        }

        ref = build_artifact_reference(payload)

        self.assertIsNotNone(ref)
        self.assertEqual(ref.id, "map_abc123")
        self.assertEqual(ref.type, "map")
        self.assertEqual(ref.title, "TEMPO NO2 over New Jersey")
        self.assertEqual(ref.metadata["bbox"], [-75.0, 39.0, -73.0, 41.0])
        self.assertEqual(ref.metadata["colorbar"], {"vmin": 0.0, "vmax": 1.0})
        self.assertEqual(ref.metadata["source_handles"], ["obs_1"])


    def test_rejects_a_heatmap_payload_missing_bounds(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "map_bad",
            "type": "heatmap",
            "title": "Broken map",
            "variable": "TEMPO_NO2",
            "units": "mol/m^2",
            "vmin": 0.0,
            "vmax": 1.0,
            "metadata": {},
        }

        with self.assertRaises(ValidationError):
            build_artifact_reference(payload)

    def test_returns_none_for_a_render_type_with_no_artifact_mapping(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        ref = build_artifact_reference({"type": "table", "title": "n/a"})

        self.assertIsNone(ref)


    def test_builds_smoke_map_artifact(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "map_hms123",
            "type": "smoke_map",
            "title": "NOAA HMS smoke",
            "bounds": [-75.0, 39.0, -73.0, 41.0],
            "date": "2026-01-01",
            "metadata": {},
        }

        ref = build_artifact_reference(payload)

        self.assertIsNotNone(ref)
        self.assertEqual(ref.type, "map")
        self.assertEqual(ref.id, "map_hms123")
        self.assertEqual(ref.metadata["bbox"], [-75.0, 39.0, -73.0, 41.0])
        self.assertEqual(ref.metadata["variable"], "smoke_density")
        self.assertEqual(ref.metadata["units"], "category")


    def test_builds_smoke_map_without_bounds(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "map_hms_global",
            "type": "smoke_map",
            "title": "Global NOAA HMS smoke",
            "bounds": None,
        }

        ref = build_artifact_reference(payload)

        self.assertIsNotNone(ref)
        self.assertEqual(ref.type, "map")
        self.assertEqual(ref.metadata["bbox"], [-180.0, -90.0, 180.0, 90.0])
        self.assertEqual(ref.metadata["units"], "category")




class BuildArtifactReferenceComparisonTests(unittest.TestCase):
    def test_builds_a_comparison_artifact_from_a_heatmap_multi_payload(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "cmp_abc123",
            "type": "heatmap_multi",
            "title": "TEMPO NO2 Comparison",
            "panels": [
                {"title": "New Jersey", "metadata": {"source_handles": ["obs_1"]}},
                {"title": "New York", "metadata": {"source_handles": ["obs_2"]}},
            ],
            "metadata": {"source_handles": ["obs_1", "obs_2"]},
        }

        ref = build_artifact_reference(payload)

        self.assertEqual(ref.type, "comparison")
        self.assertEqual(ref.metadata["mode"], "n-panel")
        self.assertEqual(len(ref.metadata["panels"]), 2)
        self.assertEqual(ref.metadata["panels"][0]["handle"], "obs_1")
        self.assertEqual(ref.metadata["panels"][0]["title"], "New Jersey")
        self.assertEqual(ref.metadata["source_handles"], ["obs_1", "obs_2"])

    def test_builds_a_difference_mode_comparison_artifact_when_payload_states_the_mode(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "cmp_diff1",
            "type": "heatmap_multi",
            "mode": "difference",
            "title": "TEMPO NO2 June 2026 vs June 2025",
            "panels": [
                {"title": "June 2025", "metadata": {"source_handles": ["obs_1"]}},
                {"title": "June 2026", "metadata": {"source_handles": ["obs_2"]}},
            ],
            "metadata": {"source_handles": ["obs_1", "obs_2"]},
        }

        ref = build_artifact_reference(payload)

        self.assertEqual(ref.type, "comparison")
        self.assertEqual(ref.metadata["mode"], "difference")
        self.assertEqual(len(ref.metadata["panels"]), 2)

    def test_rejects_a_heatmap_multi_payload_with_only_one_panel(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "cmp_bad",
            "type": "heatmap_multi",
            "title": "Broken comparison",
            "panels": [{"title": "Solo", "metadata": {"source_handles": ["obs_1"]}}],
            "metadata": {"source_handles": ["obs_1"]},
        }

        with self.assertRaises(ValidationError):
            build_artifact_reference(payload)


class BuildArtifactReferenceTimeseriesTests(unittest.TestCase):
    def test_builds_a_timeseries_artifact_from_a_timeseries_payload(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "ts_abc123",
            "type": "timeseries",
            "title": "TEMPO NO2 mean over New Jersey",
            "variable": "TEMPO_NO2",
            "units": "mol/m^2",
            "stat": "mean",
            "times": ["2024-01-01T00:00:00Z"],
            "values": [1.0],
            "metadata": {"source_handles": ["obs_1"]},
        }

        ref = build_artifact_reference(payload)

        self.assertEqual(ref.type, "timeseries")
        self.assertEqual(len(ref.metadata["series"]), 1)
        self.assertEqual(ref.metadata["series"][0]["source_kind"], "satellite")
        self.assertEqual(ref.metadata["series"][0]["label"], "TEMPO NO2 mean over New Jersey")
        self.assertEqual(ref.metadata["source_handles"], ["obs_1"])

    def test_builds_an_overlay_timeseries_artifact_with_explicit_series_list(self):
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "ts_overlay1",
            "type": "timeseries",
            "title": "TEMPO NO2 vs 34-017-0006",
            "metadata": {
                "source_handles": ["cube_1"],
                "series": [
                    {"label": "TEMPO NO2 (satellite)", "source_kind": "satellite"},
                    {"label": "EPA monitor 34-017-0006", "source_kind": "ground", "station_id": "34-017-0006"},
                ],
            },
        }

        ref = build_artifact_reference(payload)

        self.assertEqual(ref.type, "timeseries")
        self.assertEqual(len(ref.metadata["series"]), 2)
        self.assertEqual(ref.metadata["series"][0]["source_kind"], "satellite")
        self.assertEqual(ref.metadata["series"][1]["source_kind"], "ground")
        self.assertEqual(ref.metadata["series"][1]["station_id"], "34-017-0006")
        self.assertEqual(ref.metadata["source_handles"], ["cube_1"])

    def test_carries_stats_coverage_and_exceedance_dates_when_present(self):
        # validate_against_ground/exceedance_overlay compute these facts
        # (ts_payload["stats"]/["coverage"]/["exceedance_dates"]), and the
        # artifact must keep them for Overview/Details.
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "ts_overlay2",
            "type": "timeseries",
            "title": "TEMPO NO2 vs 34-017-0006",
            "stats": {"r": 0.87, "n": 12, "coverage_fraction": 0.6},
            "coverage": {"n_total": 20, "n_valid": 12, "n_excluded": 8, "coverage_fraction": 0.6},
            "exceedance_dates": ["2024-01-02", "2024-01-05"],
            "metadata": {
                "source_handles": ["cube_1"],
                "series": [
                    {"label": "TEMPO NO2 (satellite)", "source_kind": "satellite"},
                    {"label": "EPA monitor 34-017-0006", "source_kind": "ground", "station_id": "34-017-0006"},
                ],
            },
        }

        ref = build_artifact_reference(payload)

        self.assertEqual(ref.metadata["stats"], {"r": 0.87, "n": 12, "coverage_fraction": 0.6})
        self.assertEqual(ref.metadata["coverage"], {"n_total": 20, "n_valid": 12, "n_excluded": 8, "coverage_fraction": 0.6})
        self.assertEqual(ref.metadata["exceedance_dates"], ["2024-01-02", "2024-01-05"])

    def test_carries_masking_provenance_when_present(self):
        # validate_against_ground/exceedance_overlay compute QA-masking
        # provenance (ts_payload["masking"], same top-level spot plot_tools
        # uses), and the ground-validation Overview's "Data quality" needs it.
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "ts_overlay3",
            "type": "timeseries",
            "title": "TEMPO NO2 vs 34-017-0006",
            "masking": {"qa_status": "verified", "qa_source": "collections_yaml", "qa_note": ""},
            "metadata": {
                "source_handles": ["cube_1"],
                "series": [
                    {"label": "TEMPO NO2 (satellite)", "source_kind": "satellite"},
                    {"label": "EPA monitor 34-017-0006", "source_kind": "ground", "station_id": "34-017-0006"},
                ],
            },
        }

        ref = build_artifact_reference(payload)

        self.assertEqual(ref.metadata["masking"]["qa_status"], "verified")
        self.assertEqual(ref.metadata["masking"]["qa_source"], "collections_yaml")

    def test_stats_coverage_and_exceedance_dates_are_optional(self):
        # Additive/optional -- a payload with none of these still builds
        # a valid artifact, existing smaller-shape consumers unaffected.
        from tta_backend.services.artifact_registry import build_artifact_reference

        payload = {
            "chart_id": "ts_abc999",
            "type": "timeseries",
            "title": "TEMPO NO2 mean over New Jersey",
            "metadata": {"source_handles": ["obs_1"]},
        }

        ref = build_artifact_reference(payload)

        self.assertIsNone(ref.metadata.get("stats"))
        self.assertIsNone(ref.metadata.get("coverage"))
        self.assertIsNone(ref.metadata.get("exceedance_dates"))
        self.assertIsNone(ref.metadata.get("masking"))


if __name__ == "__main__":
    unittest.main()
