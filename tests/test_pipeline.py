"""Unit tests for the MSC ELSA 3 marine debris detection, drift, and priority pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

MSC_ELSA_DIR = Path(__file__).resolve().parents[1] / "msc-elsa"
if str(MSC_ELSA_DIR) not in sys.path:
    sys.path.insert(0, str(MSC_ELSA_DIR))

from drift_priority import (  # noqa: E402
    METOCEAN_PRESETS,
    PriorityWeights,
    compute_accumulation_zones,
    compute_weighted_priority_table,
    get_validation_dataframe,
    get_validation_summary,
    simulate_opendrift_particles,
)
from model_benchmark import (  # noqa: E402
    calibrate_confidence,
    generate_demo_aggregation_scene,
    georeference_debris_patches,
    get_benchmark_dataframe,
    patches_to_geojson,
)
from spectral_indices import (  # noqa: E402
    classify_aggregation_vs_lookalike,
    compute_fdi,
    compute_ndvi,
    compute_ndwi,
    compute_plastic_index,
    compute_s1_damping_ratio,
    compute_s1_slick_ratio,
    extract_marida_features,
)


class TestSpectralIndices(unittest.TestCase):
    def test_indices_and_marida_stack(self) -> None:
        img = np.full((11, 8, 8), 0.05, dtype=float)
        img[7] = 0.12  # B08 NIR
        feats = extract_marida_features(img)
        self.assertEqual(feats.shape, (15, 8, 8))

        fdi = compute_fdi(np.array([0.04]), np.array([0.11]), np.array([0.06]))
        ndvi = compute_ndvi(np.array([0.04]), np.array([0.11]))
        ndwi = compute_ndwi(np.array([0.06]), np.array([0.11]))
        pi = compute_plastic_index(np.array([0.04]), np.array([0.11]))
        self.assertEqual(fdi.shape, (1,))
        self.assertTrue(0.0 < pi[0] < 1.0)
        self.assertTrue(-1.0 <= ndvi[0] <= 1.0)
        self.assertTrue(-1.0 <= ndwi[0] <= 1.0)

    def test_s1_fusion_classification(self) -> None:
        ratio = float(compute_s1_slick_ratio(np.array([0.04]), np.array([0.015]))[0])
        damp = float(compute_s1_damping_ratio(np.array([0.04]), np.array([0.06]))[0])
        self.assertLess(damp, 0.85)
        self.assertEqual(
            classify_aggregation_vs_lookalike(0.05, 0.10, 0.10, ratio, damp),
            "Marine Debris Aggregation / Slick",
        )
        self.assertEqual(
            classify_aggregation_vs_lookalike(0.05, 0.45, 0.10, ratio, 0.95),
            "Sargassum / Vegetation",
        )
        self.assertEqual(
            classify_aggregation_vs_lookalike(0.01, 0.05, 0.10, 12.0, 3.0),
            "Ship / Hard Target",
        )


class TestBenchmarkAndPatchGeoreferencing(unittest.TestCase):
    def test_benchmark_table_and_calibration(self) -> None:
        df = get_benchmark_dataframe()
        self.assertEqual(len(df), 3)
        self.assertIn("U-Net (Spatial-Spectral)", set(df["model"]))
        cal = calibrate_confidence(np.array([0.2, 0.8]))
        self.assertTrue(np.all((cal > 0.0) & (cal < 1.0)))

    def test_georeference_debris_patches(self) -> None:
        scene = generate_demo_aggregation_scene(size=64)
        patches = georeference_debris_patches(scene, origin_lat=9.35, origin_lon=76.08)
        self.assertGreaterEqual(len(patches), 1)
        for p in patches:
            self.assertIn("patch_id", p)
            self.assertIn("extent_m2", p)
            self.assertIn("concentration", p)
            self.assertIn("calibrated_confidence", p)
        gj = patches_to_geojson(patches)
        self.assertEqual(gj["type"], "FeatureCollection")
        self.assertEqual(len(gj["features"]), len(patches))


class TestDriftAndPriority(unittest.TestCase):
    def test_weighted_priority_preserves_fields(self) -> None:
        rows = [
            {
                "location": "Kanyakumari",
                "simulated_particles_nearby": 2697,
                "coastal_sensitivity": 0.95,
                "cleanup_priority_score": 0.982,
                "priority_tier": "HIGH",
            },
            {
                "location": "Alappuzha Coast",
                "simulated_particles_nearby": 0,
                "coastal_sensitivity": 0.85,
                "cleanup_priority_score": 0.297,
                "priority_tier": "LOW",
            },
        ]
        df = compute_weighted_priority_table(rows, PriorityWeights())
        self.assertIn("weighted_priority_score", df.columns)
        self.assertIn("recommended_action", df.columns)
        self.assertEqual(df.iloc[0]["location"], "Kanyakumari")

    def test_opendrift_with_stokes_and_accumulation_zones(self) -> None:
        self.assertIn("INCOIS (Kerala SW Monsoon)", METOCEAN_PRESETS)
        sim_df = simulate_opendrift_particles(
            9.32, 76.11, days=5, n_particles=120, stokes_u_ms=0.05, stokes_v_ms=-0.03
        )
        self.assertEqual(len(sim_df), 120)
        zones = compute_accumulation_zones(sim_df, top_k=3)
        self.assertGreaterEqual(len(zones), 1)
        self.assertLessEqual(len(zones), 3)

    def test_validation_summary(self) -> None:
        val_df = get_validation_dataframe()
        summary = get_validation_summary(val_df)
        self.assertEqual(summary["total_sites"], 6)
        self.assertGreaterEqual(summary["validated_sites"], 5)
        self.assertLessEqual(summary["mean_arrival_error_days"], 1.0)


if __name__ == "__main__":
    unittest.main()
