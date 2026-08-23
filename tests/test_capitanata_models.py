import sys
import unittest
from pathlib import Path

import numpy as np

HEATWAVE_CODE = Path(__file__).resolve().parents[1] / "code" / "heatwave"
sys.path.insert(0, str(HEATWAVE_CODE))

from capitanata_models import metric_values, optimal_f1_threshold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_capitanata_benchmark import create_model  # noqa: E402


class CapitanataModelUtilitiesTest(unittest.TestCase):
    def test_threshold_is_selected_only_from_supplied_validation_scores(self):
        y = np.array([0, 0, 1, 1], dtype=np.uint8)
        scores = np.array([0.1, 0.4, 0.35, 0.8], dtype=np.float32)
        threshold, f1 = optimal_f1_threshold(y, scores)
        self.assertAlmostEqual(threshold, 0.35, places=6)
        self.assertAlmostEqual(f1, 0.8, places=6)

    def test_brier_skill_score_uses_climatology_reference(self):
        y = np.array([0, 0, 1, 1], dtype=np.uint8)
        scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
        climatology = np.full(4, 0.5, dtype=np.float32)
        metrics = metric_values(y, scores, 0.5, climatology)
        self.assertAlmostEqual(metrics["brier"], 0.025, places=6)
        self.assertAlmostEqual(metrics["brier_skill_score"], 0.9, places=6)

    def test_svm_calibration_does_not_spawn_loky_workers(self):
        model = create_model("svm_rbf", {"C": 1.0, "gamma": "scale"})
        self.assertEqual(model.n_jobs, 1)


if __name__ == "__main__":
    unittest.main()
