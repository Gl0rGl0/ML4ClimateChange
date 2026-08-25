import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.models.capitanata_models import metric_values, optimal_f1_threshold  # noqa: E402
    from src.evaluation.run_capitanata_benchmark import (  # noqa: E402
        TUNING_GRIDS,
        create_model,
        selected_configs,
        training_data_mode,
    )
except ModuleNotFoundError:
    from capitanata_models import metric_values, optimal_f1_threshold  # noqa: E402
    from run_capitanata_benchmark import (  # noqa: E402
        TUNING_GRIDS,
        create_model,
        selected_configs,
        training_data_mode,
    )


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

    def test_full_tuning_uses_full_train_and_frozen_repository_grid(self):
        args = SimpleNamespace(experiment="full_tuning", hyperparameters_from=None)
        models = ("logreg", "lstm")
        configs = selected_configs(args, models)

        self.assertEqual(training_data_mode(args.experiment), "full")
        self.assertEqual(configs, {model: TUNING_GRIDS[model] for model in models})
        self.assertIsNot(configs["logreg"], TUNING_GRIDS["logreg"])

    def test_reduced_remains_the_only_mode_using_reduced_train(self):
        self.assertEqual(training_data_mode("reduced"), "reduced")
        self.assertEqual(training_data_mode("full"), "full")
        with self.assertRaisesRegex(ValueError, "Esperimento sconosciuto"):
            training_data_mode("typo")


if __name__ == "__main__":
    unittest.main()
