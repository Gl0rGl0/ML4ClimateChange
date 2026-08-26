"""Test unitari del payload retrospettivo usato dalla mappa Capitanata."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.visualization.generate_map_data import (
    MODEL_LABELS,
    _load_model_scores,
    build_key_events,
    decode_array,
    encode_array,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestMapVisualizationData(unittest.TestCase):
    def test_binary_array_round_trip_preserves_values_shape_and_dtype(self):
        arrays = (
            (np.array([[0.1, 0.5, 0.9], [1.0, 0.0, 0.25]], dtype=np.float32), "<f4"),
            (np.array([[[5400, 5760], [5880, 6010]]], dtype=np.int16), "<i2"),
        )
        for original, dtype in arrays:
            with self.subTest(dtype=dtype):
                encoded = encode_array(original, dtype)
                decoded = decode_array(encoded)
                self.assertEqual(encoded["encoding"], "base64")
                self.assertEqual(encoded["shape"], list(original.shape))
                self.assertEqual(decoded.dtype, np.dtype(dtype))
                np.testing.assert_array_equal(decoded, original)

    def test_model_scores_keep_date_major_cell_order(self):
        n_dates = 3
        n_cells = 2
        selected_dates = np.array([0, 2])
        thresholds = {
            model: {"threshold": 0.2 + index * 0.1}
            for index, model in enumerate(MODEL_LABELS)
        }

        with tempfile.TemporaryDirectory() as directory:
            artifact_dir = Path(directory)
            (artifact_dir / "selected_thresholds.json").write_text(
                json.dumps({"models": thresholds}), encoding="utf-8"
            )
            expected = np.arange(n_dates * n_cells, dtype=np.float32) / 10
            for model in MODEL_LABELS:
                np.save(artifact_dir / f"scores_test_{model}.npy", expected)

            encoded, selected_thresholds, hashes = _load_model_scores(
                artifact_dir, n_dates, n_cells, selected_dates
            )

        expected_selected = expected.reshape(n_dates, n_cells)[selected_dates]
        self.assertEqual(set(encoded), set(MODEL_LABELS))
        self.assertEqual(set(hashes), set(MODEL_LABELS))
        for model in MODEL_LABELS:
            np.testing.assert_array_equal(decode_array(encoded[model]), expected_selected)
            self.assertEqual(selected_thresholds[model], thresholds[model]["threshold"])

    def test_key_events_are_derived_from_observed_targets(self):
        dates = np.arange(
            np.datetime64("2023-06-01"), np.datetime64("2023-09-01"), dtype="datetime64[D]"
        )
        targets = np.zeros((len(dates), 4), dtype=np.uint8)
        targets[10, :2] = 1
        targets[40, :] = 1

        events = build_key_events(dates, targets, limit=3)

        self.assertLessEqual(len(events), 3)
        self.assertEqual(events[0]["date"], "2023-07-11")
        self.assertIn("4 celle su 4", events[0]["desc"])
        self.assertTrue(all(event["split"] == "test" for event in events))

    def test_dashboard_requires_real_schema_and_has_no_demo_fallback(self):
        html = (REPO_ROOT / "src/visualization/map_visualization.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("mapData.metadata?.schema_version !== 2", html)
        self.assertIn("mapData.model_scores", html)
        self.assertIn("scoreAt(selectedModel", html)
        self.assertIn("Score non calibrato vs target osservato", html)
        self.assertNotIn("createFallbackData", html)
        self.assertNotIn("model_predictions", html)
        self.assertNotIn("z500_cells", html)


if __name__ == "__main__":
    unittest.main()
