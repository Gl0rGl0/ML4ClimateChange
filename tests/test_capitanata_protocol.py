import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT, SRC_ROOT / "data", SRC_ROOT / "evaluation", SRC_ROOT / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from src.evaluation.capitanata_protocol import (  # noqa: E402
        FEATURE_NAMES,
        FeatureStore,
        HORIZON,
        materialize_rows,
        sample_stratified_row_ids,
        target_indices_by_split,
    )
except ModuleNotFoundError:
    from capitanata_protocol import (  # noqa: E402
        FEATURE_NAMES,
        FeatureStore,
        HORIZON,
        materialize_rows,
        sample_stratified_row_ids,
        target_indices_by_split,
    )


class CapitanataProtocolTest(unittest.TestCase):
    def setUp(self):
        self.times = pd.date_range("2009-12-20", "2019-01-10", freq="D")
        n_times, n_cells = len(self.times), 3
        base = np.arange(n_times * n_cells, dtype=np.float32).reshape(n_times, n_cells)
        labels = ((base.astype(int) + self.times.year.to_numpy()[:, None]) % 7 == 0)
        features = tuple(base + i * 10_000 for i in range(len(FEATURE_NAMES)))
        self.store = FeatureStore(
            self.times,
            features,
            labels,
            np.array([41.0, 41.1, 41.2]),
            np.array([15.0, 15.1, 15.2]),
        )

    def test_split_boundaries_are_exact(self):
        splits = target_indices_by_split(self.times, train_end=2010, validation_end=2017)
        self.assertEqual(self.times[splits["validation"][0]], pd.Timestamp("2011-01-01"))
        self.assertEqual(self.times[splits["validation"][-1]], pd.Timestamp("2017-12-31"))
        self.assertEqual(self.times[splits["test"][0]], pd.Timestamp("2018-01-01"))

    def test_window_ends_three_days_before_target(self):
        splits = target_indices_by_split(self.times, train_end=2010, validation_end=2017)
        first_validation_row = np.array([0], dtype=np.int64)
        X, y = materialize_rows(self.store, splits["validation"], first_validation_row)
        target = splits["validation"][0]
        expected_times = np.arange(target - HORIZON, target - 2)
        expected = np.stack(
            [feature[expected_times, 0] for feature in self.store.features], axis=1
        ).reshape(-1)
        np.testing.assert_array_equal(X[0], expected)
        self.assertEqual(y[0], self.store.heatwave[target, 0])

    def test_stratified_sample_is_deterministic_unique_and_exact(self):
        splits = target_indices_by_split(self.times, train_end=2017, validation_end=2018)
        train_targets = splits["train"]
        first = sample_stratified_row_ids(
            train_targets, self.times, self.store.heatwave, sample_size=500, seed=42
        )
        second = sample_stratified_row_ids(
            train_targets, self.times, self.store.heatwave, sample_size=500, seed=42
        )
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 500)
        self.assertEqual(len(np.unique(first)), 500)


if __name__ == "__main__":
    unittest.main()
