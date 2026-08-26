"""Test unitari per la generazione dati e coerenza della mappa di validazione (513 celle)."""
import json
import tempfile
import unittest
from pathlib import Path

from src.visualization.generate_map_data import generate_map_dataset


class TestMapVisualizationData(unittest.TestCase):
    def setUp(self):
        tmp_dir = Path(tempfile.gettempdir())
        self.test_js = tmp_dir / "test_map_data.js"
        self.test_json = tmp_dir / "test_map_data.json"

    def tearDown(self):
        if self.test_js.exists():
            self.test_js.unlink()
        if self.test_json.exists():
            self.test_json.unlink()

    def test_generate_map_dataset_structure(self):
        # Genera piccolo intervallo di test (2022-2023)
        data = generate_map_dataset(
            start_year=2022,
            end_year=2023,
            output_js=self.test_js,
            output_json=self.test_json,
        )

        # Verifica chiavi principali
        self.assertIn("metadata", data)
        self.assertIn("dates", data)
        self.assertIn("cells", data)
        self.assertIn("z500_cells", data)
        self.assertIn("model_predictions", data)
        self.assertIn("key_events", data)

        # Verifica coerenza temporale
        n_dates = len(data["dates"])
        self.assertGreater(n_dates, 300)
        self.assertEqual(data["dates"][0][:4], "2022")
        self.assertEqual(data["dates"][-1][:4], "2023")

        # Verifica griglia celle (513 celle terrestri reali)
        cells = data["cells"]
        self.assertEqual(len(cells), 513)
        for c in cells:
            self.assertIn("lat", c)
            self.assertIn("lon", c)
            self.assertIn("bounds", c)
            self.assertEqual(len(c["bounds"]), 2)
            self.assertEqual(len(c["tmax"]), n_dates)
            self.assertEqual(len(c["hw"]), n_dates)
            self.assertEqual(len(c["thr"]), n_dates)

        # Verifica modelli e predizioni
        preds = data["model_predictions"]
        first_date = data["dates"][0]
        self.assertIn(first_date, preds)
        self.assertIn("models", preds[first_date])
        self.assertIn("ground_truth_in_3d", preds[first_date])
        self.assertEqual(len(preds[first_date]["ground_truth_in_3d"]), len(cells))

        models = preds[first_date]["models"]
        for m_name in ("op_model", "lstm", "rf", "svm", "logreg"):
            self.assertIn(m_name, models)
            self.assertEqual(len(models[m_name]), len(cells))
            for cell_pred in models[m_name]:
                if isinstance(cell_pred, dict):
                    self.assertIn("prob", cell_pred)
                    self.assertGreaterEqual(cell_pred["prob"], 0.0)
                    self.assertLessEqual(cell_pred["prob"], 1.0)
                else:
                    self.assertIsInstance(cell_pred, (float, int))
                    self.assertGreaterEqual(cell_pred, 0.0)
                    self.assertLessEqual(cell_pred, 1.0)

        # Verifica file scritti su disco
        self.assertTrue(self.test_js.exists())
        self.assertTrue(self.test_json.exists())

        # Verifica che il JS inizi con window.CAPITANATA_MAP_DATA
        js_text = self.test_js.read_text(encoding="utf-8")
        self.assertTrue(js_text.startswith("window.CAPITANATA_MAP_DATA = {"))


if __name__ == "__main__":
    unittest.main()
