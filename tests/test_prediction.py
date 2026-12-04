"""
test_prediction.py
==================
Unit tests for Random Forest model loading, prediction routines, and outputs.
"""

import unittest
import sys
from pathlib import Path
import joblib
import json
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestModelPrediction(unittest.TestCase):
    """Test suite covering Random Forest model inference and evaluation artifacts."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = PROJECT_ROOT / "models"
        cls.data_dir = PROJECT_ROOT / "data" / "processed"
        cls.reports_dir = PROJECT_ROOT / "reports"
        cls.model_path = cls.models_dir / "random_forest_model.pkl"
        cls.metadata_path = cls.models_dir / "model_metadata.json"

        cls.model = joblib.load(cls.model_path)
        cls.X_test = pd.read_csv(cls.data_dir / "X_test_selected.csv")
        cls.y_test = pd.read_csv(cls.data_dir / "y_test.csv")["Developmental_Status"].values.ravel()

    def test_model_file_exists(self):
        """Verifies model pickle and metadata files exist."""
        self.assertTrue(self.model_path.exists())
        self.assertTrue(self.metadata_path.exists())

    def test_model_metadata_structure(self):
        """Verifies metadata fields in JSON."""
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["model_name"], "RandomForestClassifier")
        self.assertEqual(meta["target_variable"], "Developmental_Status")
        self.assertEqual(meta["training_dataset_size"], 3500)
        self.assertEqual(meta["testing_dataset_size"], 1500)
        self.assertEqual(meta["features_count"], 37)

    def test_prediction_output_and_classes(self):
        """Verifies that predictions are valid binary labels (0 or 1)."""
        preds = self.model.predict(self.X_test)
        self.assertEqual(len(preds), len(self.X_test))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))

    def test_prediction_probabilities(self):
        """Verifies that probabilities sum to 1.0 and have correct shape."""
        probs = self.model.predict_proba(self.X_test)
        self.assertEqual(probs.shape, (len(self.X_test), 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(self.X_test)), rtol=1e-5)

    def test_single_sample_inference(self):
        """Verifies model capability to run inference on a single test record."""
        single_row = self.X_test.iloc[[0]]
        pred = self.model.predict(single_row)
        prob = self.model.predict_proba(single_row)
        self.assertIn(int(pred[0]), [0, 1])
        self.assertEqual(prob.shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
