"""
test_preprocessing.py
=====================
Unit and integration tests for the Child Development AI preprocessing module.
"""

import unittest
import sys
from pathlib import Path

# Add project root to sys.path so 'preprocessing' package can be imported directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from preprocessing.clean_data import (
    load_raw_dataset,
    validate_dataset,
    remove_duplicate_records,
    clean_dataset
)
from preprocessing.handle_missing_values import MissingValueHandler
from preprocessing.encode_data import (
    CategoricalEncoder,
    encode_target,
    decode_target,
    TARGET_MAPPING
)
from preprocessing.feature_selection import (
    categorize_features,
    separate_features_and_target,
    check_target_leakage_and_collinearity,
    EXCLUDED_THERAPY_COLUMNS,
    TARGET_COLUMN
)


class TestPreprocessingModule(unittest.TestCase):
    """Test suite covering data cleaning, missing values, encoding, and feature segregation."""

    @classmethod
    def setUpClass(cls):
        """Loads clean dataset once for test assertions."""
        cls.raw_df = load_raw_dataset()
        cls.cleaned_df, cls.val_report = clean_dataset()

    def test_raw_data_shape_and_completeness(self):
        """Verifies that dataset has 5000 rows and 47 columns without nulls."""
        self.assertEqual(self.raw_df.shape, (5000, 47))
        self.assertEqual(self.raw_df.isnull().sum().sum(), 0)
        self.assertEqual(self.raw_df.duplicated().sum(), 0)

    def test_target_column_and_distribution(self):
        """Checks target variable existence and category counts."""
        self.assertIn(TARGET_COLUMN, self.raw_df.columns)
        counts = self.raw_df[TARGET_COLUMN].value_counts().to_dict()
        self.assertEqual(counts.get("Normal"), 3962)
        self.assertEqual(counts.get("Delayed"), 1038)

    def test_therapy_columns_exclusion(self):
        """Ensures all 4 therapy columns are identified and removed from predictor features."""
        X, y, excluded = separate_features_and_target(self.cleaned_df)
        for col in EXCLUDED_THERAPY_COLUMNS:
            self.assertNotIn(col, X.columns)
            self.assertIn(col, excluded)
        self.assertNotIn(TARGET_COLUMN, X.columns)
        self.assertEqual(len(y), 5000)
        self.assertEqual(X.shape[1], 42)  # 47 - 1 target - 4 therapy = 42

    def test_missing_value_imputer_anti_leakage(self):
        """Tests that imputer learns statistics solely from train and fills test accordingly."""
        train_data = pd.DataFrame({
            "age": [10.0, 20.0, np.nan],
            "gender": ["Male", "Female", np.nan]
        })
        test_data = pd.DataFrame({
            "age": [np.nan],
            "gender": [np.nan]
        })

        imputer = MissingValueHandler(strategy_num="median", strategy_cat="most_frequent")
        imputer.fit(train_data)

        # Median of [10.0, 20.0] is 15.0
        self.assertEqual(imputer.numerical_impute_values_["age"], 15.0)

        transformed_test = imputer.transform(test_data)
        self.assertEqual(transformed_test.loc[0, "age"], 15.0)
        self.assertIn(transformed_test.loc[0, "gender"], ["Male", "Female"])

    def test_categorical_encoder_mappings(self):
        """Tests binary mapping and one-hot encoding on simulated data."""
        df_sample = pd.DataFrame({
            "Age": [5, 6, 7],
            "Gender": ["Male", "Female", "Male"],
            "Ethnicity": ["Asian", "Black", "Asian"]
        })

        encoder = CategoricalEncoder()
        encoder.fit(df_sample)
        transformed = encoder.transform(df_sample)

        self.assertIn("Gender", transformed.columns)
        self.assertIn("Age", transformed.columns)
        self.assertIn("Ethnicity_Asian", transformed.columns)
        self.assertIn("Ethnicity_Black", transformed.columns)
        self.assertEqual(transformed["Gender"].tolist(), [1, 0, 1])

    def test_target_encoding_and_decoding(self):
        """Tests forward and backward target mapping."""
        y_raw = pd.Series(["Normal", "Delayed", "Normal"])
        y_enc = encode_target(y_raw)
        self.assertEqual(y_enc.tolist(), [0, 1, 0])
        y_dec = decode_target(y_enc)
        self.assertEqual(y_dec.tolist(), ["Normal", "Delayed", "Normal"])

    def test_screening_score_collinearity(self):
        """Verifies that Screening_Score equals sum(Q1..Q10) exactly."""
        q_cols = [c for c in self.raw_df.columns if c.startswith("Does") or c.startswith("Can") or c.startswith("Is")]
        expected = self.raw_df[q_cols].sum(axis=1)
        mismatches = (expected != self.raw_df["Screening_Score"]).sum()
        self.assertEqual(mismatches, 0)


if __name__ == "__main__":
    unittest.main()
