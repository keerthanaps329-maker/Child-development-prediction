"""
encode_data.py
==============
Categorical encoding module for Child Development AI.

Provides scikit-learn compatible CategoricalEncoder to prevent data leakage:
- Automatically distinguishes binary features from multi-class nominal features.
- Binary features are encoded into {0, 1} with explicit mapping.
- Nominal multi-class features are encoded using One-Hot Encoding.
- Target variable ('Normal' vs 'Delayed') is mapped deterministically.
- All mapping definitions are saved for reproducible inference.
"""

from typing import Dict, Any, List, Optional, Tuple
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder


# Deterministic mappings for binary variables
DEFAULT_BINARY_MAPPINGS = {
    "Gender": {"Female": 0, "Male": 1},
    "Born_with_Jaundice": {"No": 0, "Yes": 1},
    "Family_Member_with_PDD": {"No": 0, "Yes": 1},
    "Previous_Screening": {"No": 0, "Yes": 1},
}

# Known nominal categorical columns in Child Development AI schema
DEFAULT_NOMINAL_COLUMNS = [
    "Ethnicity",
    "Country_of_Residence",
    "Who_Completed_Test"
]

# Target variable encoding mapping
TARGET_MAPPING = {
    "Normal": 0,
    "Delayed": 1
}

INVERSE_TARGET_MAPPING = {
    0: "Normal",
    1: "Delayed"
}


def encode_target(y: pd.Series) -> pd.Series:
    """
    Encodes the target series 'Developmental_Status' to binary integer:
    Normal -> 0, Delayed -> 1.
    """
    if not isinstance(y, pd.Series):
        y = pd.Series(y)

    unmapped = set(y.dropna().unique()) - set(TARGET_MAPPING.keys())
    if unmapped:
        raise ValueError(f"Unrecognized target labels detected in target column: {unmapped}")

    y_encoded = y.map(TARGET_MAPPING).astype(int)
    return y_encoded


def decode_target(y_encoded: pd.Series) -> pd.Series:
    """Decodes integer predictions back to original string labels ('Normal', 'Delayed')."""
    return y_encoded.map(INVERSE_TARGET_MAPPING)


class CategoricalEncoder(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn compatible encoder for child development features.
    
    Fit strictly on X_train to prevent test data leakage.
    """

    def __init__(
        self,
        binary_mappings: Optional[Dict[str, Dict[str, int]]] = None,
        nominal_cols: Optional[List[str]] = None
    ):
        self.binary_mappings = binary_mappings or DEFAULT_BINARY_MAPPINGS
        self.nominal_cols_spec = nominal_cols or DEFAULT_NOMINAL_COLUMNS
        self.learned_binary_mappings_: Dict[str, Dict[str, int]] = {}
        self.nominal_cols_: List[str] = []
        self.binary_cols_: List[str] = []
        self.numerical_cols_: List[str] = []
        self.ohe_transformer_: Optional[OneHotEncoder] = None
        self.encoded_feature_names_: List[str] = []
        self.is_fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Fits encoder solely on X_train.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        self.numerical_cols_ = list(X.select_dtypes(include=[np.number, "int64", "float64"]).columns)
        cat_candidate_cols = list(X.select_dtypes(include=["object", "category", "str"]).columns)

        self.binary_cols_ = []
        self.nominal_cols_ = []

        for col in cat_candidate_cols:
            if col in self.nominal_cols_spec:
                self.nominal_cols_.append(col)
            elif col in self.binary_mappings:
                self.binary_cols_.append(col)
                self.learned_binary_mappings_[col] = self.binary_mappings[col]
            else:
                unique_vals = list(X[col].dropna().unique())
                if len(unique_vals) <= 2:
                    self.binary_cols_.append(col)
                    sorted_vals = sorted(str(v) for v in unique_vals)
                    self.learned_binary_mappings_[col] = {
                        sorted_vals[0]: 0,
                        (sorted_vals[1] if len(sorted_vals) > 1 else sorted_vals[0]): 1
                    }
                else:
                    self.nominal_cols_.append(col)

        # Fit OneHotEncoder on nominal features
        if self.nominal_cols_:
            self.ohe_transformer_ = OneHotEncoder(
                sparse_output=False,
                handle_unknown="ignore",
                dtype=np.int64
            )
            self.ohe_transformer_.fit(X[self.nominal_cols_])
            ohe_names = list(self.ohe_transformer_.get_feature_names_out(self.nominal_cols_))
        else:
            self.ohe_transformer_ = None
            ohe_names = []

        # Build final deterministic feature order
        self.encoded_feature_names_ = (
            self.numerical_cols_ +
            self.binary_cols_ +
            ohe_names
        )

        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms features using parameters learned during fit().
        """
        if not self.is_fitted_:
            raise RuntimeError("CategoricalEncoder must be fitted before calling transform().")

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        # 1. Numerical columns
        num_part = X[self.numerical_cols_].copy()

        # 2. Binary columns
        bin_part = pd.DataFrame(index=X.index)
        for col in self.binary_cols_:
            mapping = self.learned_binary_mappings_[col]
            # Map known values, fallback to 0 for unknown
            bin_part[col] = X[col].map(mapping).fillna(0).astype(int)

        # 3. Nominal One-Hot columns
        if self.nominal_cols_ and self.ohe_transformer_ is not None:
            ohe_array = self.ohe_transformer_.transform(X[self.nominal_cols_])
            ohe_cols = list(self.ohe_transformer_.get_feature_names_out(self.nominal_cols_))
            ohe_part = pd.DataFrame(ohe_array, index=X.index, columns=ohe_cols, dtype=int)
            result_df = pd.concat([num_part, bin_part, ohe_part], axis=1)
        else:
            result_df = pd.concat([num_part, bin_part], axis=1)

        # Ensure exact column alignment
        result_df = result_df.reindex(columns=self.encoded_feature_names_, fill_value=0)
        return result_df

    def get_feature_mapping_dict(self) -> Dict[str, Any]:
        """
        Returns full serializable dictionary of all encoding mappings.
        """
        ohe_categories = {}
        if self.nominal_cols_ and self.ohe_transformer_ is not None:
            for col, cats in zip(self.nominal_cols_, self.ohe_transformer_.categories_):
                ohe_categories[col] = [str(c) for c in cats]

        return {
            "target_mapping": TARGET_MAPPING,
            "binary_features_mapping": self.learned_binary_mappings_,
            "nominal_one_hot_columns": self.nominal_cols_,
            "nominal_categories": ohe_categories,
            "numerical_features": self.numerical_cols_,
            "total_encoded_features": len(self.encoded_feature_names_),
            "final_feature_names": self.encoded_feature_names_
        }

    def save_mapping_json(self, output_path: str):
        """Saves encoding mapping to JSON file."""
        mapping_dict = self.get_feature_mapping_dict()
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(mapping_dict, f, indent=2)
        print(f"[INFO] Saved feature mapping JSON to: {output_path}")
