"""
handle_missing_values.py
========================
Missing value detection and imputation module for Child Development AI.

Provides scikit-learn compatible MissingValueHandler to prevent data leakage:
- Fits imputation statistics (median for numerical, mode for categorical)
  strictly on training data.
- Transforms training and test sets consistently.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MissingValueHandler(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer for handling missing values.
    
    Strategies:
    - Numerical features: median imputation (robust against skew/outliers).
    - Categorical features: mode imputation (most frequent category).
    """

    def __init__(self, strategy_num: str = "median", strategy_cat: str = "most_frequent"):
        self.strategy_num = strategy_num
        self.strategy_cat = strategy_cat
        self.numerical_impute_values_: Dict[str, float] = {}
        self.categorical_impute_values_: Dict[str, Any] = {}
        self.numerical_cols_: List[str] = []
        self.categorical_cols_: List[str] = []
        self.missing_counts_before_: Dict[str, int] = {}
        self.is_fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Calculates imputation statistics strictly on the provided training set X.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        self.missing_counts_before_ = X.isnull().sum().to_dict()

        # Identify numerical and categorical columns
        self.numerical_cols_ = list(X.select_dtypes(include=[np.number, "int64", "float64"]).columns)
        self.categorical_cols_ = list(X.select_dtypes(include=["object", "category", "str"]).columns)

        # 1. Numerical imputation values (Median)
        for col in self.numerical_cols_:
            med_val = X[col].median()
            # If all are missing, default to 0
            self.numerical_impute_values_[col] = 0.0 if pd.isna(med_val) else float(med_val)

        # 2. Categorical imputation values (Mode)
        for col in self.categorical_cols_:
            modes = X[col].mode(dropna=True)
            mode_val = modes.iloc[0] if not modes.empty else "Missing"
            self.categorical_impute_values_[col] = mode_val

        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Imputes missing values using the parameters learned during fit().
        """
        if not self.is_fitted_:
            raise RuntimeError("MissingValueHandler must be fitted on training data before transform().")

        X_out = X.copy()

        # Impute numerical columns
        for col in self.numerical_cols_:
            if col in X_out.columns:
                fill_val = self.numerical_impute_values_.get(col, 0.0)
                X_out[col] = X_out[col].fillna(fill_val)

        # Impute categorical columns
        for col in self.categorical_cols_:
            if col in X_out.columns:
                fill_val = self.categorical_impute_values_.get(col, "Missing")
                X_out[col] = X_out[col].fillna(fill_val)

        return X_out

    def get_summary(self) -> Dict[str, Any]:
        """Returns statistics on missing values and learned imputation values."""
        return {
            "missing_before_fit": self.missing_counts_before_,
            "total_missing_in_fit": sum(self.missing_counts_before_.values()),
            "numerical_imputation_values": self.numerical_impute_values_,
            "categorical_imputation_values": self.categorical_impute_values_
        }
