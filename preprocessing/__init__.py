"""
Preprocessing Package
=====================
Child Development AI data preprocessing and feature selection package.
"""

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
    TARGET_MAPPING,
    INVERSE_TARGET_MAPPING
)
from preprocessing.feature_selection import (
    categorize_features,
    separate_features_and_target,
    check_target_leakage_and_collinearity,
    EXCLUDED_THERAPY_COLUMNS,
    TARGET_COLUMN,
    compute_rf_importance,
    compute_mutual_information,
    compute_target_correlations,
    compute_composite_ranking,
    categorize_selected_features,
    FeatureSelector,
    plot_feature_selection_metrics
)
from preprocessing.run_preprocessing import run_preprocessing_pipeline
from preprocessing.run_feature_selection import run_feature_selection_pipeline

__all__ = [
    "load_raw_dataset",
    "validate_dataset",
    "remove_duplicate_records",
    "clean_dataset",
    "MissingValueHandler",
    "CategoricalEncoder",
    "encode_target",
    "decode_target",
    "TARGET_MAPPING",
    "INVERSE_TARGET_MAPPING",
    "categorize_features",
    "separate_features_and_target",
    "check_target_leakage_and_collinearity",
    "EXCLUDED_THERAPY_COLUMNS",
    "TARGET_COLUMN",
    "compute_rf_importance",
    "compute_mutual_information",
    "compute_target_correlations",
    "compute_composite_ranking",
    "categorize_selected_features",
    "FeatureSelector",
    "plot_feature_selection_metrics",
    "run_preprocessing_pipeline",
    "run_feature_selection_pipeline"
]
