"""
clean_data.py
==============
Data loading, validation, and cleaning module for Child Development AI.

Responsible for:
1. Safe loading of raw Excel dataset with error handling.
2. Data validation (ranges, expected columns, invalid categories).
3. Duplicate row detection and removal.
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import pandas as pd
import numpy as np


class DataValidationError(Exception):
    """Custom exception raised when data fails structural or value validation."""
    pass


def resolve_dataset_path(preferred_path: Optional[str] = None) -> Path:
    """
    Locates the raw Excel dataset file, supporting alternate candidate names.
    """
    candidates = []
    if preferred_path:
        candidates.append(Path(preferred_path))
    
    # Standard candidate paths within project hierarchy
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    candidates.extend([
        raw_dir / "child_development_screening_therapy_dataset_5000(1).xlsx",
        raw_dir / "child_development_screening_therapy_dataset_5000.xlsx",
        Path(r"F:\Help by Praveen\Child_Development_AI\data\raw\child_development_screening_therapy_dataset_5000(1).xlsx"),
        Path(r"F:\Help by Praveen\Child_Development_AI\data\raw\child_development_screening_therapy_dataset_5000.xlsx"),
    ])

    for path in candidates:
        if path.exists() and path.is_file():
            return path

    raise FileNotFoundError(
        f"Raw Excel dataset not found. Checked candidate locations:\n" +
        "\n".join(f" - {p}" for p in candidates)
    )


def load_raw_dataset(
    file_path: Optional[str] = None,
    sheet_name: str = "Dataset"
) -> pd.DataFrame:
    """
    Loads raw Excel dataset into a pandas DataFrame.
    
    Parameters
    ----------
    file_path : str, optional
        Path to raw Excel file. If None, auto-resolved from data/raw/.
    sheet_name : str, default 'Dataset'
        Target sheet name to load.

    Returns
    -------
    pd.DataFrame
        Loaded raw dataset.
    """
    resolved_path = resolve_dataset_path(file_path)
    print(f"[INFO] Loading raw dataset from: {resolved_path}")

    try:
        xl = pd.ExcelFile(resolved_path)
    except Exception as e:
        raise DataValidationError(f"Failed to open Excel file '{resolved_path}': {str(e)}")

    if sheet_name not in xl.sheet_names:
        raise DataValidationError(
            f"Sheet '{sheet_name}' not found in Excel file. Available sheets: {xl.sheet_names}"
        )

    df = pd.read_excel(xl, sheet_name=sheet_name)

    if df.empty:
        raise DataValidationError(f"Dataset sheet '{sheet_name}' is empty.")

    expected_min_rows = 100
    if len(df) < expected_min_rows:
        raise DataValidationError(
            f"Dataset has only {len(df)} rows, expected at least {expected_min_rows}."
        )

    target_col = "Developmental_Status"
    if target_col not in df.columns:
        raise DataValidationError(
            f"Mandatory target column '{target_col}' not found in dataset columns."
        )

    print(f"[INFO] Successfully loaded {len(df)} rows and {len(df.columns)} columns.")
    return df


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validates dataset structure, column value ranges, questionnaire answers,
    and categorical consistency without mutating data.

    Returns
    -------
    Dict[str, Any]
        Dictionary of validation results and detected anomalies.
    """
    validation_report: Dict[str, Any] = {
        "is_valid": True,
        "total_records": len(df),
        "total_columns": len(df.columns),
        "missing_values_count": int(df.isnull().sum().sum()),
        "duplicate_rows_count": int(df.duplicated().sum()),
        "out_of_range_features": {},
        "invalid_categorical_levels": {},
        "target_distribution": {},
        "warnings": []
    }

    # 1. Target column check
    target_col = "Developmental_Status"
    if target_col in df.columns:
        valid_targets = {"Normal", "Delayed"}
        actual_targets = set(df[target_col].dropna().unique())
        validation_report["target_distribution"] = df[target_col].value_counts().to_dict()
        invalid_target_vals = actual_targets - valid_targets
        if invalid_target_vals:
            validation_report["is_valid"] = False
            validation_report["invalid_categorical_levels"][target_col] = list(invalid_target_vals)
            validation_report["warnings"].append(
                f"Unexpected target values detected: {invalid_target_vals}"
            )

    # 2. Age Range check (documented 0-18, typical 2-12)
    if "Age" in df.columns:
        age_min, age_max = df["Age"].min(), df["Age"].max()
        if age_min < 0 or age_max > 25:
            validation_report["out_of_range_features"]["Age"] = {
                "min": int(age_min), "max": int(age_max), "expected": [0, 25]
            }

    # 3. Questionnaire responses check (Q1-Q10: binary 0/1)
    q_cols = [c for c in df.columns if c.startswith("Does") or c.startswith("Can") or c.startswith("Is")]
    for col in q_cols:
        unique_vals = set(df[col].dropna().unique())
        if not unique_vals.issubset({0, 1}):
            validation_report["out_of_range_features"][col] = {
                "unique_values": list(unique_vals), "expected": [0, 1]
            }
            validation_report["warnings"].append(f"Question column '{col}' has values outside {{0, 1}}.")

    # 4. Score ranges check (all scores should be 0-10)
    score_cols = [c for c in df.columns if c.endswith("_Score")]
    for col in score_cols:
        s_min, s_max = df[col].min(), df[col].max()
        if s_min < 0 or s_max > 10:
            validation_report["out_of_range_features"][col] = {
                "min": int(s_min), "max": int(s_max), "expected": [0, 10]
            }
            validation_report["warnings"].append(
                f"Score column '{col}' outside expected [0, 10] range: [{s_min}, {s_max}]."
            )

    # 5. Screening_Score consistency check (should match sum of Q1-Q10)
    if q_cols and "Screening_Score" in df.columns:
        expected_sum = df[q_cols].sum(axis=1)
        mismatch_count = int((expected_sum != df["Screening_Score"]).sum())
        validation_report["screening_score_mismatches"] = mismatch_count
        if mismatch_count > 0:
            validation_report["warnings"].append(
                f"Screening_Score deviates from sum of Q1-Q10 in {mismatch_count} rows."
            )

    return validation_report


def remove_duplicate_records(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Detects and removes duplicate records from DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, int]
        Cleaned DataFrame and count of duplicate rows removed.
    """
    initial_count = len(df)
    duplicates_count = int(df.duplicated().sum())

    if duplicates_count > 0:
        df_cleaned = df.drop_duplicates().copy()
        print(f"[INFO] Removed {duplicates_count} duplicate rows ({initial_count} -> {len(df_cleaned)}).")
    else:
        df_cleaned = df.copy()
        print("[INFO] No duplicate rows found in dataset.")

    return df_cleaned, duplicates_count


def clean_dataset(
    file_path: Optional[str] = None,
    sheet_name: str = "Dataset"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Complete pipeline step for loading, validating, and cleaning raw dataset.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Cleaned DataFrame and validation summary dictionary.
    """
    raw_df = load_raw_dataset(file_path=file_path, sheet_name=sheet_name)
    validation_report = validate_dataset(raw_df)
    cleaned_df, dup_removed = remove_duplicate_records(raw_df)
    validation_report["duplicates_removed"] = dup_removed
    validation_report["final_cleaned_rows"] = len(cleaned_df)
    return cleaned_df, validation_report
