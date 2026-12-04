"""
run_feature_selection.py
========================
Execution script for the Child Development AI Feature Selection Module.

Workflow:
1. Loads processed datasets:
   - data/processed/X_train.csv
   - data/processed/X_test.csv
   - data/processed/y_train.csv
   - data/processed/y_test.csv
2. Applies 3 feature selection techniques strictly on training data:
   - Random Forest Feature Importance (MDI)
   - Mutual Information Classification
   - Pearson Correlation Analysis with Target
3. Ranks features using a composite relevance score.
4. Categorizes features across:
   - Demographic Information
   - Behavioral Characteristics
   - Development Indicators
   - Questionnaire Responses & Screening Scores
5. Filters out uninformative, noise, and redundant features (e.g. sparse one-hots).
6. Generates and persists:
   - data/processed/selected_features.json
   - data/processed/X_train_selected.csv
   - data/processed/X_test_selected.csv
   - static/plots/feature_importance.png
   - static/plots/rf_feature_importance.png
   - static/plots/mutual_information_scores.png
   - static/plots/selected_feature_comparison.png
7. Prints detailed summary metrics and verifies all artifacts.
"""

import os
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.feature_selection import (
    FeatureSelector,
    compute_composite_ranking,
    categorize_selected_features,
    plot_feature_selection_metrics
)


def run_feature_selection_pipeline():
    print("=" * 75)
    print("   CHILD DEVELOPMENT AI - FEATURE SELECTION MODULE")
    print("=" * 75)

    data_dir = PROJECT_ROOT / "data" / "processed"
    plots_dir = PROJECT_ROOT / "static" / "plots"

    x_train_path = data_dir / "X_train.csv"
    x_test_path = data_dir / "X_test.csv"
    y_train_path = data_dir / "y_train.csv"
    y_test_path = data_dir / "y_test.csv"

    # 1. Validation & Input Loading
    print("\n[STEP 1] Loading processed train and test datasets...")
    for p in [x_train_path, x_test_path, y_train_path, y_test_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required input file missing: {p}")

    X_train = pd.read_csv(x_train_path)
    X_test = pd.read_csv(x_test_path)
    y_train = pd.read_csv(y_train_path).values.ravel()
    y_test = pd.read_csv(y_test_path).values.ravel()

    print(f"       Initial X_train dimensions : {X_train.shape}")
    print(f"       Initial X_test dimensions  : {X_test.shape}")
    print(f"       Initial y_train dimensions : {y_train.shape}")
    print(f"       Initial y_test dimensions  : {y_test.shape}")
    print(f"       Total original features    : {X_train.shape[1]}")

    # 2. Fit FeatureSelector strictly on Training Data (Zero Leakage)
    print("\n[STEP 2] Computing Random Forest Importance, Mutual Info & Correlation on X_train...")
    selector = FeatureSelector(top_n=37, random_state=42)
    selector.fit(X_train, y_train)

    ranking_df = selector.ranking_df_
    selected_features = selector.selected_features_
    removed_features = selector.removed_features_

    # 3. Transform Training and Testing Data
    print("\n[STEP 3] Transforming X_train and X_test using selected feature subset...")
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    # 4. Save Selected Datasets and JSON Metadata
    print("\n[STEP 4] Saving selected feature datasets and JSON metadata...")
    x_train_sel_path = data_dir / "X_train_selected.csv"
    x_test_sel_path = data_dir / "X_test_selected.csv"
    selected_json_path = data_dir / "selected_features.json"

    X_train_selected.to_csv(x_train_sel_path, index=False)
    X_test_selected.to_csv(x_test_sel_path, index=False)
    selector.save_selection_json(str(selected_json_path))

    # 5. Generate and Save Feature Selection Plots
    print("\n[STEP 5] Generating feature selection visualization plots...")
    plot_feature_selection_metrics(ranking_df, selected_features, plots_dir)

    # 6. Categorize and Display Findings
    domain_categorization = categorize_selected_features(selected_features)

    print("\n" + "=" * 75)
    print("   FEATURE SELECTION SUMMARY REPORT")
    print("=" * 75)
    print(f"Total Original Features : {X_train.shape[1]}")
    print(f"Total Selected Features : {len(selected_features)}")
    print(f"Total Removed Features  : {len(removed_features)}")
    print(f"Final Training Dims     : {X_train_selected.shape}")
    print(f"Final Testing Dims      : {X_test_selected.shape}")

    print("\n--- SELECTED FEATURES BY CLINICAL DOMAIN ---")
    for domain, feats in domain_categorization.items():
        print(f"\n* {domain} ({len(feats)} features):")
        for f in feats:
            print(f"    - {f}")

    print("\n--- REMOVED FEATURES (NOISE / REDUNDANT / LOW SIGNAL) ---")
    for f in removed_features:
        rank_row = ranking_df[ranking_df["Feature"] == f].iloc[0]
        print(f"  - {f} (RF: {rank_row['RF_Importance']:.5f}, MI: {rank_row['Mutual_Info']:.5f}, Corr: {rank_row['Abs_Corr']:.5f})")

    print("\n--- TOP 15 FEATURE IMPORTANCE RANKINGS ---")
    top15 = ranking_df.head(15)
    print(top15[["Rank", "Feature", "RF_Importance", "Mutual_Info", "Abs_Corr", "Composite_Score"]].to_string(index=False))

    # 7. Verification & Sanity Checks
    print("\n[STEP 6] Running sanity verification checks...")
    assert x_train_sel_path.exists(), "X_train_selected.csv missing!"
    assert x_test_sel_path.exists(), "X_test_selected.csv missing!"
    assert selected_json_path.exists(), "selected_features.json missing!"
    assert (plots_dir / "feature_importance.png").exists(), "feature_importance.png missing!"
    assert (plots_dir / "mutual_information_scores.png").exists(), "mutual_information_scores.png missing!"
    assert (plots_dir / "selected_feature_comparison.png").exists(), "selected_feature_comparison.png missing!"
    assert not X_train_selected.isnull().values.any(), "NaNs detected in X_train_selected!"
    assert not X_test_selected.isnull().values.any(), "NaNs detected in X_test_selected!"
    assert X_train_selected.shape[1] == len(selected_features), "Column count mismatch in X_train_selected!"
    assert X_test_selected.shape[1] == len(selected_features), "Column count mismatch in X_test_selected!"
    assert len(X_train_selected) == len(y_train), "Row count mismatch with y_train!"
    assert len(X_test_selected) == len(y_test), "Row count mismatch with y_test!"
    print("[SUCCESS] All feature selection sanity checks passed cleanly.")

    return {
        "status": "success",
        "original_features": X_train.shape[1],
        "selected_features_count": len(selected_features),
        "removed_features_count": len(removed_features),
        "X_train_selected_shape": X_train_selected.shape,
        "X_test_selected_shape": X_test_selected.shape
    }


if __name__ == "__main__":
    result = run_feature_selection_pipeline()
    print("\nExecution Completed:", result)
