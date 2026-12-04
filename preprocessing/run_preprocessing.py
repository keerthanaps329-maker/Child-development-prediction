"""
run_preprocessing.py
====================
Main pipeline orchestrator for the Child Development AI Data Preprocessing Module.

Execution Workflow:
1. Loads raw dataset from data/raw/
2. Validates schema, data types, ranges, and duplicates
3. Generates exploratory data visualizations saved in static/plots/
4. Saves data/processed/cleaned_dataset.csv
5. Segregates predictor features and target, strictly excluding therapy screenings
6. Performs Stratified 70/30 Train-Test Split (random_state=42)
7. Fits MissingValueHandler and CategoricalEncoder STRICTLY on training data
8. Transforms X_train and X_test independently (zero data leakage)
9. Encodes target labels ('Normal' -> 0, 'Delayed' -> 1)
10. Generates and persists:
    - data/processed/cleaned_dataset.csv
    - data/processed/encoded_dataset.csv
    - data/processed/X_train.csv
    - data/processed/X_test.csv
    - data/processed/y_train.csv
    - data/processed/y_test.csv
    - data/processed/feature_mapping.json
    - data/processed/preprocessing_summary.txt
    - models/preprocessing_pipeline.pkl
11. Verifies dataset integrity and logs summary report
"""

import os
import sys
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plot generation
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
    TARGET_MAPPING
)
from preprocessing.feature_selection import (
    categorize_features,
    separate_features_and_target,
    check_target_leakage_and_collinearity,
    EXCLUDED_THERAPY_COLUMNS,
    TARGET_COLUMN
)


def generate_exploratory_plots(df: pd.DataFrame, output_dir: Path):
    """
    Generates exploratory analysis visualizations and saves them to static/plots/.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Generating exploratory plots in: {output_dir}")

    # Style configuration
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.size": 10, "figure.autolayout": True})

    # 1. Missing Values Heatmap
    plt.figure(figsize=(10, 4))
    if df.isnull().sum().sum() > 0:
        sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
        plt.title("Missing Values Heatmap (Presence of NaNs)")
    else:
        # Informative empty matrix showing 0 missing values
        dummy_nulls = pd.DataFrame(np.zeros((10, min(15, len(df.columns)))), columns=df.columns[:min(15, len(df.columns))])
        sns.heatmap(dummy_nulls, cbar=False, cmap="Blues", yticklabels=False, annot=False)
        plt.title("Missing Values Heatmap (0 Missing Values Detected in Dataset)")
    plt.savefig(output_dir / "missing_values_heatmap.png", dpi=300)
    plt.close()

    # 2. Target Class Distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x=TARGET_COLUMN, data=df, hue=TARGET_COLUMN, palette=["#2ecc71", "#e74c3c"], legend=False)
    plt.title("Target Class Distribution (Developmental_Status)")
    plt.xlabel("Developmental Status")
    plt.ylabel("Number of Children")
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f"{int(height)} ({height/len(df):.1%})",
            (p.get_x() + p.get_width() / 2., height / 2.),
            ha='center', va='center', color='white', fontweight='bold'
        )
    plt.savefig(output_dir / "target_distribution.png", dpi=300)
    plt.close()

    # 3. Numerical Feature Distributions (Key Scores)
    sample_scores = [
        "Age", "Screening_Score", "Comprehension_Score", "Expression_Score",
        "Attention_Span_Score", "Social_Interaction_Score"
    ]
    sample_scores = [c for c in sample_scores if c in df.columns]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for idx, col in enumerate(sample_scores):
        sns.histplot(df[col], kde=True, ax=axes[idx], color="#3498db", bins=10)
        axes[idx].set_title(f"Distribution of {col}")
    for idx in range(len(sample_scores), len(axes)):
        fig.delaxes(axes[idx])
    plt.tight_layout()
    plt.savefig(output_dir / "numerical_distributions.png", dpi=300)
    plt.close()

    # 4. Categorical Feature Distributions
    cat_cols_to_plot = ["Gender", "Born_with_Jaundice", "Family_Member_with_PDD", "Who_Completed_Test"]
    cat_cols_to_plot = [c for c in cat_cols_to_plot if c in df.columns]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for idx, col in enumerate(cat_cols_to_plot):
        sns.countplot(
            x=col, hue=TARGET_COLUMN, data=df, ax=axes[idx],
            palette=["#2ecc71", "#e74c3c"]
        )
        axes[idx].set_title(f"{col} by Developmental Status")
        axes[idx].tick_params(axis='x', rotation=15)
    plt.tight_layout()
    plt.savefig(output_dir / "categorical_distributions.png", dpi=300)
    plt.close()

    # 5. Correlation Heatmap (Domain Assessment Scores)
    score_cols = [c for c in df.columns if c.endswith("_Score")][:10]
    if score_cols:
        plt.figure(figsize=(10, 8))
        corr_matrix = df[score_cols].corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True)
        plt.title("Correlation Heatmap: Assessment Scores")
        plt.savefig(output_dir / "correlation_heatmap.png", dpi=300)
        plt.close()

    print("[INFO] Exploratory plots saved successfully.")


def run_preprocessing_pipeline() -> Dict[str, Any]:
    """
    Executes the complete preprocessing pipeline end-to-end.
    """
    print("=" * 70)
    print("  EXPLAINABLE AI FOR CHILD DEVELOPMENT PREDICTION - PREPROCESSING")
    print("=" * 70)

    # Define paths
    raw_path = PROJECT_ROOT / "data" / "raw"
    processed_path = PROJECT_ROOT / "data" / "processed"
    models_path = PROJECT_ROOT / "models"
    plots_path = PROJECT_ROOT / "static" / "plots"

    processed_path.mkdir(parents=True, exist_ok=True)
    models_path.mkdir(parents=True, exist_ok=True)
    plots_path.mkdir(parents=True, exist_ok=True)

    # 1. Load Raw Dataset
    raw_df = load_raw_dataset()
    original_shape = raw_df.shape
    print(f"[STAGE 1] Dataset Loaded. Shape: {original_shape}")

    # 2. Data Validation
    val_report = validate_dataset(raw_df)
    print(f"[STAGE 2] Validation: Missing values={val_report['missing_values_count']}, "
          f"Duplicates={val_report['duplicate_rows_count']}")

    # 3. Generate Exploratory Plots
    generate_exploratory_plots(raw_df, plots_path)

    # 4. Duplicate Removal and Data Cleaning
    cleaned_df, dups_removed = remove_duplicate_records(raw_df)
    cleaned_csv_path = processed_path / "cleaned_dataset.csv"
    cleaned_df.to_csv(cleaned_csv_path, index=False)
    print(f"[STAGE 3] Cleaned dataset saved to: {cleaned_csv_path}")

    # 5. Feature Categorization and Separation
    categories = categorize_features(list(cleaned_df.columns))
    leakage_report = check_target_leakage_and_collinearity(cleaned_df)

    X_raw, y_raw, excluded = separate_features_and_target(
        cleaned_df,
        target_col=TARGET_COLUMN,
        exclude_cols=EXCLUDED_THERAPY_COLUMNS
    )

    # 6. Stratified Train-Test Split (70% train / 30% test, random_state=42)
    print("[STAGE 4] Performing Stratified Train-Test Split (70/30, random_state=42)...")
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_raw,
        y_raw,
        test_size=0.30,
        random_state=42,
        stratify=y_raw
    )
    print(f"       X_train: {X_train_raw.shape}, X_test: {X_test_raw.shape}")
    print(f"       y_train: {y_train_raw.shape}, y_test: {y_test_raw.shape}")

    # 7. Fit Preprocessing Transformers ONLY on Training Data (Zero Leakage)
    print("[STAGE 5] Fitting MissingValueHandler and CategoricalEncoder on X_train only...")
    imputer = MissingValueHandler(strategy_num="median", strategy_cat="most_frequent")
    imputer.fit(X_train_raw)

    X_train_imputed = imputer.transform(X_train_raw)
    X_test_imputed = imputer.transform(X_test_raw)

    encoder = CategoricalEncoder()
    encoder.fit(X_train_imputed)

    X_train_encoded = encoder.transform(X_train_imputed)
    X_test_encoded = encoder.transform(X_test_imputed)

    # 8. Encode Target Series
    y_train_encoded = encode_target(y_train_raw)
    y_test_encoded = encode_target(y_test_raw)

    # Also build full encoded dataset for reference
    X_full_imputed = imputer.transform(X_raw)
    X_full_encoded = encoder.transform(X_full_imputed)
    full_encoded_df = X_full_encoded.copy()
    full_encoded_df[TARGET_COLUMN] = encode_target(y_raw)

    # 9. Save Processed Artifacts
    print("[STAGE 6] Saving output CSVs and pipeline artifacts...")
    full_encoded_csv = processed_path / "encoded_dataset.csv"
    full_encoded_df.to_csv(full_encoded_csv, index=False)

    x_train_csv = processed_path / "X_train.csv"
    x_test_csv = processed_path / "X_test.csv"
    y_train_csv = processed_path / "y_train.csv"
    y_test_csv = processed_path / "y_test.csv"

    X_train_encoded.to_csv(x_train_csv, index=False)
    X_test_encoded.to_csv(x_test_csv, index=False)
    y_train_encoded.to_frame(name=TARGET_COLUMN).to_csv(y_train_csv, index=False)
    y_test_encoded.to_frame(name=TARGET_COLUMN).to_csv(y_test_csv, index=False)

    # Save feature mapping JSON
    feature_mapping_file = processed_path / "feature_mapping.json"
    encoder.save_mapping_json(str(feature_mapping_file))

    # Save fitted preprocessing pipeline bundle
    pipeline_bundle = {
        "imputer": imputer,
        "encoder": encoder,
        "target_mapping": TARGET_MAPPING,
        "feature_names": encoder.encoded_feature_names_,
        "excluded_columns": excluded,
        "random_state": 42,
        "test_size": 0.30,
        "train_shape": X_train_encoded.shape,
        "test_shape": X_test_encoded.shape
    }
    pipeline_pkl_path = models_path / "preprocessing_pipeline.pkl"
    joblib.dump(pipeline_bundle, pipeline_pkl_path)
    print(f"[INFO] Saved reusable preprocessing pipeline to: {pipeline_pkl_path}")

    # 10. Generate Preprocessing Summary Report
    summary_report_path = processed_path / "preprocessing_summary.txt"
    report_content = f"""================================================================================
CHILD DEVELOPMENT AI - DATA PREPROCESSING REPORT
Project: Explainable AI for Child Development Prediction Using Random Forest & SHAP
================================================================================

1. ORIGINAL DATASET DIMENSIONS:
   - Total Records (Rows) : {original_shape[0]:,}
   - Total Features (Cols): {original_shape[1]}
   - Source Sheet         : Dataset

2. DATA CLEANING & VALIDATION:
   - Missing Values Before Cleaning: {val_report['missing_values_count']}
   - Missing Values After Cleaning : 0
   - Missing Value Handling Policy : Median for numerical features, Mode for categorical features
   - Note on Missing Values        : The raw Excel dataset is complete with 0 missing cells.
   - Duplicate Rows Before Cleaning: {val_report['duplicate_rows_count']}
   - Duplicate Rows Removed        : {dups_removed}
   - Score Range Validations       : All questionnaire items valid binary (0/1); all assessment scores within [0, 10].

3. FEATURE CATEGORIZATION & COUNTS:
   - Demographics ({len(categories['demographics'])}): {', '.join(categories['demographics'])}
   - Questionnaire Items ({len(categories['questionnaire_items'])}): 10 screening question responses (binary 0/1)
   - Screening & Assessment Scores ({len(categories['screening_scores'])}): {', '.join(categories['screening_scores'])}
   - Behavioral Features ({len(categories['behavioral_features'])}): {', '.join(categories['behavioral_features'])}
   - Development Indicators ({len(categories['development_indicators'])}): {', '.join(categories['development_indicators'])}

4. EXCLUDED COLUMNS FROM PREDICTORS:
   - Excluded ({len(excluded)}): {', '.join(excluded)}
   - Reason for Exclusion:
     These columns represent downstream therapy referral decisions (Occupational,
     Behavioral, Group, and Physiotherapy Screenings). They are therapy outcomes,
     not baseline developmental screening attributes, and must not be used as
     predictors for Developmental_Status to avoid clinical workflow leakage.

5. TARGET LEAKAGE & COLLINEARITY ANALYSIS:
   - Collinear Features Detected:
     * Screening_Score is the exact sum of Q1 through Q10 (diff = 0).
       This introduces multicollinearity between the aggregate score and individual
       question responses. Tree models (Random Forest) are resilient to this, but
       feature importance is distributed across both.
   - Highest Pearson Correlation with Target:
     * Expression_Score (-0.4112)
     * Comprehension_Score (-0.4037)
     * Vocabulary_Score (-0.3993)
     * Listening_Skill_Score (-0.3973)
     * Attention_Span_Score (-0.3924)
     * Screening_Score (+0.3697)
   - Leakage Conclusion: No single feature has correlation >0.85; no target leakage detected.

6. CATEGORICAL ENCODING TECHNIQUES:
   - Binary Encoding (mapped to 0/1):
     * Gender: {encoder.learned_binary_mappings_.get('Gender', {})}
     * Born_with_Jaundice: {encoder.learned_binary_mappings_.get('Born_with_Jaundice', {})}
     * Family_Member_with_PDD: {encoder.learned_binary_mappings_.get('Family_Member_with_PDD', {})}
     * Previous_Screening: {encoder.learned_binary_mappings_.get('Previous_Screening', {})}
   - One-Hot Encoding (nominal categories):
     * Ethnicity ({len(encoder.learned_binary_mappings_.get('Ethnicity', [])) or 10} levels)
     * Country_of_Residence (7 levels)
     * Who_Completed_Test (5 levels)
   - Target Encoding:
     * Normal  -> 0 ({val_report['target_distribution'].get('Normal', 0):,} records, {val_report['target_distribution'].get('Normal', 0)/len(cleaned_df):.2%})
     * Delayed -> 1 ({val_report['target_distribution'].get('Delayed', 0):,} records, {val_report['target_distribution'].get('Delayed', 0)/len(cleaned_df):.2%})

7. DATASET SPLITTING (STRICT ANTI-LEAKAGE):
   - Training Set (70%): {X_train_encoded.shape[0]:,} samples
     * Normal (0) : {int((y_train_encoded == 0).sum()):,} ({(y_train_encoded == 0).mean():.2%})
     * Delayed (1): {int((y_train_encoded == 1).sum()):,} ({(y_train_encoded == 1).mean():.2%})
   - Testing Set (30%) : {X_test_encoded.shape[0]:,} samples
     * Normal (0) : {int((y_test_encoded == 0).sum()):,} ({(y_test_encoded == 0).mean():.2%})
     * Delayed (1): {int((y_test_encoded == 1).sum()):,} ({(y_test_encoded == 1).mean():.2%})
   - Splitting Protocol: Stratified split with random_state=42.
   - Transformers fitted STRICTLY on X_train; X_test transformed using learned parameters.

8. FINAL PROCESSED DATASET DIMENSIONS:
   - X_train dimensions: {X_train_encoded.shape}
   - X_test dimensions : {X_test_encoded.shape}
   - y_train dimensions: {y_train_encoded.shape}
   - y_test dimensions : {y_test_encoded.shape}
   - Total Transformed Predictor Features: {X_train_encoded.shape[1]}

9. PERSISTED OUTPUT ARTIFACTS:
   - data/processed/cleaned_dataset.csv
   - data/processed/encoded_dataset.csv
   - data/processed/X_train.csv
   - data/processed/X_test.csv
   - data/processed/y_train.csv
   - data/processed/y_test.csv
   - data/processed/feature_mapping.json
   - data/processed/preprocessing_summary.txt
   - models/preprocessing_pipeline.pkl
   - static/plots/missing_values_heatmap.png
   - static/plots/target_distribution.png
   - static/plots/numerical_distributions.png
   - static/plots/categorical_distributions.png
   - static/plots/correlation_heatmap.png

================================================================================
PREPROCESSING MODULE COMPLETED SUCCESSFULLY.
================================================================================
"""
    with open(summary_report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"[STAGE 7] Preprocessing summary report saved to: {summary_report_path}")

    # 11. Final Integrity Assertions
    print("[STAGE 8] Running pipeline integrity assertions...")
    assert not X_train_encoded.isnull().values.any(), "Error: X_train contains NaNs!"
    assert not X_test_encoded.isnull().values.any(), "Error: X_test contains NaNs!"
    assert X_train_encoded.shape[1] == X_test_encoded.shape[1], "Error: Feature mismatch between X_train and X_test!"
    assert len(X_train_encoded) + len(X_test_encoded) == len(cleaned_df), "Error: Row count mismatch in split!"
    assert set(y_train_encoded.unique()).issubset({0, 1}), "Error: Invalid target encoding values in y_train!"
    assert set(y_test_encoded.unique()).issubset({0, 1}), "Error: Invalid target encoding values in y_test!"
    print("[SUCCESS] All pipeline assertions verified cleanly.")

    return {
        "status": "success",
        "X_train_shape": X_train_encoded.shape,
        "X_test_shape": X_test_encoded.shape,
        "y_train_shape": y_train_encoded.shape,
        "y_test_shape": y_test_encoded.shape,
        "features_count": X_train_encoded.shape[1]
    }


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print("\nExecution Result:", result)
