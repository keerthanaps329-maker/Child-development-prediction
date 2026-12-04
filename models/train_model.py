"""
train_model.py
==============
Random Forest Classification Model Training Module for Child Development AI.

Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP.

Responsible for:
1. Ingesting feature-selected training and testing datasets.
2. Validating dimensions, column consistency, zero nulls, and matching rows.
3. Training Scikit-learn RandomForestClassifier strictly on training data.
4. Evaluating predictions across Accuracy, Precision, Recall, F1-Score, ROC-AUC,
   Confusion Matrix, and Classification Report.
5. Generating and saving evaluation plots:
   - Confusion Matrix Heatmap
   - Feature Importance Barplot
   - Receiver Operating Characteristic (ROC) Curve
6. Persisting trained model (models/random_forest_model.pkl) and metadata (models/model_metadata.json).
7. Exporting detailed text reports inside reports/:
   - model_evaluation.txt
   - classification_report.txt
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plot generation
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# Project path resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_processed_data(data_dir: Path = None):
    """
    Loads and validates the feature-selected training and testing datasets.
    """
    if data_dir is None:
        data_dir = PROJECT_ROOT / "data" / "processed"

    x_train_path = data_dir / "X_train_selected.csv"
    x_test_path = data_dir / "X_test_selected.csv"
    y_train_path = data_dir / "y_train.csv"
    y_test_path = data_dir / "y_test.csv"

    # 1. Existence Check
    for p in [x_train_path, x_test_path, y_train_path, y_test_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required dataset file not found: {p}")

    X_train = pd.read_csv(x_train_path)
    X_test = pd.read_csv(x_test_path)
    y_train_df = pd.read_csv(y_train_path)
    y_test_df = pd.read_csv(y_test_path)

    target_col = "Developmental_Status"
    if target_col not in y_train_df.columns or target_col not in y_test_df.columns:
        raise KeyError(f"Mandatory target column '{target_col}' missing from target CSVs.")

    y_train = y_train_df[target_col].values.ravel()
    y_test = y_test_df[target_col].values.ravel()

    # 2. Row Count Alignment Checks
    if len(X_train) != len(y_train):
        raise ValueError(
            f"Row count mismatch in training set: X_train has {len(X_train)} rows, y_train has {len(y_train)} rows."
        )
    if len(X_test) != len(y_test):
        raise ValueError(
            f"Row count mismatch in testing set: X_test has {len(X_test)} rows, y_test has {len(y_test)} rows."
        )

    # 3. Missing Value Checks
    if X_train.isnull().values.any() or X_test.isnull().values.any():
        raise ValueError("Missing (NaN) values detected in feature matrices.")
    if pd.isna(y_train).any() or pd.isna(y_test).any():
        raise ValueError("Missing (NaN) values detected in target vectors.")

    # 4. Feature Column Consistency
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Feature columns or column order do not match between X_train and X_test.")

    print(f"[INFO] Successfully loaded and validated datasets from: {data_dir}")
    print(f"       X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"       X_test : {X_test.shape} | y_test : {y_test.shape}")
    print(f"       Features count: {X_train.shape[1]}")
    print(f"       Class distribution (Train) : Normal(0)={(y_train == 0).sum()}, Delayed(1)={(y_train == 1).sum()}")
    print(f"       Class distribution (Test)  : Normal(0)={(y_test == 0).sum()}, Delayed(1)={(y_test == 1).sum()}")

    return X_train, X_test, y_train, y_test


def train_random_forest_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42,
    max_depth: int = None,
    class_weight: str = "balanced"
) -> RandomForestClassifier:
    """
    Initializes and fits Scikit-learn RandomForestClassifier strictly on training data.
    """
    print("\n[INFO] Initializing RandomForestClassifier...")
    print(f"       n_estimators = {n_estimators}")
    print(f"       random_state = {random_state}")
    print(f"       max_depth    = {max_depth}")
    print(f"       class_weight = '{class_weight}'")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=max_depth,
        class_weight=class_weight,
        n_jobs=-1
    )

    print("[INFO] Fitting Random Forest model on training data...")
    model.fit(X_train, y_train)
    print("[SUCCESS] Model training complete.")
    return model


def evaluate_model(
    model: RandomForestClassifier,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray
):
    """
    Evaluates model performance on both training and testing datasets.
    """
    print("\n[INFO] Generating predictions and calculating performance metrics...")

    # Training set predictions (for overfitting/bias diagnostics)
    y_train_pred = model.predict(X_train)
    y_train_prob = model.predict_proba(X_train)[:, 1]

    # Testing set predictions
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        # Test Set Metrics
        "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
        "test_precision_delayed": float(precision_score(y_test, y_test_pred, pos_label=1)),
        "test_recall_delayed": float(recall_score(y_test, y_test_pred, pos_label=1)),
        "test_f1_delayed": float(f1_score(y_test, y_test_pred, pos_label=1)),
        "test_f1_macro": float(f1_score(y_test, y_test_pred, average="macro")),
        "test_f1_weighted": float(f1_score(y_test, y_test_pred, average="weighted")),
        "test_roc_auc": float(roc_auc_score(y_test, y_test_prob)),
        # Train Set Metrics
        "train_accuracy": float(accuracy_score(y_train, y_train_pred)),
        "train_f1_delayed": float(f1_score(y_train, y_train_pred, pos_label=1)),
        "train_roc_auc": float(roc_auc_score(y_train, y_train_prob)),
        # Confusion Matrix
        "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
        "classification_report_str": classification_report(
            y_test, y_test_pred, target_names=["Normal (0)", "Delayed (1)"], digits=4
        )
    }

    return metrics, y_test_pred, y_test_prob


def generate_evaluation_plots(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_test_prob: np.ndarray,
    cm: np.ndarray,
    plots_dir: Path,
    reports_dir: Path
):
    """
    Generates and saves:
    1. Confusion Matrix Heatmap
    2. Feature Importance Graph
    3. ROC Curve
    """
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.size": 10, "figure.autolayout": True})

    # 1. Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Delayed (1)"],
        yticklabels=["Normal (0)", "Delayed (1)"],
        cbar=False
    )
    plt.title("Random Forest Confusion Matrix (Test Set)")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual True Class")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=300)
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    # 2. Feature Importance Graph (Top 20)
    importances = pd.Series(model.feature_importances_, index=X_test.columns).sort_values(ascending=False).head(20)
    plt.figure(figsize=(10, 8))
    sns.barplot(x=importances.values, y=importances.index, palette="Blues_r")
    plt.title("Random Forest Top 20 Feature Importances (MDI)")
    plt.xlabel("Mean Decrease in Impurity (Gini Importance)")
    plt.ylabel("Feature Name")
    plt.tight_layout()
    plt.savefig(plots_dir / "feature_importance.png", dpi=300)
    plt.savefig(reports_dir / "feature_importance.png", dpi=300)
    plt.close()

    # 3. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    auc_val = roc_auc_score(y_test, y_test_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="#2980b9", lw=2.5, label=f"Random Forest (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color="#7f8c8d", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curve.png", dpi=300)
    plt.savefig(reports_dir / "roc_curve.png", dpi=300)
    plt.close()

    print(f"[INFO] Evaluation graphs successfully saved to {plots_dir} and {reports_dir}")


def save_model_artifacts(
    model: RandomForestClassifier,
    metrics: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    models_dir: Path,
    reports_dir: Path
):
    """
    Saves trained model, JSON metadata, and text evaluation reports.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save Trained Model
    model_pkl_path = models_dir / "random_forest_model.pkl"
    joblib.dump(model, model_pkl_path)
    print(f"[INFO] Saved trained Random Forest model to: {model_pkl_path}")

    # 2. Save Model Metadata JSON
    metadata = {
        "model_name": "RandomForestClassifier",
        "project_title": "Explainable AI for Child Development Prediction Using Random Forest and SHAP",
        "target_variable": "Developmental_Status",
        "target_classes": {"0": "Normal", "1": "Delayed"},
        "training_dataset_size": len(X_train),
        "testing_dataset_size": len(X_test),
        "features_count": X_train.shape[1],
        "selected_features": list(X_train.columns),
        "random_state": 42,
        "model_parameters": {
            "n_estimators": model.n_estimators,
            "max_depth": model.max_depth,
            "class_weight": model.class_weight,
            "min_samples_split": model.min_samples_split,
            "min_samples_leaf": model.min_samples_leaf
        },
        "performance_metrics": {
            "test_accuracy": metrics["test_accuracy"],
            "test_precision_delayed": metrics["test_precision_delayed"],
            "test_recall_delayed": metrics["test_recall_delayed"],
            "test_f1_delayed": metrics["test_f1_delayed"],
            "test_f1_macro": metrics["test_f1_macro"],
            "test_roc_auc": metrics["test_roc_auc"],
            "train_accuracy": metrics["train_accuracy"]
        },
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    metadata_path = models_dir / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[INFO] Saved model metadata to: {metadata_path}")

    # 3. Save Text Reports inside reports/
    report_eval_path = reports_dir / "model_evaluation.txt"
    cm = np.array(metrics["confusion_matrix"])
    eval_text = f"""================================================================================
RANDOM FOREST MODEL EVALUATION REPORT
Project: Explainable AI for Child Development Prediction Using Random Forest & SHAP
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
================================================================================

1. DATASET CONFIGURATION:
   - Target Variable           : Developmental_Status (Normal=0, Delayed=1)
   - Total Selected Features   : {X_train.shape[1]}
   - Training Set Dimensions   : {X_train.shape} (70% stratified split)
   - Testing Set Dimensions    : {X_test.shape} (30% stratified split)
   - Zero Data Leakage Protocol: Strictly observed (Fit on Train only)

2. HYPERPARAMETER CONFIGURATION:
   - Estimator                 : RandomForestClassifier (Scikit-Learn)
   - n_estimators              : {model.n_estimators}
   - max_depth                 : {model.max_depth}
   - class_weight              : {model.class_weight} (addresses 79.2% / 20.8% class imbalance)
   - random_state              : 42

3. TESTING SET PERFORMANCE METRICS:
   - Accuracy                  : {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']*100:.2f}%)
   - ROC-AUC Score             : {metrics['test_roc_auc']:.4f}
   - Delayed Class (1) Precision: {metrics['test_precision_delayed']:.4f}
   - Delayed Class (1) Recall   : {metrics['test_recall_delayed']:.4f}
   - Delayed Class (1) F1-Score : {metrics['test_f1_delayed']:.4f}
   - Macro Average F1-Score    : {metrics['test_f1_macro']:.4f}
   - Weighted Average F1-Score : {metrics['test_f1_weighted']:.4f}

4. CONFUSION MATRIX (TEST SET):
   True Normal  (0) correctly predicted as Normal  (TN): {cm[0, 0]}
   True Normal  (0) incorrectly predicted as Delayed (FP): {cm[0, 1]}
   True Delayed (1) incorrectly predicted as Normal (FN): {cm[1, 0]}
   True Delayed (1) correctly predicted as Delayed (TP): {cm[1, 1]}

5. TRAIN VS TEST GENERALIZATION CHECK:
   - Train Accuracy            : {metrics['train_accuracy']:.4f}
   - Test Accuracy             : {metrics['test_accuracy']:.4f}
   - Train ROC-AUC             : {metrics['train_roc_auc']:.4f}
   - Test ROC-AUC              : {metrics['test_roc_auc']:.4f}

================================================================================
"""
    with open(report_eval_path, "w", encoding="utf-8") as f:
        f.write(eval_text)
    print(f"[INFO] Saved model evaluation report to: {report_eval_path}")

    # 4. Save Classification Report Text
    class_report_path = reports_dir / "classification_report.txt"
    with open(class_report_path, "w", encoding="utf-8") as f:
        f.write("CLASSIFICATION REPORT - RANDOM FOREST CLASSIFIER\n")
        f.write("=" * 60 + "\n\n")
        f.write(metrics["classification_report_str"])
    print(f"[INFO] Saved classification report to: {class_report_path}")


def run_training_pipeline():
    """
    Main orchestration routine for Random Forest model training and evaluation.
    """
    print("=" * 75)
    print("   RANDOM FOREST MODEL TRAINING MODULE")
    print("   Explainable AI for Child Development Prediction")
    print("=" * 75)

    data_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    plots_dir = PROJECT_ROOT / "static" / "plots"
    reports_dir = PROJECT_ROOT / "reports"

    # Step 1: Load and Validate Data
    X_train, X_test, y_train, y_test = load_processed_data(data_dir)

    # Step 2: Train Model
    model = train_random_forest_model(
        X_train=X_train,
        y_train=y_train,
        n_estimators=100,
        random_state=42,
        max_depth=None,
        class_weight="balanced"
    )

    # Step 3: Evaluate Model
    metrics, y_test_pred, y_test_prob = evaluate_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test
    )

    # Step 4: Generate Plots
    cm = np.array(metrics["confusion_matrix"])
    generate_evaluation_plots(
        model=model,
        X_test=X_test,
        y_test=y_test,
        y_test_prob=y_test_prob,
        cm=cm,
        plots_dir=plots_dir,
        reports_dir=reports_dir
    )

    # Step 5: Save Artifacts
    save_model_artifacts(
        model=model,
        metrics=metrics,
        X_train=X_train,
        X_test=X_test,
        models_dir=models_dir,
        reports_dir=reports_dir
    )

    # Step 6: Print Detailed Summary
    print("\n" + "=" * 75)
    print("   FINAL EVALUATION RESULTS (TEST SET)")
    print("=" * 75)
    print(f"Accuracy                 : {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']*100:.2f}%)")
    print(f"Precision (Delayed Class): {metrics['test_precision_delayed']:.4f}")
    print(f"Recall (Delayed Class)   : {metrics['test_recall_delayed']:.4f}")
    print(f"F1-Score (Delayed Class) : {metrics['test_f1_delayed']:.4f}")
    print(f"Macro F1-Score           : {metrics['test_f1_macro']:.4f}")
    print(f"ROC-AUC Score            : {metrics['test_roc_auc']:.4f}")
    print("\nConfusion Matrix:")
    print(f"  TN: {cm[0, 0]} | FP: {cm[0, 1]}")
    print(f"  FN: {cm[1, 0]}  | TP: {cm[1, 1]}")
    print("\nClassification Report:\n")
    print(metrics["classification_report_str"])

    # Step 7: Sanity Checks & Assertions
    assert (models_dir / "random_forest_model.pkl").exists(), "Model pickle file missing!"
    assert (models_dir / "model_metadata.json").exists(), "Model metadata JSON missing!"
    assert (reports_dir / "model_evaluation.txt").exists(), "Evaluation text report missing!"
    assert (reports_dir / "classification_report.txt").exists(), "Classification report missing!"
    assert (plots_dir / "confusion_matrix.png").exists(), "Confusion matrix plot missing!"
    assert (plots_dir / "feature_importance.png").exists(), "Feature importance plot missing!"
    assert (plots_dir / "roc_curve.png").exists(), "ROC curve plot missing!"
    print("[SUCCESS] All model training assertions verified cleanly.")

    return {
        "status": "success",
        "accuracy": metrics["test_accuracy"],
        "f1_delayed": metrics["test_f1_delayed"],
        "roc_auc": metrics["test_roc_auc"],
        "model_file": str(models_dir / "random_forest_model.pkl")
    }


if __name__ == "__main__":
    result = run_training_pipeline()
    print("\nPipeline Result:", result)
