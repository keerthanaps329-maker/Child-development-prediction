"""
evaluate_model.py
=================
Model Evaluation Module
Project: Explainable AI for Child Development Prediction

This script provides a thorough evaluation of the trained
Random Forest model using the held-out test set.

Metrics computed:
  - Accuracy, Precision, Recall, F1 (per-class + macro/weighted)
  - Confusion Matrix
  - ROC-AUC score
  - Cross-validation scores (5-fold on training data)
  - Threshold analysis (find optimal decision threshold)

Outputs:
  - reports/model_evaluation_full.txt
  - reports/classification_report.txt  (overwrite)
  - static/plots/confusion_matrix_normalized.png
  - static/plots/roc_curve.png  (overwrite)
  - static/plots/precision_recall_curve.png
  - static/plots/cv_scores.png
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

MODEL_PATH    = os.path.join(PROJECT_ROOT, "models", "random_forest_model.pkl")
META_PATH     = os.path.join(PROJECT_ROOT, "models", "model_metadata.json")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "selected_features.json")

X_TRAIN_PATH  = os.path.join(PROJECT_ROOT, "data", "processed", "X_train_selected.csv")
X_TEST_PATH   = os.path.join(PROJECT_ROOT, "data", "processed", "X_test_selected.csv")
Y_TRAIN_PATH  = os.path.join(PROJECT_ROOT, "data", "processed", "y_train.csv")
Y_TEST_PATH   = os.path.join(PROJECT_ROOT, "data", "processed", "y_test.csv")

PLOTS_DIR   = os.path.join(PROJECT_ROOT, "static", "plots")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

LABEL_MAP = {0: "Normal", 1: "Delayed"}


# ─────────────────────────────────────────────────
# HELPER: Save plot
# ─────────────────────────────────────────────────
def save_plot(fig, name: str, dpi: int = 150):
    import shutil
    p = os.path.join(PLOTS_DIR, name)
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    shutil.copy(p, os.path.join(REPORTS_DIR, name))
    print(f"   💾 {name}")


# ─────────────────────────────────────────────────
# STEP 1: Load data and model
# ─────────────────────────────────────────────────
def load_all():
    print("\n" + "="*60)
    print("  MODEL EVALUATION MODULE")
    print("="*60)

    model    = joblib.load(MODEL_PATH)
    print(f"\n✅ Model loaded from: {MODEL_PATH}")

    with open(FEATURES_PATH) as f:
        feat_data = json.load(f)
    if isinstance(feat_data, list):
        features = feat_data
    elif isinstance(feat_data, dict) and "selected_features" in feat_data:
        features = feat_data["selected_features"]
    else:
        features = list(feat_data.keys())
    print(f"✅ Feature count: {len(features)}")

    X_train = pd.read_csv(X_TRAIN_PATH)[features]
    X_test  = pd.read_csv(X_TEST_PATH)[features]
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze()
    y_test  = pd.read_csv(Y_TEST_PATH).squeeze()

    # Encode string labels to 0/1 if needed
    if y_train.dtype == object:
        y_train = y_train.map({"Normal": 0, "Delayed": 1})
    if y_test.dtype == object:
        y_test = y_test.map({"Normal": 0, "Delayed": 1})

    print(f"✅ X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"✅ y_train dist: Normal={( y_train==0).sum()}, Delayed={(y_train==1).sum()}")
    print(f"✅ y_test  dist: Normal={(y_test==0).sum()},  Delayed={(y_test==1).sum()}")

    return model, features, X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────
# STEP 2: Core Metrics
# ─────────────────────────────────────────────────
def compute_metrics(model, X_test, y_test):
    print("\n" + "-"*50)
    print("  CORE TEST SET METRICS")
    print("-"*50)

    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]

    acc         = accuracy_score(y_test, y_pred)
    prec_macro  = precision_score(y_test, y_pred, average="macro",    zero_division=0)
    rec_macro   = recall_score(y_test,   y_pred, average="macro",    zero_division=0)
    f1_macro    = f1_score(y_test,       y_pred, average="macro",    zero_division=0)
    prec_del    = precision_score(y_test, y_pred, pos_label=1,        zero_division=0)
    rec_del     = recall_score(y_test,   y_pred, pos_label=1,        zero_division=0)
    f1_del      = f1_score(y_test,       y_pred, pos_label=1,        zero_division=0)
    roc_auc     = roc_auc_score(y_test, y_prob)
    avg_prec    = average_precision_score(y_test, y_prob)

    print(f"\n  Accuracy          : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  ROC-AUC           : {roc_auc:.4f}")
    print(f"  Avg Precision     : {avg_prec:.4f}")
    print(f"\n  ── Class: Delayed (1) ──")
    print(f"  Precision         : {prec_del:.4f}")
    print(f"  Recall            : {rec_del:.4f}")
    print(f"  F1-score          : {f1_del:.4f}")
    print(f"\n  ── Macro Averages ──")
    print(f"  Precision (macro) : {prec_macro:.4f}")
    print(f"  Recall (macro)    : {rec_macro:.4f}")
    print(f"  F1 (macro)        : {f1_macro:.4f}")

    report = classification_report(y_test, y_pred,
                                   target_names=["Normal", "Delayed"],
                                   digits=4)
    print(f"\n  Classification Report:\n{report}")

    metrics = {
        "accuracy": acc, "roc_auc": roc_auc, "avg_precision": avg_prec,
        "precision_delayed": prec_del, "recall_delayed": rec_del, "f1_delayed": f1_del,
        "precision_macro": prec_macro, "recall_macro": rec_macro, "f1_macro": f1_macro
    }
    return y_pred, y_prob, metrics, report


# ─────────────────────────────────────────────────
# STEP 3: Cross-Validation
# ─────────────────────────────────────────────────
def cross_validate(model, X_train, y_train, cv=5):
    print("\n" + "-"*50)
    print(f"  {cv}-FOLD CROSS-VALIDATION (Training Data)")
    print("-"*50)

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    cv_acc  = cross_val_score(model, X_train, y_train, cv=skf, scoring="accuracy",   n_jobs=-1)
    cv_f1   = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1",         n_jobs=-1)
    cv_auc  = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc",    n_jobs=-1)

    print(f"\n  Accuracy : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
    print(f"  F1       : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    print(f"  ROC-AUC  : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

    # Plot CV scores
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, scores, label, color in zip(
        axes,
        [cv_acc, cv_f1, cv_auc],
        ["Accuracy", "F1-Score", "ROC-AUC"],
        ["#3498db", "#e74c3c", "#2ecc71"]
    ):
        folds = [f"Fold {i+1}" for i in range(cv)]
        ax.bar(folds, scores, color=color, alpha=0.8)
        ax.axhline(scores.mean(), color="black", linestyle="--", linewidth=1.5,
                   label=f"Mean = {scores.mean():.4f}")
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_ylim(max(0, scores.min() - 0.05), min(1.05, scores.max() + 0.05))
        ax.legend(fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("5-Fold Cross-Validation Scores on Training Data",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_plot(fig, "cv_scores.png")

    return {"acc_mean": cv_acc.mean(), "f1_mean": cv_f1.mean(), "auc_mean": cv_auc.mean()}


# ─────────────────────────────────────────────────
# STEP 4: Confusion Matrix (raw + normalized)
# ─────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred):
    print("\n📊 Generating Confusion Matrix plots ...")
    cm    = confusion_matrix(y_test, y_pred)
    cm_n  = cm.astype(float) / cm.sum(axis=1, keepdims=True)   # row-normalized

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_n],
        ["d", ".2%"],
        ["Confusion Matrix (Counts)", "Confusion Matrix (Normalized by True Label)"]
    ):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=["Normal", "Delayed"],
                    yticklabels=["Normal", "Delayed"],
                    ax=ax, linewidths=0.5)
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label",      fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_plot(fig, "confusion_matrix_normalized.png")

    # Simple counts version
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Delayed"],
                yticklabels=["Normal", "Delayed"],
                ax=ax2, linewidths=0.5, annot_kws={"size": 14})
    ax2.set_xlabel("Predicted Label", fontsize=12)
    ax2.set_ylabel("True Label",      fontsize=12)
    ax2.set_title("Confusion Matrix — Random Forest (Test Set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_plot(fig2, "confusion_matrix.png")

    tn, fp, fn, tp = cm.ravel()
    print(f"   TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    return cm


# ─────────────────────────────────────────────────
# STEP 5: ROC Curve
# ─────────────────────────────────────────────────
def plot_roc_curve(y_test, y_prob, roc_auc_val):
    print("\n📊 Generating ROC Curve ...")
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#e74c3c", linewidth=2.5,
            label=f"Random Forest (AUC = {roc_auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier (AUC = 0.50)")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#e74c3c")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curve — Child Development Classification",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save_plot(fig, "roc_curve.png")
    return fpr, tpr, thresholds


# ─────────────────────────────────────────────────
# STEP 6: Precision-Recall Curve
# ─────────────────────────────────────────────────
def plot_precision_recall_curve(y_test, y_prob, avg_prec):
    print("\n📊 Generating Precision-Recall Curve ...")
    prec, rec, thresh = precision_recall_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(rec, prec, color="#3498db", linewidth=2.5,
            label=f"Random Forest (AP = {avg_prec:.4f})")
    baseline = y_test.mean()
    ax.axhline(baseline, color="gray", linestyle="--", linewidth=1,
               label=f"Baseline Prevalence = {baseline:.3f}")
    ax.fill_between(rec, prec, alpha=0.1, color="#3498db")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve — Delayed Class",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save_plot(fig, "precision_recall_curve.png")


# ─────────────────────────────────────────────────
# STEP 7: Optimal Threshold
# ─────────────────────────────────────────────────
def find_optimal_threshold(y_test, y_prob, fpr, tpr, thresholds):
    """Find the threshold that maximises Youden's J = TPR - FPR."""
    j_scores  = tpr - fpr
    best_idx  = np.argmax(j_scores)
    best_thr  = thresholds[best_idx]
    best_tpr  = tpr[best_idx]
    best_fpr  = fpr[best_idx]

    print(f"\n  Optimal Threshold (Youden's J):")
    print(f"    Threshold = {best_thr:.4f}")
    print(f"    TPR (Recall) = {best_tpr:.4f}  |  FPR = {best_fpr:.4f}")

    y_pred_opt = (y_prob >= best_thr).astype(int)
    opt_f1  = f1_score(y_test,       y_pred_opt, pos_label=1, zero_division=0)
    opt_rec = recall_score(y_test,   y_pred_opt, pos_label=1, zero_division=0)
    opt_pre = precision_score(y_test, y_pred_opt, pos_label=1, zero_division=0)
    opt_acc = accuracy_score(y_test,  y_pred_opt)
    print(f"    At this threshold → Acc={opt_acc:.4f}  Prec={opt_pre:.4f}  Rec={opt_rec:.4f}  F1={opt_f1:.4f}")

    return best_thr


# ─────────────────────────────────────────────────
# STEP 8: Save Reports
# ─────────────────────────────────────────────────
def save_reports(metrics, cv_scores, report_str, cm, best_threshold):
    full_report = f"""
===============================================================
  MODEL EVALUATION REPORT — Random Forest Classifier
  Project: Explainable AI for Child Development Prediction
===============================================================

TARGET VARIABLE : Developmental_Status (Normal=0, Delayed=1)
TEST SET SIZE   : 1500 samples

─────────────────────────────────────────
  CORE TEST SET METRICS
─────────────────────────────────────────
  Accuracy          : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)
  ROC-AUC           : {metrics['roc_auc']:.4f}
  Average Precision : {metrics['avg_precision']:.4f}

  ── Delayed Class ──
  Precision         : {metrics['precision_delayed']:.4f}
  Recall            : {metrics['recall_delayed']:.4f}
  F1-score          : {metrics['f1_delayed']:.4f}

  ── Macro Averages ──
  Precision (macro) : {metrics['precision_macro']:.4f}
  Recall (macro)    : {metrics['recall_macro']:.4f}
  F1 (macro)        : {metrics['f1_macro']:.4f}

─────────────────────────────────────────
  CONFUSION MATRIX
─────────────────────────────────────────
  [[TN={cm[0,0]}  FP={cm[0,1]}]
   [FN={cm[1,0]}  TP={cm[1,1]}]]

─────────────────────────────────────────
  5-FOLD CROSS-VALIDATION (Training Data)
─────────────────────────────────────────
  Accuracy Mean : {cv_scores['acc_mean']:.4f}
  F1 Mean       : {cv_scores['f1_mean']:.4f}
  ROC-AUC Mean  : {cv_scores['auc_mean']:.4f}

─────────────────────────────────────────
  OPTIMAL THRESHOLD
─────────────────────────────────────────
  Best Threshold (Youden's J) : {best_threshold:.4f}
  (Default threshold = 0.5)

─────────────────────────────────────────
  CLASSIFICATION REPORT
─────────────────────────────────────────
{report_str}

─────────────────────────────────────────
  PLOTS GENERATED
─────────────────────────────────────────
  static/plots/confusion_matrix.png
  static/plots/confusion_matrix_normalized.png
  static/plots/roc_curve.png
  static/plots/precision_recall_curve.png
  static/plots/cv_scores.png
===============================================================
"""
    # Save both model_evaluation.txt and model_evaluation_full.txt to satisfy all specifications
    path1 = os.path.join(REPORTS_DIR, "model_evaluation.txt")
    path1_full = os.path.join(REPORTS_DIR, "model_evaluation_full.txt")
    with open(path1, "w") as f:
        f.write(full_report)
    with open(path1_full, "w") as f:
        f.write(full_report)
    print(f"\n✅ Model evaluation report saved: {path1}")
    print(f"✅ Full evaluation report saved:  {path1_full}")

    path2 = os.path.join(REPORTS_DIR, "classification_report.txt")
    with open(path2, "w") as f:
        f.write(report_str)
    print(f"✅ Classification report saved:   {path2}")


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────
def main():
    # 1. Load
    model, features, X_train, X_test, y_train, y_test = load_all()

    # 2. Metrics
    y_pred, y_prob, metrics, report_str = compute_metrics(model, X_test, y_test)

    # 3. Cross-validation
    cv_scores = cross_validate(model, X_train, y_train, cv=5)

    # 4. Confusion matrix
    cm = plot_confusion_matrix(y_test, y_pred)

    # 5. ROC curve
    fpr, tpr, thresh = plot_roc_curve(y_test, y_prob, metrics["roc_auc"])

    # 6. Precision-Recall curve
    plot_precision_recall_curve(y_test, y_prob, metrics["avg_precision"])

    # 7. Optimal threshold
    best_thr = find_optimal_threshold(y_test, y_prob, fpr, tpr, thresh)

    # 8. Save reports
    save_reports(metrics, cv_scores, report_str, cm, best_thr)

    print("\n" + "="*60)
    print("  EVALUATION COMPLETE")
    print("="*60)
    print(f"\n  Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"  F1-macro : {metrics['f1_macro']:.4f}")
    print(f"  F1-Delay : {metrics['f1_delayed']:.4f}")
    print("\n✅ All plots saved to: static/plots/")
    print("✅ Reports saved to:   reports/")


if __name__ == "__main__":
    main()
