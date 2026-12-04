"""
shap_plots.py
=============
SHAP Visualizations Module
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

Generates publication-quality explainability visualizations:
1. Global Visualizations:
   - shap_summary.png: SHAP Summary Plot
   - shap_feature_importance.png: SHAP Feature Importance Plot (Mean |SHAP| Ranking)
   - shap_bar.png: SHAP Bar Plot of most influential features
   - shap_beeswarm.png: SHAP Beeswarm Plot showing positive & negative impact
2. Individual Prediction Visualizations:
   - shap_waterfall_normal.png: SHAP Waterfall Plot for a Normal prediction
   - shap_waterfall_delayed.png: SHAP Waterfall Plot for a Delayed prediction
"""

import os
import sys
import shutil
import warnings
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg") # Headless backend for reliable plot generation
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# Path setup
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

PLOTS_DIR   = os.path.join(PROJECT_ROOT, "static", "plots")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def _save_and_duplicate(fig_or_none, filename: str, dpi: int = 150):
    """
    Saves the figure to static/plots/ and makes a copy in reports/.
    """
    plot_path = os.path.join(PLOTS_DIR, filename)
    report_path = os.path.join(REPORTS_DIR, filename)

    if fig_or_none is not None:
        fig_or_none.savefig(plot_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig_or_none)
    else:
        plt.savefig(plot_path, dpi=dpi, bbox_inches="tight")
        plt.close()

    shutil.copy(plot_path, report_path)
    print(f"   💾 Saved -> static/plots/{filename}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. GLOBAL VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_shap_summary(shap_values_delayed, X_sample, feature_names, max_display: int = 20):
    """
    A. SHAP Summary Plot
    Displays the distribution of the impacts each feature has on the Delayed prediction.
    """
    print("\n📊 Generating A. SHAP Summary Plot (static/plots/shap_summary.png) ...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values_delayed,
        X_sample,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_type="dot"
    )
    plt.title("SHAP Summary Plot — Feature Impact on Child Developmental Delay",
              fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("SHAP Value (Impact on Delayed Prediction; Positive = Higher Risk)", fontsize=11)
    plt.tight_layout()
    _save_and_duplicate(None, "shap_summary.png")


def plot_shap_beeswarm(explanation_delayed, max_display: int = 20):
    """
    B. SHAP Beeswarm Plot
    Visualizes positive and negative feature contributions with density clustering.
    """
    print("\n📊 Generating B. SHAP Beeswarm Plot (static/plots/shap_beeswarm.png) ...")
    plt.figure(figsize=(12, 8))
    try:
        shap.plots.beeswarm(explanation_delayed, max_display=max_display, show=False)
    except Exception:
        # Fallback if explanation object structure differs
        shap.summary_plot(explanation_delayed.values, explanation_delayed.data,
                          feature_names=explanation_delayed.feature_names,
                          max_display=max_display, show=False, plot_type="dot")
    plt.title("SHAP Beeswarm Plot — Feature Value vs Directional Impact",
              fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    _save_and_duplicate(None, "shap_beeswarm.png")


def plot_shap_feature_importance(shap_values_delayed, feature_names, top_n: int = 20):
    """
    C. SHAP Feature Importance Plot
    Ranks features according to their global mean absolute SHAP values.
    """
    print("\n📊 Generating C. SHAP Feature Importance Plot (static/plots/shap_feature_importance.png) ...")
    mean_abs_shap = np.abs(shap_values_delayed).mean(axis=0)
    df = pd.DataFrame({"Feature": feature_names, "Mean_Abs_SHAP": mean_abs_shap})
    df = df.sort_values("Mean_Abs_SHAP", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(11, 8))
    colors = plt.cm.Blues_r(np.linspace(0.1, 0.8, len(df)))[::-1]
    bars = ax.barh(df["Feature"], df["Mean_Abs_SHAP"], color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Mean Absolute SHAP Value: E[|SHAP value|] (Impact on Delay Outcome)", fontsize=11, fontweight="bold")
    ax.set_title(f"Top {top_n} Features by SHAP Global Feature Importance", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    for bar, val in zip(bars, df["Mean_Abs_SHAP"]):
        ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left", fontsize=9, fontweight="semibold")

    plt.tight_layout()
    _save_and_duplicate(fig, "shap_feature_importance.png")


def plot_shap_bar(shap_values_delayed, X_sample, feature_names, max_display: int = 15):
    """
    D. SHAP Bar Plot
    Standard SHAP bar plot displaying the most influential features.
    """
    print("\n📊 Generating D. SHAP Bar Plot (static/plots/shap_bar.png) ...")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values_delayed,
        X_sample,
        feature_names=feature_names,
        max_display=max_display,
        plot_type="bar",
        show=False
    )
    plt.title("SHAP Global Feature Importance (Bar Chart)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    _save_and_duplicate(None, "shap_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. INDIVIDUAL PREDICTION WATERFALL VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_shap_waterfall_prediction(explanation_delayed, sample_idx: int,
                                   predicted_class: str, prob: float,
                                   true_class: str, filename: str):
    """
    Generates a SHAP Waterfall Plot for an individual test instance.
    Shows the step-by-step contribution of each feature from the expected baseline.
    """
    print(f"\n📊 Generating Waterfall Plot: {filename} (Sample #{sample_idx}) ...")
    plt.figure(figsize=(11, 7))

    exp_slice = explanation_delayed[sample_idx]
    try:
        shap.plots.waterfall(exp_slice, max_display=14, show=False)
    except Exception:
        # Fallback explanation construction
        shap.waterfall_plot(exp_slice, max_display=14, show=False)

    fig = plt.gcf()
    fig.set_size_inches(11, 7)
    plt.title(
        f"SHAP Waterfall Explanation: {predicted_class.upper()} Prediction\n"
        f"Sample #{sample_idx} | True Label: {true_class} | P(Delayed) = {prob*100:.1f}%",
        fontsize=12, fontweight="bold", pad=15
    )
    plt.tight_layout()
    _save_and_duplicate(None, filename)
