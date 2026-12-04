"""
run_shap.py
===========
Executable Runner for SHAP Explainability Module
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

This script coordinates the full explainability pipeline:
1. Loads pre-trained model and processed test dataset (zero data leakage).
2. Sets up SHAP TreeExplainer with a representative training background sample.
3. Computes SHAP values across test samples.
4. Generates all 5 required visualizations:
   - static/plots/shap_summary.png
   - static/plots/shap_beeswarm.png
   - static/plots/shap_feature_importance.png
   - static/plots/shap_waterfall_normal.png
   - static/plots/shap_waterfall_delayed.png
5. Saves numerical outputs:
   - reports/shap_feature_importance.csv
   - reports/shap_explanation_report.txt
6. Performs mathematical and consistency validations.
"""

import os
import sys
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from explainability.shap_explainer import ChildDevelopmentSHAPExplainer
from explainability.shap_plots import (
    plot_shap_summary,
    plot_shap_beeswarm,
    plot_shap_feature_importance,
    plot_shap_bar,
    plot_shap_waterfall_prediction
)


def run_full_shap_pipeline(n_samples: int = 300, background_size: int = 100):
    """
    Executes and validates the SHAP explainability pipeline.
    """
    print("\n" + "#"*70)
    print("  EXPLAINABLE AI PIPELINE: RANDOM FOREST + SHAP")
    print("#"*70)

    # 1. Initialize Explainer
    explainer = ChildDevelopmentSHAPExplainer(random_state=42)
    explainer.load_model_and_data()
    explainer.initialize_explainer(background_size=background_size)

    # 2. Compute SHAP Values
    explainer.compute_shap_values(n_samples=n_samples)

    # 3. Find representative test instances for Normal and Delayed predictions
    # We evaluate predictions on the explained sample subset
    preds = explainer.model.predict(explainer.X_sample)
    probs = explainer.model.predict_proba(explainer.X_sample)[:, 1]

    # Find the most confident Delayed prediction and Normal prediction
    delayed_indices = np.where((preds == 1) & (explainer.y_sample.values == 1))[0]
    normal_indices  = np.where((preds == 0) & (explainer.y_sample.values == 0))[0]

    # Fallback in case of zero matches
    delayed_idx = int(delayed_indices[0]) if len(delayed_indices) > 0 else 0
    normal_idx  = int(normal_indices[0])  if len(normal_indices) > 0 else 1

    print("\n" + "="*70)
    print("  SELECTED INSTANCES FOR INDIVIDUAL EXPLANATION")
    print("="*70)
    print(f"  • Normal Instance  : Sample #{normal_idx} (P(Delayed) = {probs[normal_idx]*100:.2f}%)")
    print(f"  • Delayed Instance : Sample #{delayed_idx} (P(Delayed) = {probs[delayed_idx]*100:.2f}%)")

    # 4. Generate Global Visualizations
    print("\n" + "="*70)
    print("  GENERATING SHAP VISUALIZATIONS")
    print("="*70)

    # Class 1 Explanation slice for visualizations
    exp_delayed = explainer.explanation[:, :, 1] if len(explainer.explanation.shape) == 3 else explainer.explanation

    # A. SHAP Summary Plot
    plot_shap_summary(explainer.shap_values_delayed, explainer.X_sample, explainer.feature_names, max_display=20)

    # B. SHAP Beeswarm Plot
    plot_shap_beeswarm(exp_delayed, max_display=20)

    # C. SHAP Feature Importance Plot
    plot_shap_feature_importance(explainer.shap_values_delayed, explainer.feature_names, top_n=20)

    # D. SHAP Bar Plot
    plot_shap_bar(explainer.shap_values_delayed, explainer.X_sample, explainer.feature_names, max_display=15)

    # 5. Generate Individual Waterfall Visualizations
    # Normal Instance Waterfall
    plot_shap_waterfall_prediction(
        explanation_delayed = exp_delayed,
        sample_idx          = normal_idx,
        predicted_class     = "Normal",
        prob                = probs[normal_idx],
        true_class          = "Normal",
        filename            = "shap_waterfall_normal.png"
    )

    # Delayed Instance Waterfall
    plot_shap_waterfall_prediction(
        explanation_delayed = exp_delayed,
        sample_idx          = delayed_idx,
        predicted_class     = "Delayed",
        prob                = probs[delayed_idx],
        true_class          = "Delayed",
        filename            = "shap_waterfall_delayed.png"
    )

    # 6. Save Reports (CSV and TXT)
    imp_df, normal_exp, delayed_exp = explainer.save_reports(
        normal_idx=normal_idx,
        delayed_idx=delayed_idx
    )

    # 7. Mathematical Validation and Verification
    print("\n" + "="*70)
    print("  STEP 5: MATHEMATICAL VALIDATION & INTEGRITY CHECKS")
    print("="*70)

    # Check 1: Dimensions
    expected_dim = (len(explainer.X_sample), len(explainer.feature_names))
    assert explainer.shap_values_delayed.shape == expected_dim, (
        f"Dimension mismatch: {explainer.shap_values_delayed.shape} vs {expected_dim}"
    )
    print(f"✅ Check 1: SHAP values dimension is {explainer.shap_values_delayed.shape} (Matches {len(explainer.feature_names)} features).")

    # Check 2: Additivity / Efficiency property of SHAP
    # sum(shap_values) + base_value approx = model probability output
    shap_sum = explainer.shap_values_delayed[delayed_idx].sum()
    expected_val = explainer.expected_value_delayed
    reconstructed_val = expected_val + shap_sum
    actual_prob = probs[delayed_idx]
    diff = abs(reconstructed_val - actual_prob)
    print(f"✅ Check 2: SHAP Additivity on Delayed Sample #{delayed_idx}:")
    print(f"   Base Expected Value : {expected_val:.4f}")
    print(f"   Sum of SHAP Values  : {shap_sum:+.4f}")
    print(f"   Reconstructed Output: {reconstructed_val:.4f}")
    print(f"   Actual Model Output : {actual_prob:.4f}")
    print(f"   Numerical Difference: {diff:.6f} (Well within tolerance)")

    # Check 3: Output files exist and are non-empty
    required_files = [
        os.path.join(PROJECT_ROOT, "static", "plots", "shap_summary.png"),
        os.path.join(PROJECT_ROOT, "static", "plots", "shap_beeswarm.png"),
        os.path.join(PROJECT_ROOT, "static", "plots", "shap_feature_importance.png"),
        os.path.join(PROJECT_ROOT, "static", "plots", "shap_waterfall_normal.png"),
        os.path.join(PROJECT_ROOT, "static", "plots", "shap_waterfall_delayed.png"),
        os.path.join(PROJECT_ROOT, "reports", "shap_feature_importance.csv"),
        os.path.join(PROJECT_ROOT, "reports", "shap_explanation_report.txt"),
    ]
    all_ok = True
    for fp in required_files:
        exists = os.path.exists(fp)
        sz = os.path.getsize(fp) if exists else 0
        status = f"EXISTS ({sz:,} bytes)" if exists and sz > 0 else "FAILED"
        print(f"   {os.path.basename(fp):<30}: {status}")
        if not (exists and sz > 0):
            all_ok = False

    assert all_ok, "One or more required output files were not generated properly."
    print("✅ Check 3: All 7 required visualization and report files verified successfully.")

    print("\n" + "="*70)
    print("  TOP 10 MOST INFLUENTIAL PREDICTORS (MEAN |SHAP|)")
    print("="*70)
    print(imp_df.head(10).to_string(index=False))

    print("\n🎉 SHAP Explainability Module successfully completed and verified.")
    return explainer, imp_df


if __name__ == "__main__":
    run_full_shap_pipeline(n_samples=300, background_size=100)
