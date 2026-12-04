"""
explainability/__init__.py
==========================
Exports public classes and plotting functions for the SHAP Explainability Module.
"""

from .shap_explainer import ChildDevelopmentSHAPExplainer
from .shap_plots import (
    plot_shap_summary,
    plot_shap_beeswarm,
    plot_shap_feature_importance,
    plot_shap_bar,
    plot_shap_waterfall_prediction
)

__all__ = [
    "ChildDevelopmentSHAPExplainer",
    "plot_shap_summary",
    "plot_shap_beeswarm",
    "plot_shap_feature_importance",
    "plot_shap_bar",
    "plot_shap_waterfall_prediction"
]
