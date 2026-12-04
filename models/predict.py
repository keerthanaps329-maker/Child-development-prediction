"""
predict.py
==========
Prediction and Real-time SHAP Explanation Module
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

Provides:
- build_feature_vector(form_data): Prepares the exact 37-feature vector matching the trained model.
- predict_single(form_data, threshold=None, generate_shap=True, screening_id=None):
    Runs inference, computes exact probabilities, and generates an individual SHAP waterfall explanation.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# Project root setup
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Config

# Cached instances
_model         = None
_feature_names = None
_shap_summary  = None
_explainer     = None


def _load_artifacts():
    """Load model, features list, and SHAP explainer once (cached in memory)."""
    global _model, _feature_names, _shap_summary, _explainer

    if _model is None:
        if not os.path.exists(Config.MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {Config.MODEL_PATH}")
        _model = joblib.load(Config.MODEL_PATH)

    if _feature_names is None:
        with open(Config.FEATURES_PATH, "r") as f:
            d = json.load(f)
        if isinstance(d, list):
            _feature_names = d
        elif isinstance(d, dict) and "selected_features" in d:
            _feature_names = d["selected_features"]
        else:
            _feature_names = list(d.keys())

    if _shap_summary is None and os.path.exists(Config.SHAP_SUMMARY_PATH):
        try:
            with open(Config.SHAP_SUMMARY_PATH, "r") as f:
                _shap_summary = json.load(f)
        except Exception:
            _shap_summary = {}

    if _explainer is None and _model is not None:
        # TreeExplainer for instant single-row explanations
        _explainer = shap.TreeExplainer(_model)

    return _model, _feature_names, _explainer


def build_feature_vector(form_data: dict) -> pd.DataFrame:
    """
    Transforms raw form inputs into a 1-row DataFrame containing the exact 37 features
    in the exact order expected by the trained Random Forest model.
    """
    _, feature_names, _ = _load_artifacts()

    # 1. Map 10 questions to their exact column names in the dataset
    q_map = {
        "Does the child interact and participate in activities with other children?": float(form_data.get("q1", 0)),
        "Does the child use an age-appropriate range of words when communicating?":  float(form_data.get("q2", 0)),
        "Can the child maintain attention during an activity or conversation?":       float(form_data.get("q3", 0)),
        "Can the child cooperate and follow instructions during activities?":         float(form_data.get("q4", 0)),
        "Can the child express their needs, thoughts, or feelings appropriately?":   float(form_data.get("q5", 0)),
        "Can the child perform age-appropriate daily and physical activities independently?": float(form_data.get("q6", 0)),
        "Does the child interact appropriately with parents, caregivers, or other people?":  float(form_data.get("q7", 0)),
        "Does the child understand and follow simple instructions given by others?":  float(form_data.get("q8", 0)),
        "Does the child listen and respond appropriately when spoken to?":            float(form_data.get("q9", 0)),
        "Is the child's speech generally clear and understandable?":                 float(form_data.get("q10", 0)),
    }

    # 2. Map domain assessment and demographic scores
    score_map = {
        "comprehension_score":        "Comprehension_Score",
        "vocabulary_score":           "Vocabulary_Score",
        "listening_skill_score":      "Listening_Skill_Score",
        "expression_score":           "Expression_Score",
        "speech_clarity_score":       "Speech_Clarity_Score",
        "social_interaction_score":   "Social_Interaction_Score",
        "attention_span_score":       "Attention_Span_Score",
        "screening_score":            "Screening_Score",
        "coordination_score":         "Coordination_Score",
        "fine_motor_skills_score":    "Fine_Motor_Skills_Score",
        "hand_eye_coordination_score":"Hand_Eye_Coordination_Score",
        "gross_motor_skills_score":   "Gross_Motor_Skills_Score",
        "muscle_strength_score":      "Muscle_Strength_Score",
        "daily_living_skills_score":  "Daily_Living_Skills_Score",
        "mobility_score":             "Mobility_Score",
        "balance_score":              "Balance_Score",
        "sensory_processing_score":   "Sensory_Processing_Score",
        "peer_interaction_score":     "Peer_Interaction_Score",
        "group_participation_score":  "Group_Participation_Score",
        "cooperation_score":          "Cooperation_Score",
        "behavioral_regulation_score":"Behavioral_Regulation_Score",
        "emotional_control_score":    "Emotional_Control_Score",
        "repetitive_behavior_score":  "Repetitive_Behavior_Score",
        "age":                        "Age",
        "family_member_with_pdd":     "Family_Member_with_PDD",
        "previous_screening":         "Previous_Screening",
        "gender_encoded":             "Gender",
    }

    row = {}
    for feat in feature_names:
        if feat in q_map:
            row[feat] = q_map[feat]
            continue
        matched = False
        for form_key, model_col in score_map.items():
            if model_col == feat:
                row[feat] = float(form_data.get(form_key, 0.0))
                matched = True
                break
        if not matched:
            row[feat] = 0.0

    return pd.DataFrame([row], columns=feature_names)


def predict_single(form_data: dict, threshold: float = None,
                   generate_shap: bool = True, screening_id: int = None) -> dict:
    """
    Executes model inference and real-time SHAP analysis for an individual child screening.

    Returns:
    - prediction: "Normal" or "Delayed"
    - probability_normal: float
    - probability_delayed: float
    - threshold_used: float
    - top_features: list of global SHAP feature importance
    - positive_contributions: list of features increasing Delay risk
    - negative_contributions: list of features promoting Normal development
    - individual_plot_url: filename of generated waterfall plot
    """
    if threshold is None:
        threshold = Config.DEFAULT_THRESHOLD

    age_ok, validated_age, age_err = Config.validate_screening_age(form_data.get("age"))
    if not age_ok:
        raise ValueError(age_err)

    model, feature_names, explainer = _load_artifacts()

    # 1. Build input feature vector (normalize validated numeric age)
    normalized_form = dict(form_data)
    normalized_form["age"] = validated_age
    X = build_feature_vector(normalized_form)

    # 2. Model prediction
    proba = model.predict_proba(X)[0]
    prob_normal  = float(proba[0])
    prob_delayed = float(proba[1])
    prediction   = "Delayed" if prob_delayed >= threshold else "Normal"

    # 3. Individual SHAP computation
    positive_contribs = []
    negative_contribs = []
    individual_plot_filename = None

    if generate_shap and explainer is not None:
        try:
            explanation = explainer(X)
            # Binary classification explanation slice for Delayed (class 1)
            exp_delayed = explanation[:, :, 1] if len(explanation.shape) == 3 else explanation
            row_shap = exp_delayed.values[0]

            feat_df = pd.DataFrame({
                "feature": feature_names,
                "value": X.iloc[0].values,
                "shap_value": row_shap
            })

            # Top positive: factors pushing towards Delayed
            pos_df = feat_df[feat_df["shap_value"] > 0].sort_values("shap_value", ascending=False)
            for _, r in pos_df.head(5).iterrows():
                positive_contribs.append({
                    "feature": r["feature"],
                    "value": float(r["value"]),
                    "shap_value": round(float(r["shap_value"]), 4)
                })

            # Top negative: factors pushing towards Normal (protective)
            neg_df = feat_df[feat_df["shap_value"] < 0].sort_values("shap_value", ascending=True)
            for _, r in neg_df.head(5).iterrows():
                negative_contribs.append({
                    "feature": r["feature"],
                    "value": float(r["value"]),
                    "shap_value": round(float(r["shap_value"]), 4)
                })

            # Generate and save dynamic waterfall plot for this screening
            plot_id = screening_id if screening_id is not None else "latest"
            individual_plot_filename = f"individual_shap_{plot_id}.png"
            out_path = os.path.join(Config.PLOTS_DIR, individual_plot_filename)

            plt.figure(figsize=(10, 6))
            try:
                shap.plots.waterfall(exp_delayed[0], max_display=12, show=False)
            except Exception:
                shap.waterfall_plot(exp_delayed[0], max_display=12, show=False)

            fig = plt.gcf()
            fig.set_size_inches(10, 6)
            plt.title(
                f"Personalized SHAP Waterfall: P(Delayed) = {prob_delayed*100:.1f}%\n"
                f"Predicted Status: {prediction}",
                fontsize=11, fontweight="bold", pad=12
            )
            plt.tight_layout()
            fig.savefig(out_path, dpi=120, bbox_inches="tight")
            plt.close(fig)

        except Exception as e:
            print(f"Warning: Dynamic SHAP generation encountered: {e}")

    # Fallback / Global top features
    top_global_features = []
    if _shap_summary and "top_features_by_mean_abs_shap" in _shap_summary:
        for item in _shap_summary["top_features_by_mean_abs_shap"][:10]:
            top_global_features.append({
                "feature": item["Feature"],
                "importance": round(item["Mean_Abs_SHAP"], 4)
            })

    return {
        "prediction":             prediction,
        "probability_normal":     round(prob_normal, 4),
        "probability_delayed":    round(prob_delayed, 4),
        "threshold_used":         threshold,
        "top_features":           top_global_features,
        "positive_contributions": positive_contribs,
        "negative_contributions": negative_contribs,
        "individual_plot_url":    individual_plot_filename,
        "feature_vector":         X.iloc[0].to_dict()
    }
