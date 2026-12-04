"""
feature_selection.py
====================
Feature categorization, target separation, exclusion, leakage detection,
and statistical feature selection module for Child Development AI.

Responsible for:
1. Categorizing features into clinical domains:
   - Demographic information
   - Behavioral characteristics
   - Development indicators
   - Questionnaire responses & screening scores
2. Excluding downstream therapy screening targets from predictors:
   - Occupational_Therapy_Screening
   - Behavioral_Therapy_Screening
   - Group_Therapy_Screening
   - Physiotherapy_Screening
3. Performing data leakage and multicollinearity diagnostics.
4. Computing Random Forest Feature Importance (MDI) strictly on training data.
5. Computing Mutual Information classification scores.
6. Performing Pearson Correlation analysis against the target.
7. Deriving a unified composite ranking metric:
   Composite = (Norm_RF + Norm_MI + Norm_Corr) / 3
8. Identifying and removing uninformative, noisy, or redundant features.
9. Transforming training and testing partitions without data leakage.
"""

from typing import Dict, Any, List, Tuple, Optional
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import minmax_scale


# Mandatorily excluded columns from model input (downstream therapy targets)
EXCLUDED_THERAPY_COLUMNS = [
    "Occupational_Therapy_Screening",
    "Behavioral_Therapy_Screening",
    "Group_Therapy_Screening",
    "Physiotherapy_Screening"
]

TARGET_COLUMN = "Developmental_Status"


def categorize_features(columns: List[str]) -> Dict[str, List[str]]:
    """
    Groups dataset columns into their respective domain categories.
    """
    categories: Dict[str, List[str]] = {
        "demographics": [],
        "questionnaire_items": [],
        "screening_scores": [],
        "behavioral_features": [],
        "development_indicators": [],
        "target": [],
        "excluded_therapy_outcomes": []
    }

    demographic_names = {
        "Age", "Gender", "Ethnicity", "Country_of_Residence",
        "Born_with_Jaundice", "Family_Member_with_PDD",
        "Who_Completed_Test", "Previous_Screening", "Screening_Method_Type"
    }

    behavioral_names = {
        "Sensory_Processing_Score", "Behavioral_Regulation_Score",
        "Emotional_Control_Score", "Repetitive_Behavior_Score",
        "Peer_Interaction_Score", "Cooperation_Score",
        "Group_Participation_Score"
    }

    development_names = {
        "Fine_Motor_Skills_Score", "Daily_Living_Skills_Score",
        "Hand_Eye_Coordination_Score", "Gross_Motor_Skills_Score",
        "Balance_Score", "Muscle_Strength_Score",
        "Coordination_Score", "Mobility_Score"
    }

    screening_score_names = {
        "Screening_Score", "Comprehension_Score", "Expression_Score",
        "Attention_Span_Score", "Listening_Skill_Score", "Vocabulary_Score",
        "Speech_Clarity_Score", "Social_Interaction_Score"
    }

    for col in columns:
        if col == TARGET_COLUMN:
            categories["target"].append(col)
        elif col in EXCLUDED_THERAPY_COLUMNS:
            categories["excluded_therapy_outcomes"].append(col)
        elif col in demographic_names:
            categories["demographics"].append(col)
        elif col in behavioral_names:
            categories["behavioral_features"].append(col)
        elif col in development_names:
            categories["development_indicators"].append(col)
        elif col in screening_score_names:
            categories["screening_scores"].append(col)
        elif col.startswith("Does") or col.startswith("Can") or col.startswith("Is") or col.startswith("Q"):
            categories["questionnaire_items"].append(col)
        else:
            if "Score" in col:
                categories["screening_scores"].append(col)
            else:
                categories["demographics"].append(col)

    return categories


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    exclude_cols: List[str] = None
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Separates predictor features X and target y, dropping excluded therapy columns.
    """
    if exclude_cols is None:
        exclude_cols = EXCLUDED_THERAPY_COLUMNS

    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataframe.")

    to_drop = [c for c in exclude_cols if c in df.columns]
    to_drop.append(target_col)

    X = df.drop(columns=to_drop).copy()
    y = df[target_col].copy()

    return X, y, [c for c in to_drop if c != target_col]


def check_target_leakage_and_collinearity(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyzes potential target leakage and multicollinearity:
    1. Checks if Screening_Score is an exact sum of Q1-Q10.
    2. Computes Pearson correlations of numerical features with the binary target.
    3. Flags features with extreme correlation (>0.85) or deterministic relationships.
    """
    report: Dict[str, Any] = {
        "collinear_features": [],
        "high_correlation_features": [],
        "leakage_risk": "Low",
        "observations": []
    }

    q_cols = [c for c in df.columns if c.startswith("Does") or c.startswith("Can") or c.startswith("Is")]
    if q_cols and "Screening_Score" in df.columns:
        diff = (df[q_cols].sum(axis=1) - df["Screening_Score"]).abs().sum()
        if diff == 0:
            report["collinear_features"].append({
                "feature": "Screening_Score",
                "derived_from": "Exact arithmetic sum of 10 questionnaire items (Q1-Q10)",
                "note": "Presents exact multicollinearity with the individual questions."
            })
            report["observations"].append(
                "Screening_Score is mathematically identical to sum(Q1..Q10)."
            )

    if TARGET_COLUMN in df.columns:
        target_num = (df[TARGET_COLUMN] == "Delayed").astype(int)
        num_cols = df.select_dtypes(include=[np.number, "int64", "float64"]).columns
        corrs = df[num_cols].corrwith(target_num).abs().sort_values(ascending=False)

        high_corr = corrs[corrs > 0.85]
        if not high_corr.empty:
            report["leakage_risk"] = "High"
            for feat, val in high_corr.items():
                report["high_correlation_features"].append({
                    "feature": feat,
                    "correlation": float(val)
                })
        else:
            report["observations"].append(
                f"Maximum feature correlation with target is {corrs.iloc[0]:.4f} ({corrs.index[0]}), "
                "confirming no single feature trivially leaks the target class."
            )

    return report


def compute_rf_importance(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42
) -> pd.Series:
    """
    Computes Random Forest feature importance strictly on training data.
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return pd.Series(rf.feature_importances_, index=X_train.columns, name="RF_Importance")


def compute_mutual_information(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    random_state: int = 42
) -> pd.Series:
    """
    Computes Mutual Information classification scores strictly on training data.
    """
    mi = mutual_info_classif(X_train, y_train, random_state=random_state)
    return pd.Series(mi, index=X_train.columns, name="Mutual_Info")


def compute_target_correlations(
    X_train: pd.DataFrame,
    y_train: np.ndarray
) -> pd.Series:
    """
    Computes Pearson correlation between each feature and the target variable.
    """
    y_series = pd.Series(y_train, index=X_train.index)
    corrs = X_train.corrwith(y_series).abs()
    corrs.name = "Abs_Corr"
    return corrs


def compute_composite_ranking(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Combines Random Forest Importance, Mutual Information, and Absolute Correlation
    into a standardized composite ranking table.
    """
    rf_imp = compute_rf_importance(X_train, y_train, random_state=random_state)
    mi_scores = compute_mutual_information(X_train, y_train, random_state=random_state)
    corr_scores = compute_target_correlations(X_train, y_train)

    df_rank = pd.DataFrame({
        "Feature": X_train.columns,
        "RF_Importance": rf_imp.values,
        "Mutual_Info": mi_scores.values,
        "Abs_Corr": corr_scores.values,
        "RF_Norm": minmax_scale(rf_imp.values),
        "MI_Norm": minmax_scale(mi_scores.values),
        "Corr_Norm": minmax_scale(corr_scores.values)
    })

    df_rank["Composite_Score"] = (df_rank["RF_Norm"] + df_rank["MI_Norm"] + df_rank["Corr_Norm"]) / 3.0
    df_rank = df_rank.sort_values(by="Composite_Score", ascending=False).reset_index(drop=True)
    df_rank["Rank"] = range(1, len(df_rank) + 1)
    return df_rank


def categorize_selected_features(feature_names: List[str]) -> Dict[str, List[str]]:
    """
    Categorizes a given list of selected features into domain categories.
    """
    domain_groups: Dict[str, List[str]] = {
        "Demographic Information": [],
        "Behavioral Characteristics": [],
        "Development Indicators": [],
        "Questionnaire Responses & Screening Scores": []
    }

    demographic_keys = {"Age", "Gender", "Family_Member_with_PDD", "Previous_Screening", "Born_with_Jaundice", "Screening_Method_Type"}
    behavioral_keys = {
        "Sensory_Processing_Score", "Behavioral_Regulation_Score",
        "Emotional_Control_Score", "Repetitive_Behavior_Score",
        "Peer_Interaction_Score", "Cooperation_Score",
        "Group_Participation_Score"
    }
    development_keys = {
        "Fine_Motor_Skills_Score", "Daily_Living_Skills_Score",
        "Hand_Eye_Coordination_Score", "Gross_Motor_Skills_Score",
        "Balance_Score", "Muscle_Strength_Score",
        "Coordination_Score", "Mobility_Score"
    }

    for feat in feature_names:
        if feat in demographic_keys or feat.startswith("Country_") or feat.startswith("Ethnicity_") or feat.startswith("Who_Completed_"):
            domain_groups["Demographic Information"].append(feat)
        elif feat in behavioral_keys:
            domain_groups["Behavioral Characteristics"].append(feat)
        elif feat in development_keys:
            domain_groups["Development Indicators"].append(feat)
        else:
            domain_groups["Questionnaire Responses & Screening Scores"].append(feat)

    return domain_groups


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible feature selector that selects top features
    based on training data rankings.
    """

    def __init__(self, top_n: int = 37, random_state: int = 42):
        self.top_n = top_n
        self.random_state = random_state
        self.selected_features_: List[str] = []
        self.removed_features_: List[str] = []
        self.ranking_df_: Optional[pd.DataFrame] = None
        self.is_fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        """
        Fits ranking strictly on training data.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        if isinstance(y, pd.Series):
            y_arr = y.values.ravel()
        else:
            y_arr = np.asarray(y).ravel()

        self.ranking_df_ = compute_composite_ranking(X, y_arr, random_state=self.random_state)
        self.selected_features_ = list(self.ranking_df_.head(self.top_n)["Feature"])
        self.removed_features_ = list(self.ranking_df_.iloc[self.top_n:]["Feature"])
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Subsets X to the selected features.
        """
        if not self.is_fitted_:
            raise RuntimeError("FeatureSelector must be fitted on training data before transform().")

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        return X[self.selected_features_].copy()

    def save_selection_json(self, output_path: str):
        """
        Saves selected feature names and metadata to JSON.
        """
        domain_categorization = categorize_selected_features(self.selected_features_)
        payload = {
            "total_original_features": len(self.ranking_df_),
            "total_selected_features": len(self.selected_features_),
            "total_removed_features": len(self.removed_features_),
            "selected_features": self.selected_features_,
            "removed_features": self.removed_features_,
            "domain_categorization": domain_categorization,
            "feature_rankings": self.ranking_df_[["Rank", "Feature", "RF_Importance", "Mutual_Info", "Abs_Corr", "Composite_Score"]].to_dict(orient="records")
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[INFO] Saved selected features metadata to: {output_path}")


def plot_feature_selection_metrics(
    ranking_df: pd.DataFrame,
    selected_features: List[str],
    output_dir: Path
):
    """
    Generates and saves the three required feature selection plots:
    1. Random Forest Feature Importance
    2. Mutual Information Scores
    3. Selected Feature Comparison
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.size": 10, "figure.autolayout": True})

    # 1. Random Forest Feature Importance (Top 25)
    plt.figure(figsize=(10, 8))
    rf_top25 = ranking_df.sort_values(by="RF_Importance", ascending=False).head(25)
    sns.barplot(
        x="RF_Importance",
        y="Feature",
        data=rf_top25,
        palette="Blues_r"
    )
    plt.title("Top 25 Features: Random Forest Importance (MDI)")
    plt.xlabel("Mean Decrease in Impurity (Gini Importance)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=300)
    plt.savefig(output_dir / "rf_feature_importance.png", dpi=300)
    plt.close()

    # 2. Mutual Information Scores (Top 25)
    plt.figure(figsize=(10, 8))
    mi_top25 = ranking_df.sort_values(by="Mutual_Info", ascending=False).head(25)
    sns.barplot(
        x="Mutual_Info",
        y="Feature",
        data=mi_top25,
        palette="Greens_r"
    )
    plt.title("Top 25 Features: Mutual Information Scores")
    plt.xlabel("Mutual Information Score with Target")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_dir / "mutual_information_scores.png", dpi=300)
    plt.close()

    # 3. Selected Feature Comparison (Comparing Selected vs Removed across composite score)
    plt.figure(figsize=(12, 6))
    ranking_plot_df = ranking_df.copy()
    ranking_plot_df["Status"] = ranking_plot_df["Feature"].apply(
        lambda f: "Selected" if f in selected_features else "Removed (Noise/Redundant)"
    )
    sns.barplot(
        x="Rank",
        y="Composite_Score",
        hue="Status",
        data=ranking_plot_df,
        dodge=False,
        palette={"Selected": "#2ecc71", "Removed (Noise/Redundant)": "#e74c3c"}
    )
    plt.axvline(x=len(selected_features) - 0.5, color="black", linestyle="--", linewidth=1.5, label="Selection Cutoff")
    plt.title(f"Feature Selection Threshold: Selected ({len(selected_features)}) vs Removed ({len(ranking_plot_df) - len(selected_features)})")
    plt.xlabel("Feature Rank (Sorted by Composite Score)")
    plt.ylabel("Composite Relevance Score [0, 1]")
    plt.xticks(ticks=range(0, len(ranking_plot_df), 5), labels=range(1, len(ranking_plot_df) + 1, 5))
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "selected_feature_comparison.png", dpi=300)
    plt.close()

    print(f"[INFO] Feature selection plots saved successfully in {output_dir}")
