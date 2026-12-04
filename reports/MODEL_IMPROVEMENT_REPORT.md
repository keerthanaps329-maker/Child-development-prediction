# Model Improvement Report

## 1. Dataset Audit
- **Missing values:** 0
- **Duplicate rows:** 0
- **Class distribution:**
  - Normal: 3962 (≈79.2%)
  - Delayed: 1038 (≈20.8%)
- **Target leakage check:** No target column present in feature set (`target_in_features`: false)

## 2. Baseline Model Evaluation (Existing Random Forest)
- **Test set size:** 1500 (Normal=1189, Delayed=311)
- **Accuracy:** 0.8060 (80.60%)
- **ROC‑AUC:** 0.8115
- **Average Precision:** 0.5557
- **Delayed class metrics:**
  - Precision: 0.5307
  - Recall: 0.5563
  - F1‑score: 0.5432
- **Macro averages:**
  - Precision: 0.7066
  - Recall: 0.7138
  - F1: 0.7100
- **5‑fold cross‑validation (training data):**
  - Accuracy: 0.8029 ± 0.0106
  - F1: 0.5321 ± 0.0144
  - ROC‑AUC: 0.8134 ± 0.0111
- **Confusion matrix (test):** TN=1036, FP=153, FN=138, TP=173

## 3. Next Steps
1. **Hyper‑parameter tuning** of the Random Forest using `RandomizedSearchCV` (search space: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight`).
2. **Train alternative models** for comparison:
   - ExtraTreesClassifier
   - XGBoost (`XGBClassifier`)
   - CatBoost (`CatBoostClassifier`)
3. **Evaluate each candidate** on the untouched test set using the same metrics as the baseline (accuracy, ROC‑AUC, precision/recall/F1 for Delayed class, macro averages).
4. **Select the best model** based on improvement in Delayed‑class F1 (target > 0.60) while maintaining overall accuracy ≥ 0.80.
5. **Update SHAP explainability** if the chosen model uses the same feature set; otherwise note any required adjustments.
6. **Document final results** and recommendations in this report.

*All steps will preserve the existing database, Flask routes, and SHAP pipeline. No changes will be deployed to production until you approve the final model.*