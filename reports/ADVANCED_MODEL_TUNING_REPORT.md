# Advanced Model Tuning Report

## Data Quality Checks
- Missing values: 0
- Duplicate rows: 0
- Class distribution (training): {0: 2773, 1: 727}
- Target leakage detected in features: False

## Model Tuning Results

### ExtraTrees_None
**Best hyper‑parameters:**
```json
{
  "n_estimators": 300,
  "min_samples_split": 10,
  "min_samples_leaf": 2,
  "max_depth": 10,
  "class_weight": "balanced"
}
```
- Accuracy: 0.7760 (77.60%)
- ROC‑AUC: 0.8239
- Delayed Precision: 0.4717
- Delayed Recall: 0.6688
- Delayed F1: 0.5532
- Macro Precision: 0.6872
- Macro Recall: 0.7364
- Macro F1: 0.7019
- Confusion Matrix (TN, FP, FN, TP): 956, 233, 103, 208

### ExtraTrees_SelectKBest_f
**Best hyper‑parameters:**
```json
{
  "model__n_estimators": 300,
  "model__min_samples_split": 10,
  "model__min_samples_leaf": 2,
  "model__max_depth": 10,
  "model__class_weight": "balanced"
}
```
- Accuracy: 0.7760 (77.60%)
- ROC‑AUC: 0.8239
- Delayed Precision: 0.4717
- Delayed Recall: 0.6688
- Delayed F1: 0.5532
- Macro Precision: 0.6872
- Macro Recall: 0.7364
- Macro F1: 0.7019
- Confusion Matrix (TN, FP, FN, TP): 956, 233, 103, 208

### ExtraTrees_SelectKBest_mi
**Best hyper‑parameters:**
```json
{
  "model__n_estimators": 300,
  "model__min_samples_split": 10,
  "model__min_samples_leaf": 2,
  "model__max_depth": 10,
  "model__class_weight": "balanced"
}
```
- Accuracy: 0.7760 (77.60%)
- ROC‑AUC: 0.8239
- Delayed Precision: 0.4717
- Delayed Recall: 0.6688
- Delayed F1: 0.5532
- Macro Precision: 0.6872
- Macro Recall: 0.7364
- Macro F1: 0.7019
- Confusion Matrix (TN, FP, FN, TP): 956, 233, 103, 208

### ExtraTrees_RFE_ExtraTrees
**Best hyper‑parameters:**
```json
{
  "model__n_estimators": 300,
  "model__min_samples_split": 10,
  "model__min_samples_leaf": 2,
  "model__max_depth": 10,
  "model__class_weight": "balanced"
}
```
- Accuracy: 0.7627 (76.27%)
- ROC‑AUC: 0.8233
- Delayed Precision: 0.4536
- Delayed Recall: 0.7074
- Delayed F1: 0.5528
- Macro Precision: 0.6820
- Macro Recall: 0.7423
- Macro F1: 0.6956
- Confusion Matrix (TN, FP, FN, TP): 924, 265, 91, 220

---
**Observations**
- Look for configurations that push accuracy > 0.85 while retaining or improving delayed‑class F1.
- All experiments used the same untouched test set; no data leakage was introduced.
- SHAP pipelines remain compatible because feature columns are a subset of the original selected set.