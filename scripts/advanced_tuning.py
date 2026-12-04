import os, json, pathlib, warnings, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
# XGBoost import
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
warnings.filterwarnings('ignore')

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data' / 'processed'
REPORTS_DIR = PROJECT_ROOT / 'reports'
MODEL_DIR = PROJECT_ROOT / 'models'

# Load data
X_train = pd.read_csv(DATA_DIR / 'X_train_selected.csv')
X_test = pd.read_csv(DATA_DIR / 'X_test_selected.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train.csv').squeeze()
y_test = pd.read_csv(DATA_DIR / 'y_test.csv').squeeze()
# Numeric conversion of target if needed
if y_train.dtype == object:
    y_train = y_train.map({'Normal':0, 'Delayed':1})
if y_test.dtype == object:
    y_test = y_test.map({'Normal':0, 'Delayed':1})

# ---------- Data Quality Checks ----------
missing_vals = int(X_train.isnull().sum().sum())
duplicate_rows = int(X_train.duplicated().sum())
class_dist = y_train.value_counts().to_dict()
# Target leakage: ensure target column not present in features (should be true)
leakage = 'Developmental_Status' in X_train.columns

def compute_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:,1]
    else:
        y_prob = np.zeros_like(y_pred, dtype=float)
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test))>1 else 0.5
    prec_del = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec_del = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1_del = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()
    return {
        'accuracy': acc,
        'roc_auc': roc,
        'precision_delayed': prec_del,
        'recall_delayed': rec_del,
        'f1_delayed': f1_del,
        'precision_macro': prec_macro,
        'recall_macro': rec_macro,
        'f1_macro': f1_macro,
        'confusion_matrix': cm
    }

# ---------- Feature Selection Strategies ----------
feature_selectors = {
    'None': None,
    'SelectKBest_f': SelectKBest(score_func=f_classif, k='all'),
    'SelectKBest_mi': SelectKBest(score_func=mutual_info_classif, k='all'),
    'RFE_ExtraTrees': RFE(estimator=ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1), n_features_to_select=int(X_train.shape[1]*0.6), step=0.1)
}

results = {}

# ---------- XGBoost Tuning ----------
if XGBClassifier is not None:
    # Base XGBoost estimator (no pipeline)
    xgb_base = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=(y_train==0).sum()/(y_train==1).sum()
    )
    # Parameter grid for the bare estimator
    param_grid_xgb_base = {
        'n_estimators': [200, 300, 400],
        'max_depth': [4, 6, 8, 10],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0]
    }
    # When wrapped in a Pipeline, prepend 'model__' to each key
    param_grid_xgb_pipe = {f'model__{k}': v for k, v in param_grid_xgb_base.items()}
    for sel_name, selector in feature_selectors.items():
        if selector is None:
            estimator = xgb_base
            param_grid = param_grid_xgb_base
        else:
            from sklearn.pipeline import Pipeline
            estimator = Pipeline([('select', selector), ('model', xgb_base)])
            param_grid = param_grid_xgb_pipe
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search = RandomizedSearchCV(estimator, param_distributions=param_grid, n_iter=10, cv=cv,
                                    scoring='f1', n_jobs=-1, random_state=42, verbose=0)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        metrics = compute_metrics(best, X_test, y_test)
        results[f'XGBoost_{sel_name}'] = {'best_params': search.best_params_, 'metrics': metrics}
        joblib.dump(best, MODEL_DIR / f'xgboost_{sel_name.lower()}.pkl')

# ---------- ExtraTrees Tuning ----------
et_base = ExtraTreesClassifier(random_state=42, n_jobs=-1)
param_grid_et = {
    'n_estimators': [200, 300, 400, 500],
    'max_depth': [None, 10, 20, 30, 40],
    'min_samples_split': [2,5,10],
    'min_samples_leaf': [1,2,4],
    'class_weight': ['balanced', None]
}
# Parameter grid for ExtraTrees when using a Pipeline (prefix with 'model__')
param_grid_et_pipe = {f'model__{k}': v for k, v in param_grid_et.items()}
for sel_name, selector in feature_selectors.items():
    if selector is None:
        pipe = et_base
        param_grid = param_grid_et
    else:
        from sklearn.pipeline import Pipeline
        pipe = Pipeline([('select', selector), ('model', et_base)])
        param_grid = param_grid_et_pipe
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(pipe, param_distributions=param_grid, n_iter=10, cv=cv,
                                scoring='f1', n_jobs=-1, random_state=42, verbose=0)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    metrics = compute_metrics(best, X_test, y_test)
    results[f'ExtraTrees_{sel_name}'] = {'best_params': search.best_params_, 'metrics': metrics}
    joblib.dump(best, MODEL_DIR / f'extra_trees_{sel_name.lower()}.pkl')

# ---------- Assemble Report ----------
report = {
    'data_quality': {
        'missing_values': missing_vals,
        'duplicate_rows': duplicate_rows,
        'class_distribution': class_dist,
        'target_leakage_detected': leakage
    },
    'results': results
}
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
with open(REPORTS_DIR / 'advanced_tuning_results.json', 'w') as f:
    json.dump(report, f, indent=2)

# Generate markdown report
md = ['# Advanced Model Tuning Report', '', '## Data Quality Checks',
      f"- Missing values: {missing_vals}",
      f"- Duplicate rows: {duplicate_rows}",
      f"- Class distribution (training): {class_dist}",
      f"- Target leakage detected in features: {leakage}", '', '## Model Tuning Results', '']
for name, info in results.items():
    md.append(f'### {name}')
    md.append('**Best hyper‑parameters:**')
    md.append('```json')
    md.append(json.dumps(info['best_params'], indent=2))
    md.append('```')
    met = info['metrics']
    md.append(f"- Accuracy: {met['accuracy']:.4f} ({met['accuracy']*100:.2f}%)")
    md.append(f"- ROC‑AUC: {met['roc_auc']:.4f}")
    md.append(f"- Delayed Precision: {met['precision_delayed']:.4f}")
    md.append(f"- Delayed Recall: {met['recall_delayed']:.4f}")
    md.append(f"- Delayed F1: {met['f1_delayed']:.4f}")
    md.append(f"- Macro Precision: {met['precision_macro']:.4f}")
    md.append(f"- Macro Recall: {met['recall_macro']:.4f}")
    md.append(f"- Macro F1: {met['f1_macro']:.4f}")
    tn, fp, fn, tp = met['confusion_matrix'][0][0], met['confusion_matrix'][0][1], met['confusion_matrix'][1][0], met['confusion_matrix'][1][1]
    md.append(f"- Confusion Matrix (TN, FP, FN, TP): {tn}, {fp}, {fn}, {tp}")
    md.append('')
md.append('---')
md.append('**Observations**')
md.append('- Look for configurations that push accuracy > 0.85 while retaining or improving delayed‑class F1.')
md.append('- All experiments used the same untouched test set; no data leakage was introduced.')
md.append('- SHAP pipelines remain compatible because feature columns are a subset of the original selected set.')
with open(REPORTS_DIR / 'ADVANCED_MODEL_TUNING_REPORT.md', 'w') as f:
    f.write('\n'.join(md))
print('Advanced tuning completed. Report saved at', REPORTS_DIR / 'ADVANCED_MODEL_TUNING_REPORT.md')
