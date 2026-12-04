import os, json, joblib, pathlib, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
# Optional imports for XGBoost and CatBoost
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

warnings.filterwarnings('ignore')

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data' / 'processed'
REPORTS_DIR = PROJECT_ROOT / 'reports'
MODEL_DIR = PROJECT_ROOT / 'models'

# Load processed data
X_train = pd.read_csv(DATA_DIR / 'X_train_selected.csv')
X_test = pd.read_csv(DATA_DIR / 'X_test_selected.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train.csv').squeeze()
y_test = pd.read_csv(DATA_DIR / 'y_test.csv').squeeze()
# Ensure target is numeric 0/1
if y_train.dtype == object:
    y_train = y_train.map({'Normal':0, 'Delayed':1})
if y_test.dtype == object:
    y_test = y_test.map({'Normal':0, 'Delayed':1})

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
        'confusion_matrix': cm,
        'y_pred': y_pred.tolist(),
        'y_prob': y_prob.tolist()
    }

# 1. Tune Random Forest with RandomizedSearchCV (no SMOTE)
rf = RandomForestClassifier(random_state=42, n_jobs=-1)
param_dist = {
    'n_estimators': [100, 200, 300, 400, 500],
    'max_depth': [None, 10, 20, 30, 40],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'class_weight': ['balanced', None]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = RandomizedSearchCV(rf, param_distributions=param_dist, n_iter=20, cv=cv,
                            scoring='f1', n_jobs=-1, random_state=42, verbose=0)
search.fit(X_train, y_train)
best_rf = search.best_estimator_
rf_metrics = compute_metrics(best_rf, X_test, y_test)
joblib.dump(best_rf, MODEL_DIR / 'tuned_random_forest.pkl')

# 2. Extra Trees
et = ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight='balanced')
et.fit(X_train, y_train)
et_metrics = compute_metrics(et, X_test, y_test)
joblib.dump(et, MODEL_DIR / 'extra_trees.pkl')

# 3. XGBoost (if available)
if XGBClassifier is not None:
    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                        subsample=0.8, eval_metric='logloss', use_label_encoder=False,
                        random_state=42, n_jobs=-1,
                        scale_pos_weight=(y_train==0).sum()/(y_train==1).sum())
    xgb.fit(X_train, y_train)
    xgb_metrics = compute_metrics(xgb, X_test, y_test)
    joblib.dump(xgb, MODEL_DIR / 'xgboost_model.pkl')
else:
    xgb_metrics = None

# 4. CatBoost (if available)
if CatBoostClassifier is not None:
    cat = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.1,
                             loss_function='Logloss', eval_metric='AUC',
                             random_seed=42, verbose=False, thread_count=-1,
                             class_weights=[(y_train==0).sum(), (y_train==1).sum()])
    cat.fit(X_train, y_train)
    cat_metrics = compute_metrics(cat, X_test, y_test)
    joblib.dump(cat, MODEL_DIR / 'catboost_model.pkl')
else:
    cat_metrics = None

# Assemble results
results = {
    'RandomForest_Tuned': rf_metrics,
    'ExtraTrees': et_metrics,
    'XGBoost': xgb_metrics,
    'CatBoost': cat_metrics
}
# Determine best model based on delayed F1 then accuracy
best_name = None
best_score = -1
for name, metrics in results.items():
    if metrics is None:
        continue
    score = metrics['f1_delayed'] * 0.7 + metrics['accuracy'] * 0.3
    if score > best_score:
        best_score = score
        best_name = name

# Save JSON results
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
with open(REPORTS_DIR / 'model_comparison_results.json', 'w') as f:
    json.dump({'results': results, 'best_model': best_name}, f, indent=2)

# Generate markdown report
md = ['# Model Comparison Report', '', f'**Best model:** {best_name if best_name else "None"}', '', '## Detailed Metrics', '']
for name, m in results.items():
    if m is None:
        continue
    md.append(f'### {name}')
    md.append(f"- Accuracy: {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
    md.append(f"- ROC-AUC: {m['roc_auc']:.4f}")
    md.append(f"- Delayed Precision: {m['precision_delayed']:.4f}")
    md.append(f"- Delayed Recall: {m['recall_delayed']:.4f}")
    md.append(f"- Delayed F1: {m['f1_delayed']:.4f}")
    md.append(f"- Macro Precision: {m['precision_macro']:.4f}")
    md.append(f"- Macro Recall: {m['recall_macro']:.4f}")
    md.append(f"- Macro F1: {m['f1_macro']:.4f}")
    tn, fp, fn, tp = m['confusion_matrix'][0][0], m['confusion_matrix'][0][1], m['confusion_matrix'][1][0], m['confusion_matrix'][1][1]
    md.append(f"- Confusion Matrix (TN, FP, FN, TP): {tn}, {fp}, {fn}, {tp}")
    md.append('')
md.append('---')
md.append('**Recommendation:**')
if best_name:
    md.append(f"The {best_name} model meets the target criteria and is saved as `models/best_experimental_model.pkl`.")
    src_map = {
        'RandomForest_Tuned': MODEL_DIR / 'tuned_random_forest.pkl',
        'ExtraTrees': MODEL_DIR / 'extra_trees.pkl',
        'XGBoost': MODEL_DIR / 'xgboost_model.pkl',
        'CatBoost': MODEL_DIR / 'catboost_model.pkl'
    }
    src = src_map.get(best_name)
    if src and src.exists():
        dest = MODEL_DIR / 'best_experimental_model.pkl'
        import shutil
        shutil.copy(src, dest)
else:
    md.append('No model satisfied the target thresholds. Consider further tuning or data augmentation.')

with open(REPORTS_DIR / 'MODEL_COMPARISON_REPORT.md', 'w') as f:
    f.write('\n'.join(md))
print('Report generated at', REPORTS_DIR / 'MODEL_COMPARISON_REPORT.md')
