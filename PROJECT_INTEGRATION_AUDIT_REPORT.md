# Project Integration Audit Report (Phase 1 — Read-Only Audit)

**Project:** Explainable AI for Child Development Prediction Using Random Forest and SHAP  
**Workspace Root:** `f:\Help by Praveen\Child_Development_AI`  
**Audit Date:** 2026-11-26  
**Scope:** Phase 1 Read-Only Audit for integrating the 7-stage end-to-end clinical workflow:  
1. Child Assessment → 2. Random Forest Prediction → 3. SHAP Explanation → 4. Developmental Concern Identification → 5. Specialist Review → 6. Specialist Recommendations → 7. Parent-Friendly Development Report.

> **Read-Only Guarantee:** No existing files, SQLite tables/records, trained models, preprocessing artifacts, routes, templates, or configurations were modified, migrated, or retrained during this audit.

---

## Executive Summary

**Is the 7-stage workflow supported today?** **Partially (4.5 of 7 stages exist; 2.5 stages require new implementation and wiring fixes).**

- **Strong Reusable Foundation:** Stages **1 (Child Assessment)**, **2 (Random Forest Prediction)**, and **4 (Developmental Concern Identification via domain analysis)** are substantially implemented, along with an automated **AI Therapy Recommender** (`utils/ai_therapy_recommender.py`), an **Admin Portal** (`/admin/*`), and a **ReportLab PDF generator** (`utils/helpers.py`).
- **Critical Integration Bugs Found in Existing Code:**
  1. `app.py:result()` and `app.py:report()` do not extract or pass `positive_factors` / `negative_factors` to `templates/result.html`, `templates/report.html`, or `generate_pdf_report()`, leaving SHAP risk/protective tables empty on those pages/PDFs.
  2. `templates/result.html` displays generic static waterfall images (`shap_waterfall_delayed.png` / `shap_waterfall_normal.png`) instead of the per-screening `individual_shap_<screening_id>.png` already generated in `handle_prediction_submission()`.
  3. `app.py:admin_prediction_details()` calls `predict_single(dict(screening), ...)`, where `get_assessment_details_admin()` returns `child_age` instead of `age`. `Config.validate_screening_age(None)` raises `ValueError`, which is caught and silenced, causing admin SHAP recomputation to fail silently and fall back to a nonexistent filename (`screening_<id>_shap_waterfall.png`).
  4. `app.py` sets `app.secret_key = Config.SECRET_KEY` but never calls `app.config.from_object(Config)`, so `SESSION_COOKIE_HTTPONLY` and `SESSION_COOKIE_SAMESITE` defined in `Config` are not applied.
  5. Admin-only sessions (`session["admin_id"]` without `session["user_id"]`) are blocked by `@login_required` on `/result/<id>`, `/therapy-recommendations/<id>`, and `/report/<id>`, breaking links from `admin/recommendations.html` and `admin/prediction_details.html`.
- **Major Missing Capabilities:** There is **no Specialist role or Specialist Review Portal**, **no specialist review/findings storage** at the assessment level, **no specialist-authored/edited recommendations**, and **no parent-friendly plain-language summary layer** for SHAP and developmental reports.

---

## Task 1: Project Structure & Component Inventory

> **Note:** A separate directory `f:\Help by Praveen\Child_Development_AI_Temporary_Prototype` exists in the parent workspace, but is not referenced or imported by `Child_Development_AI`. All findings below pertain to `f:\Help by Praveen\Child_Development_AI`.

### 1.1 Entry Point & Configuration
- **Flask Entry Point:** `app.py` (1,181 lines; initializes `app = Flask(__name__)`, calls `init_db()`, runs on `0.0.0.0:5000` with `debug=True`).
- **Configuration:** `config.py` (`Config` class: paths, `OPTIMAL_THRESHOLD = 0.33`, `DEFAULT_THRESHOLD = 0.50`, `MIN_SCREENING_AGE = 2.0`, `MAX_SCREENING_AGE = 12.0`, `validate_screening_age()`, `Q_ITEMS`, `Q_LABELS`, `ASSESSMENT_SCORES`, `MOTOR_SCORES`, `BEHAVIORAL_SCORES`).
- **Dependencies:** `requirements.txt` (`flask`, `numpy`, `pandas`, `scikit-learn`, `shap`, `matplotlib`, `seaborn`, `openpyxl`, `joblib`, `pytest`). *Gap:* `reportlab` is imported dynamically in `utils/helpers.py` but missing from `requirements.txt`.

### 1.2 Backend Modules
- **Database Layer:** `database/database.py` (1,023 lines; SQLite helper functions for users, children, screenings, admins, recommendations, and screening drafts).
- **ML Training, Evaluation & Inference:**
  - `models/train_model.py` — Trains `RandomForestClassifier` on `X_train_selected.csv`.
  - `models/evaluate_model.py` — Computes metrics, 5-fold CV, confusion matrix, ROC/PR curves, Youden's J optimal threshold (`0.33`).
  - `models/predict.py` — Loads model/features/SHAP summary and runs `build_feature_vector()` + `predict_single()`.
  - Model Artifacts: `models/random_forest_model.pkl` (8,230,953 bytes), `models/model_metadata.json`, `models/preprocessing_pipeline.pkl` (8,233 bytes), `models/extra_trees_*.pkl` (experimental), `models/scaler.pkl` (0 bytes / empty unused artifact).
- **Explainability (SHAP):**
  - `explainability/shap_explainer.py` (`ChildDevelopmentSHAPExplainer` — offline `TreeExplainer` with 100 background training samples).
  - `explainability/shap_plots.py` (global summary, beeswarm, bar, feature importance, sample waterfall plots).
  - `explainability/run_shap.py` (offline runner + additivity validation).
  - Artifacts: `data/processed/shap_values.npy`, `data/processed/shap_summary.json`, `reports/shap_feature_importance.csv`, `reports/shap_explanation_report.txt`.
- **Dataset & Preprocessing:**
  - Raw Data: `data/raw/child_development_screening_therapy_dataset_5000.xlsx` (and `(1).xlsx`).
  - Preprocessing Scripts: `preprocessing/clean_data.py`, `handle_missing_values.py`, `encode_data.py`, `feature_selection.py`, `run_preprocessing.py`, `run_feature_selection.py`.
  - Processed Artifacts: `data/processed/{cleaned_dataset.csv, encoded_dataset.csv, X_train.csv, X_test.csv, X_train_selected.csv, X_test_selected.csv, y_train.csv, y_test.csv, selected_features.json, feature_mapping.json, preprocessing_summary.txt}`.
- **Domain Analysis, Therapy & PDF Utilities:**
  - `utils/developmental_domain_analysis.py` (`analyze_child_developmental_domains()`, `DOMAIN_DEFINITIONS`).
  - `utils/ai_therapy_recommender.py` (`generate_ai_therapy_recommendations()`, `THERAPY_KNOWLEDGE_BASE`).
  - `utils/helpers.py` (`generate_pdf_report()`, `NumberedCanvas` via ReportLab).
- **Operational Scripts:** `scripts/create_admin.py`, `audit_dataset.py`, `check_db.py`, `cleanup_test_data.py`, `verify_final_admin_parent_data.py`, `advanced_tuning.py`, `model_experiments.py`.

### 1.3 Templates & Frontend Assets
- **Parent/Public Templates (`templates/`):** `base.html`, `index.html`, `register.html`, `login.html`, `dashboard.html`, `profile.html`, `child_details.html`, `questionnaire.html`, `components/rating_component.html`, `result.html`, `therapy_recommendations.html`, `report.html`.
- **Admin Templates (`templates/admin/`):** `base.html`, `login.html`, `dashboard.html`, `parents.html`, `parent_detail.html`, `children.html`, `child_detail.html`, `assessments.html`, `prediction_details.html`, `recommendations.html`.
- **CSS & JS (`static/`):** `static/css/style.css`, `static/css/admin.css`, `static/js/questionnaire.js`, `static/js/validation.js` (with Bootstrap 5.3.0, FontAwesome 6.4.0, Chart.js 4.4.0 via CDN).
- **Generated Visuals & Reports:** `static/plots/*.png` (global EDA/ROC/SHAP plots + `individual_shap_<id>.png`), `reports/generated_reports/*.pdf`.

### 1.4 Authentication & Core Domain Modules Mapping
- **Parent Auth:** `app.py` (`/register`, `/login`, `/logout`, `/profile`, `login_required`, `current_user`) + `database.py` (`create_user`, `authenticate_user`, `get_user_by_id`, `hash_password`, `check_password`).
- **Admin Auth:** `app.py` (`/admin/login`, `/admin/logout`, `admin_required`, `current_admin`) + `database.py` (`create_admin`, `authenticate_admin`, `get_admin_by_id`).
- **Child Profile:** `app.py` (`/child-details`, `/child/add`, `/child/<id>`, `/child/<id>/edit`, `/child/<id>/delete`) + `templates/child_details.html` + `database.py` (`add_child`, `get_children_by_user`, `get_child_by_id`, `update_child`, `delete_child`).
- **Questionnaire:** `app.py` (`/questionnaire`, `/questionnaire/<id>`, `/questionnaire/<id>/step/<step>`, `/predict`, `_validate_questionnaire_step`, `_validate_score_fields`) + `templates/questionnaire.html` + `templates/components/rating_component.html` + `static/js/questionnaire.js` + `database.py` (`get_screening_draft`, `upsert_screening_draft`, `delete_screening_draft`).

---

## Task 2: ML, Preprocessing, SHAP & Persistence Verification

### 2.1 Exact Functions & Execution Flow
1. **Model Loading:** `models/predict.py:_load_artifacts()` lazily loads and caches `models/random_forest_model.pkl`, `data/processed/selected_features.json`, `data/processed/shap_summary.json`, and initializes `shap.TreeExplainer(_model)`.
2. **Offline Preprocessing & Feature Selection:**
   - `preprocessing/run_preprocessing.py:run_preprocessing_pipeline()` loads raw Excel data, excludes 4 downstream therapy columns (`Occupational_Therapy_Screening`, `Behavioral_Therapy_Screening`, `Group_Therapy_Screening`, `Physiotherapy_Screening`), performs a 70/30 stratified split (`random_state=42`), fits `MissingValueHandler` (median/mode) and `CategoricalEncoder` (binary + OneHotEncoder = 61 features) strictly on `X_train`, and persists `models/preprocessing_pipeline.pkl`.
   - `preprocessing/run_feature_selection.py` fits `FeatureSelector(top_n=37)` using composite RF MDI + Mutual Information + Pearson correlation ranking, keeping 37 features and dropping 24 noisy/one-hot columns (`Ethnicity_*`, `Country_of_Residence_*`, `Who_Completed_Test_*`, `Born_with_Jaundice`, `Screening_Method_Type`).
3. **Live Feature Preparation:** `app.py:handle_prediction_submission()` collects `q1..q10`, computes `screening_score = sum(q_vals.values())`, reads 22 continuous scores (7 cognitive/speech, 8 motor, 7 behavioral), encodes `gender_encoded = 1 if child["gender"].lower() == "male" else 0`, validates `age` via `Config.validate_screening_age()`, and merges into `form_data`. `models/predict.py:build_feature_vector(form_data)` maps these into a 1-row `pd.DataFrame` ordered by `selected_features.json`.
4. **Prediction:** `models/predict.py:predict_single()` calls `model.predict_proba(X)[0]`, classifies `"Delayed"` if `prob_delayed >= threshold` else `"Normal"` (supporting `0.50` or `0.33`).
5. **SHAP Explanation:** `predict_single()` evaluates `explainer(X)`, slices class 1 (`explanation[:, :, 1]`), extracts top 5 positive (`shap_value > 0`) and top 5 negative (`shap_value < 0`) features, and renders `static/plots/individual_shap_latest.png` (copied by `app.py` to `static/plots/individual_shap_<screening_id>.png`).
6. **Storage:** `app.py` saves inputs, prediction, probabilities, `threshold_used`, and `top_features` JSON via `database.py:save_screening()`, and saves ranked therapy suggestions via `database.py:save_recommendations()`.

### 2.2 Feature & Preprocessing Consistency Verification
- **Verified Consistent:**
  - Read-only inspection of `models/random_forest_model.pkl` confirmed `n_features_in_ == 37` and `list(model.feature_names_in_) == selected_features.json["selected_features"]` (`True`).
  - `Gender` encoding (`Female -> 0`, `Male -> 1`) matches across `encode_data.py`, `feature_mapping.json`, `X_train_selected.csv`, and `app.py:685`.
  - Age bounds `[2.0, 12.0]` match `X_train_selected.csv` (`Age` min `2`, max `12`) and `Config.validate_screening_age()`.
  - `Screening_Score` equals `sum(Q1..Q10)` in both `clean_data.py` validation and `app.py:648`.
- **Inconsistencies / Anomalies Found:**
  - `models/preprocessing_pipeline.pkl` is **not** used at inference time (live inference relies on `build_feature_vector()` in `models/predict.py`, which defaults omitted keys to `0.0`).
  - `models/scaler.pkl` is **0 bytes** (unusable/unused; Random Forest does not require scaling).
  - Direct POST to `/predict` (`app.py:623`) validates steps `(1, 2, 3, 4)` but omits Step `5` (`threshold` validation).
  - Offline SHAP (`explainability/shap_explainer.py`) uses interventional `TreeExplainer` with 100 training background samples (`expected_value_delayed = 0.3171`), whereas live `predict.py` uses path-dependent `TreeExplainer(_model)` without background data.
  - `screenings.top_features` in SQLite contains inconsistent legacy/current JSON formats (some rows store a flat list of positive+negative dicts, one row `id=182` stores `{"positive": [...]}`, some older rows store `None`).
  - Model overfitting & sensitivity metrics (`models/model_metadata.json`, `reports/model_evaluation_full.txt`): `train_accuracy = 0.9986` vs `test_accuracy = 0.8060`, `test_roc_auc = 0.8115`, `test_f1_delayed = 0.5432` (at 0.50 threshold).

---

## Task 3: Seven-Stage Workflow Audit

### Stage 1: Child Assessment
- **Exists:** Child profile CRUD (`app.py`, `templates/child_details.html`), age validation (2–12 yrs), 5-step sequential wizard (`questionnaire.html`, `rating_component.html`, `questionnaire.js`), draft save/resume (`screening_drafts`), server-side validation (`_validate_questionnaire_step`).
- **Works:** End-to-end parent screening submission for 10 binary items + 22 integer scores (1–10) + PDD/prior screening + threshold.
- **Missing:** CSRF token enforcement (`questionnaire.html` renders empty `{{ csrf_token }}`), Step 5 validation on direct `/predict`, optional specialist/clinician-administered assessment workflow or structured observation notes per screening.

### Stage 2: Random Forest Prediction
- **Exists:** `RandomForestClassifier` (`random_forest_model.pkl`), `predict_single()`, threshold toggle (`0.50` / `0.33`), DB storage (`screenings`), UI display (`result.html`, `report.html`, `admin/prediction_details.html`).
- **Works:** Produces deterministic class prediction (`Normal`/`Delayed`) and calibrated tree vote probabilities.
- **Missing:** Validation on `/predict` threshold input; cleanup/removal of 0-byte `scaler.pkl`; optional confidence band / screening triage categorization (e.g., Low / Moderate / High Risk) for specialist queue prioritization.

### Stage 3: SHAP Explanation
- **Exists:** Global SHAP (`explainability/*.py`, `shap_summary.json`, global PNGs) and local SHAP (`predict.py` generating `positive_contributions`, `negative_contributions`, `individual_shap_<id>.png`).
- **Works:** Computes local Shapley values on submission and stores `top_features` JSON + per-screening PNG.
- **Missing / Broken:**
  - `app.py:result()` never passes `positive_factors` / `negative_factors` to `result.html`, and `result.html` shows static sample plots (`shap_waterfall_delayed.png` / `shap_waterfall_normal.png`) instead of `individual_shap_<id>.png`.
  - `app.py:report()` never passes `positive_factors` / `negative_factors` to `report.html` or `positive_contributions` / `negative_contributions` to `generate_pdf_report()`.
  - `app.py:admin_prediction_details()` passes `dict(screening)` (which has `child_age`, not `age`) to `predict_single()`, triggering a caught `ValueError` so admin SHAP factor tables render empty and the image falls back away from `individual_shap_<id>.png`.
  - No parent-friendly natural-language translation of SHAP drivers.

### Stage 4: Developmental Concern Identification
- **Exists:** `utils/developmental_domain_analysis.py:analyze_child_developmental_domains()`.
- **Domain Mapping & Valid Score Check:**
  - Maps **32** of the 37 features across 5 domains:
    1. `speech_and_communication`: `q2, q5, q8, q9, q10` + `comprehension_score, vocabulary_score, listening_skill_score, expression_score, speech_clarity_score`
    2. `fine_motor_skills`: `fine_motor_skills_score, hand_eye_coordination_score, coordination_score`
    3. `gross_motor_skills`: `gross_motor_skills_score, balance_score, mobility_score, muscle_strength_score`
    4. `social_interaction`: `q1, q4, q7` + `social_interaction_score, peer_interaction_score, group_participation_score, cooperation_score`
    5. `sensory_and_daily_living`: `q3, q6` + `daily_living_skills_score, sensory_processing_score, attention_span_score, behavioral_regulation_score, emotional_control_score, repetitive_behavior_score` (inverted via `11.0 - bounded_val`)
  - Valid scores: `q1..q10` in `{0, 1}` (scaled to `1.0` or `10.0`), continuous scores clamped to `[1, 10]`. Missing/unparseable values are skipped (`"Insufficient Data"` if none valid).
  - Concern thresholds: item-level `val == 0` (`high`) or `effective_val < 5.0` (`moderate` `<5.0`, `significant` `<4.0`); domain-level `>=7.0 & 0 concerns` (`typical`), `>=5.5 & <=1 concern` (`mild`), `>=4.0` (`moderate`), `<4.0` (`significant`).
- **Missing:**
  - Concerns are **not persisted in SQLite** (computed on the fly only), preventing admin/specialist filtering or historical concern tracking.
  - `admin/prediction_details.html` does not render `domain_analysis` at all.
  - `result.html` only displays compact domain score badges, hiding specific item-level concerns/strengths.
  - `ai_therapy_recommender.py` merges `sensory_and_daily_living` into `Occupational Therapy` tagged with `domain_key="fine_motor_skills"` and uses `fine_motor_domain.get("status")` even when only sensory needs exist.

### Stage 5: Specialist Review
- **Exists:** Admin portal (`/admin/*`) with read-only assessment/SHAP inspection and a per-recommendation status toggle (`Pending Review` / `Approved`) in `admin/recommendations.html` + `update_recommendation_review_status()`.
- **Missing (Major Gap):**
  - No **Specialist user role**, registration/provisioning, or dedicated **Specialist Review Portal** (separate from system Admin).
  - No **assessment-level review record** (review status, clinical verification/override of AI risk, specialist observations/findings, `reviewed_by`, `reviewed_at`, `published_to_parent` flag).
  - No structured **Specialist Findings** UI for either the specialist to write or the parent to read.
  - `admin/recommendations.html` has no `Flagged` or `Needs Revision` workflow or review comment box.

### Stage 6: Specialist Recommendations
- **Exists:** Automated `utils/ai_therapy_recommender.py` generating ranked AI recommendations stored in `recommendations` table (`therapy_category`, `recommendation_reason`, `developmental_domain`, `recommendation_rank`, `expected_goals`, `professional_to_consult`, `suggested_next_steps`, `professional_review_status`), displayed in `therapy_recommendations.html` and `admin/recommendations.html`.
- **Works:** Generates and persists structured AI therapy plans based on domain deficits, SHAP weights, child age, and prior history.
- **Missing:**
  - Specialists cannot **create custom recommendations**, **edit** AI goals/next steps/rationale, **reorder priority ranks**, **approve/reject/flag with rationale**, or **add parent home-activity guidance**.
  - `recommendations` table lacks `source` (`'ai'` vs `'specialist'`), `specialist_id`, `specialist_notes`, `is_approved_for_parent`, `updated_at`.
  - `save_recommendations()` deletes and recreates all rows for an `assessment_id`, risking accidental loss of specialist edits/reviews if triggered again.

### Stage 7: Parent-Friendly Development Report
- **Exists:** Printable HTML (`templates/report.html`) and ReportLab PDF (`utils/helpers.py:generate_pdf_report()`), saved to `reports/generated_reports/`.
- **Verified PDF Contents Currently:** Report ID/Date, Parent & Child info, AI Prediction & Probabilities + Threshold + Screening Score, 12 domain scores table, SHAP plot image (prefers `individual_shap_<id>.png`), SHAP Risk/Protective table (currently empty when called from `app.py`), 1-line domain summary, top 5 AI therapy recommendations table, clinical disclaimers, running headers/footers/page numbers.
- **Missing:**
  - **Parent-Friendly Language:** Uses technical ML/clinical terminology (`SHAP Attribution Analysis`, `Decision Threshold`, `Youden's J`, raw feature identifiers like `Comprehension_Score`, raw Shapley decimals) without plain-language explanations ("What this means for your child" / "Everyday strengths & areas to support").
  - **Report Parity & Completeness:** `report.html` lacks domain analysis, therapy recommendations, and the SHAP waterfall chart; PDF lacks `Q1–Q10` summary, remaining 10 of 22 domain scores, SHAP factor table data (due to `app.py` omission), and all **Specialist Review / Specialist Findings / Specialist-Approved Recommendations**.
  - **Storage Hygiene:** Repeated PDF downloads create duplicate timestamped files in `reports/generated_reports/`.

---

## Task 4: Seven-Stage Integration Mapping Table

| Workflow Stage | Existing Files (Verified) | Existing Functionality | Missing Functionality | Files That May Need Modification | Proposed New Files |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Child Assessment** | `app.py`, `config.py`, `database/database.py`, `templates/child_details.html`, `templates/questionnaire.html`, `templates/components/rating_component.html`, `static/js/questionnaire.js` | Child CRUD (age 2–12 validation), 5-step wizard (Q1–Q10 + 22 scores + clinical history + threshold), draft save/resume in `screening_drafts`. | CSRF token generation/validation, Step 5 validation on `/predict`, optional assessment-level parent/clinician observation notes. | `app.py`, `config.py`, `templates/questionnaire.html`, `database/database.py` | None required (optional `utils/security.py` for CSRF helpers). |
| **2. Random Forest Prediction** | `models/predict.py`, `models/train_model.py`, `models/evaluate_model.py`, `models/random_forest_model.pkl`, `models/model_metadata.json`, `app.py` | 37-feature vector builder, `RandomForestClassifier` inference, `0.50` / `0.33` threshold classification, DB persistence in `screenings`. | Threshold validation on `/predict`, risk-tier badge (`Low`/`Moderate`/`Elevated`) for triage, cleanup of 0-byte `scaler.pkl`. | `app.py`, `models/predict.py` | None required. |
| **3. SHAP Explanation** | `models/predict.py`, `explainability/{shap_explainer.py, shap_plots.py, run_shap.py}`, `templates/result.html`, `templates/admin/prediction_details.html`, `static/plots/individual_shap_*.png` | Global SHAP summaries + per-screening `TreeExplainer` waterfall PNG & top +/- contributions stored in `top_features`. | `result.html` & `report.html` not receiving `positive_factors`/`negative_factors`; `result.html` showing static waterfall PNG; `admin_prediction_details()` failing due to `child_age` vs `age` mismatch; plain-language SHAP labels. | `app.py`, `models/predict.py`, `templates/result.html`, `templates/admin/prediction_details.html` | `utils/plain_language.py` (human-friendly SHAP & feature label mapper). |
| **4. Developmental Concern Identification** | `utils/developmental_domain_analysis.py`, `app.py`, `templates/result.html`, `templates/therapy_recommendations.html` | Computes 5-domain scores (1–10), item-level concerns/strengths, severity levels (`typical`, `mild`, `moderate`, `significant`, `insufficient`), `highest_concern_domain`. | Persisting concern summary/domain scores in SQLite; displaying full concern/strength breakdown in `result.html` and `admin/prediction_details.html`; separating sensory vs fine-motor concern attribution cleanly. | `utils/developmental_domain_analysis.py`, `database/database.py`, `app.py`, `templates/result.html`, `templates/admin/prediction_details.html` | Optional `assessment_concerns` table (or JSON column on `screenings`) via migration script. |
| **5. Specialist Review** | `app.py` (`/admin/*`), `database/database.py`, `templates/admin/{assessments.html, prediction_details.html, recommendations.html}` | Admin read-only inspection of assessments and per-recommendation `Pending Review`/`Approved` toggle. | Dedicated Specialist role & login/portal, assessment-level review workflow (`Pending Review` -> `Reviewed`/`Follow-Up Needed`), specialist clinical findings/notes, AI agreement/override status, visibility controls before publishing to parents. | `app.py`, `database/database.py`, `templates/base.html`, `templates/admin/base.html`, `templates/admin/assessments.html` | `templates/specialist/{base.html, login.html, dashboard.html, queue.html, review_assessment.html}`, `static/css/specialist.css` (or shared clinical CSS), `scripts/create_specialist.py`. |
| **6. Specialist Recommendations** | `utils/ai_therapy_recommender.py`, `database/database.py` (`recommendations`), `app.py`, `templates/therapy_recommendations.html`, `templates/admin/recommendations.html` | Automated ranked AI recommendations (7 modalities) stored in `recommendations` and displayed to parents/admins. | Specialist ability to edit AI recommendations, add custom specialist recommendations, set status (`Approved`, `Modified`, `Rejected`, `Flagged`), record clinical rationale/home tips, and preserve edits against AI overwrite. | `database/database.py`, `app.py`, `utils/ai_therapy_recommender.py`, `templates/therapy_recommendations.html`, `templates/admin/recommendations.html` | Integrated into `templates/specialist/review_assessment.html` (and optionally `specialist_routes.py` Blueprint). |
| **7. Parent-Friendly Development Report** | `utils/helpers.py` (`generate_pdf_report`), `templates/report.html`, `app.py` (`/report/<id>`), `requirements.txt` | HTML printable report and ReportLab PDF with demographics, RF outcome, 12 domain scores, fallback SHAP plot, AI recommendations (PDF only), and disclaimers. | Plain-language parent narrative & actionable home summary; passing SHAP +/- factors to HTML & PDF; parity between `report.html` and PDF (domain analysis, specialist findings, approved recommendations, waterfall plot); `reportlab` in `requirements.txt`. | `utils/helpers.py`, `templates/report.html`, `app.py`, `requirements.txt` | `utils/plain_language.py` (shared parent-friendly translator for web + PDF). |

---

## Task 5: Read-Only SQLite Schema & Recommendations

**Database Path:** `f:\Help by Praveen\Child_Development_AI\database\child_development.db`  
**Inspection Method:** Read-only URI (`?mode=ro`).

### 5.1 Current Schema & Row Counts
| Table | Rows | Columns & Relationships |
| :--- | :--- | :--- |
| `users` | 11 | `id` PK, `name`, `email` UNIQUE, `password_hash`, `role` (`'parent'`), `created_at`, `account_type` (`'genuine'`=3, `'test'`=8). |
| `children` | 79 | `id` PK, `user_id` FK→`users(id) ON DELETE CASCADE`, `name`, `age` (observed `2.0`–`10.0`), `gender`, `dob`, `notes`, `created_at`. |
| `screenings` | 79 | `id` PK, `child_id` FK→`children(id) ON DELETE CASCADE`, `user_id` FK→`users(id)` (no cascade), `q1..q10`, `screening_score`, 22 domain scores, `family_member_with_pdd`, `previous_screening`, `gender_encoded`, `prediction`, `probability_delayed`, `probability_normal`, `threshold_used`, `top_features` (JSON), `screened_at`. |
| `admins` | 2 | `admin_id` PK, `username` UNIQUE, `password_hash`, `role` (`'admin'`), `created_at`, `account_type` (`'genuine'`=1, `'test'`=1). |
| `recommendations` | 123 | `recommendation_id` PK, `child_id` FK→`children(id) ON DELETE CASCADE`, `assessment_id` FK→`screenings(id) ON DELETE CASCADE`, `therapy_category`, `recommendation_reason`, `developmental_domain`, `recommendation_rank`, `expected_goals` (JSON), `professional_to_consult`, `suggested_next_steps` (JSON), `professional_review_status` (all 123 currently `'Pending Review'`), `created_at`. |
| `screening_drafts` | 1 | `id` PK, `user_id` FK→`users(id) ON DELETE CASCADE`, `child_id` FK→`children(id) ON DELETE CASCADE`, `current_step`, `highest_unlocked_step`, `completed_steps` (JSON), `responses_json` (JSON), `updated_at`, `UNIQUE(user_id, child_id)`. |

### 5.2 Recommended Schema Additions (Only If Approved in Phase 2)
*Do not apply in Phase 1.* To support Stages 4–7 cleanly without breaking existing queries:
1. **New table `specialists`** (or add `specialty`, `license_number`, `is_active` and support `role = 'specialist'` cleanly—a dedicated `specialists` table or `staff_users` separation is cleanest and avoids mixing parent accounts with clinical staff).
2. **New table `specialist_reviews`:**
   - `id` PK, `screening_id` FK→`screenings(id) ON DELETE CASCADE` (UNIQUE for 1:1 latest review or 1:N audit trail), `specialist_id` FK→`specialists(id)`, `review_status` (`'Pending Review'`, `'In Review'`, `'Reviewed'`, `'Follow-Up Required'`), `clinical_agreement` (`'Confirmed'`, `'Modified'`, `'Deferred'`), `validated_risk_level`, `clinical_findings` (TEXT), `parent_summary_notes` (TEXT), `internal_notes` (TEXT — never shown to parents), `is_published_to_parent` (INTEGER DEFAULT 0), `reviewed_at`, `updated_at`.
3. **Optional `screenings` column / `developmental_concerns` table:**
   - Store serialized `domain_analysis_json` (or normalized `screening_concerns` rows: `screening_id`, `domain_key`, `domain_score`, `severity_level`, `concerns_json`) so Stages 4 and 5 can filter/sort cases by domain concern without recomputing every row in Python.
4. **Extend `recommendations` table (backward-compatible `ALTER TABLE`):**
   - Add `source TEXT DEFAULT 'ai'` (`'ai'` / `'specialist'`), `reviewed_by_specialist_id INTEGER`, `specialist_notes TEXT`, `updated_at TEXT`.

---

## Task 6: Security, Authorization & Sensitive Data Audit

| Area | Current State (Verified) | Risk / Finding | Recommendation |
| :--- | :--- | :--- | :--- |
| **Parent Ownership** | `get_child_by_id(child_id, session["user_id"])` and `screening["user_id"] == session.get("user_id")` enforced on child CRUD, questionnaire, result, therapy, and report routes. | **Strong** for parent-to-parent isolation (IDOR checks present in `test_pdf_report.py` & `test_end_to_end.py`). | Keep ownership checks; also ensure `static/plots/individual_shap_<id>.png` is served via an authenticated Flask route rather than public `/static/plots/` so screening plots cannot be enumerated. |
| **Admin Authorization** | `@admin_required` checks `session["admin_id"]` and `session["admin_role"] == "admin"`. | **Broken cross-portal access & inconsistency:** `/result/<id>`, `/therapy-recommendations/<id>`, and `/report/<id>` use `@login_required` (requires `user_id`), blocking logged-in admins who don't have a parent session. Also `/admin/recommendations*` checks session manually instead of `@admin_required`. | Create a combined `@login_or_staff_required` decorator for shared view/report routes, and apply `@admin_required` uniformly. |
| **Specialist Authorization** | **Not implemented.** | No `specialist` role, login, case assignment, or RBAC boundary between Admin (platform governance) and Specialist (clinical review). | Implement `@specialist_required`, explicit role separation (Admin manages accounts/analytics; Specialist reviews clinical assessments/recommendations), and optionally case-assignment checks. |
| **Specialist Findings Protection** | **Not implemented.** | Once added, clinical draft/internal notes could leak to parents if rendered indiscriminately in `result.html` or `report.html`. | Separate `internal_notes` (specialist/admin only) from `parent_summary_notes` gated by `is_published_to_parent = 1`; never expose specialist edit/status endpoints to parent sessions. |
| **Session & Cookie Security** | `Config` defines `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = "Lax"`, and fallback `SECRET_KEY`. | **`app.py` never calls `app.config.from_object(Config)`**, so cookie security flags are NOT active! Hardcoded `SECRET_KEY` fallback is insecure in production. | Call `app.config.from_object(Config)` in `app.py`, require `SECRET_KEY` via environment variable in non-dev mode, and set `debug=False` outside local dev. |
| **CSRF Protection** | `questionnaire.html` renders `{{ csrf_token }}` (undefined), and tests set `WTF_CSRF_ENABLED = False`, but Flask-WTF is not installed or initialized. | All state-changing POST routes (`/child/<id>/delete`, `/questionnaire/...`, `/admin/recommendations/.../status`) lack CSRF verification. | Add CSRF protection (e.g., `Flask-WTF` `CSRFProtect(app)`) across all forms/POST endpoints. |
| **Password Hashing** | `database.py` uses salted single-round `hashlib.sha256`. | Functional for an academic project, but weaker against brute-force than `werkzeug.security` PBKDF2/scrypt or `argon2`. | Upgrade `hash_password()` / `check_password()` with backward-compatible verification if production hardening is desired. |
| **Test vs Genuine Isolation** | `users.account_type` (`'genuine'` vs `'test'`) isolates `@example.com` / `@test.com` from Admin stats by default. | Works well in Admin queries; must be preserved in Specialist queues so test fixtures do not clutter genuine clinical reviews. | Apply `u.account_type = 'genuine'` filtering (with optional `include_test` toggle) to Specialist queues as well. |

---

## Task 7: Integration Risks, Compatibility & Safest Implementation Order

### 7.1 Verification Boundaries (Not Executed / Not Modified in Phase 1)
- `notebooks/01_*.ipynb` through `06_*.ipynb`, `scripts/advanced_tuning.py`, `scripts/model_experiments.py`, and `Child_Development_AI_Temporary_Prototype/` were not inspected in full or executed.
- The existing `pytest`/`unittest` suite (`tests/*.py`) was inspected read-only and **not executed** to avoid mutating `database/child_development.db` or generated plot/PDF artifacts during Phase 1.

### 7.2 Key Risks & Compatibility Concerns
1. **Breaking Existing Tests:** `tests/test_admin.py`, `tests/test_ai_therapy_recommender.py`, `tests/test_pdf_report.py`, `tests/test_multi_step_questionnaire.py`, and `tests/test_end_to_end.py` expect existing routes (`/result/<id>`, `/report/<id>`, `/admin/*`, `/therapy-recommendations/<id>`) and PDF title `"Child Development Assessment Report"` to keep working. All new specialist/report features must be additive and backward-compatible.
2. **Overwriting Specialist Edits:** Currently `save_recommendations()` runs `DELETE FROM recommendations WHERE assessment_id = ?`. If `/result/<id>` or `/therapy-recommendations/<id>` regenerates recommendations, it must never overwrite specialist-reviewed or specialist-authored recommendations.
3. **Mixed `top_features` Formats in SQLite:** Existing rows in `screenings` have `list` format, `{"positive": [...]}` dict format, or `None`. Helper parsing in `app.py` must normalize all three safely.
4. **PDF/Plot File Accumulation & Missing Dependency:** `reportlab` must be added to `requirements.txt`; SHAP waterfall plots (`individual_shap_<id>.png`) should be served securely and cleaned/reused cleanly.

### 7.3 Recommended First Files to Modify & Safest Implementation Order (Phase 2 Roadmap)

1. **Step 1 — Fix Core Bugs & Config (Zero Schema Risk):**
   - `app.py`: Load `app.config.from_object(Config)`; normalize `top_features` into `positive_factors` / `negative_factors` in `result()` and `report()`, and pass them to `result.html`, `report.html`, and `generate_pdf_report()`; fix `admin_prediction_details()` to inject `"age": screening["child_age"]` before calling `predict_single()` and look up `individual_shap_<id>.png`; allow authenticated admins on `/result/<id>`, `/therapy-recommendations/<id>`, `/report/<id>`; add Step 5 validation on `/predict`.
   - `templates/result.html`: Display `individual_shap_<screening.id>.png` (with fallback to static class waterfall plot) and detailed `domain_analysis` concerns/strengths.
   - `requirements.txt`: Add `reportlab>=4.0.0`.
2. **Step 2 — Database Schema Additions (Additive, Backward-Compatible):**
   - `database/database.py`: Add `specialists`, `specialist_reviews`, and additive `ALTER TABLE recommendations` columns (`source`, `reviewed_by_specialist_id`, `specialist_notes`, `updated_at`), plus optional `domain_analysis_json` on `screenings`; guard `save_recommendations()` against deleting reviewed rows.
3. **Step 3 — Specialist Portal & Review/Recommendation Workflow (Stages 5 & 6):**
   - Create `scripts/create_specialist.py` and `templates/specialist/*` (or Blueprint `specialist_routes.py`) with `@specialist_required`.
   - Implement case queue (filtering genuine accounts, prioritized by `Delayed` status / concern severity), assessment + SHAP + domain concern viewer, clinical review form (`review_status`, `clinical_agreement`, `clinical_findings`, `parent_summary_notes`, `internal_notes`, `is_published_to_parent`), and recommendation editor (approve, modify goals/steps, add custom specialist recommendation, flag/reject).
   - Update `templates/result.html` and `templates/therapy_recommendations.html` to display published specialist findings & verified recommendation badges to parents.
4. **Step 4 — Plain-Language Layer & Parent-Friendly Report (Stages 4 & 7):**
   - Create `utils/plain_language.py` to translate technical feature names (`Comprehension_Score`, `Q1..Q10`, SHAP impacts) into parent-friendly explanations.
   - Update `templates/report.html` and `utils/helpers.py:generate_pdf_report()` for full parity: plain-language summary, all 5 domain analyses + scores, SHAP risk/protective factors + waterfall visual, specialist review status & published findings, approved/custom recommendations, and non-diagnostic clinical disclaimers.
5. **Step 5 — Security Hardening & Verification Tests:**
   - Serve `individual_shap_<id>.png` via an authenticated route; add CSRF protection (`Flask-WTF` or token validation); update `tests/` with unit and integration tests covering specialist RBAC, findings visibility protection, SHAP bug fixes, recommendation preservation, and parent-friendly PDF generation.

---

## Conclusion
Your codebase already has a working **5-step Child Assessment**, **37-feature Random Forest model**, **live SHAP TreeExplainer**, **5-domain Concern Analyzer**, **AI Therapy Recommender**, **Admin Console**, and **ReportLab PDF generator**. Fixing the identified SHAP/admin wiring bugs, adding the additive **Specialist Review & Recommendation** layer (`specialists`, `specialist_reviews`, `recommendations` extensions), and introducing a **plain-language parent report layer** will cleanly complete all 7 stages while preserving your existing Random Forest model and passing tests.

**Audit complete — awaiting your approval before starting Phase 2.**
