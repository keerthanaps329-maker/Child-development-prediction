# AI Integration Technical Audit Report

**Project:** Explainable AI for Child Development Prediction Using Random Forest and SHAP  
**Audit Date:** 2026-11-25  
**Audit Mode:** Read-only inspection & synthetic fixture verification (no model retraining, no database mutations)

---

## 1. Modules Inspected
- Random Forest Training & Inference (`models/`)
- SHAP Explainability (`explainability/`, `models/predict.py`)
- Developmental Domain Analysis (`utils/developmental_domain_analysis.py`)
- AI Therapy Recommendation Engine (`utils/ai_therapy_recommender.py`)
- Flask Web Application & Security (`app.py`, `templates/`)
- SQLite Persistence Layer (`database/database.py`, `database/child_development.db`)
- PDF Report Generation (`utils/helpers.py`)
- Automated Test Suite (`tests/`)

---

## 2. Files Inspected
- `models/train_model.py`, `models/predict.py`, `models/model_metadata.json`, `models/random_forest_model.pkl`
- `data/processed/selected_features.json`
- `explainability/shap_explainer.py`
- `utils/developmental_domain_analysis.py`
- `utils/ai_therapy_recommender.py`
- `app.py`, `templates/questionnaire.html`, `templates/result.html`, `templates/therapy_recommendations.html`, `templates/dashboard.html`, `templates/admin/recommendations.html`, `templates/admin/base.html`
- `database/database.py`, `database/child_development.db`
- `utils/helpers.py`
- `tests/test_prediction.py`, `tests/test_ai_therapy_recommender.py`, `tests/test_admin.py`, `tests/test_pdf_report.py`, `tests/test_login_page_admin_option.py`, `tests/test_preprocessing.py`, `tests/test_app.py`, `tests/test_dashboard_clean.py`, `tests/test_end_to_end.py`

---

## 3. Actual AI Architecture
- **Prediction Model:** Pre-trained Scikit-learn `RandomForestClassifier` (`models/random_forest_model.pkl`, `n_estimators=100`, `class_weight="balanced"`, `n_features_in_=37`) trained on `X_train_selected.csv` (`3500` rows, `37` features).
- **Explainability:** `shap.TreeExplainer` over the loaded `RandomForestClassifier` (`models/predict.py`, `explainability/shap_explainer.py`).
- **Therapy Recommendation Engine:** **Deterministic rule-based Python engine + static clinician-reviewed knowledge base (`THERAPY_KNOWLEDGE_BASE`)** in `utils/ai_therapy_recommender.py`.
  - **No ML recommendation model** is trained or used for therapy labels.
  - **No LLM / external AI API** is integrated or called (no API keys or external LLM client exist in the codebase).

---

## 4. Random Forest Verification — **PASS**
- **Loaded Model:** `models/predict.py` loads `models/random_forest_model.pkl` via `joblib.load` (`RandomForestClassifier`).
- **Feature Count & Order:** Verified `model.n_features_in_ == 37`, `len(selected_features) == 37`, and `list(feature_names) == list(model.feature_names_in_)` is `True`.
- **Preprocessing Consistency:** `build_feature_vector(form_data)` maps `q1`–`q10` to the exact dataset question strings and maps all 27 domain/demographic fields to their exact Title_Case column names in `selected_features.json` order.
- **Probabilities & Inference:** `predict_single()` calls `model.predict_proba(X)[0]`, returning valid complementary probabilities (`prob_normal + prob_delayed = 1.0`) and comparing `prob_delayed >= threshold` (default `0.50`).

---

## 5. SHAP Verification — **PARTIAL**
- **PASS (Core SHAP Calculation):** `models/predict.py` creates `shap.TreeExplainer(_model)` on the actual `RandomForestClassifier`, computes local Shapley values for Class 1 (`Delayed`), extracts `positive_contributions` (risk-increasing, `shap_value > 0`) and `negative_contributions` (protective, `shap_value < 0`), and renders a waterfall plot.
- **PARTIAL / GAP in `app.py` Integration:**
  1. `app.py` line 423 calls `predict_single(form_data, threshold=threshold)` **without passing `screening_id`** (because `save_screening()` is called afterward at line 432). As a result, `predict_single()` saves the waterfall plot as `individual_shap_latest.png` instead of `individual_shap_<screening_id>.png`. When `utils/helpers.py` (line 301) looks for `individual_shap_{screening['id']}.png`, it falls back to the static `shap_waterfall_delayed.png` / `shap_waterfall_normal.png`.
  2. `app.py` line 431 stores `result_data["top_features"]` (global mean `|SHAP|` importance from `shap_summary.json` with keys `feature`, `importance`) in `screenings.top_features`, rather than the child's individual `positive_contributions` / `negative_contributions` (`shap_value`).

---

## 6. Developmental Domain Analysis Verification — **PASS**
- **Q1–Q10 Mapping Verified Against `templates/questionnaire.html`:**
  - Speech & Communication: `q2`, `q5`, `q8`, `q9`, `q10` + 5 speech scores (`comprehension_score`, `vocabulary_score`, `listening_skill_score`, `expression_score`, `speech_clarity_score`).
  - Fine Motor Skills: `fine_motor_skills_score`, `hand_eye_coordination_score`, `coordination_score`.
  - Gross Motor Skills: `gross_motor_skills_score`, `balance_score`, `mobility_score`, `muscle_strength_score`.
  - Social Interaction: `q1`, `q4`, `q7` + 4 social scores (`social_interaction_score`, `peer_interaction_score`, `group_participation_score`, `cooperation_score`).
  - Sensory & Daily Living Skills: `q3`, `q6` + 6 scores including inverted `repetitive_behavior_score` (`11.0 - bounded_val`).
- **Missing Value Handling:** Missing or `None` values are skipped without inventing scores; domains with zero valid items return `score: None` and `status: "Insufficient Data"`.

---

## 7. Therapy Recommender Verification — **PARTIAL**
- **Verified Working (`PASS` aspects):**
  - Receives actual assessment data and developmental domain scores (`analyze_child_developmental_domains`).
  - Ranks multiple options by `priority_weight`, provides `concern_identified`, `observations`, `reason`, `goals`, `professional`, and `next_steps` from `THERAPY_KNOWLEDGE_BASE`.
  - Handles multiple concerns by ranking `Comprehensive Developmental Assessment` alongside domain-specific therapies.
- **Identified Gaps (`PARTIAL`):**
  1. **Insufficient Information Handling (Clinical Safety Gap):** In `utils/ai_therapy_recommender.py` lines 412–429, when all domains return `Insufficient Data` (`total_valid_domains == 0`), `candidates` is empty and the engine falls back to `"Routine Developmental Monitoring & Enrichment"` stating *"Assessment observations align with expected neurotypical developmental milestones"*, rather than stating that information is insufficient and further assessment is required.
  2. **Unused Inputs (`child_age` & `assessment_history`):** `child_age` is resolved at line 191 and `assessment_history` is accepted at line 161, but neither variable is referenced in scoring, ranking, or explanation text.
  3. **SHAP Key & Payload Mismatch:**
     - `app.py` passes `result_data.get("top_features", [])` (which contains `"importance"`, not `"shap_value"`), so `_extract_shap_features()` returns `{}` during live Flask requests.
     - Even when `positive_contributions` are passed directly, `speech_shap_keys` / `social_shap_keys` / `ot_shap_keys` look for `"q1"`–`"q10"`, whereas `predict_single` outputs full question strings (e.g., `"Does the child use an age-appropriate range of words when communicating?"`), so Q-item SHAP values do not match.

---

## 8. Personalization Test Results — **PASS (Scenarios A–E) / FAIL (Scenario F)**
Executed controlled synthetic scenarios through `predict_single`, `analyze_child_developmental_domains`, and `generate_ai_therapy_recommendations`:

| Scenario | Domain Analysis | RF Output | Rank #1 Recommendation | Status |
| :--- | :--- | :--- | :--- | :--- |
| **A. Communication Concerns** | `speech_and_communication`: 1.5/10 (Significant) | Normal (`P_delayed=0.34`) | `Speech and Language Therapy` | **PASS** |
| **B. Fine Motor Concerns** | `fine_motor_skills`: 2.3/10 (Significant) | Normal (`P_delayed=0.37`) | `Occupational Therapy` | **PASS** |
| **C. Gross Motor Concerns** | `gross_motor_skills`: 2.1/10 (Significant) | Normal (`P_delayed=0.35`) | `Physiotherapy` | **PASS** |
| **D. Social Interaction Concerns** | `social_interaction`: 1.7/10 (Significant) | Normal (`P_delayed=0.28`) | `Social Communication Support` | **PASS** |
| **E. Multiple Concerns** | Speech 3.8, Social 4.7, Fine Motor 6.3, Gross Motor 6.8 | Normal (`P_delayed=0.24`) | `Comprehensive Developmental Assessment` (followed by Speech, Social, OT, PT) | **PASS** |
| **F. Insufficient Information** (`{"age": 4.0}`) | All 5 domains: `None` (`Insufficient Data`) | Skipped | `Routine Developmental Monitoring & Enrichment` (incorrectly claims typical milestones) | **FAIL** |

Changing assessment responses dynamically changes domain scores, SHAP attributions, and ranked therapy recommendations (no hardcoded single recommendation).

---

## 9. Database Verification — **PASS**
Inspected `database/child_development.db` (read-only):
- **Tables & Row Counts:** `users` (10), `children` (21), `screenings` (19), `admins` (2), `recommendations` (13).
- **Foreign Keys:** `recommendations.assessment_id -> screenings(id) ON DELETE CASCADE` and `recommendations.child_id -> children(id) ON DELETE CASCADE`; `get_connection()` enables `PRAGMA foreign_keys = ON`.
- **Referential Integrity Check:** `0` orphaned `recommendations.child_id`, `0` orphaned `recommendations.assessment_id`, `0` `child_id` mismatches between `recommendations` and `screenings`, `0` orphaned `screenings.child_id`, `0` orphaned `children.user_id`.

---

## 10. Flask Integration Verification — **PARTIAL**
- **PASS:** Complete route pipeline works end-to-end: `/login` -> `/questionnaire/<child_id>` -> `/predict` (`handle_prediction_submission`) -> `save_screening` -> `generate_ai_therapy_recommendations` -> `save_recommendations` -> `/result/<screening_id>` -> `/therapy-recommendations/<assessment_id>` -> `/report/<screening_id>?format=pdf` -> `/admin/recommendations`.
- **PARTIAL:** As noted in Section 5, `app.py` does not pass `screening_id` into `predict_single()` (preventing per-screening `individual_shap_<id>.png` filenames) and passes global `top_features` instead of local `positive_contributions` to `generate_ai_therapy_recommendations()`, and does not pass `assessment_history`.

---

## 11. PDF Integration Verification — **PASS**
- Generated a synthetic PDF via `generate_pdf_report()` (`112,707` bytes, verified non-empty and valid).
- Confirmed `utils/helpers.py` includes child profile, Random Forest prediction & probabilities, SHAP section, domain scores & summary, Section `5. AI-Based Personalized Therapy Suggestions` (ranked table, explanations, specialist consultation), and the mandatory clinical disclaimer.
- Note: Because `individual_shap_<id>.png` is not saved under the DB `screening_id` during `/predict`, PDFs generated from live web submissions fall back to the generic `shap_waterfall_delayed.png` / `shap_waterfall_normal.png` instead of the child's individual waterfall plot.

---

## 12. Security Verification — **PASS**
- `@login_required` protects `/dashboard`, `/predict`, `/result/<id>`, `/therapy-recommendations/<assessment_id>`, and `/report/<id>`.
- Cross-parent isolation: `/result`, `/therapy-recommendations/<assessment_id>`, and `/report` verify `screening["user_id"] == session.get("user_id")` unless `is_admin` is true.
- `@admin_required` protects `/admin/*` routes (`admin_role == "admin"` and `admin_id` in session).
- Verified by passing tests in `tests/test_ai_therapy_recommender.py` (`test_08`, `test_09`, `test_10`), `tests/test_admin.py` (`test_04`, `test_05`, `test_10`), and `tests/test_pdf_report.py` (`test_07`, `test_08`).

---

## 13. Failed / Missing Tests
- **Full Existing Suite:** `python -m unittest discover -s tests -v` -> **75 tests ran, 75 passed (`OK`)**.
- **Requested Individual Test Files:**
  - `tests/test_prediction.py` -> **PASS** (5/5 tests passed, uses real model & `predict_single`).
  - `tests/test_ai_therapy_recommender.py` -> **PASS** (12/12 tests passed, uses real `analyze_child_developmental_domains`, `generate_ai_therapy_recommendations`, SQLite DB, Flask test client, and `generate_pdf_report`).
  - `tests/test_therapy_recommendations.py` -> **MISSING** (File does not exist; route and recommendation tests are located in `tests/test_ai_therapy_recommender.py`).

---

## 14. Missing Integrations
1. **No LLM / External AI API:** `utils/ai_therapy_recommender.py` uses deterministic Python rules only (no LLM narrative layer).
2. **Insufficient-Data Clinical Fallback:** No dedicated `"Further Developmental Assessment Required (Insufficient Data)"` path when `total_valid_domains == 0`.
3. **Age & History Weighting:** `child_age` and `assessment_history` parameters are accepted by `generate_ai_therapy_recommendations()` but unused.
4. **Local SHAP Wiring in `app.py`:** `predict_single()` is called before `screening_id` exists, and `top_features` (global importance) is passed to the recommender instead of `positive_contributions` (local SHAP values).
5. **`tests/test_therapy_recommendations.py`:** Not present as a separate file (covered under `tests/test_ai_therapy_recommender.py`).

---

## 15. Recommended Corrections (Awaiting Approval)
1. **Fix Insufficient-Data Handling (`utils/ai_therapy_recommender.py`):** When `domain_analysis["total_valid_domains"] == 0` (and no SHAP/clinical concern flags exist), return an explicit *"Further Assessment Required (Insufficient Screening Data)"* recommendation advising consultation with a pediatrician instead of *"Routine Developmental Monitoring & Enrichment"*.
2. **Wire Local SHAP Contributions & Per-Screening Plot (`app.py` & `utils/ai_therapy_recommender.py`):**
   - Pass `positive_contributions` (with `shap_value`) to `generate_ai_therapy_recommendations()` in `handle_prediction_submission()`, and store/rename `individual_shap_<screening_id>.png` after `save_screening()` returns `screening_id`.
   - Map full dataset question strings in `_extract_shap_features()` (or `speech_shap_keys`, `social_shap_keys`, `ot_shap_keys`) to `q1`–`q10` so Q-item SHAP values are recognized.
3. **Use `child_age` & `assessment_history` (`utils/ai_therapy_recommender.py`, `app.py`):** Incorporate age-band clinical context (e.g., early intervention `< 3 yrs` vs school-readiness `>= 4 yrs`) and prior screening trend comparison when `assessment_history` is provided.
