# Final Live Integration Testing Report

**Project:** Explainable AI for Child Development Prediction Using Random Forest and SHAP  
**Date:** 2026-11-25  
**Test Environment:** Live WSGI HTTP Server (`127.0.0.1` ephemeral port via `werkzeug.serving.make_server`), real SQLite database (`database/child_development.db`), real Random Forest model (`models/random_forest_model.pkl`), real SHAP `TreeExplainer`, and `unittest` suite.  
**Data Protection:** All tests used synthetic test profiles (`live_e2e_parent@example.com`, `Synthetic Child Alpha`, `Synthetic Child Beta`) that were cleaned up after execution; no existing records, assessments, or trained model weights were modified or deleted.

---

## 1. Live End-to-End Application Scenarios (1–10)

| # | Test Scenario | Expected Result | Actual Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Parent Registration & Login** (`POST /register`, `/logout`, `POST /login`) | Parent logs in and redirects to `/dashboard` with HTTP 200. | HTTP 200 after redirect to `http://127.0.0.1:60513/dashboard` with session cookie. | **PASS** |
| **2** | **Child Profile Creation** (`POST /child/add`) | Two distinct synthetic child profiles created for parent. | Created `child_id=113` (`Synthetic Child Alpha`, 2.5 yrs, Male) and `child_id=114` (`Synthetic Child Beta`, 5.0 yrs, Female). | **PASS** |
| **3** | **Child Screening Submission** (`POST /predict`) | Screening saved to `screenings` table and redirected to `/result/<id>`. | `POST /predict` -> `302` -> `GET /result/78` (HTTP 200); repeat `sid=79`; Child Beta `sid=80`. | **PASS** |
| **4** | **Random Forest Prediction** | Actual trained `RandomForestClassifier` predicts status and probabilities. | `sid=78`: `RF=Normal`, `P_delayed=0.33`; model weights untouched (`test_prediction.py` 5/5 PASS). | **PASS** |
| **5** | **Individual SHAP Explanation** | Local `shap_value` contributions computed and stored in `screenings.top_features`. | `json.loads(scr1["top_features"])` verified to contain local `shap_value` entries. | **PASS** |
| **6** | **Developmental Domain Analysis** | Domain scores reflect actual questionnaire/score inputs without inventing missing values. | Speech-concern input (`sid=78`) flagged `Speech and Communication`; Gross-motor input (`sid=80`) flagged `Gross Motor Skills`. | **PASS** |
| **7** | **Personalized AI Therapy Recommendations** | Recommendations adapt to domain inputs and rank appropriately. | `sid=78` Rank #1: `Speech and Language Therapy`; `sid=80` Rank #1: `Physiotherapy`. | **PASS** |
| **8** | **Recommendation Database Storage** | Recommendations saved in `recommendations` table linked to `child_id` and `assessment_id`. | `get_recommendations_by_assessment(78)` and `(80)` returned persisted ranked records. | **PASS** |
| **9** | **Parent Dashboard & UI Display** | `/dashboard`, `/result/<id>`, and `/therapy-recommendations/<id>` display child-specific plans & disclaimer. | HTTP 200 on `/dashboard`, `/therapy-recommendations/78` (Speech + disclaimer), `/therapy-recommendations/80` (Physiotherapy). | **PASS** |
| **10** | **PDF Report Generation** (`GET /report/<id>?format=pdf`) | Valid, distinct `application/pdf` reports generated per child/screening. | `PDF1` (`sid=78`): `103,790` bytes; `PDF2` (`sid=80`): `106,225` bytes; both start with `%PDF` and differ in content. | **PASS** |

---

## 2. Correction Verification Matrix (A–F)

| Code | Correction Area | Expected Behavior | Actual Observed Evidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| **A** | **Insufficient-Data Fallback** | Missing/empty assessment (`{"age": 4.0}`) must NOT return normal/typical monitoring. | Returned **`Further Developmental Assessment Required (Insufficient Data)`**. | **PASS** |
| **B** | **Full-Question SHAP Mapping** | Full dataset question text maps to `q1–q10`; global `importance`-only entries ignored. | `"Does the child use an age-appropriate range of words when communicating?"` (`shap_value=0.14`) mapped to `q2=0.14`; `{"feature": "Vocabulary_Score", "importance": 0.99}` ignored. | **PASS** |
| **C** | **Local SHAP Contributions** | Live `/predict` stores and passes local `shap_value` entries to recommender. | Verified in `scr1["top_features"]` and `test_16_flask_submission_saves_local_shap_and_unique_waterfall_plots`. | **PASS** |
| **D** | **Child Age Integration** | `child_age` (`2.5` yrs) reflected in priority and rationale without arbitrary prescriptions. | Rationale for `sid=79` included `"At age 2.5 years, early childhood is a particularly responsive window for foundational developmental support."` | **PASS** |
| **E** | **Assessment History Integration** | Chronological prior screenings considered (excluding current screening ID). | Repeat screening `sid=79` for Child Alpha accurately cited `"1 prior screening record(s)"` after `app.py` passed `id: screening_id`. | **PASS** |
| **F** | **Screening-Specific SHAP Waterfall Plots** | Each screening saves its own `individual_shap_<id>.png` without overwriting others. | Verified distinct files `individual_shap_78.png`, `individual_shap_79.png`, and `individual_shap_80.png` with distinct binary content. | **PASS** |

---

## 3. Automated Test Suite Results
- **`python -m unittest discover -s tests -v`:** **Ran 79 tests in 9.630s — OK** (79 passed, 0 failed, 0 errors).
- **`python -m pytest tests/ -v`:** Not available in this environment (`No module named pytest`); all 79 tests were executed via Python's built-in `unittest` runner.

---

## 4. Remaining Issues / Notes
- **No `pytest` package installed:** `python -m pytest` cannot run unless `pytest` is installed; `python -m unittest discover -s tests -v` runs the complete 79-test suite cleanly.
- **No external LLM / API layer:** Therapy explanations use deterministic clinician-reviewed Python rules and templates rather than an external LLM API.
- **Visual UI screenshots:** Verified via HTTP 200 status codes, HTML content assertions, PDF binary verification, and SHAP PNG file generation rather than browser screenshots.
