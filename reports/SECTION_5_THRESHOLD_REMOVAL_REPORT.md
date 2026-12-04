# Section 5 AI Decision Threshold Removal Report

**Project:** Explainable AI for Child Development Prediction Using Random Forest and SHAP  
**Date:** 2026-11-26  
**Scope:** Remove the **AI Decision Threshold** UI option from Section 5 (*Clinical Background & Decision Setting*) while preserving all backend threshold settings, Random Forest model behavior, SHAP explanations, database schema, and existing records.

---

## 1. Files Changed

| File | Lines / Scope | Change Summary |
| :--- | :--- | :--- |
| `templates/questionnaire.html` | Lines 267–303 | 1. Removed the third card (`AI Decision Threshold` label, `<select name="threshold">`, `0.50`/`0.33` `<option>` items, and `"0.33 prioritizes early detection sensitivity"` helper text).<br>2. Updated Section 5 instruction text to remove `"and choose the AI screening threshold"`.<br>3. Updated the two remaining cards (**Family History of PDD / Autism** and **Prior Screening History**) from `col-md-4` to `col-12 col-md-6` inside `row g-3` so they span equal 50%/50% widths on tablet/desktop (`>=768px`) and stack cleanly full-width on mobile (`<768px`) with equal `h-100` card heights. |
| `app.py` | Lines 386–399 (`_validate_questionnaire_step`) | Updated Step 5 validation so `threshold` is no longer required from the UI form submission. When omitted by the UI, `handle_prediction_submission()` uses `Config.DEFAULT_THRESHOLD` (`0.50`) as before; if a caller explicitly passes `threshold`, valid values (`0.50` or `0.33`) are still accepted and validated. |

### Unchanged Protected Components (Verified)
- **Random Forest Model & SHAP:** `models/random_forest_model.pkl`, `models/predict.py`, and `explainability/*` were not modified.
- **Backend Threshold Configuration:** `Config.OPTIMAL_THRESHOLD = 0.33` and `Config.DEFAULT_THRESHOLD = 0.50` in `config.py`, as well as `threshold = float(f.get("threshold", Config.DEFAULT_THRESHOLD))` in `app.py:handle_prediction_submission()`, remain intact.
- **JavaScript & Styles:** `static/js/questionnaire.js` and `static/js/validation.js` had no threshold-specific event handlers; both remain unchanged and pass syntax checks.
- **SQLite Schema & Records:** `database/database.py` and `database/child_development.db` schema and existing records were not altered.
- **Other Pages & Sections:** Sections 1–4 of the questionnaire and all other parent/admin pages were not modified.

---

## 2. Validation & Test Results

All tests below were executed **after** the final edits to `templates/questionnaire.html` and `app.py`:

| Check / Suite | Command / Method | Result | Verified Scope |
| :--- | :--- | :--- | :--- |
| **Multi-Step Questionnaire Suite** | `python tests/test_multi_step_questionnaire.py` | **PASSED (10/10 tests, 3.384s)** | 5-step locking/progression, back navigation, draft persistence, validation 1–10, 37-feature alignment, SHAP + therapy generation, existing DB record counts intact. |
| **Prediction Module Suite** | `python tests/test_prediction.py` | **PASSED (5/5 tests, 3.133s)** | Random Forest inference, feature vector ordering, SHAP outputs unchanged. |
| **Age Validation Suite** | `python tests/test_age_validation.py` | **PASSED (5/5 tests, 0.808s)** | Age range `[2.0, 12.0]` guards on child profiles, questionnaire, and `predict_single()`. |
| **End-to-End Integration Suite** | `python tests/test_end_to_end.py` | **PASSED (12/12 tests, 1.987s)** | Registration/login, child CRUD, prediction, SHAP plots, PDF report, and cross-parent isolation. |
| **Section 5 UI & Submission Check (No Threshold Field)** | Flask test client verification (`verify_sec5.py`, temporary user/records cleaned up) | **PASSED (6/6 assertions)** | • Confirmed rendered Section 5 HTML shows only **Family History of PDD / Autism** and **Prior Screening History**.<br>• Confirmed zero occurrences of `AI Decision Threshold`, `name="threshold"`, `0.33`, or `Youden` in rendered Step 5 HTML and `templates/questionnaire.html`.<br>• Confirmed 2 responsive `col-12 col-md-6` cards.<br>• Submitted Step 5 **without** `threshold`: verified `family_member_with_pdd` and `previous_screening` saved accurately for both `(1, 1)` and `(0, 0)` with `threshold_used = 0.50`.<br>• Verified Step 5 `previous` navigation and `/result/<id>` HTTP 200.<br>• Verified prediction & `probability_delayed` match direct `predict_single()` output (`Normal`, `P(Delayed) = 0.27`, `threshold = 0.5`). |
| **JavaScript Syntax Check** | `node --check static/js/questionnaire.js` & `validation.js` | **PASSED (`node syntax ok`)** | Zero JS syntax errors in questionnaire and validation scripts. |

### Verification Note on Browser Viewport Testing
- Responsive layout classes (`row g-3` + `col-12 col-md-6` + `h-100`) and rendered Step 5 HTML were verified via Flask test client.
- Interactive live-browser rendering in Chrome DevTools was not executed in this session because Chrome remote debugging (`DevToolsActivePort`) was unavailable; visual check on desktop/mobile can be viewed directly in your browser at `http://127.0.0.1:5000/questionnaire/<child_id>?step=5`.
