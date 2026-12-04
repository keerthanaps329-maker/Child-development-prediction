# Dataset Age Range Validation Report (2 to 12 Years)

**Date:** 2026-11-26  
**Project:** Child Development AI — Flask Web Application  
**Dataset Supported Age Range:** `2` to `12` years inclusive (`2.0 <= age <= 12.0`)  
**Status:** ✅ IMPLEMENTED & VERIFIED (`94` / `94` tests passing)

---

## 1. Age Rule Enforced

- **Minimum screening age:** `2.0` years (inclusive)
- **Maximum screening age:** `12.0` years (inclusive)
- **Rejected ages:** Any value `< 2.0`, `> 12.0`, empty, boolean, non-numeric, or non-finite (`NaN`/`inf`)
- **Validation error message:**  
  `"Screening is available only for children aged 2 to 12 years, based on the supported dataset age range."`

---

## 2. Backups Created Before Editing

All modified files were backed up under `backups/20261126_age/`:
- `backups/20261126_age/config.py.bak`
- `backups/20261126_age/child_details.html.bak`
- `backups/20261126_age/app.py.bak`
- `backups/20261126_age/predict.py.bak`
- `backups/20261126_age/test_end_to_end.py.bak`

---

## 3. Files Modified & Added

| File | Summary of Changes |
|------|--------------------|
| `config.py` | Added `MIN_SCREENING_AGE = 2.0`, `MAX_SCREENING_AGE = 12.0`, `AGE_VALIDATION_ERROR`, and shared `Config.validate_screening_age(raw_age)` validator. |
| `templates/child_details.html` | Updated `<input type="number" name="age">` from `min="0" max="18"` to `min="2" max="12"` (`step="0.1"`), added supported range helper text, and added `.invalid-feedback` with the exact error message. |
| `app.py` | Applied `Config.validate_screening_age()` consistently across:<br>1. `add_child_route()` (`/child/add`, `/child-details`)<br>2. `edit_child()` (`/child/<id>/edit`) — previously lacked age bounds validation<br>3. `questionnaire()` (`/questionnaire`, `/questionnaire/<id>`) — blocks screening access for out-of-range existing child records without deleting or modifying them<br>4. `questionnaire_step()` (`/questionnaire/<id>/step/<step>`)<br>5. `predict()` (`/predict`)<br>6. `handle_prediction_submission()` — blocks prediction & therapy generation and handles `ValueError`<br>7. `result()` and `therapy_recommendations()` — prevents generating new therapy suggestions for out-of-range ages. |
| `models/predict.py` | Added direct `Config.validate_screening_age(form_data.get("age"))` guard at the entry of `predict_single()` raising `ValueError(Config.AGE_VALIDATION_ERROR)` so direct Python calls cannot bypass `[2.0, 12.0]`. |
| `tests/test_end_to_end.py` | Updated `test_tc05_invalid_child_age_validation` expectation to the new `2` to `12` years validation message. |
| `tests/test_age_validation.py` | *(New test file)* Added boundary tests covering `1.9`, `2.0`, `5.0`, `10.0`, `12.0`, `12.1`, and `13.0` across frontend HTML attributes, Add/Edit Child, Questionnaire, `/predict`, and direct `predict_single()`. |

---

## 4. Boundary Age & Validation Test Results

Executed via `tests/test_age_validation.py` (`python -m unittest discover -s tests -v`):

| Test Age | Expected | Frontend HTML (`min="2" max="12"`) | Add Child (`/child/add`) | Edit Child (`/child/<id>/edit`) | Direct `predict_single()` |
|----------|----------|-----------------------------------|--------------------------|---------------------------------|---------------------------|
| **1.9** | Reject | Invalid (`< min="2"`) | ✅ Rejected with exact message | ✅ Rejected (DB unchanged) | ✅ Raises `ValueError` |
| **2.0** | Allow | Valid | ✅ Created | ✅ Updated | ✅ Returns prediction |
| **5.0** | Allow | Valid | ✅ Created | ✅ Updated | ✅ Returns prediction |
| **10.0** | Allow | Valid | ✅ Created | ✅ Updated | ✅ Returns prediction |
| **12.0** | Allow | Valid | ✅ Created | ✅ Updated | ✅ Returns prediction |
| **12.1** | Reject | Invalid (`> max="12"`) | ✅ Rejected with exact message | ✅ Rejected (DB unchanged) | ✅ Raises `ValueError` |
| **13.0** | Reject | Invalid (`> max="12"`) | ✅ Rejected with exact message | ✅ Rejected (DB unchanged) | ✅ Raises `ValueError` |

### Existing Out-of-Range Record Protection (`test_04`)
- Verified pre-existing DB child records aged `1.9` and `13.0` are **preserved unmodified** in SQLite (`children` table), while `/questionnaire/<id>`, `/questionnaire/<id>/step/1`, and `/predict` block screening access with the exact error message and create `0` screening or therapy rows.

### Full Project Test Suite
- Command: `python -m unittest discover -s tests -v`
- **Result:** **`94` tests run, `94` passed (`0` failures, `0` errors)**

---

## 5. Preserved Systems Confirmation

- ✅ Dataset (`data/raw/child_development_screening_therapy_dataset_5000.xlsx`) — unmodified (`Age` `2`–`12`, `5,000` rows)
- ✅ Random Forest model (`models/random_forest_model.pkl`) — not retrained or replaced
- ✅ SHAP explainability & feature vector alignment — unchanged
- ✅ SQLite database schema and existing records — unchanged
- ✅ Therapy recommendation logic & Admin/Parent UI designs — preserved
