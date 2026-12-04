# Multi-Step Screening Questionnaire Implementation Report

**Project:** Explainable AI for Child Development Prediction Using Random Forest and SHAP  
**Date:** 2026-11-25  

---

## 1. Files Modified / Created
1. `database/database.py` — Added `screening_drafts` table and `get_screening_draft()`, `upsert_screening_draft()`, `delete_screening_draft()` helpers.
2. `app.py` — Added `SECTION_META`, `_validate_questionnaire_step()`, server-side progression enforcement in `questionnaire()`, new `POST/GET /questionnaire/<child_id>/step/<step>` route (`questionnaire_step`), and complete 5-section validation in `predict()`.
3. `templates/questionnaire.html` — Converted to a sequential 5-step wizard showing one active section at a time, top progress bar (`Section X of 5`, `20%–100%`), step status pills (Completed / Current / Unlocked / Locked), and `Previous Section`, `Save and Continue`, and `Submit Final Screening` controls.
4. `static/js/questionnaire.js` — Added client-side Section 1 completeness check (`Q1–Q10` all explicitly answered) while preserving `updateScreeningScore()` and allowing `Previous Section` navigation without validation blocks.
5. `tests/test_multi_step_questionnaire.py` — Added dedicated wizard verification tests.

---

## 2. Existing Sections Preserved
All 5 sections, titles, question wording, order, input types, and scales were preserved without modification:
1. **Section 1:** Behavioral Screening Checklist (`Q1–Q10`, Yes `1` / No `0` radios; no default pre-checked answer when unanswered).
2. **Section 2:** Cognitive, Speech & Communication (`Config.ASSESSMENT_SCORES`, 7 sliders `1–10`).
3. **Section 3:** Motor Skills & Physical Development (`Config.MOTOR_SCORES`, 8 sliders `1–10`).
4. **Section 4:** Social, Emotional & Sensory Regulation (`Config.BEHAVIORAL_SCORES`, 7 sliders `1–10`).
5. **Section 5:** Clinical Background & Decision Setting (`family_member_with_pdd`, `previous_screening`, `threshold` `0.50` / `0.33`).

---

## 3. Navigation & Progress Indicator Implementation
- **Progress Indicator:** Displays `Section X of 5`, percentage badge (`20%`, `40%`, `60%`, `80%`, `100%`), gradient progress bar, and 5 step cards with `Completed`, `Current`, `Unlocked`, and `Locked` states.
- **Buttons:**
  - `Previous Section`: Revisits completed earlier sections and preserves saved answers.
  - `Save and Continue`: Validates the active section, saves draft responses, and unlocks the next section.
  - `Submit Final Screening`: Shown only on Section 5 after Sections 1–4 are completed.
- **Invalidation on Edit:** Editing any previously completed earlier section (`1–4`) invalidates completion status of subsequent sections (`completed_steps` truncated to `<= step`, `highest_unlocked_step = step + 1`) so subsequent sections must be reviewed again before final submission.

---

## 4. Validation Implementation
- Server-side `_validate_questionnaire_step()` validates every section:
  - Section 1: Requires explicit `"0"` or `"1"` for all `q1–q10` (missing answers are never treated as `0`).
  - Sections 2–4: Requires numeric scores within `1–10` for every field in that section.
  - Section 5: Validates `threshold` (`0.50` or `0.33`) and clinical background checkboxes.
- On validation failure, HTTP `400` is returned with clear flash messages and entered inputs preserved; the next section remains locked.

---

## 5. Data Storage Behaviour
- Progress is persisted per `(user_id, child_id)` in `screening_drafts` (`UNIQUE(user_id, child_id)`), so:
  - Browser refreshes resume at `current_step` with all prior answers intact.
  - Repeated `Previous` / `Save and Continue` navigation updates the single draft row without duplicating records.
  - Random Forest prediction, SHAP explanation, domain analysis, and therapy recommendations run **only once** upon final Section 5 submission, after which the draft is deleted and the completed assessment is saved to `screenings` and `recommendations`.
  - Existing `screenings` and `recommendations` records are untouched.

---

## 6. Security Checks
- All routes require `@login_required` and verify `get_child_by_id(child_id, session["user_id"])` (cross-parent access is redirected/blocked).
- Server enforces `step <= highest_unlocked_step` on both `GET /questionnaire/<child_id>?step=<n>` and `POST /questionnaire/<child_id>/step/<n>` (URL tampering or direct POST to locked sections redirects back to the highest unlocked step without modifying state).
- Final submission on Step 5 verifies `all(s in completed_steps for s in (1, 2, 3, 4, 5))`.

---

## 7. Test Results
Executed full test suite after final edit:
```
python -m unittest discover -s tests -v
```
- **Total Tests Executed:** 83
- **Passed:** 83
- **Failed / Errors:** 0
- **Result:** `Ran 83 tests in 11.312s — OK`
- `tests/test_multi_step_questionnaire.py` (`4` test methods covering all 15 Step-11 requirements) passed alongside all 79 existing tests.

---

## 8. Remaining Issues / Notes
- Note: The Flask dev server (`task-1764` on `http://127.0.0.1:5000`) uses `TEMPLATES_AUTO_RELOAD = True` and Flask's watchdog reloader; if needed, refreshing the browser picks up the new `questionnaire.html`, `questionnaire.js`, and `app.py`.
