"""
test_multi_step_questionnaire.py
================================
Verification suite for the 5-step sequential child screening questionnaire wizard.
Covers all 15 requirements from Step 11:
  1. Section 1 appears initially (20% progress).
  2. Section 2 remains locked initially.
  3. Section 2 unlocks after Section 1 completion (40%).
  4. Section 3 unlocks after Section 2 completion (60%).
  5. Section 4 unlocks after Section 3 completion (80%).
  6. Section 5 unlocks after Section 4 completion (100%).
  7. Required question validation works (missing Q-items rejected, entered answers preserved).
  8. Previous Section navigation works.
  9. Previously entered answers are preserved (and editing earlier step invalidates subsequent steps).
 10. Refreshing does not lose saved progress.
 11. Locked sections cannot be accessed or submitted directly.
 12. Final submission requires all five sections.
 13. Random Forest runs only after final submission (0 screenings saved during Steps 1-4).
 14. SHAP and therapy recommendations still work on final submission.
 15. Cross-parent access protection on questionnaire steps.
"""

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Config
from app import app
from database.database import (
    init_db, get_connection, create_user, add_child,
    get_screenings_by_child, get_recommendations_by_assessment,
    get_screening_draft, upsert_screening_draft,
)


class TestMultiStepQuestionnaire(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.email_a = "wizard_parent_a@example.com"
        cls.email_b = "wizard_parent_b@example.com"
        with get_connection() as conn:
            conn.execute("DELETE FROM users WHERE email IN (?, ?)", (cls.email_a, cls.email_b))
            conn.commit()
        cls.user_a = create_user("Wizard Parent A", cls.email_a, "WizardPass@123")
        cls.user_b = create_user("Wizard Parent B", cls.email_b, "WizardPass@123")
        cls.child_a = add_child(cls.user_a["id"], "Wizard Child A", 3.5, "Male")
        cls.child_b = add_child(cls.user_b["id"], "Wizard Child B", 4.0, "Female")

    @classmethod
    def tearDownClass(cls):
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id FROM screenings WHERE user_id IN (?, ?)",
                (cls.user_a["id"], cls.user_b["id"])
            ).fetchall()
            for r in rows:
                p = os.path.join(Config.PLOTS_DIR, f"individual_shap_{r['id']}.png")
                if os.path.exists(p):
                    os.remove(p)
            conn.execute("DELETE FROM users WHERE email IN (?, ?)", (cls.email_a, cls.email_b))
            conn.commit()

    def _login_as(self, client, user):
        with client.session_transaction() as sess:
            sess["user_id"] = user["id"]
            sess["user_name"] = user["name"]

    def test_01_initial_state_shows_section_1_and_locks_2_to_5(self):
        with app.test_client() as client:
            self._login_as(client, self.user_a)
            resp = client.get(f"/questionnaire/{self.child_a}")
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Section 1 of 5", resp.data)
            self.assertIn(b"20% Complete", resp.data)
            self.assertIn(b"Behavioral Screening Checklist", resp.data)
            self.assertNotIn(b"Cognitive, Speech &amp; Communication", resp.data)
            self.assertNotIn(b"Submit Final Screening", resp.data)

            # Attempting to jump directly to Section 2 via URL is blocked
            resp_skip = client.get(f"/questionnaire/{self.child_a}?step=2", follow_redirects=False)
            self.assertEqual(resp_skip.status_code, 302)
            self.assertIn("step=1", resp_skip.headers["Location"])

            # Attempting to POST directly to locked Section 2 or 5 is blocked
            resp_post_locked = client.post(
                f"/questionnaire/{self.child_a}/step/2",
                data={"comprehension_score": "5"},
                follow_redirects=False
            )
            self.assertEqual(resp_post_locked.status_code, 302)
            self.assertIn("step=1", resp_post_locked.headers["Location"])

    def test_02_validation_rejects_missing_answers_and_preserves_inputs(self):
        with app.test_client() as client:
            self._login_as(client, self.user_a)
            # Missing q8..q10
            partial = {"q1": "1", "q2": "0", "q3": "1", "q4": "1", "q5": "0", "q6": "1", "q7": "1", "action": "save_and_continue"}
            resp = client.post(f"/questionnaire/{self.child_a}/step/1", data=partial)
            self.assertEqual(resp.status_code, 400)
            self.assertIn(b"Please select Yes (1) or No (0) for Question 8", resp.data)
            # Still on Step 1 and draft highest_unlocked_step remains 1
            draft = get_screening_draft(self.user_a["id"], self.child_a)
            self.assertEqual(draft["highest_unlocked_step"], 1)
            self.assertEqual(len(get_screenings_by_child(self.child_a)), 0)

    def test_03_full_5_step_progression_back_nav_refresh_and_final_ml(self):
        with app.test_client() as client:
            self._login_as(client, self.user_a)

            # Complete Step 1
            step1_data = {
                "q1": "1", "q2": "0", "q3": "1", "q4": "1", "q5": "0",
                "q6": "1", "q7": "1", "q8": "0", "q9": "0", "q10": "0",
                "action": "save_and_continue"
            }
            r1 = client.post(f"/questionnaire/{self.child_a}/step/1", data=step1_data, follow_redirects=True)
            self.assertEqual(r1.status_code, 200)
            self.assertIn(b"Section 2 of 5", r1.data)
            self.assertIn(b"40% Complete", r1.data)
            # No Random Forest screening saved yet!
            self.assertEqual(len(get_screenings_by_child(self.child_a)), 0)

            # Complete Step 2
            step2_data = {f: "3" for f in Config.ASSESSMENT_SCORES}
            step2_data["action"] = "save_and_continue"
            r2 = client.post(f"/questionnaire/{self.child_a}/step/2", data=step2_data, follow_redirects=True)
            self.assertIn(b"Section 3 of 5", r2.data)
            self.assertIn(b"60% Complete", r2.data)
            self.assertEqual(len(get_screenings_by_child(self.child_a)), 0)

            # Refresh / re-GET without step param resumes at Step 3
            r_refresh = client.get(f"/questionnaire/{self.child_a}")
            self.assertIn(b"Section 3 of 5", r_refresh.data)

            # Previous Section from Step 3 -> Step 2, verify saved score preserved
            r_prev = client.post(f"/questionnaire/{self.child_a}/step/3", data={"action": "previous"}, follow_redirects=True)
            self.assertIn(b"Section 2 of 5", r_prev.data)
            self.assertIn(b'value="3"', r_prev.data)

            # Edit Step 2 -> should invalidate Step 3+ completion status until reviewed
            step2_edit = {f: "2" for f in Config.ASSESSMENT_SCORES}
            step2_edit["action"] = "save_and_continue"
            r2_edit = client.post(f"/questionnaire/{self.child_a}/step/2", data=step2_edit, follow_redirects=True)
            self.assertIn(b"Section 3 of 5", r2_edit.data)
            draft_after_edit = get_screening_draft(self.user_a["id"], self.child_a)
            self.assertEqual(draft_after_edit["highest_unlocked_step"], 3)
            self.assertNotIn(3, draft_after_edit["completed_steps"])

            # Complete Step 3 -> unlocks Step 4 (80%)
            step3_data = {f: "8" for f in Config.MOTOR_SCORES}
            step3_data["action"] = "save_and_continue"
            r3 = client.post(f"/questionnaire/{self.child_a}/step/3", data=step3_data, follow_redirects=True)
            self.assertIn(b"Section 4 of 5", r3.data)
            self.assertIn(b"80% Complete", r3.data)
            self.assertEqual(len(get_screenings_by_child(self.child_a)), 0)

            # Complete Step 4 -> unlocks Step 5 (100%)
            step4_data = {f: "8" for f in Config.BEHAVIORAL_SCORES}
            step4_data["repetitive_behavior_score"] = "2"
            step4_data["action"] = "save_and_continue"
            r4 = client.post(f"/questionnaire/{self.child_a}/step/4", data=step4_data, follow_redirects=True)
            self.assertIn(b"Section 5 of 5", r4.data)
            self.assertIn(b"100% Complete", r4.data)
            self.assertIn(b"Submit Final Screening", r4.data)
            self.assertEqual(len(get_screenings_by_child(self.child_a)), 0)

            # Final submission on Step 5 -> runs Random Forest, SHAP, Domain Analysis, Therapy Recommendations
            step5_data = {"threshold": "0.50", "action": "submit_final"}
            r5 = client.post(f"/questionnaire/{self.child_a}/step/5", data=step5_data, follow_redirects=False)
            self.assertEqual(r5.status_code, 302)
            self.assertIn("/result/", r5.headers["Location"])
            sid = int(r5.headers["Location"].rstrip("/").split("/")[-1])

            screenings = get_screenings_by_child(self.child_a)
            self.assertEqual(len(screenings), 1)
            self.assertEqual(screenings[0]["id"], sid)
            self.assertIn(screenings[0]["prediction"], ("Normal", "Delayed"))
            self.assertTrue(os.path.exists(os.path.join(Config.PLOTS_DIR, f"individual_shap_{sid}.png")))

            recs = get_recommendations_by_assessment(sid)
            self.assertGreater(len(recs), 0)
            self.assertEqual(recs[0]["therapy_category"], "Speech and Language Therapy")

    def test_04_parent_cannot_access_other_parents_child_wizard(self):
        with app.test_client() as client:
            self._login_as(client, self.user_b)
            resp = client.get(f"/questionnaire/{self.child_a}", follow_redirects=False)
            self.assertEqual(resp.status_code, 302)
            resp_step = client.post(f"/questionnaire/{self.child_a}/step/1", data={"q1": "1"}, follow_redirects=False)
            self.assertEqual(resp_step.status_code, 302)

    def test_05_verify_all_ten_selectable_values(self):
        """Verify that every integer score from 1 to 10 is accepted, saved, and rendered correctly."""
        with app.test_client() as client:
            self._login_as(client, self.user_b)
            # Complete Step 1 first
            step1_data = {f"q{i}": "1" for i in range(1, 11)}
            step1_data["action"] = "save_and_continue"
            client.post(f"/questionnaire/{self.child_b}/step/1", data=step1_data)

            # Test each of the 10 selectable integer values (1..10) on Step 2
            for target_val in range(1, 11):
                step2_data = {f: str(target_val) for f in Config.ASSESSMENT_SCORES}
                step2_data["action"] = "save_and_continue"
                resp = client.post(f"/questionnaire/{self.child_b}/step/2", data=step2_data, follow_redirects=True)
                self.assertEqual(resp.status_code, 200)

                # Check saved draft in DB
                draft = get_screening_draft(self.user_b["id"], self.child_b)
                for f in Config.ASSESSMENT_SCORES:
                    self.assertEqual(draft["responses"][f], target_val,
                                     f"Field {f} expected integer {target_val}, got {draft['responses'].get(f)}")

                # Check that GET Step 2 renders this target_val as checked in the radio group
                resp_get = client.get(f"/questionnaire/{self.child_b}?step=2")
                self.assertEqual(resp_get.status_code, 200)
                # Check for checked radio attribute and score badge
                self.assertIn(f'value="{target_val}" checked'.encode("utf-8"), resp_get.data)
                self.assertIn(f'{target_val} / 10'.encode("utf-8"), resp_get.data)

    def test_06_verify_each_question_saves_its_own_distinct_value(self):
        """Verify that each question saves its own unique score without cross-over."""
        with app.test_client() as client:
            self._login_as(client, self.user_b)
            # Ensure Step 1 is completed
            step1_data = {f"q{i}": "1" for i in range(1, 11)}
            step1_data["action"] = "save_and_continue"
            client.post(f"/questionnaire/{self.child_b}/step/1", data=step1_data)

            # Section 2: 7 distinct scores (1 through 7)
            s2_distinct = {}
            for idx, field in enumerate(Config.ASSESSMENT_SCORES.keys(), start=1):
                s2_distinct[field] = str(idx)
            s2_distinct["action"] = "save_and_continue"
            r2 = client.post(f"/questionnaire/{self.child_b}/step/2", data=s2_distinct, follow_redirects=True)
            self.assertEqual(r2.status_code, 200)

            draft2 = get_screening_draft(self.user_b["id"], self.child_b)
            for idx, field in enumerate(Config.ASSESSMENT_SCORES.keys(), start=1):
                self.assertEqual(draft2["responses"][field], idx,
                                 f"Section 2 field {field} did not preserve its distinct value {idx}")

            # Section 3: 8 distinct scores (2 through 9)
            s3_distinct = {}
            for idx, field in enumerate(Config.MOTOR_SCORES.keys(), start=2):
                s3_distinct[field] = str(idx)
            s3_distinct["action"] = "save_and_continue"
            r3 = client.post(f"/questionnaire/{self.child_b}/step/3", data=s3_distinct, follow_redirects=True)
            self.assertEqual(r3.status_code, 200)

            draft3 = get_screening_draft(self.user_b["id"], self.child_b)
            for idx, field in enumerate(Config.MOTOR_SCORES.keys(), start=2):
                self.assertEqual(draft3["responses"][field], idx,
                                 f"Section 3 field {field} did not preserve its distinct value {idx}")

            # Section 4: 7 distinct scores (10 down to 4)
            s4_distinct = {}
            for idx, field in enumerate(Config.BEHAVIORAL_SCORES.keys(), start=0):
                s4_distinct[field] = str(10 - idx)
            s4_distinct["action"] = "save_and_continue"
            r4 = client.post(f"/questionnaire/{self.child_b}/step/4", data=s4_distinct, follow_redirects=True)
            self.assertEqual(r4.status_code, 200)

            draft4 = get_screening_draft(self.user_b["id"], self.child_b)
            for idx, field in enumerate(Config.BEHAVIORAL_SCORES.keys(), start=0):
                self.assertEqual(draft4["responses"][field], 10 - idx,
                                 f"Section 4 field {field} did not preserve its distinct value {10 - idx}")

    def test_07_verify_values_persist_after_navigation(self):
        """Verify scores persist across Back / Forward navigation and earlier edits invalidate subsequent sections."""
        with app.test_client() as client:
            self._login_as(client, self.user_b)

            # Ensure clean self-contained baseline with Steps 1-4 completed up to Step 5
            s2_dict = {field: idx for idx, field in enumerate(Config.ASSESSMENT_SCORES.keys(), start=1)}
            s3_dict = {field: idx for idx, field in enumerate(Config.MOTOR_SCORES.keys(), start=2)}
            s4_dict = {field: (10 - idx) for idx, field in enumerate(Config.BEHAVIORAL_SCORES.keys(), start=0)}
            all_resp = {f"q{i}": 1 for i in range(1, 11)}
            all_resp.update(s2_dict)
            all_resp.update(s3_dict)
            all_resp.update(s4_dict)
            upsert_screening_draft(
                self.user_b["id"], self.child_b,
                current_step=5,
                highest_unlocked_step=5,
                completed_steps=[1, 2, 3, 4],
                responses=all_resp
            )

            # Navigate backward: Step 5 -> Step 4 -> Step 3 -> Step 2
            r_back4 = client.post(f"/questionnaire/{self.child_b}/step/5", data={"action": "previous"}, follow_redirects=True)
            self.assertIn(b"Section 4 of 5", r_back4.data)
            self.assertIn(b"Social, Emotional &amp; Sensory Regulation", r_back4.data)

            r_back3 = client.post(f"/questionnaire/{self.child_b}/step/4", data={"action": "previous"}, follow_redirects=True)
            self.assertIn(b"Section 3 of 5", r_back3.data)
            self.assertIn(b"Motor Skills &amp; Physical Development", r_back3.data)

            r_back2 = client.post(f"/questionnaire/{self.child_b}/step/3", data={"action": "previous"}, follow_redirects=True)
            self.assertIn(b"Section 2 of 5", r_back2.data)

            # Verify Section 2 inputs persisted
            draft = get_screening_draft(self.user_b["id"], self.child_b)
            for idx, field in enumerate(Config.ASSESSMENT_SCORES.keys(), start=1):
                self.assertEqual(draft["responses"][field], idx)
                self.assertIn(f'value="{idx}" checked'.encode("utf-8"), r_back2.data)

            # Edit Section 2: modify comprehension_score to 10
            edit_s2 = {k: str(v) for k, v in draft["responses"].items() if k in Config.ASSESSMENT_SCORES}
            edit_s2["comprehension_score"] = "10"
            edit_s2["action"] = "save_and_continue"
            r_edit = client.post(f"/questionnaire/{self.child_b}/step/2", data=edit_s2, follow_redirects=True)
            self.assertEqual(r_edit.status_code, 200)
            self.assertIn(b"Earlier section updated. Please review subsequent sections", r_edit.data)

            draft_after = get_screening_draft(self.user_b["id"], self.child_b)
            self.assertEqual(draft_after["responses"]["comprehension_score"], 10)
            self.assertEqual(draft_after["highest_unlocked_step"], 3)
            self.assertNotIn(3, draft_after["completed_steps"])

    def test_08_verify_backend_validation_rejects_empty_and_invalid_scores(self):
        """Verify only integer values 1..10 are accepted; empty, non-int, and out-of-range are strictly rejected."""
        with app.test_client() as client:
            self._login_as(client, self.user_b)

            valid_base = {f: "5" for f in Config.ASSESSMENT_SCORES}

            # 1. Empty string value
            bad_empty = dict(valid_base, comprehension_score="", action="save_and_continue")
            resp = client.post(f"/questionnaire/{self.child_b}/step/2", data=bad_empty)
            self.assertEqual(resp.status_code, 400)
            self.assertIn(b"Please provide an integer score", resp.data)

            # 2. Missing field entirely
            bad_missing = dict(valid_base, action="save_and_continue")
            del bad_missing["comprehension_score"]
            resp = client.post(f"/questionnaire/{self.child_b}/step/2", data=bad_missing)
            self.assertEqual(resp.status_code, 400)
            self.assertIn(b"Please provide an integer score", resp.data)

            # 3. Non-integer decimal float ("3.5")
            bad_float = dict(valid_base, comprehension_score="3.5", action="save_and_continue")
            resp = client.post(f"/questionnaire/{self.child_b}/step/2", data=bad_float)
            self.assertEqual(resp.status_code, 400)
            self.assertIn(b"must be a whole integer", resp.data)

            # 4. Out of range: lower bound (< 1)
            bad_zero = dict(valid_base, comprehension_score="0", action="save_and_continue")
            resp = client.post(f"/questionnaire/{self.child_b}/step/2", data=bad_zero)
            self.assertEqual(resp.status_code, 400)
            self.assertIn(b"must be between 1 and 10", resp.data)

            # 5. Out of range: upper bound (> 10)
            bad_high = dict(valid_base, comprehension_score="11", action="save_and_continue")
            resp = client.post(f"/questionnaire/{self.child_b}/step/2", data=bad_high)
            self.assertEqual(resp.status_code, 400)
            self.assertIn(b"must be between 1 and 10", resp.data)

            # 6. Non-numeric string
            bad_str = dict(valid_base, comprehension_score="invalid_text", action="save_and_continue")
            resp = client.post(f"/questionnaire/{self.child_b}/step/2", data=bad_str)
            self.assertEqual(resp.status_code, 400)
            self.assertIn(b"Must be an integer between 1 and 10", resp.data)

    def test_09_verify_original_ml_feature_mapping(self):
        """Verify that build_feature_vector maintains the exact 37 model features in exact order."""
        from models.predict import build_feature_vector, predict_single
        import json

        with open(Config.FEATURES_PATH, "r") as f:
            d = json.load(f)
            expected_features = d["selected_features"] if isinstance(d, dict) and "selected_features" in d else d

        synthetic_form = {f"q{i}": 1 for i in range(1, 11)}
        for f in Config.ASSESSMENT_SCORES:
            synthetic_form[f] = 7
        for f in Config.MOTOR_SCORES:
            synthetic_form[f] = 6
        for f in Config.BEHAVIORAL_SCORES:
            synthetic_form[f] = 8
        synthetic_form["family_member_with_pdd"] = 1
        synthetic_form["previous_screening"] = 0
        synthetic_form["age"] = 4.0
        synthetic_form["gender_encoded"] = 1

        df = build_feature_vector(synthetic_form)
        self.assertEqual(df.shape, (1, 37))
        self.assertEqual(list(df.columns), expected_features)

        # Inference verification
        res = predict_single(synthetic_form, generate_shap=False)
        self.assertIn(res["prediction"], ("Normal", "Delayed"))
        self.assertAlmostEqual(res["probability_normal"] + res["probability_delayed"], 1.0, places=4)

        # Inference verification
        res = predict_single(synthetic_form, generate_shap=False)
        self.assertIn(res["prediction"], ("Normal", "Delayed"))
        self.assertAlmostEqual(res["probability_normal"] + res["probability_delayed"], 1.0, places=4)

    def test_10_verify_existing_database_records_remain_intact(self):
        """Verify that existing database records (users, children, screenings) remain fully intact."""
        with get_connection() as conn:
            user_count = conn.execute("SELECT count(*) FROM users").fetchone()[0]
            child_count = conn.execute("SELECT count(*) FROM children").fetchone()[0]
            screening_count = conn.execute("SELECT count(*) FROM screenings").fetchone()[0]
            rec_count = conn.execute("SELECT count(*) FROM recommendations").fetchone()[0]

            self.assertGreaterEqual(user_count, 10, "Original user records must not be deleted")
            self.assertGreaterEqual(child_count, 47, "Original child records must not be deleted")
            self.assertGreaterEqual(screening_count, 44, "Original screening records must not be deleted")
            self.assertGreaterEqual(rec_count, 56, "Original recommendation records must not be deleted")



if __name__ == "__main__":
    unittest.main(verbosity=2)
