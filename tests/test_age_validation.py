"""
test_age_validation.py
======================
Comprehensive frontend & backend age range validation tests (2.0 to 12.0 years inclusive).
Covers: 1.9 (reject), 2.0 (allow), 5.0 (allow), 10.0 (allow), 12.0 (allow), 12.1 (reject), 13.0 (reject).
"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from config import Config
from database.database import (
    init_db, get_connection, create_user, add_child,
    get_child_by_id, get_screenings_by_child, get_recommendations_by_assessment
)
from models.predict import predict_single


class TestAgeValidation(unittest.TestCase):
    """Test suite verifying strict 2 to 12 year age enforcement across UI, Flask, and ML prediction."""

    EXPECTED_MSG = (
        "Screening is available only for children aged 2 to 12 years, "
        "based on the supported dataset age range."
    )

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()
        init_db()

        cls.email = "age_validation_test_parent@example.com"
        cls.password = "TestPassword@123"

        conn = get_connection()
        try:
            conn.execute("DELETE FROM users WHERE email = ?", (cls.email,))
            conn.commit()
        finally:
            conn.close()

        cls.user = create_user("Age Test Parent", cls.email, cls.password, account_type="test")
        # Create valid child and pre-existing out-of-range child directly in DB
        cls.valid_child_id = add_child(cls.user["id"], "Valid Child", 5.0, "Female")
        cls.underage_child_id = add_child(cls.user["id"], "Existing Underage Child", 1.9, "Male")
        cls.overage_child_id = add_child(cls.user["id"], "Existing Overage Child", 13.0, "Female")

    @classmethod
    def tearDownClass(cls):
        conn = get_connection()
        try:
            conn.execute("DELETE FROM users WHERE email = ?", (cls.email,))
            conn.commit()
        finally:
            conn.close()

    def setUp(self):
        self.client.post("/login", data={"email": self.email, "password": self.password})

    @staticmethod
    def _sample_form_data(age):
        data = {f"q{i}": 1 for i in range(1, 11)}
        data["screening_score"] = 10
        for field in (
            "comprehension_score", "vocabulary_score", "listening_skill_score",
            "expression_score", "speech_clarity_score", "social_interaction_score",
            "attention_span_score", "coordination_score", "fine_motor_skills_score",
            "hand_eye_coordination_score", "gross_motor_skills_score", "muscle_strength_score",
            "daily_living_skills_score", "mobility_score", "balance_score",
            "sensory_processing_score", "peer_interaction_score", "group_participation_score",
            "cooperation_score", "behavioral_regulation_score", "emotional_control_score"
        ):
            data[field] = 7.0
        data["repetitive_behavior_score"] = 2.0
        data["age"] = age
        data["gender_encoded"] = 1
        data["family_member_with_pdd"] = 0
        data["previous_screening"] = 0
        return data

    def test_01_frontend_html_min_max_attributes(self):
        """Verify add/edit child template enforces min='2' and max='12' and exact validation feedback."""
        resp_add = self.client.get("/child/add")
        self.assertEqual(resp_add.status_code, 200)
        html_add = resp_add.data.decode("utf-8")
        self.assertIn('min="2"', html_add)
        self.assertIn('max="12"', html_add)
        self.assertNotIn('max="18"', html_add)
        self.assertIn(self.EXPECTED_MSG, html_add)

        resp_edit = self.client.get(f"/child/{self.valid_child_id}/edit")
        self.assertEqual(resp_edit.status_code, 200)
        html_edit = resp_edit.data.decode("utf-8")
        self.assertIn('min="2"', html_edit)
        self.assertIn('max="12"', html_edit)
        self.assertIn(self.EXPECTED_MSG, html_edit)

    def test_02_add_child_boundary_ages(self):
        """Verify Add Child rejects 1.9, 12.1, 13.0 and allows 2.0, 5.0, 10.0, 12.0."""
        for invalid_age in ["1.9", "12.1", "13.0"]:
            resp = self.client.post(
                "/child/add",
                data={"name": f"Reject_{invalid_age}", "age": invalid_age, "gender": "Male"},
                follow_redirects=True,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(self.EXPECTED_MSG.encode(), resp.data, f"Age {invalid_age} should be rejected")

        for valid_age in ["2.0", "5.0", "10.0", "12.0"]:
            resp = self.client.post(
                "/child/add",
                data={"name": f"Allow_{valid_age}", "age": valid_age, "gender": "Female"},
                follow_redirects=True,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(f"Child profile for Allow_{valid_age} created.".encode(), resp.data)
            self.assertNotIn(self.EXPECTED_MSG.encode(), resp.data)

    def test_03_edit_child_boundary_ages(self):
        """Verify Edit Child enforces [2.0, 12.0] inclusive and leaves DB unchanged on invalid age."""
        for invalid_age in ["1.9", "12.1", "13.0"]:
            resp = self.client.post(
                f"/child/{self.valid_child_id}/edit",
                data={"name": "Valid Child", "age": invalid_age, "gender": "Female"},
                follow_redirects=True,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(self.EXPECTED_MSG.encode(), resp.data, f"Edit age {invalid_age} should be rejected")
            child = get_child_by_id(self.valid_child_id, self.user["id"])
            self.assertNotEqual(float(child["age"]), float(invalid_age))

        for valid_age in ["2.0", "10.0", "12.0", "5.0"]:
            resp = self.client.post(
                f"/child/{self.valid_child_id}/edit",
                data={"name": "Valid Child", "age": valid_age, "gender": "Female"},
                follow_redirects=True,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Child profile updated.", resp.data)
            child = get_child_by_id(self.valid_child_id, self.user["id"])
            self.assertEqual(float(child["age"]), float(valid_age))

    def test_04_questionnaire_and_predict_block_existing_out_of_range_children(self):
        """Existing DB child records outside [2, 12] are preserved but blocked from screening/prediction."""
        payload = self._sample_form_data(13.0)
        payload["child_id"] = str(self.overage_child_id)
        payload["threshold"] = "0.50"

        for cid in (self.underage_child_id, self.overage_child_id):
            # 1. Questionnaire GET blocked
            r_q = self.client.get(f"/questionnaire/{cid}", follow_redirects=True)
            self.assertEqual(r_q.status_code, 200)
            self.assertIn(self.EXPECTED_MSG.encode(), r_q.data)
            self.assertNotIn(b"Developmental Screening Questionnaire", r_q.data)

            # 2. Questionnaire step POST blocked
            r_step = self.client.post(
                f"/questionnaire/{cid}/step/1",
                data={f"q{i}": "1" for i in range(1, 11)},
                follow_redirects=True,
            )
            self.assertEqual(r_step.status_code, 200)
            self.assertIn(self.EXPECTED_MSG.encode(), r_step.data)

            # 3. Direct /predict POST blocked with 0 screenings/recommendations created
            p_copy = dict(payload)
            p_copy["child_id"] = str(cid)
            r_pred = self.client.post("/predict", data=p_copy, follow_redirects=True)
            self.assertEqual(r_pred.status_code, 200)
            self.assertIn(self.EXPECTED_MSG.encode(), r_pred.data)
            self.assertEqual(len(get_screenings_by_child(cid)), 0)

            # 4. Existing DB child record preserved untouched
            self.assertIsNotNone(get_child_by_id(cid, self.user["id"]))

    def test_05_predict_single_direct_guard(self):
        """Direct predict_single() calls reject ages < 2 or > 12 and allow [2.0, 12.0]."""
        for invalid_age in [1.9, 12.1, 13.0, None, ""]:
            with self.assertRaises(ValueError) as ctx:
                predict_single(self._sample_form_data(invalid_age), generate_shap=False)
            self.assertEqual(str(ctx.exception), self.EXPECTED_MSG)

        for valid_age in [2.0, 5.0, 10.0, 12.0]:
            res = predict_single(self._sample_form_data(valid_age), generate_shap=False)
            self.assertIn(res["prediction"], ("Normal", "Delayed"))
            self.assertAlmostEqual(res["probability_normal"] + res["probability_delayed"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
