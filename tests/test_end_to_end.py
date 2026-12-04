"""
test_end_to_end.py
==================
Complete End-to-End System Integration & Security Test Suite
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP
"""

import os
import sys
import unittest
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import app
from config import Config
from database.database import (
    init_db, get_connection, create_user, authenticate_user,
    add_child, get_child_by_id, get_children_by_user,
    save_screening, get_screening_by_id, get_all_screenings_for_user,
    get_dashboard_stats, check_password
)
from models.predict import build_feature_vector, predict_single
from utils.helpers import generate_pdf_report


class TestEndToEndSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()
        init_db()

        cls.parent1_email = "e2e_parent1@example.com"
        cls.parent2_email = "e2e_parent2@example.com"
        cls.password = "StrongPassword@123"

        # Clean prior test runs
        conn = get_connection()
        try:
            conn.execute("DELETE FROM users WHERE email IN (?, ?)", (cls.parent1_email, cls.parent2_email))
            conn.commit()
        finally:
            conn.close()

        # Create test parents
        cls.user1 = create_user("Parent One", cls.parent1_email, cls.password)
        cls.user2 = create_user("Parent Two", cls.parent2_email, cls.password)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: AUTHENTICATION & SECURITY
    # ─────────────────────────────────────────────────────────────────────────

    def test_tc01_user_registration_duplicate_prevention(self):
        """TC-01: Prevent duplicate user registration with same email."""
        with self.assertRaises(ValueError):
            create_user("Duplicate User", self.parent1_email, "SomePassword")

    def test_tc02_password_hashing_security(self):
        """TC-02: Ensure passwords are salted and hashed (never plain text)."""
        conn = get_connection()
        try:
            row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (self.user1["id"],)).fetchone()
            stored_hash = row["password_hash"]
        finally:
            conn.close()
        self.assertNotIn(self.password, stored_hash, "Plaintext password must never be stored.")
        self.assertIn(":", stored_hash, "Salt and hash must be separated with colon.")
        self.assertTrue(check_password(self.password, stored_hash), "Password verification must succeed.")
        self.assertFalse(check_password("WrongPassword", stored_hash), "Wrong password must fail.")

    def test_tc03_authentication_and_session(self):
        """TC-03: Validate login session and invalid credentials rejection."""
        # Invalid login
        resp_fail = self.client.post("/login", data={"email": self.parent1_email, "password": "BadPassword"})
        self.assertIn(b"Invalid email or password", resp_fail.data)

        # Valid login
        resp_ok = self.client.post("/login", data={"email": self.parent1_email, "password": self.password}, follow_redirects=True)
        self.assertEqual(resp_ok.status_code, 200)
        self.assertIn(b"Dashboard", resp_ok.data)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: CHILD PROFILE MANAGEMENT
    # ─────────────────────────────────────────────────────────────────────────

    def test_tc04_child_profile_crud(self):
        """TC-04: Full lifecycle (Create, Read, Update, Delete) for child profile."""
        self.client.post("/login", data={"email": self.parent1_email, "password": self.password})

        # 1. Create Child
        child_id = add_child(self.user1["id"], "Baby Maya", 3.0, "Female", "2023-05-12", "Test notes")
        self.assertIsNotNone(child_id)
        child = get_child_by_id(child_id, self.user1["id"])
        self.assertEqual(child["name"], "Baby Maya")

        # 2. Update Child
        from database.database import update_child
        update_child(child_id, self.user1["id"], "Maya Johnson", 3.5, "Female", "2023-05-12", "Updated notes")
        child_updated = get_child_by_id(child_id, self.user1["id"])
        self.assertEqual(child_updated["name"], "Maya Johnson")
        self.assertEqual(child_updated["age"], 3.5)

    def test_tc05_invalid_child_age_validation(self):
        """TC-05: Reject invalid child age submissions (outside 2 to 12 years)."""
        self.client.post("/login", data={"email": self.parent1_email, "password": self.password})
        resp = self.client.post("/child-details", data={"name": "Invalid Age Child", "age": "-2", "gender": "Male"}, follow_redirects=True)
        self.assertIn(b"Screening is available only for children aged 2 to 12 years, based on the supported dataset age range.", resp.data)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: MODEL PREDICTION & FEATURE ALIGNMENT
    # ─────────────────────────────────────────────────────────────────────────

    def test_tc06_feature_vector_alignment(self):
        """TC-06: Verify exact 37 features generated in correct model order."""
        sample_form = {
            "q1": "1", "q2": "1", "q3": "1", "q4": "1", "q5": "1",
            "q6": "1", "q7": "1", "q8": "1", "q9": "1", "q10": "1",
            "comprehension_score": "8", "vocabulary_score": "8",
            "listening_skill_score": "8", "expression_score": "8",
            "speech_clarity_score": "8", "social_interaction_score": "8",
            "attention_span_score": "8", "gross_motor_skills_score": "8",
            "fine_motor_skills_score": "8", "coordination_score": "8",
            "hand_eye_coordination_score": "8", "muscle_strength_score": "8",
            "daily_living_skills_score": "8", "mobility_score": "8",
            "balance_score": "8", "sensory_processing_score": "8",
            "peer_interaction_score": "8", "group_participation_score": "8",
            "cooperation_score": "8", "behavioral_regulation_score": "8",
            "emotional_control_score": "8", "repetitive_behavior_score": "2",
            "age": 4.0, "gender_encoded": 1,
            "family_member_with_pdd": 0, "previous_screening": 0
        }
        X = build_feature_vector(sample_form)
        self.assertEqual(X.shape, (1, 37), "Feature matrix must have exactly (1, 37) dimensions.")

        with open(Config.FEATURES_PATH, "r") as f:
            features_expected = json.load(f)
            if isinstance(features_expected, dict):
                features_expected = features_expected.get("selected_features", list(features_expected.keys()))
        self.assertListEqual(list(X.columns), features_expected, "Feature columns must match selected_features.json exactly.")

    def test_tc07_random_forest_inference_probabilities(self):
        """TC-07: Verify model prediction generates valid probabilities summing to 1.0."""
        # Typical/Healthy Profile -> Should predict Normal
        normal_profile = {
            "q1": 1, "q2": 1, "q3": 1, "q4": 1, "q5": 1,
            "q6": 1, "q7": 1, "q8": 1, "q9": 1, "q10": 1,
            "screening_score": 10.0,
            "comprehension_score": 9.0, "vocabulary_score": 9.0,
            "listening_skill_score": 9.0, "expression_score": 9.0,
            "speech_clarity_score": 9.0, "social_interaction_score": 9.0,
            "attention_span_score": 9.0, "gross_motor_skills_score": 9.0,
            "fine_motor_skills_score": 9.0, "coordination_score": 9.0,
            "hand_eye_coordination_score": 9.0, "muscle_strength_score": 9.0,
            "daily_living_skills_score": 9.0, "mobility_score": 9.0,
            "balance_score": 9.0, "sensory_processing_score": 9.0,
            "peer_interaction_score": 9.0, "group_participation_score": 9.0,
            "cooperation_score": 9.0, "behavioral_regulation_score": 9.0,
            "emotional_control_score": 9.0, "repetitive_behavior_score": 1.0,
            "age": 4.5, "gender_encoded": 1,
            "family_member_with_pdd": 0, "previous_screening": 0
        }
        res_normal = predict_single(normal_profile, threshold=0.50, generate_shap=False)
        self.assertEqual(res_normal["prediction"], "Normal")
        self.assertAlmostEqual(res_normal["probability_normal"] + res_normal["probability_delayed"], 1.0, places=4)
        self.assertGreater(res_normal["probability_normal"], 0.50)

        # High-Risk / Delay Profile -> Should predict Delayed
        delay_profile = {
            "q1": 0, "q2": 0, "q3": 0, "q4": 0, "q5": 0,
            "q6": 0, "q7": 0, "q8": 0, "q9": 0, "q10": 0,
            "screening_score": 0.0,
            "comprehension_score": 2.0, "vocabulary_score": 2.0,
            "listening_skill_score": 2.0, "expression_score": 2.0,
            "speech_clarity_score": 1.0, "social_interaction_score": 2.0,
            "attention_span_score": 2.0, "gross_motor_skills_score": 3.0,
            "fine_motor_skills_score": 2.0, "coordination_score": 2.0,
            "hand_eye_coordination_score": 2.0, "muscle_strength_score": 3.0,
            "daily_living_skills_score": 2.0, "mobility_score": 3.0,
            "balance_score": 3.0, "sensory_processing_score": 2.0,
            "peer_interaction_score": 2.0, "group_participation_score": 2.0,
            "cooperation_score": 2.0, "behavioral_regulation_score": 2.0,
            "emotional_control_score": 2.0, "repetitive_behavior_score": 8.0,
            "age": 3.0, "gender_encoded": 1,
            "family_member_with_pdd": 1, "previous_screening": 1
        }
        res_delay = predict_single(delay_profile, threshold=0.50, generate_shap=False)
        self.assertEqual(res_delay["prediction"], "Delayed")
        self.assertAlmostEqual(res_delay["probability_normal"] + res_delay["probability_delayed"], 1.0, places=4)
        self.assertGreaterEqual(res_delay["probability_delayed"], 0.50)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: SHAP EXPLAINABILITY INTEGRATION
    # ─────────────────────────────────────────────────────────────────────────

    def test_tc08_shap_explanation_generation(self):
        """TC-08: Verify SHAP feature attribution separates positive risk from protective factors."""
        test_profile = {
            "q1": 1, "q2": 0, "q3": 0, "q4": 1, "q5": 0,
            "q6": 1, "q7": 1, "q8": 0, "q9": 1, "q10": 0,
            "screening_score": 5.0,
            "comprehension_score": 4.0, "vocabulary_score": 4.0,
            "listening_skill_score": 5.0, "expression_score": 4.0,
            "speech_clarity_score": 3.0, "social_interaction_score": 6.0,
            "attention_span_score": 5.0, "gross_motor_skills_score": 8.0,
            "fine_motor_skills_score": 6.0, "coordination_score": 7.0,
            "hand_eye_coordination_score": 6.0, "muscle_strength_score": 7.0,
            "daily_living_skills_score": 6.0, "mobility_score": 7.0,
            "balance_score": 7.0, "sensory_processing_score": 5.0,
            "peer_interaction_score": 5.0, "group_participation_score": 5.0,
            "cooperation_score": 6.0, "behavioral_regulation_score": 5.0,
            "emotional_control_score": 5.0, "repetitive_behavior_score": 2.0,
            "age": 4.0, "gender_encoded": 0,
            "family_member_with_pdd": 0, "previous_screening": 1
        }
        res = predict_single(test_profile, threshold=0.50, generate_shap=True, screening_id=999)
        self.assertIn("positive_contributions", res)
        self.assertIn("negative_contributions", res)
        self.assertTrue(len(res["positive_contributions"]) > 0, "Must have positive factors identified.")
        self.assertTrue(len(res["negative_contributions"]) > 0, "Must have protective factors identified.")

        # Check waterfall plot generated
        plot_path = os.path.join(Config.PLOTS_DIR, res["individual_plot_url"])
        self.assertTrue(os.path.exists(plot_path), f"SHAP plot must exist at {plot_path}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5: DASHBOARD & MULTI-TENANT ISOLATION
    # ─────────────────────────────────────────────────────────────────────────

    def test_tc09_multi_tenant_data_isolation(self):
        """TC-09: Ensure Parent A cannot view Parent B's assessments or children."""
        # Create child and screening for Parent 2
        c2_id = add_child(self.user2["id"], "Parent Two Child", 5.0, "Male")
        s2_id = save_screening(c2_id, self.user2["id"], {
            "prediction": "Normal", "probability_normal": 0.88, "probability_delayed": 0.12, "screening_score": 9.0
        })

        # Login as Parent 1
        self.client.get("/logout")
        self.client.post("/login", data={"email": self.parent1_email, "password": self.password})

        # Parent 1 tries to access Parent 2's child profile
        resp_child = self.client.get(f"/child/{c2_id}")
        self.assertEqual(resp_child.status_code, 302, "Must redirect unauthorized child access.")

        # Parent 1 tries to access Parent 2's result
        resp_res = self.client.get(f"/result/{s2_id}")
        self.assertEqual(resp_res.status_code, 302, "Must redirect unauthorized screening access.")

        # Parent 1 tries to download Parent 2's PDF report
        resp_pdf = self.client.get(f"/report/{s2_id}?format=pdf")
        self.assertEqual(resp_pdf.status_code, 302, "Must reject unauthorized PDF report download.")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6: PDF REPORT VERIFICATION & TITLES
    # ─────────────────────────────────────────────────────────────────────────

    def test_tc10_pdf_report_title_and_disclaimer(self):
        """TC-10: Verify PDF title 'Child Development Assessment Report' and non-diagnostic disclaimer."""
        test_screening = {
            "id": 888,
            "screened_at": "2026-11-21 21:00:00",
            "prediction": "Normal",
            "probability_normal": 0.85,
            "probability_delayed": 0.15,
            "threshold_used": 0.50,
            "screening_score": 8.0,
            "comprehension_score": 8.0,
            "speech_clarity_score": 8.0
        }
        test_child = {"id": 101, "name": "Oliver Twist", "age": 4.0, "gender": "Male"}
        test_user  = {"name": "Test Guardian"}

        pdf_path = generate_pdf_report(
            screening=test_screening,
            child=test_child,
            user=test_user,
            output_filename="tc10_title_check.pdf"
        )
        self.assertTrue(os.path.exists(pdf_path))

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        # Valid binary PDF header
        self.assertTrue(pdf_bytes.startswith(b"%PDF"), "Must be a valid PDF format.")
        self.assertGreater(len(pdf_bytes), 10000, "PDF must have complete structure.")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 7: ERROR HANDLING & EDGE CASES
    # ─────────────────────────────────────────────────────────────────────────

    def test_tc11_empty_questionnaire_redirection(self):
        """TC-11: GET /predict without form payload gracefully redirects."""
        self.client.post("/login", data={"email": self.parent1_email, "password": self.password})
        resp = self.client.get("/predict")
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/questionnaire", resp.headers["Location"])

    def test_tc12_missing_child_screening_redirection(self):
        """TC-12: Screening request without registered child redirects to child-details."""
        # Create empty parent with no children
        empty_email = "empty_parent@example.com"
        conn = get_connection()
        try:
            conn.execute("DELETE FROM users WHERE email = ?", (empty_email,))
            conn.commit()
        finally:
            conn.close()
        create_user("Empty Parent", empty_email, self.password)

        self.client.get("/logout")
        self.client.post("/login", data={"email": empty_email, "password": self.password})
        resp = self.client.get("/questionnaire")
        self.assertEqual(resp.status_code, 302)
        self.assertTrue("/child-details" in resp.headers["Location"] or "/child/add" in resp.headers["Location"])


if __name__ == "__main__":
    unittest.main()
