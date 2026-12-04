"""
test_app.py
===========
Flask Integration & End-to-End Workflow Tests
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP
"""

import os
import sys
import unittest
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import app
from database.database import init_db, get_connection


class TestFlaskIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()

    def setUp(self):
        self.email = "testparent@example.com"
        self.password = "password123"

    def test_01_home_page(self):
        """Verifies home landing page returns HTTP 200."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Child Development", response.data)

    def test_02_registration_and_login(self):
        """Verifies parent registration and subsequent login."""
        # Registration
        reg_data = {
            "name": "Test Parent",
            "email": self.email,
            "password": self.password,
            "confirm_password": self.password
        }
        resp = self.client.post("/register", data=reg_data, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)

        # Logout
        self.client.get("/logout", follow_redirects=True)

        # Login
        login_data = {"email": self.email, "password": self.password}
        resp_login = self.client.post("/login", data=login_data, follow_redirects=True)
        self.assertEqual(resp_login.status_code, 200)
        self.assertIn(b"Dashboard", resp_login.data)

    def test_03_child_profile_creation(self):
        """Verifies child profile creation via /child-details."""
        # Login
        self.client.post("/login", data={"email": self.email, "password": self.password})

        child_data = {
            "name": "Little Charlie",
            "age": "3.5",
            "gender": "Male",
            "dob": "2023-01-15",
            "notes": "Testing child record"
        }
        resp = self.client.post("/child-details", data=child_data, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Little Charlie", resp.data)
        self.assertIn(b"Screening", resp.data)

    def test_04_prediction_and_result(self):
        """Verifies questionnaire submission, model prediction, and result display."""
        # Login
        self.client.post("/login", data={"email": self.email, "password": self.password})

        # Fetch child id
        with get_connection() as conn:
            row = conn.execute("SELECT id FROM children ORDER BY id DESC LIMIT 1").fetchone()
            child_id = row["id"]

        form_payload = {
            "child_id": str(child_id),
            "threshold": "0.50",
            # 10 Questions
            "q1": "1", "q2": "1", "q3": "0", "q4": "1", "q5": "1",
            "q6": "0", "q7": "1", "q8": "1", "q9": "1", "q10": "1",
            # Assessment Scores
            "comprehension_score": "7", "vocabulary_score": "7",
            "listening_skill_score": "6", "expression_score": "7",
            "speech_clarity_score": "6", "social_interaction_score": "7",
            "attention_span_score": "6",
            # Motor Scores
            "gross_motor_skills_score": "6", "fine_motor_skills_score": "6",
            "coordination_score": "6", "hand_eye_coordination_score": "6",
            "muscle_strength_score": "6", "daily_living_skills_score": "6",
            "mobility_score": "7", "balance_score": "6",
            # Behavioral Scores
            "sensory_processing_score": "6", "peer_interaction_score": "6",
            "group_participation_score": "6", "cooperation_score": "6",
            "behavioral_regulation_score": "6", "emotional_control_score": "6",
            "repetitive_behavior_score": "2",
            # Demographics
            "family_member_with_pdd": "0",
            "previous_screening": "1"
        }
        resp = self.client.post("/predict", data=form_payload, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Developmental Screening Result", resp.data)
        self.assertIn(b"Explainable AI: SHAP", resp.data)

    def test_05_dashboard_and_report(self):
        """Verifies dashboard display and report generation."""
        self.client.post("/login", data={"email": self.email, "password": self.password})

        # Dashboard check
        resp_dash = self.client.get("/dashboard")
        self.assertEqual(resp_dash.status_code, 200)
        self.assertIn(b"Children", resp_dash.data)

        # Get latest screening ID
        with get_connection() as conn:
            row = conn.execute("SELECT id FROM screenings ORDER BY id DESC LIMIT 1").fetchone()
            screening_id = row["id"]

        # HTML Report check
        resp_rep = self.client.get(f"/report/{screening_id}")
        self.assertEqual(resp_rep.status_code, 200)
        self.assertIn(b"CHILD DEVELOPMENT SCREENING REPORT", resp_rep.data)

        # PDF Report check
        resp_pdf = self.client.get(f"/report/{screening_id}?format=pdf")
        self.assertEqual(resp_pdf.status_code, 200)
        self.assertEqual(resp_pdf.mimetype, "application/pdf")


if __name__ == "__main__":
    unittest.main()
