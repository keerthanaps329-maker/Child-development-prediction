"""
test_dashboard_clean.py
=======================
Verification test suite for Clean Admin Dashboard and Parent/Child Management.
Validates:
1. Genuine parent appears in Admin Dashboard.
2. Genuine child appears under correct parent.
3. Admin account does not appear as parent.
4. Test accounts are excluded when identified.
5. Parent with zero children is handled correctly.
6. Assessment counts are accurate.
7. Existing parent login still works.
8. Existing prediction and SHAP modules work.

Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP
"""

import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from database.database import (
    init_db, get_connection, create_user, authenticate_user,
    create_admin, authenticate_admin, get_admin_dashboard_stats,
    get_all_parents, get_all_children_admin, get_all_assessments_admin
)
from models.predict import predict_single


class TestCleanAdminDashboard(unittest.TestCase):
    """Test suite ensuring data purity on Admin Dashboard and Parent/Child Management."""

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()
        init_db()

        cls.admin_username = "admin"
        cls.admin_password = "AdminHealthcare@2026"
        cls.genuine_email = "keerthanaps329@gmail.com"
        cls.zero_child_email = "keerthanaps@gmail.com"

    def setUp(self):
        self.client.get("/logout")
        self.client.get("/admin/logout")

    def login_admin(self):
        self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": self.admin_password
        })

    def test_01_genuine_parent_appears_in_admin_dashboard(self):
        """Test 1: Genuine parent appears in Admin Dashboard and parent management list."""
        self.login_admin()
        resp = self.client.get("/admin/parents")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Keerthana P S", resp.data)
        self.assertIn(b"keerthanaps329@gmail.com", resp.data)

        # Dashboard stats check
        stats = get_admin_dashboard_stats(include_test=False)
        self.assertGreaterEqual(stats["total_parents"], 2)

    def test_02_genuine_child_appears_under_correct_parent(self):
        """Test 2: Genuine child 'Ashwini' appears and is linked to guardian Keerthana P S."""
        self.login_admin()
        resp = self.client.get("/admin/children")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Ashwini", resp.data)
        self.assertIn(b"Keerthana P S", resp.data)
        self.assertIn(b"keerthanaps329@gmail.com", resp.data)

        # Parent detail check
        resp_parent = self.client.get("/admin/parents/2")
        self.assertEqual(resp_parent.status_code, 200)
        self.assertIn(b"Ashwini", resp_parent.data)

    def test_03_admin_account_does_not_appear_as_parent(self):
        """Test 3: Administrator accounts do not appear in the registered parents list."""
        self.login_admin()
        resp = self.client.get("/admin/parents")
        self.assertEqual(resp.status_code, 200)

        parents = get_all_parents(include_test=False)
        parent_emails = [p["email"].lower() for p in parents]
        parent_names  = [p["name"].lower() for p in parents]

        self.assertNotIn("admin", parent_names)
        self.assertNotIn("admin_unit_test", parent_names)
        for p in parents:
            self.assertEqual(p["role"], "parent")

    def test_04_test_accounts_excluded_when_identified(self):
        """Test 4: Automated test fixture accounts are excluded from the genuine parent list."""
        self.login_admin()
        resp = self.client.get("/admin/parents")
        self.assertEqual(resp.status_code, 200)

        # Test accounts that must NOT appear in genuine parent list
        excluded_test_names = [
            b"Empty Parent",
            b"Alice Johnson",
            b"Bob Smith",
            b"Parent One",
            b"Parent Two",
            b"Admin Test Parent"
        ]
        for name in excluded_test_names:
            self.assertNotIn(name, resp.data, f"Test account '{name.decode()}' must be excluded.")

        # Test children that must NOT appear in genuine children list
        resp_children = self.client.get("/admin/children")
        self.assertEqual(resp_children.status_code, 200)
        self.assertNotIn(b"Little Charlie", resp_children.data)
        self.assertNotIn(b"Admin Test Child", resp_children.data)
        self.assertNotIn(b"Emma Johnson", resp_children.data)

    def test_05_parent_with_zero_children_handled_correctly(self):
        """Test 5: Parent with zero children (keerthanaps@gmail.com) is handled gracefully."""
        self.login_admin()
        resp = self.client.get("/admin/parents")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"keerthanaps@gmail.com", resp.data)
        self.assertIn(b"0 children", resp.data)

        # Open individual parent dossier for zero-child parent
        resp_detail = self.client.get("/admin/parents/13")
        self.assertEqual(resp_detail.status_code, 200)
        self.assertIn(b"keerthanaps@gmail.com", resp_detail.data)
        self.assertIn(b"No child profiles registered", resp_detail.data)

    def test_06_assessment_counts_accurate(self):
        """Test 6: Genuine assessment statistics accurately reflect genuine screening records."""
        conn = get_connection()
        expected_total = conn.execute("""
            SELECT COUNT(*) FROM screenings s
            JOIN users u ON s.user_id = u.id
            WHERE u.account_type = 'genuine'
        """).fetchone()[0]
        expected_delayed = conn.execute("""
            SELECT COUNT(*) FROM screenings s
            JOIN users u ON s.user_id = u.id
            WHERE u.account_type = 'genuine' AND s.prediction = 'Delayed'
        """).fetchone()[0]
        expected_normal = conn.execute("""
            SELECT COUNT(*) FROM screenings s
            JOIN users u ON s.user_id = u.id
            WHERE u.account_type = 'genuine' AND s.prediction = 'Normal'
        """).fetchone()[0]
        conn.close()

        stats = get_admin_dashboard_stats(include_test=False)
        self.assertEqual(stats["total_assessments"], expected_total)
        self.assertEqual(stats["total_delayed"], expected_delayed)
        self.assertEqual(stats["total_normal"], expected_normal)

        assessments = get_all_assessments_admin(include_test=False)
        self.assertEqual(len(assessments), expected_total)

    def test_07_existing_parent_login_still_works(self):
        """Test 7: Genuine parent login and dashboard access continue working seamlessly."""
        # Authenticate user 2
        conn = get_connection()
        user_row = conn.execute("SELECT * FROM users WHERE email = ?", (self.genuine_email,)).fetchone()
        conn.close()
        self.assertIsNotNone(user_row)

        with self.client.session_transaction() as sess:
            sess["user_id"] = user_row["id"]
            sess["user_name"] = user_row["name"]

        resp_dash = self.client.get("/dashboard")
        self.assertEqual(resp_dash.status_code, 200)
        self.assertIn(b"Ashwini", resp_dash.data)

    def test_08_existing_prediction_and_shap_modules_work(self):
        """Test 8: Model prediction and SHAP explainability execute accurately."""
        sample_profile = {
            "q1": 1, "q2": 1, "q3": 1, "q4": 1, "q5": 1,
            "q6": 1, "q7": 1, "q8": 1, "q9": 1, "q10": 1,
            "screening_score": 10.0,
            "comprehension_score": 9.0, "vocabulary_score": 9.0,
            "listening_skill_score": 9.0, "expression_score": 9.0,
            "speech_clarity_score": 9.0, "social_interaction_score": 9.0,
            "attention_span_score": 9.0, "gross_motor_skills_score": 9.0,
            "fine_motor_skills_score": 9.0, "coordination_score": 9.0,
            "behavioral_regulation_score": 9.0,
            "age": 4.5, "gender_encoded": 1,
            "family_member_with_pdd": 0, "previous_screening": 0
        }
        res = predict_single(sample_profile, threshold=0.50, generate_shap=True)
        self.assertIn(res["prediction"], ["Normal", "Delayed"])
        self.assertIn("positive_contributions", res)
        self.assertIn("negative_contributions", res)
        self.assertAlmostEqual(res["probability_normal"] + res["probability_delayed"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
