"""
test_admin.py
=============
Integration and security test suite for Admin Authentication, Role-Based Access Control,
Admin Dashboard, Parent Management, Child Records, and SHAP Inspection.

Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP
"""

import os
import sys
import unittest
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from database.database import (
    init_db, get_connection, create_user, authenticate_user,
    add_child, save_screening, create_admin, authenticate_admin,
    get_admin_by_username
)


class TestAdminPortal(unittest.TestCase):
    """Test suite for Admin Login, Dashboard, Role-Based Access Control, and Records."""

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()
        init_db()

        cls.admin_username = "admin_unit_test"
        cls.admin_password = "SuperAdminPassword@123"
        cls.parent_email    = "admin_test_parent@example.com"
        cls.parent_password = "ParentSecurePassword@123"

        # Clean prior test fixtures
        conn = get_connection()
        try:
            conn.execute("DELETE FROM admins WHERE username = ?", (cls.admin_username,))
            conn.execute("DELETE FROM users WHERE email = ?", (cls.parent_email,))
            conn.commit()
        finally:
            conn.close()

        # Create Admin
        cls.admin = create_admin(cls.admin_username, cls.admin_password)

        # Create Parent with Child and Screening
        cls.parent = create_user("Admin Test Parent", cls.parent_email, cls.parent_password)
        cls.child_id = add_child(cls.parent["id"], "Admin Test Child", 4.5, "Female", "2022-05-15", "Screening fixture")
        cls.screening_id = save_screening(cls.child_id, cls.parent["id"], {
            "prediction": "Normal",
            "probability_normal": 0.82,
            "probability_delayed": 0.18,
            "threshold_used": 0.50,
            "screening_score": 9.0,
            "q1": 1, "q2": 1, "q3": 1, "q4": 1, "q5": 1,
            "q6": 1, "q7": 1, "q8": 1, "q9": 1, "q10": 1,
            "comprehension_score": 8.0, "expression_score": 8.0,
            "attention_span_score": 8.0, "speech_clarity_score": 8.0,
            "vocabulary_score": 8.0, "social_interaction_score": 8.0,
            "listening_skill_score": 8.0, "gross_motor_skills_score": 8.0,
            "fine_motor_skills_score": 8.0, "coordination_score": 8.0,
            "behavioral_regulation_score": 8.0
        })

    def setUp(self):
        # Clear cookies before each test
        self.client.get("/logout")
        self.client.get("/admin/logout")

    def test_01_admin_login_correct_credentials(self):
        """Test 1: Admin login with correct credentials succeeds and redirects to dashboard."""
        resp = self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": self.admin_password
        }, follow_redirects=False)

        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/dashboard", resp.headers["Location"])

        # Follow redirect and verify session established
        resp_dash = self.client.get("/admin/dashboard")
        self.assertEqual(resp_dash.status_code, 200)
        self.assertIn(b"Executive Healthcare Dashboard", resp_dash.data)
        self.assertIn(self.admin_username.encode(), resp_dash.data)

    def test_02_admin_login_incorrect_credentials(self):
        """Test 2: Admin login with incorrect credentials fails and shows error."""
        resp = self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": "WrongPassword@999"
        }, follow_redirects=True)

        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Invalid admin username or password", resp.data)

    def test_03_admin_dashboard_access(self):
        """Test 3: Admin dashboard renders summary cards and chart canvas components."""
        self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": self.admin_password
        })
        resp = self.client.get("/admin/dashboard")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Registered Parents", resp.data)
        self.assertIn(b"Child Profiles", resp.data)
        self.assertIn(b"Total Screenings", resp.data)
        self.assertIn(b"predictionChart", resp.data)
        self.assertIn(b"ageDistributionChart", resp.data)

    def test_04_parent_cannot_access_admin_dashboard(self):
        """Test 4: Parent logged in cannot access admin dashboard (redirects to admin login)."""
        self.client.post("/login", data={
            "email": self.parent_email,
            "password": self.parent_password
        })
        resp = self.client.get("/admin/dashboard", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/login", resp.headers["Location"])

    def test_05_parent_cannot_access_admin_parent_records(self):
        """Test 5: Parent logged in cannot access admin parent management routes."""
        self.client.post("/login", data={
            "email": self.parent_email,
            "password": self.parent_password
        })
        resp = self.client.get("/admin/parents", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/login", resp.headers["Location"])

        resp_detail = self.client.get(f"/admin/parents/{self.parent['id']}", follow_redirects=False)
        self.assertEqual(resp_detail.status_code, 302)
        self.assertIn("/admin/login", resp_detail.headers["Location"])

    def test_06_admin_can_view_all_parent_records(self):
        """Test 6: Admin can view all registered parent accounts and individual dossiers."""
        self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": self.admin_password
        })
        # Default view displays genuine accounts and filters out test accounts
        resp = self.client.get("/admin/parents")
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn(b"password_hash", resp.data)
        self.assertNotIn(self.parent_email.encode(), resp.data)

        # Verified test view when explicitly requested
        resp_test = self.client.get("/admin/parents?include_test=1")
        self.assertEqual(resp_test.status_code, 200)
        self.assertIn(self.parent_email.encode(), resp_test.data)
        self.assertIn(b"Admin Test Parent", resp_test.data)

        # Parent individual dossier
        resp_detail = self.client.get(f"/admin/parents/{self.parent['id']}")
        self.assertEqual(resp_detail.status_code, 200)
        self.assertIn(b"Parent Profile", resp_detail.data)
        self.assertIn(b"Admin Test Child", resp_detail.data)

    def test_07_admin_can_view_all_child_records(self):
        """Test 7: Admin can view all child records and individual child profile."""
        self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": self.admin_password
        })
        # Default view displays genuine children (Ashwini)
        resp_default = self.client.get("/admin/children")
        self.assertEqual(resp_default.status_code, 200)

        # Children list with include_test=1 includes fixture
        resp = self.client.get("/admin/children?include_test=1")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Admin Test Child", resp.data)
        self.assertIn(b"Admin Test Parent", resp.data)

        # Filter by age with include_test=1
        resp_filter = self.client.get("/admin/children?min_age=4&max_age=5&include_test=1")
        self.assertEqual(resp_filter.status_code, 200)
        self.assertIn(b"Admin Test Child", resp_filter.data)

        # Child detail dossier
        resp_detail = self.client.get(f"/admin/children/{self.child_id}")
        self.assertEqual(resp_detail.status_code, 200)
        self.assertIn(b"Child Demographic Profile", resp_detail.data)
        self.assertIn(b"Associated Guardian / Parent", resp_detail.data)

    def test_08_admin_can_view_assessment_records(self):
        """Test 8: Admin can view assessment listings and deep SHAP explanation details."""
        self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": self.admin_password
        })
        # Default view loads cleanly
        resp_default = self.client.get("/admin/assessments")
        self.assertEqual(resp_default.status_code, 200)

        # Assessments list with include_test=1 includes test fixture
        resp = self.client.get("/admin/assessments?include_test=1")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Admin Test Child", resp.data)
        self.assertIn(b"Normal", resp.data)

        # SHAP prediction inspection
        resp_shap = self.client.get(f"/admin/prediction/{self.screening_id}")
        self.assertEqual(resp_shap.status_code, 200)
        self.assertIn(b"Explainable AI Model Inspection", resp_shap.data)
        self.assertIn(b"SHAP Local Attribution", resp_shap.data)

    def test_09_admin_logout(self):
        """Test 9: Admin logout clears session and redirects to admin login."""
        self.client.post("/admin/login", data={
            "username": self.admin_username,
            "password": self.admin_password
        })
        resp = self.client.get("/admin/logout", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/login", resp.headers["Location"])

        # Attempt to access dashboard after logout
        resp_after = self.client.get("/admin/dashboard", follow_redirects=False)
        self.assertEqual(resp_after.status_code, 302)
        self.assertIn("/admin/login", resp_after.headers["Location"])

    def test_10_unauthorized_users_redirected_to_login(self):
        """Test 10: Anonymous users requesting protected admin URLs are redirected to admin login."""
        protected_urls = [
            "/admin/dashboard",
            "/admin/parents",
            f"/admin/parents/{self.parent['id']}",
            "/admin/children",
            f"/admin/children/{self.child_id}",
            "/admin/assessments",
            f"/admin/prediction/{self.screening_id}",
        ]
        for url in protected_urls:
            resp = self.client.get(url, follow_redirects=False)
            self.assertEqual(resp.status_code, 302, f"URL {url} must redirect unauthorized visitors.")
            self.assertIn("/admin/login", resp.headers["Location"])

    def test_11_parent_portal_continues_uninterrupted(self):
        """Test 11: Verify parent registration, login, and dashboard work independently."""
        # Parent login
        resp_login = self.client.post("/login", data={
            "email": self.parent_email,
            "password": self.parent_password
        }, follow_redirects=True)
        self.assertEqual(resp_login.status_code, 200)
        self.assertIn(b"Dashboard", resp_login.data)

        # Parent dashboard
        resp_dash = self.client.get("/dashboard")
        self.assertEqual(resp_dash.status_code, 200)
        self.assertIn(b"Admin Test Child", resp_dash.data)


if __name__ == "__main__":
    unittest.main()
