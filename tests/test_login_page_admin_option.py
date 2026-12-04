"""
test_login_page_admin_option.py
===============================
Verification test suite for:
1. Presence and styling of Admin Login option on Parent Login page.
2. Link redirection to /admin/login.
3. Parent registration and login functioning.
4. Admin authentication and dashboard access.
5. Role isolation and access control.
"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from database.database import init_db, get_connection, create_user, create_admin


class TestParentLoginAdminOption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()
        init_db()

        cls.parent_email = "test_login_flow@example.com"
        cls.parent_password = "SecureParentPass@123"

        # Ensure test parent is clean
        conn = get_connection()
        conn.execute("DELETE FROM users WHERE email = ?", (cls.parent_email,))
        conn.commit()
        conn.close()

    def setUp(self):
        self.client.get("/logout")
        self.client.get("/admin/logout")

    def test_01_parent_login_page_renders_cleanly_without_admin_option(self):
        """Test 1: Verify parent login page displays parent fields and excludes admin option."""
        resp = self.client.get("/login")
        self.assertEqual(resp.status_code, 200)

        # Existing elements intact
        self.assertIn(b"Welcome Back", resp.data)
        self.assertIn(b"Sign in to your account", resp.data)
        self.assertIn(b"Email Address", resp.data)
        self.assertIn(b"Password", resp.data)
        self.assertIn(b"Don't have an account?", resp.data)
        self.assertIn(b"Register here", resp.data)

        # Admin Login option elements excluded from parent login
        self.assertNotIn(b"admin-login-option", resp.data)
        self.assertNotIn(b"Administrator access only", resp.data)

    def test_02_admin_login_link_accessible(self):
        """Test 2: Verify that navigating to /admin/login from the link loads the Admin Login page."""
        resp = self.client.get("/admin/login")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Administrator Portal", resp.data)
        self.assertIn(b"Admin Username", resp.data)
        self.assertIn(b"Admin Password", resp.data)

    def test_03_parent_registration_works(self):
        """Test 3: Verify parent registration flow functions smoothly."""
        reg_resp = self.client.post("/register", data={
            "name": "Integration Test Parent",
            "email": self.parent_email,
            "password": self.parent_password,
            "confirm_password": self.parent_password
        }, follow_redirects=True)
        self.assertEqual(reg_resp.status_code, 200)
        # Should redirect to login or dashboard with flash message
        self.assertTrue(b"Registration successful" in reg_resp.data or b"Dashboard" in reg_resp.data)

    def test_04_parent_login_works(self):
        """Test 4: Verify parent login works and directs parent to parent dashboard."""
        login_resp = self.client.post("/login", data={
            "email": self.parent_email,
            "password": self.parent_password
        }, follow_redirects=True)
        self.assertEqual(login_resp.status_code, 200)
        self.assertIn(b"Dashboard", login_resp.data)

    def test_05_admin_login_works(self):
        """Test 5: Verify admin authentication works and directs admin to admin dashboard."""
        admin_resp = self.client.post("/admin/login", data={
            "username": "admin",
            "password": "AdminHealthcare@2026"
        }, follow_redirects=True)
        self.assertEqual(admin_resp.status_code, 200)
        self.assertIn(b"Executive Healthcare Dashboard", admin_resp.data)

    def test_06_unauthorized_parent_cannot_access_admin_dashboard(self):
        """Test 6: Verify parent cannot bypass authentication to access admin dashboard."""
        # Log in as parent
        self.client.post("/login", data={
            "email": self.parent_email,
            "password": self.parent_password
        })
        # Attempt to access admin dashboard
        resp = self.client.get("/admin/dashboard", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/login", resp.headers["Location"])

    def test_07_unauthorized_anonymous_user_blocked(self):
        """Test 7: Verify anonymous visitors are redirected to admin login."""
        resp = self.client.get("/admin/dashboard", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/login", resp.headers["Location"])


if __name__ == "__main__":
    unittest.main()
