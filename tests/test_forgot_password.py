"""
test_forgot_password.py
=======================
Tests for Parent Login Forgot Password UI, OTP Verification, Password Validation,
Rate Limiting, and Existing-Account Password Update.
"""

import os
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import hash_password, check_password


class TestForgotPassword(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with patch("database.database.init_db", return_value=None):
            import app as flask_app_module
        cls.app_module = flask_app_module
        cls.app = flask_app_module.app
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def setUp(self):
        self.app_module._RESET_RATE_LIMIT.clear()
        with self.client.session_transaction() as sess:
            sess.clear()

    def test_login_page_contains_forgot_password_modal(self):
        resp = self.client.get("/login")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Forgot Password?", html)
        self.assertIn("forgotPasswordModal", html)
        self.assertIn("Registered Email Address", html)
        self.assertIn("New Password", html)
        self.assertIn("Confirm New Password", html)
        self.assertIn("Change Password", html)
        self.assertIn("Cancel", html)

    def test_request_otp_anti_enumeration_and_invalid_email(self):
        resp_bad = self.client.post("/api/forgot-password/request", json={"email": "not-an-email"})
        self.assertEqual(resp_bad.status_code, 400)

        with patch("app.get_user_by_email", return_value=None):
            resp_unknown = self.client.post("/api/forgot-password/request", json={"email": "unknown@example.com"})
            self.assertEqual(resp_unknown.status_code, 200)
            self.assertTrue(resp_unknown.get_json()["success"])

        user = {"id": 5, "email": "parent@example.com", "password_hash": hash_password("OldPass123")}
        with patch("app.get_user_by_email", return_value=user), \
             patch("app.create_password_reset_otp") as mock_create, \
             patch("app._send_reset_otp_email", return_value=True) as mock_send:
            resp_ok = self.client.post("/api/forgot-password/request", json={"email": "parent@example.com"})
            self.assertEqual(resp_ok.status_code, 200)
            self.assertEqual(resp_ok.get_json()["message"], resp_unknown.get_json()["message"])
            mock_create.assert_called_once()
            mock_send.assert_called_once()

    def test_verify_otp_rejects_wrong_or_expired_and_accepts_valid(self):
        with patch("app.verify_password_reset_otp", return_value=(False, "Incorrect verification code.")):
            resp_wrong = self.client.post("/api/forgot-password/verify-otp", json={"email": "parent@example.com", "otp": "111111"})
            self.assertEqual(resp_wrong.status_code, 400)
            self.assertIn("Incorrect", resp_wrong.get_json()["error"])

        with patch("app.verify_password_reset_otp", return_value=(True, 5)):
            resp_ok = self.client.post("/api/forgot-password/verify-otp", json={"email": "parent@example.com", "otp": "654321"})
            self.assertEqual(resp_ok.status_code, 200)
            self.assertTrue(resp_ok.get_json()["verified"])

    def test_reset_password_validates_email_strength_and_match(self):
        # Missing/invalid email rejected
        resp_bad_email = self.client.post("/api/forgot-password/reset", json={"email": "bad", "new_password": "NewPass123", "confirm_password": "NewPass123"})
        self.assertEqual(resp_bad_email.status_code, 400)

        # Unregistered email rejected
        with patch("app.get_user_by_email", return_value=None):
            resp_unknown = self.client.post("/api/forgot-password/reset", json={"email": "missing@example.com", "new_password": "NewPass123", "confirm_password": "NewPass123"})
            self.assertEqual(resp_unknown.status_code, 404)

        with self.client.session_transaction() as sess:
            sess["pwd_reset_user_id"] = 5
            sess["pwd_reset_token"] = "valid-token"

        # Weak password rejected
        resp_weak = self.client.post("/api/forgot-password/reset", json={"new_password": "123", "confirm_password": "123"})
        self.assertEqual(resp_weak.status_code, 400)

        resp_common = self.client.post("/api/forgot-password/reset", json={"new_password": "123456", "confirm_password": "123456"})
        self.assertEqual(resp_common.status_code, 400)

        # Mismatch rejected
        resp_mismatch = self.client.post("/api/forgot-password/reset", json={"new_password": "NewPass123", "confirm_password": "OtherPass123"})
        self.assertEqual(resp_mismatch.status_code, 400)

    def test_reset_password_updates_existing_account_and_invalidates_session_and_token(self):
        old_hash = hash_password("OldPass123")
        users_db = {
            5: {"id": 5, "name": "Parent A", "email": "parenta@example.com", "password_hash": old_hash},
            6: {"id": 6, "name": "Parent B", "email": "parentb@example.com", "password_hash": hash_password("KeepB123")},
        }
        used_tokens = set()

        def fake_consume(uid, token, new_pwd):
            if token in used_tokens or uid not in users_db:
                return False
            users_db[uid]["password_hash"] = hash_password(new_pwd)
            used_tokens.add(token)
            return True

        with self.client.session_transaction() as sess:
            sess["pwd_reset_user_id"] = 5
            sess["pwd_reset_token"] = "single-use-token"

        with patch("app.consume_password_reset_and_update_password", side_effect=fake_consume):
            resp_ok = self.client.post(
                "/api/forgot-password/reset",
                json={"new_password": "NewSecure99", "confirm_password": "NewSecure99"},
            )
            self.assertEqual(resp_ok.status_code, 200)
            self.assertEqual(
                resp_ok.get_json()["message"],
                "Your password has been changed successfully. Please log in with your new password.",
            )

            # Old password no longer works, new password works, other parent unaffected, same row count
            self.assertFalse(check_password("OldPass123", users_db[5]["password_hash"]))
            self.assertTrue(check_password("NewSecure99", users_db[5]["password_hash"]))
            self.assertTrue(check_password("KeepB123", users_db[6]["password_hash"]))
            self.assertEqual(len(users_db), 2)

            # Session cleared -> reusing token fails (missing email returns 400)
            resp_reuse = self.client.post(
                "/api/forgot-password/reset",
                json={"new_password": "Another99", "confirm_password": "Another99"},
            )
            self.assertEqual(resp_reuse.status_code, 400)

    def test_rate_limiting_on_reset_requests(self):
        with patch("app.get_user_by_email", return_value=None):
            for _ in range(5):
                r = self.client.post("/api/forgot-password/request", json={"email": "rate@example.com"})
                self.assertEqual(r.status_code, 200)
            r_limited = self.client.post("/api/forgot-password/request", json={"email": "rate@example.com"})
            self.assertEqual(r_limited.status_code, 429)


if __name__ == "__main__":
    unittest.main()
