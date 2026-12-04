"""
test_parent_child_management.py
===============================
Tests for Parent Registration/Login, One-Parent-Multiple-Children,
Edit Child Ownership, and Admin-Approved Child Deletion Requests.
"""

import os
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import hash_password, check_password


class TestParentChildManagement(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with patch("database.database.init_db", return_value=None):
            import app as flask_app_module
        cls.app = flask_app_module.app
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def setUp(self):
        with self.client.session_transaction() as sess:
            sess.clear()

    def test_duplicate_email_registration_shows_login_message(self):
        existing_user = {"id": 1, "name": "Parent A", "email": "parent@gmail.com", "password_hash": hash_password("Secret123")}
        with patch("app.get_user_by_email", return_value=existing_user), \
             patch("app.create_user") as mock_create:
            resp = self.client.post(
                "/register",
                data={
                    "name": "Parent A",
                    "email": "  PARENT@gmail.com ",
                    "password": "Secret123",
                    "confirm_password": "Secret123",
                },
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("An account with this email already exists. Please log in using your existing account.", html)
            self.assertIn("/login", html)
            mock_create.assert_not_called()

    def test_login_valid_and_invalid_credentials(self):
        user = {"id": 1, "name": "Parent A", "email": "parent@gmail.com", "password_hash": hash_password("Secret123")}
        with patch("app.authenticate_user", return_value=user):
            resp_ok = self.client.post("/login", data={"email": "parent@gmail.com", "password": "Secret123"})
            self.assertEqual(resp_ok.status_code, 302)
            self.assertIn("/dashboard", resp_ok.location)

        with self.client.session_transaction() as sess:
            sess.clear()

        with patch("app.authenticate_user", return_value=None):
            resp_bad = self.client.post("/login", data={"email": "parent@gmail.com", "password": "Wrong"})
            self.assertEqual(resp_bad.status_code, 200)
            self.assertIn("Invalid email or password", resp_bad.get_data(as_text=True))

    def test_one_parent_multiple_children_and_edit_ownership(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_name"] = "Parent A"

        children_store = []

        def fake_add_child(uid, name, age, gender, dob=None, notes=None):
            cid = len(children_store) + 101
            children_store.append({"id": cid, "user_id": uid, "name": name, "age": age, "gender": gender, "dob": dob, "notes": notes})
            return cid

        with patch("app.add_child", side_effect=fake_add_child), \
             patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent A"}), \
             patch("app.get_screenings_by_child", return_value=[]), \
             patch("app.get_children_by_user", side_effect=lambda uid: [c for c in children_store if c["user_id"] == uid]):
            for cname, cage, cgen in [("Aarav", "4", "Male"), ("Ananya", "6", "Female"), ("Aditya", "9", "Male")]:
                r = self.client.post("/child/add", data={"name": cname, "age": cage, "gender": cgen})
                self.assertEqual(r.status_code, 302)

            self.assertEqual(len(children_store), 3)
            self.assertTrue(all(c["user_id"] == 1 for c in children_store))
            self.assertEqual(len({c["id"] for c in children_store}), 3)

        # Edit existing child updates same ID; editing another parent's child is blocked
        with patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent A"}), \
             patch("app.get_children_by_user", return_value=children_store), \
             patch("app.get_child_by_id", side_effect=lambda cid, uid: next((c for c in children_store if c["id"] == cid and c["user_id"] == uid), None)), \
             patch("app.get_dashboard_stats", return_value={"total_children": 3, "total_screenings": 0, "normal_count": 0, "delayed_count": 0, "recent_screenings": []}), \
             patch("app.get_all_screenings_for_user", return_value=[]), \
             patch("app.get_screenings_by_child", return_value=[]), \
             patch("app.get_child_deletion_requests_for_parent", return_value=[]), \
             patch("app.update_child") as mock_upd:
            r_edit = self.client.post("/child/101/edit", data={"name": "Aarav Updated", "age": "4.5", "gender": "Male"})
            self.assertEqual(r_edit.status_code, 302)
            mock_upd.assert_called_once_with(101, 1, "Aarav Updated", 4.5, "Male", None, None)

            r_other = self.client.post("/child/999/edit", data={"name": "Hack", "age": "5", "gender": "Male"}, follow_redirects=True)
            self.assertIn("Child not found", r_other.get_data(as_text=True))
            mock_upd.assert_called_once()

    def test_parent_deletion_request_and_admin_approval_workflow(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_name"] = "Parent A"

        child = {"id": 101, "user_id": 1, "name": "Aarav", "age": 4.0, "gender": "Male"}

        # Parent cannot directly delete; /delete & /request-deletion create a Pending request
        with patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent A"}), \
             patch("app.get_children_by_user", return_value=[child]), \
             patch("app.get_child_by_id", return_value=child), \
             patch("app.get_screenings_by_child", return_value=[]), \
             patch("app.create_child_deletion_request", return_value=(True, 55)) as mock_req, \
             patch("app.get_latest_deletion_request_for_child", return_value={"request_id": 55, "child_id": 101, "request_status": "Pending", "requested_at": "2026-11-29 21:00"}):
            resp = self.client.post("/child/101/request-deletion", follow_redirects=True)
            self.assertEqual(resp.status_code, 200)
            mock_req.assert_called_once_with(101, 1)
            self.assertIn("Your child account deletion request has been submitted and is awaiting admin approval.", resp.get_data(as_text=True))

        # Parent cannot approve their own deletion request
        with patch("app.approve_child_deletion_request") as mock_approve:
            resp_forbid = self.client.post("/admin/deletion-requests/55/approve")
            self.assertEqual(resp_forbid.status_code, 302)
            self.assertIn("/admin/login", resp_forbid.location)
            mock_approve.assert_not_called()

        # Admin approves & rejects
        with self.client.session_transaction() as sess:
            sess["admin_id"] = 1
            sess["admin_role"] = "admin"

        with patch("app.get_admin_by_id", return_value={"admin_id": 1, "username": "admin"}), \
             patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent A"}), \
             patch("app.get_children_by_user", return_value=[]), \
             patch("app.get_screenings_by_child", return_value=[]), \
             patch("app.approve_child_deletion_request", return_value=(True, "Approved")) as mock_app, \
             patch("app.reject_child_deletion_request", return_value=(True, "Rejected")) as mock_rej, \
             patch("app.get_all_child_deletion_requests_admin", return_value=[]):
            r_app = self.client.post("/admin/deletion-requests/55/approve", follow_redirects=True)
            self.assertEqual(r_app.status_code, 200)
            mock_app.assert_called_once_with(55, 1)

            r_rej = self.client.post("/admin/deletion-requests/56/reject", data={"rejection_reason": "Keep records"}, follow_redirects=True)
            self.assertEqual(r_rej.status_code, 200)
            mock_rej.assert_called_once_with(56, 1, "Keep records")

    def test_unauthenticated_blocked(self):
        for path in ("/dashboard", "/child/add", "/child/1", "/child/1/edit"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 302)
            self.assertIn("/login", r.location)


if __name__ == "__main__":
    unittest.main()
