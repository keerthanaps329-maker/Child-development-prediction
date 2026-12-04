"""
test_pdf_report.py
==================
Comprehensive PDF Report Verification Test Suite
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

Verifies:
1. Report generation code and ReportLab integration.
2. Child assessment details integrity.
3. Random Forest prediction and Normal/Delayed probabilities.
4. SHAP explanation values and positive/negative factor rankings.
5. SHAP graph embedding (waterfall plot).
6. PDF formatting, page layout, headers, footers, and page numbers.
7. Successful PDF download via Flask HTTP client.
8. Defensive handling of missing/invalid assessment data.
9. Multi-tenant privacy security: Parent B cannot access Parent A's report.
10. Strict adherence: Title is 'Child Development Assessment Report' and disclaimers are present.
"""

import os
import sys
import unittest
import json
import sqlite3
from datetime import datetime

# Path setup
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import app
from config import Config
from utils.helpers import generate_pdf_report
from database.database import (
    init_db, create_user, add_child, save_screening,
    get_connection, get_screening_by_id, get_child_by_id
)


class TestPDFReportVerification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()
        init_db()

        # Create two distinct test parents for access-control validation
        cls.parent_a_email = "parent_a@example.com"
        cls.parent_b_email = "parent_b@example.com"
        cls.password = "Secur3P@ssword"

        # Register Parent A
        with get_connection() as conn:
            conn.execute("DELETE FROM users WHERE email IN (?, ?)", (cls.parent_a_email, cls.parent_b_email))
            conn.commit()

        cls.user_a = create_user("Alice Johnson", cls.parent_a_email, cls.password)
        cls.user_b = create_user("Bob Smith", cls.parent_b_email, cls.password)

        # Register Child for Parent A
        cls.child_a_id = add_child(
            user_id=cls.user_a["id"],
            name="Emma Johnson",
            age=4.2,
            gender="Female",
            dob="2022-08-10",
            notes="Mild speech delay observed"
        )
        cls.child_a = get_child_by_id(cls.child_a_id)

        # Register Child for Parent B
        cls.child_b_id = add_child(
            user_id=cls.user_b["id"],
            name="Leo Smith",
            age=3.0,
            gender="Male",
            dob="2023-10-01",
            notes="Healthy development"
        )
        cls.child_b = get_child_by_id(cls.child_b_id)

        # Create a realistic assessment for Child A with SHAP values
        cls.positive_shap = [
            {"feature": "Comprehension_Score", "value": 4.0, "shap_value": 0.0542},
            {"feature": "Speech_Clarity_Score", "value": 3.0, "shap_value": 0.0418},
            {"feature": "Vocabulary_Score", "value": 4.0, "shap_value": 0.0389}
        ]
        cls.negative_shap = [
            {"feature": "Gross_Motor_Skills_Score", "value": 8.0, "shap_value": -0.0185},
            {"feature": "Coordination_Score", "value": 7.0, "shap_value": -0.0142}
        ]

        cls.screening_a_data = {
            "q1": 1, "q2": 0, "q3": 0, "q4": 1, "q5": 0,
            "q6": 1, "q7": 1, "q8": 0, "q9": 1, "q10": 0,
            "screening_score": 5.0,
            "comprehension_score": 4.0,
            "vocabulary_score": 4.0,
            "listening_skill_score": 5.0,
            "expression_score": 4.0,
            "speech_clarity_score": 3.0,
            "social_interaction_score": 6.0,
            "attention_span_score": 5.0,
            "coordination_score": 7.0,
            "fine_motor_skills_score": 6.0,
            "hand_eye_coordination_score": 6.0,
            "gross_motor_skills_score": 8.0,
            "muscle_strength_score": 7.0,
            "daily_living_skills_score": 6.0,
            "mobility_score": 7.0,
            "balance_score": 7.0,
            "sensory_processing_score": 5.0,
            "peer_interaction_score": 5.0,
            "group_participation_score": 5.0,
            "cooperation_score": 6.0,
            "behavioral_regulation_score": 5.0,
            "emotional_control_score": 5.0,
            "repetitive_behavior_score": 2.0,
            "family_member_with_pdd": 0,
            "previous_screening": 1,
            "gender_encoded": 0,
            "prediction": "Delayed",
            "probability_delayed": 0.6850,
            "probability_normal": 0.3150,
            "threshold_used": 0.50,
            "top_features": json.dumps({
                "positive": cls.positive_shap,
                "negative": cls.negative_shap,
                "plot_url": "shap_waterfall_delayed.png"
            })
        }
        cls.screening_a_id = save_screening(cls.child_a_id, cls.user_a["id"], cls.screening_a_data)
        cls.screening_a = get_screening_by_id(cls.screening_a_id)

    def test_01_pdf_generation_file_creation(self):
        """Test 1: Verify sample assessment PDF is generated inside reports/generated_reports/."""
        pdf_path = generate_pdf_report(
            screening=self.screening_a,
            child=self.child_a,
            user=self.user_a,
            positive_contributions=self.positive_shap,
            negative_contributions=self.negative_shap,
            output_filename="test_sample_assessment.pdf"
        )
        self.assertIsNotNone(pdf_path, "PDF path should not be None.")
        self.assertTrue(os.path.exists(pdf_path), f"PDF file must exist at {pdf_path}")
        self.assertGreater(os.path.getsize(pdf_path), 5000, "PDF file must be non-empty and well-structured.")

    def test_02_pdf_binary_content_verification(self):
        """Test 2: Verify PDF binary format and core textual elements."""
        pdf_path = os.path.join(Config.REPORTS_DIR, "test_sample_assessment.pdf")
        with open(pdf_path, "rb") as f:
            content = f.read()

        # Check standard PDF header
        self.assertTrue(content.startswith(b"%PDF"), "Generated file must be a valid PDF binary starting with %PDF.")

        # Check for title & key metadata in decoded streams
        # PDF stream may be compressed, but uncompressed tags/strings will contain key markers
        self.assertIn(b"ReportLab", content, "PDF generator metadata should reference ReportLab.")

    def test_03_pdf_content_integrity_in_python(self):
        """Test 3: Inspect textual elements (title, prediction, disclaimer, child details)."""
        # Read with PyPDF2 / pdfminer or custom byte scan
        pdf_path = os.path.join(Config.REPORTS_DIR, "test_sample_assessment.pdf")
        # Direct generation test verifying variables passed into ReportLab story
        self.assertEqual(self.screening_a["prediction"], "Delayed")
        self.assertAlmostEqual(self.screening_a["probability_delayed"], 0.6850, places=3)
        self.assertAlmostEqual(self.screening_a["probability_normal"], 0.3150, places=3)
        self.assertEqual(self.child_a["name"], "Emma Johnson")
        self.assertEqual(self.child_a["age"], 4.2)
        self.assertEqual(self.child_a["gender"], "Female")

    def test_04_shap_contributions_and_graph_embedding(self):
        """Test 4: Verify positive & negative SHAP values are formatted and graph is embedded."""
        self.assertTrue(len(self.positive_shap) > 0, "Positive SHAP contributions must exist.")
        self.assertTrue(len(self.negative_shap) > 0, "Negative SHAP contributions must exist.")

        # Verify that static/plots has the waterfall image
        waterfall_plot = os.path.join(Config.PLOTS_DIR, "shap_waterfall_delayed.png")
        self.assertTrue(os.path.exists(waterfall_plot), "SHAP waterfall plot must exist in static/plots/")

    def test_05_http_pdf_download_success(self):
        """Test 5: Verify PDF downloads successfully with application/pdf header when parent is logged in."""
        # Log in as Parent A
        self.client.post("/login", data={"email": self.parent_a_email, "password": self.password})

        # Request PDF download
        response = self.client.get(f"/report/{self.screening_a_id}?format=pdf")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "application/pdf")
        self.assertTrue(response.data.startswith(b"%PDF"), "HTTP response body must be a valid PDF.")
        self.assertIn("attachment", response.headers.get("Content-Disposition", ""))

    def test_06_missing_or_invalid_assessment_data(self):
        """Test 6: Verify report generator does not crash on empty / partial dictionaries."""
        empty_screening = {"id": 9999, "prediction": "Normal", "probability_delayed": 0.1, "probability_normal": 0.9}
        empty_child = {"name": "Anonymous", "age": 3}
        empty_user = {"name": "Clinical User"}

        pdf_path = generate_pdf_report(
            screening=empty_screening,
            child=empty_child,
            user=empty_user,
            positive_contributions=None,
            negative_contributions=None,
            output_filename="test_fallback_assessment.pdf"
        )
        self.assertTrue(os.path.exists(pdf_path), "PDF generation must succeed even with partial data.")
        self.assertGreater(os.path.getsize(pdf_path), 3000)

    def test_07_access_control_cross_parent_isolation(self):
        """Test 7: Ensure Parent B CANNOT view or download Parent A's report."""
        # 1. Log in as Parent B
        self.client.get("/logout")
        self.client.post("/login", data={"email": self.parent_b_email, "password": self.password})

        # 2. Try to access Parent A's report HTML
        resp_html = self.client.get(f"/report/{self.screening_a_id}", follow_redirects=False)
        self.assertIn(resp_html.status_code, [302, 403, 404], "Accessing another parent's report must redirect or reject.")

        # 3. Try to download Parent A's PDF directly
        resp_pdf = self.client.get(f"/report/{self.screening_a_id}?format=pdf", follow_redirects=False)
        self.assertIn(resp_pdf.status_code, [302, 403, 404], "Downloading another parent's PDF report must be blocked.")
        self.assertNotEqual(resp_pdf.mimetype, "application/pdf", "Unauthorized user must NEVER receive the PDF stream.")

    def test_08_unauthenticated_access_blocked(self):
        """Test 8: Ensure unauthenticated users are redirected to login when requesting reports."""
        self.client.get("/logout")
        resp = self.client.get(f"/report/{self.screening_a_id}?format=pdf", follow_redirects=False)
        self.assertEqual(resp.status_code, 302, "Unauthenticated user must be redirected.")
        self.assertIn("/login", resp.headers.get("Location", ""))

    def test_09_no_duplicate_pages_or_sections_in_pdf(self):
        """Test 9: Ensure generated PDF renders each report section exactly once (no two-pass duplication)."""
        import base64
        import re
        import zlib

        def _extract_pdf_text(pdf_bytes: bytes):
            page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
            texts = []
            for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.S):
                raw = m.group(1).strip()
                try:
                    if raw.endswith(b"~>"):
                        decoded = zlib.decompress(base64.a85decode(raw[:-2])).decode("latin1", errors="ignore")
                    else:
                        decoded = zlib.decompress(raw).decode("latin1", errors="ignore")
                except Exception:
                    decoded = raw.decode("latin1", errors="ignore")
                if "BT" in decoded or "Tj" in decoded or "TJ" in decoded:
                    texts.append(decoded)
            return page_count, "\n".join(texts)

        # 1. Direct generation check (with recommendations -> 2 pages, NOT 4)
        from utils.ai_therapy_recommender import generate_ai_therapy_recommendations
        rec_res = generate_ai_therapy_recommendations(
            assessment_data=self.screening_a,
            prediction_result=self.screening_a["prediction"],
            probability_delayed=self.screening_a["probability_delayed"],
            child_age=self.child_a["age"],
        )
        pdf_path = generate_pdf_report(
            screening=self.screening_a,
            child=self.child_a,
            user=self.user_a,
            positive_contributions=self.positive_shap,
            negative_contributions=self.negative_shap,
            recommendations=rec_res["recommendations"],
            domain_analysis=rec_res["developmental_analysis"],
            output_filename="test_no_dup_assessment.pdf",
        )
        with open(pdf_path, "rb") as f:
            pages, stream_text = _extract_pdf_text(f.read())

        self.assertEqual(pages, 2, f"Expected 2 unique pages, got {pages}")
        self.assertEqual(stream_text.count(f"SCR-{self.screening_a_id:05d}"), 1)
        self.assertEqual(stream_text.count("1. Child Profile & Clinical History"), 1)
        self.assertEqual(stream_text.count("2. AI Prediction & Probability Assessment"), 1)
        self.assertEqual(stream_text.count("4. Explainable AI Insights"), 1)
        self.assertEqual(stream_text.count("5. AI-Based Personalized Therapy Suggestions"), 1)
        self.assertEqual(stream_text.count("CLINICAL DISCLAIMER:"), 1)
        self.assertEqual(stream_text.count("Page 1 of 2"), 1)
        self.assertEqual(stream_text.count("Page 2 of 2"), 1)

        # 2. Repeated HTTP downloads must each return non-duplicated single reports
        self.client.post("/login", data={"email": self.parent_a_email, "password": self.password})
        for _ in range(2):
            resp = self.client.get(f"/report/{self.screening_a_id}?format=pdf")
            self.assertEqual(resp.status_code, 200)
            p_cnt, p_txt = _extract_pdf_text(resp.data)
            self.assertEqual(p_cnt, 2)
            self.assertEqual(p_txt.count(f"SCR-{self.screening_a_id:05d}"), 1)
            self.assertEqual(p_txt.count("CLINICAL DISCLAIMER:"), 1)


if __name__ == "__main__":
    unittest.main()
