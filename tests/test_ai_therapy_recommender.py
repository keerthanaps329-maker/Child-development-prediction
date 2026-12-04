"""
test_ai_therapy_recommender.py
===============================
Test Suite: AI-Based Personalized Therapy Recommendation System
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

12 test scenarios covering:
  1. Communication-related concerns
  2. Fine motor-related concerns
  3. Gross motor-related concerns
  4. Social interaction concerns
  5. Multiple developmental concerns
  6. No concerns identified
  7. Missing questionnaire responses
  8. Incorrect assessment ID (route behavior)
  9. Parent access restrictions
 10. Admin access to therapy recommendations
 11. Recommendation database storage
 12. PDF recommendation generation
"""

import os
import sys
import json
import unittest
import tempfile
import io

# Ensure project root is on path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.developmental_domain_analysis import analyze_child_developmental_domains
from utils.ai_therapy_recommender import generate_ai_therapy_recommendations

# ---------------------------------------------------------------------------
# Shared test data builders
# ---------------------------------------------------------------------------

def _build_assessment(overrides=None):
    """
    Returns a complete, fully-populated assessment dictionary representing
    a child with all typical scores.  Pass overrides to introduce concerns.
    """
    base = {
        # Questionnaire binary items (1 = Yes/Typical, 0 = No/Concern)
        "q1": 1, "q2": 1, "q3": 1, "q4": 1, "q5": 1,
        "q6": 1, "q7": 1, "q8": 1, "q9": 1, "q10": 1,
        # Speech & communication scores
        "comprehension_score": 8.0, "vocabulary_score": 8.0,
        "listening_skill_score": 8.0, "expression_score": 8.0,
        "speech_clarity_score": 8.0,
        # Social scores
        "social_interaction_score": 8.0, "peer_interaction_score": 8.0,
        "group_participation_score": 8.0, "cooperation_score": 8.0,
        # Fine motor
        "fine_motor_skills_score": 8.0, "hand_eye_coordination_score": 8.0,
        "coordination_score": 8.0,
        # Gross motor
        "gross_motor_skills_score": 8.0, "balance_score": 8.0,
        "mobility_score": 8.0, "muscle_strength_score": 8.0,
        # Sensory / daily living / behavioral
        "daily_living_skills_score": 8.0, "sensory_processing_score": 8.0,
        "attention_span_score": 8.0, "behavioral_regulation_score": 8.0,
        "emotional_control_score": 8.0,
        "repetitive_behavior_score": 2.0,   # inverted: low raw = typical
        # Demographic
        "age": 4.0, "gender_encoded": 0, "family_member_with_pdd": 0,
        "previous_screening": 0,
    }
    if overrides:
        base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# TEST CLASS
# ---------------------------------------------------------------------------

class TestAITherapyRecommender(unittest.TestCase):
    """12-scenario test suite for the AI therapy recommendation engine."""

    # ── 1. Communication Concerns ────────────────────────────────────────────
    def test_01_communication_concerns_rank_speech_therapy_first(self):
        """
        When all communication Q-items are 0 and speech scores are low,
        Speech and Language Therapy must be ranked #1.
        """
        assessment = _build_assessment({
            "q2": 0, "q5": 0, "q8": 0, "q9": 0, "q10": 0,
            "comprehension_score": 2.0, "vocabulary_score": 2.0,
            "listening_skill_score": 2.0, "expression_score": 2.0,
            "speech_clarity_score": 2.0,
        })
        result = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            prediction_result="Delayed",
            probability_delayed=0.75,
        )
        self.assertIn("recommendations", result)
        recs = result["recommendations"]
        self.assertGreater(len(recs), 0, "Must produce at least one recommendation")

        # Speech & Language Therapy must be present
        categories = [r["category"] for r in recs]
        self.assertIn("Speech and Language Therapy", categories,
                      "Speech and Language Therapy must be recommended for communication concerns")

        # It must be ranked #1
        top_rec = recs[0]
        self.assertEqual(top_rec["category"], "Speech and Language Therapy",
                         f"Expected Speech and Language Therapy ranked #1, got '{top_rec['category']}'")

    # ── 2. Fine Motor Concerns ───────────────────────────────────────────────
    def test_02_fine_motor_concerns_recommend_occupational_therapy(self):
        """
        Low fine motor and hand-eye coordination scores must trigger
        Occupational Therapy as a top recommendation.
        """
        assessment = _build_assessment({
            "fine_motor_skills_score": 2.0,
            "hand_eye_coordination_score": 2.0,
            "coordination_score": 2.0,
        })
        result = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            prediction_result="Normal",
            probability_delayed=0.30,
        )
        categories = [r["category"] for r in result["recommendations"]]
        self.assertIn("Occupational Therapy", categories,
                      "Occupational Therapy must be recommended for fine motor concerns")

    # ── 3. Gross Motor Concerns ──────────────────────────────────────────────
    def test_03_gross_motor_concerns_recommend_physiotherapy(self):
        """
        Low gross motor scores must trigger Physiotherapy recommendation.
        """
        assessment = _build_assessment({
            "gross_motor_skills_score": 2.0,
            "balance_score": 2.0,
            "mobility_score": 2.0,
            "muscle_strength_score": 2.0,
        })
        result = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            prediction_result="Normal",
            probability_delayed=0.35,
        )
        categories = [r["category"] for r in result["recommendations"]]
        self.assertIn("Physiotherapy", categories,
                      "Physiotherapy must be recommended for gross motor concerns")

    # ── 4. Social Interaction Concerns ──────────────────────────────────────
    def test_04_social_concerns_recommend_social_communication_support(self):
        """
        q1=0, q7=0 and low social interaction scores must trigger
        Social Communication Support recommendation.
        """
        assessment = _build_assessment({
            "q1": 0, "q4": 0, "q7": 0,
            "social_interaction_score": 2.0,
            "peer_interaction_score": 2.0,
            "group_participation_score": 2.0,
            "cooperation_score": 2.0,
        })
        result = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            prediction_result="Normal",
            probability_delayed=0.40,
        )
        categories = [r["category"] for r in result["recommendations"]]
        self.assertIn("Social Communication Support", categories,
                      "Social Communication Support must be recommended for social concerns")

    # ── 5. Multiple Domain Concerns ──────────────────────────────────────────
    def test_05_multiple_concerns_include_comprehensive_assessment(self):
        """
        When 3+ domains show concerns, Comprehensive Developmental Assessment
        must be included and carry a high priority weight.
        """
        assessment = _build_assessment({
            # Speech concerns
            "q2": 0, "q5": 0, "comprehension_score": 2.5, "vocabulary_score": 2.5,
            # Fine motor concerns
            "fine_motor_skills_score": 2.5, "hand_eye_coordination_score": 2.5,
            # Gross motor concerns
            "gross_motor_skills_score": 2.5, "balance_score": 2.5,
            # Social concerns
            "q1": 0, "social_interaction_score": 2.5,
        })
        result = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            prediction_result="Delayed",
            probability_delayed=0.80,
        )
        recs = result["recommendations"]
        categories = [r["category"] for r in recs]

        self.assertIn("Comprehensive Developmental Assessment", categories,
                      "Comprehensive Developmental Assessment must appear for multi-domain concerns")
        self.assertGreater(len(recs), 2,
                           "Multiple concerns must generate more than 2 recommendations")

    # ── 6. No Concerns Identified ────────────────────────────────────────────
    def test_06_no_concerns_recommends_routine_monitoring(self):
        """
        When all scores are high and all Q-items are 1, Routine Developmental
        Monitoring & Enrichment must be the only recommendation.
        """
        assessment = _build_assessment()   # all typical scores
        result = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            prediction_result="Normal",
            probability_delayed=0.15,
        )
        recs = result["recommendations"]
        self.assertEqual(len(recs), 1,
                         "Only Routine Monitoring should be generated when no concerns exist")
        self.assertIn("Routine", recs[0]["category"],
                      "Single recommendation must be Routine Developmental Monitoring & Enrichment")

    # ── 7. Missing Questionnaire Responses ──────────────────────────────────
    def test_07_missing_responses_handled_gracefully_no_crash(self):
        """
        None values and missing keys in assessment_data must not crash the engine.
        Output must still be a valid recommendation dictionary.
        """
        assessment = {
            "q1": None, "q2": None, "q3": None,
            "age": 3.5,
            "comprehension_score": None,
            "vocabulary_score": None,
        }
        try:
            result = generate_ai_therapy_recommendations(
                assessment_data=assessment,
                prediction_result=None,
                probability_delayed=None,
            )
        except Exception as exc:
            self.fail(f"generate_ai_therapy_recommendations raised an exception with missing data: {exc}")

        self.assertIn("recommendations", result,
                      "Result must contain 'recommendations' key even with missing inputs")
        self.assertIsInstance(result["recommendations"], list,
                              "Recommendations must be a list even with missing inputs")

    # ── 8. Incorrect Assessment ID ───────────────────────────────────────────
    def test_08_invalid_assessment_id_returns_404_or_redirect(self):
        """
        Requesting /therapy-recommendations/999999 must return 302 or 404
        (not 200 and not 500 for a non-existent ID).
        """
        from app import app as flask_app
        flask_app.config["TESTING"] = True
        flask_app.config["WTF_CSRF_ENABLED"] = False

        with flask_app.test_client() as client:
            # Log in as a valid parent first
            with flask_app.test_request_context():
                with client.session_transaction() as sess:
                    sess["user_id"] = 1   # valid existing user

            response = client.get("/therapy-recommendations/999999",
                                   follow_redirects=False)
            # Must redirect or return not-found; must NOT be 200 or 500
            self.assertIn(response.status_code, [302, 404],
                          f"Non-existent assessment ID must return 302 or 404, got {response.status_code}")

    # ── 9. Parent Access Restrictions ────────────────────────────────────────
    def test_09_parent_cannot_view_another_parents_recommendations(self):
        """
        A logged-in parent must not be able to view therapy recommendations
        belonging to another parent's child assessment.
        """
        from database.database import get_connection
        conn = get_connection()

        # Find a screening that belongs to a different user
        rows = conn.execute(
            "SELECT s.id, s.user_id FROM screenings s "
            "JOIN users u ON s.user_id = u.id "
            "WHERE u.role != 'admin' AND u.account_type = 'genuine' "
            "ORDER BY s.id DESC LIMIT 5"
        ).fetchall()
        conn.close()

        if len(rows) < 2:
            self.skipTest("Need at least 2 genuine parent screenings for cross-parent access test")

        # Pick a screening that does NOT belong to user_id=1
        target_screening = None
        for row in rows:
            if row["user_id"] != 1:
                target_screening = row
                break

        if target_screening is None:
            self.skipTest("Could not find a screening owned by a different user for access restriction test")

        from app import app as flask_app
        flask_app.config["TESTING"] = True

        with flask_app.test_client() as client:
            with client.session_transaction() as sess:
                sess["user_id"] = 1   # logged in as user 1

            response = client.get(
                f"/therapy-recommendations/{target_screening['id']}",
                follow_redirects=False
            )
            # Must be redirected (not served)
            self.assertEqual(response.status_code, 302,
                             "Parent must be redirected when accessing another parent's recommendations")

    # ── 10. Admin Access ─────────────────────────────────────────────────────
    def test_10_admin_can_access_any_therapy_recommendations(self):
        """
        An authenticated admin session must be able to access
        /admin/recommendations without being redirected away.
        """
        from database.database import get_connection
        conn = get_connection()
        admin_row = conn.execute(
            "SELECT admin_id FROM admins LIMIT 1"
        ).fetchone()
        conn.close()

        if not admin_row:
            self.skipTest("No admin account found in database to test admin access")

        from app import app as flask_app
        flask_app.config["TESTING"] = True

        with flask_app.test_client() as client:
            with client.session_transaction() as sess:
                sess["admin_id"] = admin_row["admin_id"]
                sess["admin_role"] = "admin"
                sess["admin_username"] = "admin"

            response = client.get("/admin/recommendations", follow_redirects=False)
            self.assertEqual(response.status_code, 200,
                             f"Admin must receive 200 on /admin/recommendations, got {response.status_code}")

    # ── 11. Recommendation Database Storage ─────────────────────────────────
    def test_11_recommendations_saved_and_retrieved_from_database(self):
        """
        After calling save_recommendations with a valid assessment_id,
        get_recommendations_by_assessment must return the saved records.
        """
        from database.database import save_recommendations, get_recommendations_by_assessment, get_connection
        conn = get_connection()

        # Find a valid screening and child
        row = conn.execute(
            "SELECT s.id as screening_id, s.child_id "
            "FROM screenings s "
            "JOIN users u ON s.user_id = u.id "
            "WHERE u.role != 'admin' AND u.account_type = 'genuine' "
            "ORDER BY s.id DESC LIMIT 1"
        ).fetchone()
        conn.close()

        if not row:
            self.skipTest("No genuine screening found to test DB storage")

        screening_id = row["screening_id"]
        child_id = row["child_id"]

        # Build a sample recommendation payload
        sample_recs = [{
            "category": "Speech and Language Therapy",
            "domain_key": "speech_and_communication",
            "recommendation_rank": 1,
            "reason": "Test recommendation for unit test purposes.",
            "concern_identified": "Test Communication Concern",
            "goals": ["Improve vocabulary", "Improve articulation"],
            "professional": "Licensed Speech-Language Pathologist",
            "next_steps": ["Schedule SLP evaluation"],
            "domain_score": 4.5,
            "domain_status": "Moderate Developmental Concern",
            "observations": ["Test observation"],
            "priority_weight": 10.0
        }]

        saved = save_recommendations(child_id, screening_id, sample_recs)
        self.assertIsInstance(saved, list, "save_recommendations must return a list")
        self.assertGreater(len(saved), 0, "Saved recommendations list must not be empty")

        retrieved = get_recommendations_by_assessment(screening_id)
        self.assertIsInstance(retrieved, list, "get_recommendations_by_assessment must return a list")
        self.assertGreater(len(retrieved), 0, "Retrieved recommendations must not be empty")

        # Verify content
        first = retrieved[0]
        self.assertIn("therapy_category", first,
                      "Retrieved record must contain 'therapy_category'")
        self.assertEqual(first["therapy_category"], "Speech and Language Therapy",
                         "Retrieved category must match saved category")
        self.assertIn("expected_goals_list", first,
                      "Retrieved record must have parsed 'expected_goals_list'")
        self.assertIsInstance(first["expected_goals_list"], list,
                              "expected_goals_list must be a Python list")

    # ── 12. PDF Recommendation Generation ───────────────────────────────────
    def test_12_pdf_report_includes_therapy_recommendations(self):
        """
        generate_pdf_report must produce a non-empty PDF file when
        passed recommendations and domain_analysis.
        """
        from utils.helpers import generate_pdf_report
        from database.database import get_screening_by_id, get_child_by_id, get_user_by_id, get_connection
        conn = get_connection()

        row = conn.execute(
            "SELECT s.id as screening_id, s.child_id, s.user_id "
            "FROM screenings s "
            "JOIN users u ON s.user_id = u.id "
            "WHERE u.role != 'admin' AND u.account_type = 'genuine' "
            "ORDER BY s.id DESC LIMIT 1"
        ).fetchone()
        conn.close()

        if not row:
            self.skipTest("No genuine screening found to test PDF generation")

        screening_id = row["screening_id"]
        child_id = row["child_id"]
        user_id = row["user_id"]

        screening = get_screening_by_id(screening_id)
        child = get_child_by_id(child_id)
        user = get_user_by_id(user_id)

        if not screening or not child or not user:
            self.skipTest("Could not load screening, child, or user record for PDF test")

        # Build realistic recommendations
        assessment_data = dict(screening)
        top_features = []
        if screening.get("top_features"):
            try:
                top_features = json.loads(screening["top_features"])
            except Exception:
                pass

        rec_result = generate_ai_therapy_recommendations(
            assessment_data=assessment_data,
            prediction_result=screening.get("prediction"),
            probability_delayed=screening.get("probability_delayed"),
            shap_contributions=top_features,
            child_age=child["age"] if child else 4.0
        )

        recommendations = rec_result.get("recommendations", [])
        domain_analysis = rec_result.get("developmental_analysis", {})

        # Generate PDF — returns a file path string
        try:
            pdf_path = generate_pdf_report(
                screening=assessment_data,
                child=dict(child),
                user=dict(user),
                top_features=top_features,
                recommendations=recommendations,
                domain_analysis=domain_analysis
            )
        except Exception as exc:
            self.fail(f"generate_pdf_report raised an exception: {exc}")

        self.assertIsNotNone(pdf_path, "PDF path must not be None")
        self.assertTrue(os.path.exists(pdf_path),
                        f"Generated PDF file must exist at: {pdf_path}")
        self.assertGreater(os.path.getsize(pdf_path), 100,
                           "Generated PDF file must be non-empty (> 100 bytes)")

    # ── 13. Insufficient Data Clinical Safety Fallback ───────────────────────
    def test_13_insufficient_data_returns_further_assessment_required(self):
        """
        When all domains have insufficient/missing data (total_valid_domains == 0),
        the recommender must NOT classify the child as normal/typical, and must
        return 'Further Developmental Assessment Required (Insufficient Data)'.
        """
        result = generate_ai_therapy_recommendations(
            assessment_data={"age": 4.0},
            prediction_result=None,
            probability_delayed=None,
        )
        recs = result["recommendations"]
        self.assertGreater(len(recs), 0)
        self.assertEqual(
            recs[0]["category"],
            "Further Developmental Assessment Required (Insufficient Data)",
        )
        self.assertIn("qualified pediatrician", recs[0]["reason"].lower())

    # ── 14. Full Question Text & Short q1-q10 SHAP Mapping ───────────────────
    def test_14_shap_full_question_and_short_q_mapping(self):
        """
        Verify both full dataset question strings and short q1-q10 keys map
        correctly in _extract_shap_features(), while global 'importance'-only
        entries are ignored.
        """
        from utils.ai_therapy_recommender import _extract_shap_features

        shap_full = [{
            "feature": "Does the child use an age-appropriate range of words when communicating?",
            "value": 0.0,
            "shap_value": 0.12,
        }]
        mapped_full = _extract_shap_features(shap_full)
        self.assertIn("q2", mapped_full)
        self.assertAlmostEqual(mapped_full["q2"], 0.12, places=4)

        shap_short = [{"feature": "q1", "shap_value": 0.09}]
        mapped_short = _extract_shap_features(shap_short)
        self.assertIn("q1", mapped_short)
        self.assertAlmostEqual(mapped_short["q1"], 0.09, places=4)

        # Global importance-only dicts must be ignored
        shap_global = [{"feature": "Vocabulary_Score", "importance": 0.25}]
        mapped_global = _extract_shap_features(shap_global)
        self.assertEqual(mapped_global, {})

        # Full-question SHAP contribution triggers Speech and Language Therapy
        typical = _build_assessment()
        res = generate_ai_therapy_recommendations(
            assessment_data=typical,
            shap_contributions=shap_full,
        )
        cats = [r["category"] for r in res["recommendations"]]
        self.assertIn("Speech and Language Therapy", cats)

    # ── 15. Child Age & Assessment History Handling ──────────────────────────
    def test_15_child_age_and_assessment_history_influence_ranking(self):
        """
        Verify child_age and chronological assessment_history are reflected in
        priority_weight and clinical rationale without arbitrary prescriptions.
        """
        assessment = _build_assessment({
            "q2": 0, "comprehension_score": 3.0, "vocabulary_score": 3.0
        })
        base_res = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            child_age=3.5,
            assessment_history=None,
        )
        young_hist_res = generate_ai_therapy_recommendations(
            assessment_data=assessment,
            child_age=2.0,
            assessment_history=[{"id": 10, "prediction": "Delayed"}],
        )
        base_weight = base_res["recommendations"][0]["priority_weight"]
        boosted_weight = young_hist_res["recommendations"][0]["priority_weight"]
        self.assertGreater(boosted_weight, base_weight)
        self.assertIn("2.0 years", young_hist_res["recommendations"][0]["reason"])
        self.assertIn("prior record(s)", young_hist_res["recommendations"][0]["reason"])

    # ── 16. Flask Local SHAP & Screening-Specific Waterfall Plots ────────────
    def test_16_flask_submission_saves_local_shap_and_unique_waterfall_plots(self):
        """
        Verify /predict stores local SHAP contributions and creates distinct
        individual_shap_<screening_id>.png files per screening without overwriting.
        """
        from config import Config
        from app import app as flask_app
        from database.database import create_user, add_child, get_connection

        flask_app.config["TESTING"] = True
        flask_app.config["WTF_CSRF_ENABLED"] = False

        # Create isolated test user & two children, then clean up DB rows & plots
        test_email = "test_shap_isolation_audit@example.com"
        conn = get_connection()
        conn.execute("DELETE FROM users WHERE email = %s", (test_email,))
        conn.commit()
        conn.close()

        user = create_user("Test SHAP Parent", test_email, "TestPass@123")
        c1 = add_child(user["id"], "Child One", 3.5, "Male")
        c2 = add_child(user["id"], "Child Two", 4.5, "Female")

        created_screening_ids = []
        try:
            with flask_app.test_client() as client:
                with client.session_transaction() as sess:
                    sess["user_id"] = user["id"]
                    sess["user_name"] = user["name"]

                for cid, vocab_val in [(c1, "2"), (c2, "9")]:
                    resp = client.post("/predict", data={
                        "child_id": str(cid),
                        "q1": "1", "q2": "0" if vocab_val == "2" else "1",
                        "q3": "1", "q4": "1", "q5": "1",
                        "q6": "1", "q7": "1", "q8": "1", "q9": "1", "q10": "1",
                        "comprehension_score": vocab_val,
                        "vocabulary_score": vocab_val,
                        "listening_skill_score": "7",
                        "expression_score": vocab_val,
                        "speech_clarity_score": "7",
                        "social_interaction_score": "8",
                        "attention_span_score": "8",
                        "coordination_score": "8",
                        "fine_motor_skills_score": "8",
                        "hand_eye_coordination_score": "8",
                        "gross_motor_skills_score": "8",
                        "muscle_strength_score": "8",
                        "daily_living_skills_score": "8",
                        "mobility_score": "8",
                        "balance_score": "8",
                        "sensory_processing_score": "8",
                        "peer_interaction_score": "8",
                        "group_participation_score": "8",
                        "cooperation_score": "8",
                        "behavioral_regulation_score": "8",
                        "emotional_control_score": "8",
                        "repetitive_behavior_score": "2",
                    }, follow_redirects=False)
                    self.assertEqual(resp.status_code, 302)
                    loc = resp.headers["Location"]
                    sid = int(loc.rstrip("/").split("/")[-1])
                    created_screening_ids.append(sid)

            self.assertEqual(len(created_screening_ids), 2)
            p1 = os.path.join(Config.PLOTS_DIR, f"individual_shap_{created_screening_ids[0]}.png")
            p2 = os.path.join(Config.PLOTS_DIR, f"individual_shap_{created_screening_ids[1]}.png")
            self.assertTrue(os.path.exists(p1), f"Missing plot for screening 1: {p1}")
            self.assertTrue(os.path.exists(p2), f"Missing plot for screening 2: {p2}")

            # Verify stored top_features contain local 'shap_value' entries
            conn = get_connection()
            row = conn.execute("SELECT top_features FROM screenings WHERE id = %s", (created_screening_ids[0],)).fetchone()
            conn.close()
            parsed = json.loads(row["top_features"])
            self.assertTrue(any("shap_value" in item for item in parsed),
                            "Stored SHAP contributions must include local 'shap_value' entries")
        finally:
            conn = get_connection()
            conn.execute("DELETE FROM users WHERE email = %s", (test_email,))
            conn.commit()
            conn.close()
            for sid in created_screening_ids:
                p = os.path.join(Config.PLOTS_DIR, f"individual_shap_{sid}.png")
                if os.path.exists(p):
                    os.remove(p)


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
