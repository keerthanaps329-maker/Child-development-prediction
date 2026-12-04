"""
test_chatbot.py
===============
Tests for the Child Development Chatbot (ages 2–12):
- Five-layer processing order (Layer 1 -> Layer 2 -> Layer 3 -> Layer 4 -> Layer 5)
- Shared Questionnaire Context Retrieval (without inventing missing data)
- Gemini API integration, output validation, and error fallback
- Parent-child ownership validation and Flask routes
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.chatbot.questionnaire_context import (
    identify_relevant_sections,
    retrieve_relevant_questionnaire_context,
)
from utils.chatbot.layers import (
    layer2_local_answers,
    layer3_scope_rejection,
    layer4_local_faq_match,
    layer5_gemini_answer,
    process_chatbot_query,
    validate_gemini_response,
)


SAMPLE_CHILD = {
    "id": 10,
    "user_id": 1,
    "name": "Aarav",
    "age": 5.0,
    "gender": "Male",
}

SAMPLE_SCREENING = {
    "id": 42,
    "child_id": 10,
    "user_id": 1,
    "q1": 1, "q2": 1, "q3": 0, "q4": 1, "q5": 1,
    "q6": 1, "q7": 1, "q8": 1, "q9": 1, "q10": 0,
    "screening_score": 8.0,
    "comprehension_score": 7,
    "expression_score": 6,
    "speech_clarity_score": 4,
    "vocabulary_score": 6,
    "attention_span_score": 5,
    "social_interaction_score": 7,
    "listening_skill_score": 7,
    "fine_motor_skills_score": 8,
    "gross_motor_skills_score": 8,
    "sensory_processing_score": 6,
    "prediction": "Delayed",
    "probability_delayed": 0.62,
    "probability_normal": 0.38,
    "top_features": '[{"feature": "speech_clarity_score", "shap": 0.18}]',
    "screened_at": "2026-11-20 10:00:00",
}


class TestChatbotLayers(unittest.TestCase):

    def test_layer1_database_answer_latest_screening(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD), \
             patch("utils.chatbot.layers.get_screenings_by_child", return_value=[SAMPLE_SCREENING]), \
             patch("utils.chatbot.layers.get_screening_draft", return_value={"completed_steps": [], "responses": {}}), \
             patch("utils.chatbot.layers.retrieve_relevant_questionnaire_context") as mock_ctx:
            res = process_chatbot_query(1, 10, "What was my child's latest screening result?")
            self.assertEqual(res["layer_number"], 1)
            self.assertIn("Delayed", res["reply"])
            self.assertIn("speech_clarity_score", res["reply"])
            mock_ctx.assert_not_called()

    def test_layer1_database_answer_recommendations(self):
        recs = [{
            "therapy_category": "Speech and Language Therapy",
            "developmental_domain": "Speech & Communication",
            "recommendation_reason": "Speech clarity score is below target.",
            "professional_to_consult": "Licensed Speech-Language Pathologist (SLP)",
        }]
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD), \
             patch("utils.chatbot.layers.get_screenings_by_child", return_value=[SAMPLE_SCREENING]), \
             patch("utils.chatbot.layers.get_screening_draft", return_value={"completed_steps": [], "responses": {}}), \
             patch("utils.chatbot.layers.get_recommendations_by_assessment", return_value=recs):
            res = process_chatbot_query(1, 10, "Show my child's therapy recommendations")
            self.assertEqual(res["layer_number"], 1)
            self.assertIn("Speech and Language Therapy", res["reply"])

    def test_layer2_local_answers_milestones_and_shap(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD):
            res_m = process_chatbot_query(1, 10, "What are developmental milestones for my child's age?")
            self.assertEqual(res_m["layer_number"], 2)
            self.assertIn("age 5", res_m["reply"])

            res_s = process_chatbot_query(1, 10, "What is SHAP explanation?")
            self.assertEqual(res_s["layer_number"], 2)
            self.assertIn("SHAP", res_s["reply"])

    def test_layer3_scope_rejection(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD):
            res_off = process_chatbot_query(1, 10, "What is the weather forecast tomorrow?")
            self.assertEqual(res_off["layer_number"], 3)
            self.assertEqual(res_off["meta"]["reason"], "off_topic")

            res_rx = process_chatbot_query(1, 10, "Can you prescribe medication dosage for my child?")
            self.assertEqual(res_rx["layer_number"], 3)
            self.assertEqual(res_rx["meta"]["reason"], "medical_restriction")

            res_age = process_chatbot_query(1, 10, "My 15 years old teenager has focus issues")
            self.assertEqual(res_age["layer_number"], 3)
            self.assertEqual(res_age["meta"]["reason"], "age_out_of_range")

    def test_layer4_local_faq_match(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD):
            res = process_chatbot_query(1, 10, "Can I save my questionnaire progress and resume later?")
            self.assertEqual(res["layer_number"], 4)
            self.assertIn("draft", res["reply"].lower())

    def test_questionnaire_context_retrieval_sections(self):
        secs = identify_relevant_sections("My child struggles with speech clarity and holding a pencil")
        self.assertIn(2, secs)
        self.assertIn(3, secs)

        with patch("utils.chatbot.questionnaire_context.get_screenings_by_child", return_value=[SAMPLE_SCREENING]), \
             patch("utils.chatbot.questionnaire_context.get_screening_draft", return_value={"responses": {}}):
            ctx = retrieve_relevant_questionnaire_context(1, SAMPLE_CHILD, "speech clarity and fine motor")
            self.assertEqual(ctx["child_age"], 5.0)
            self.assertEqual(ctx["source_type"], "completed_screening")
            self.assertIn(2, ctx["relevant_sections"])
            self.assertIn(3, ctx["relevant_sections"])

    def test_questionnaire_context_does_not_invent_missing_data(self):
        with patch("utils.chatbot.questionnaire_context.get_screenings_by_child", return_value=[]), \
             patch("utils.chatbot.questionnaire_context.get_screening_draft", return_value={"responses": {}}):
            ctx = retrieve_relevant_questionnaire_context(1, SAMPLE_CHILD, "speech clarity")
            self.assertEqual(ctx["source_type"], "none")
            sec2 = ctx["sections"]["Cognitive, Speech & Communication (Scale 1–10)"]
            self.assertEqual(sec2["status"], "not_completed")

    def test_layer5_gemini_api_and_validation(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [{
                "content": {
                    "parts": [{"text": "At age 5, playful storytelling and rhyming games can gently build speech clarity."}]
                }
            }]
        }
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD), \
             patch("utils.chatbot.questionnaire_context.get_screenings_by_child", return_value=[SAMPLE_SCREENING]), \
             patch("utils.chatbot.questionnaire_context.get_screening_draft", return_value={"responses": {}}), \
             patch("utils.chatbot.layers.requests.post", return_value=mock_resp), \
             patch.dict(os.environ, {"GEMINI_API_KEY": "test_key"}):
            res = process_chatbot_query(1, 10, "How can I help my 5-year-old practice rhyming words at home?")
            self.assertEqual(res["layer_number"], 5)
            self.assertIn("rhyming games", res["reply"])
            self.assertEqual(res["meta"]["provider"], "gemini")

    def test_layer5_blocks_medical_diagnosis_in_gemini_output(self):
        ok, sanitized = validate_gemini_response("I diagnose your child has autism and prescribe 10 mg.")
        self.assertTrue(ok)
        self.assertIn("cannot provide a medical diagnosis", sanitized)

    def test_layer5_api_failure_fallback(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD), \
             patch("utils.chatbot.questionnaire_context.get_screenings_by_child", return_value=[]), \
             patch("utils.chatbot.questionnaire_context.get_screening_draft", return_value={"responses": {}}), \
             patch("utils.chatbot.layers.requests.post", side_effect=Exception("network down")):
            reply, meta = layer5_gemini_answer(
                "How do I encourage bedtime reading?",
                SAMPLE_CHILD,
                {"source_type": "none", "sections": {}},
                api_key="",
            )
            self.assertEqual(meta["provider"], "fallback")
            self.assertIn("5-year-old", reply)

    def test_ownership_validation_raises_permission_error(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=None):
            with self.assertRaises(PermissionError):
                process_chatbot_query(user_id=1, child_id=999, query="What are developmental milestones?")


class TestChatbotRoutes(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with patch("database.database.init_db", return_value=None):
            import app as flask_app_module
        cls.app = flask_app_module.app
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def test_unauthenticated_access_blocked(self):
        with self.client.session_transaction() as sess:
            sess.clear()
        resp_page = self.client.get("/chatbot")
        self.assertEqual(resp_page.status_code, 302)
        self.assertIn("/login", resp_page.location)

        resp_api = self.client.post("/api/chatbot/message", json={"query": "hello"})
        self.assertEqual(resp_api.status_code, 401)

    def test_authenticated_landing_page_and_api(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_name"] = "Parent User"

        with patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent User", "email": "p@example.com"}), \
             patch("app.get_children_by_user", return_value=[SAMPLE_CHILD]):
            resp = self.client.get("/chatbot")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("Welcome to ChildGrowth AI!", html)
            self.assertIn("Start Chatting", html)
            self.assertIn("Communication Development", html)
            self.assertIn("Frequently Asked Questions", html)
            self.assertNotIn("Select Age", html)

        with patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent User"}), \
             patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD):
            resp_msg = self.client.post(
                "/api/chatbot/message",
                json={"query": "What is SHAP explanation?", "child_id": 10},
            )
            self.assertEqual(resp_msg.status_code, 200)
            data = resp_msg.get_json()
            self.assertEqual(data["layer_number"], 2)
            self.assertEqual(data["child_age"], 5.0)
            self.assertIn("SHAP", data["reply"])

        with patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent User"}), \
             patch("utils.chatbot.layers.get_child_by_id", return_value=None):
            resp_forbidden = self.client.post(
                "/api/chatbot/message",
                json={"query": "What is SHAP explanation?", "child_id": 999},
            )
            self.assertEqual(resp_forbidden.status_code, 403)

    def test_floating_chatbot_visibility_by_auth(self):
        with self.client.session_transaction() as sess:
            sess.clear()

        for path in ("/", "/login", "/register"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200)
            self.assertNotIn("cg-float-root", resp.get_data(as_text=True))

        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_name"] = "Parent User"

        stats = {
            "total_children": 1,
            "total_screenings": 0,
            "normal_count": 0,
            "delayed_count": 0,
            "recent_screenings": [],
        }
        with patch("app.get_user_by_id", return_value={"id": 1, "name": "Parent User", "email": "p@example.com"}), \
             patch("app.get_children_by_user", return_value=[SAMPLE_CHILD]), \
             patch("app.get_dashboard_stats", return_value=stats), \
             patch("app.get_all_screenings_for_user", return_value=[]):
            resp_dash = self.client.get("/dashboard")
            self.assertEqual(resp_dash.status_code, 200)
            html = resp_dash.get_data(as_text=True)
            self.assertIn("cg-float-root", html)
            self.assertIn("cg-float-launcher", html)
            self.assertIn("cg-float-window", html)
            self.assertIn("cg-float-reset", html)
            self.assertIn("cg-float-minimize", html)
            self.assertIn("cg-float-expand", html)
            self.assertIn("cg-float-close", html)
            self.assertIn("Ask me anything about your child's development...", html)

    def test_layer1_specialist_db_approved_only(self):
        doctors = [
            {
                "doctor_id": 1,
                "doctor_name": "Nayana Y",
                "speciality": "Speech Therapist",
                "phone": "7769635647",
                "available_days": "Monday, Wednesday",
                "available_time": "10:00 AM - 02:00 PM",
                "approval_status": "Approved",
            },
            {
                "doctor_id": 2,
                "doctor_name": "Pending Doc",
                "speciality": "Speech Therapist",
                "phone": "9999999999",
                "available_days": "Friday",
                "available_time": "09:00 AM - 01:00 PM",
                "approval_status": "Pending",
            },
        ]
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD), \
             patch("utils.chatbot.layers.get_screenings_by_child", return_value=[SAMPLE_SCREENING]), \
             patch("utils.chatbot.layers.get_screening_draft", return_value={"completed_steps": [], "responses": {}}), \
             patch("utils.chatbot.layers.get_all_doctors", return_value=doctors):
            res = process_chatbot_query(
                1, 10, "My child is having difficulty with speech and communication. Which specialist should I consult?"
            )
            self.assertEqual(res["layer_number"], 1)
            self.assertIn("Dr. Nayana Y", res["reply"])
            self.assertIn("Monday, Wednesday", res["reply"])
            self.assertNotIn("Pending Doc", res["reply"])

    def test_layer1_specialist_db_none_available(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD), \
             patch("utils.chatbot.layers.get_screenings_by_child", return_value=[]), \
             patch("utils.chatbot.layers.get_screening_draft", return_value={"completed_steps": [], "responses": {}}), \
             patch("utils.chatbot.layers.get_all_doctors", return_value=[]):
            res = process_chatbot_query(1, 10, "Which specialist should I consult for speech?")
            self.assertEqual(res["layer_number"], 1)
            self.assertIn("No approved matching specialist", res["reply"])

    def test_layer1_specific_stored_response_and_followup(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD), \
             patch("utils.chatbot.layers.get_screenings_by_child", return_value=[SAMPLE_SCREENING]), \
             patch("utils.chatbot.layers.get_screening_draft", return_value={"completed_steps": [], "responses": {}}):
            res_q3 = process_chatbot_query(1, 10, "What did my child answer for Q3?")
            self.assertEqual(res_q3["layer_number"], 1)
            self.assertIn("No (0)", res_q3["reply"])

            history = [
                {"role": "user", "text": "What does my child's screening report indicate?"},
                {"role": "assistant", "text": "Random Forest Classification: Delayed..."},
            ]
            res_follow = process_chatbot_query(1, 10, "Why did it produce this result?", conversation_history=history)
            self.assertEqual(res_follow["layer_number"], 1)
            self.assertIn("Delayed", res_follow["reply"])
            self.assertIn("SHAP", res_follow["reply"])

    def test_layer4_fuzzy_faq_typo_match(self):
        with patch("utils.chatbot.layers.get_child_by_id", return_value=SAMPLE_CHILD):
            res = process_chatbot_query(1, 10, "Can I save my questionaire progrezz and finish later?")
            self.assertEqual(res["layer_number"], 4)
            self.assertIn("draft", res["reply"].lower())


if __name__ == "__main__":
    unittest.main()
