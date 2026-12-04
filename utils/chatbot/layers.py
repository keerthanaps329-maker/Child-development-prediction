"""
layers.py
=========
Exact Five-Layer Processing Architecture for ChildGrowth AI Chatbot (ages 2–12):
  Layer 1 – Database Answer
  Layer 2 – Local Answers
  Layer 3 – Scope Rejection
  Layer 4 – Local FAQ Match (configurable threshold)
  Layer 5 – Gemini API (with shared Questionnaire Context Retrieval & output validation)
"""

import difflib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import Config
from database.database import (
    get_all_doctors,
    get_child_by_id,
    get_children_by_user,
    get_recommendations_by_assessment,
    get_screening_draft,
    get_screenings_by_child,
)
from utils.chatbot.questionnaire_context import retrieve_relevant_questionnaire_context

FAQ_MATCH_THRESHOLD = float(os.environ.get("CHATBOT_FAQ_THRESHOLD", "0.42"))
GEMINI_TIMEOUT_SECONDS = int(os.environ.get("GEMINI_TIMEOUT_SECONDS", "12"))
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_CANDIDATE_MODELS = [
    GEMINI_MODEL,
    "gemini-2.5-flash",
    "gemini-1.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-pro",
]

# ─────────────────────────────────────────────────
# Landing Page Catalog (Categories, Suggested Qs, FAQs)
# ─────────────────────────────────────────────────
DEVELOPMENT_CATEGORIES = [
    {
        "id": "communication",
        "title": "Communication Development",
        "icon": "fa-comments",
        "color": "primary",
        "description": "Speech clarity, vocabulary, comprehension, and expressive language skills.",
        "prompt": "What is communication development and how can I support my child?",
    },
    {
        "id": "social_emotional",
        "title": "Social & Emotional Development",
        "icon": "fa-heart",
        "color": "danger",
        "description": "Peer play, emotional regulation, cooperation, and sensory comfort.",
        "prompt": "What are social and emotional development skills for my child's age?",
    },
    {
        "id": "cognitive",
        "title": "Cognitive Development",
        "icon": "fa-brain",
        "color": "info",
        "description": "Attention span, problem-solving, listening, and following instructions.",
        "prompt": "How can I support cognitive and attention skills at home?",
    },
    {
        "id": "motor",
        "title": "Motor Development",
        "icon": "fa-running",
        "color": "success",
        "description": "Gross motor balance, fine motor hand-eye coordination, and daily living.",
        "prompt": "What is motor development and what activities help build it?",
    },
    {
        "id": "milestones",
        "title": "Developmental Milestones",
        "icon": "fa-flag-checkered",
        "color": "warning",
        "description": "Age-appropriate developmental expectations for children aged 2–12.",
        "prompt": "What are developmental milestones for my child's age?",
    },
    {
        "id": "specialist",
        "title": "Specialist Recommendations",
        "icon": "fa-user-md",
        "color": "secondary",
        "description": "Understanding screening outcomes, therapy paths, and when to consult.",
        "prompt": "Why is specialist review important after a developmental screening?",
    },
]

SUGGESTED_QUESTIONS = [
    "What are developmental milestones for my child's age?",
    "What was my child's latest screening result?",
    "What is communication development?",
    "What are social and emotional development skills?",
    "What does Normal or Delayed mean?",
    "What is SHAP explanation?",
    "Why is specialist review important?",
    "How can I understand my child's assessment report?",
]

FAQS = [
    {
        "question": "How does ChildGrowth AI evaluate my child's development?",
        "keywords": ["how", "evaluate", "work", "random forest", "screening", "model", "predict"],
        "answer": (
            "ChildGrowth AI uses a five-section developmental questionnaire covering behavioral "
            "checklist items (Q1–Q10), speech/cognitive skills, motor skills, social-emotional "
            "regulation, and clinical background. A Random Forest classifier analyzes these "
            "inputs alongside child age (2–12 years), and SHAP explains which features influenced "
            "the screening outcome most."
        ),
    },
    {
        "question": "Is ChildGrowth AI a medical diagnosis?",
        "keywords": ["medical", "diagnosis", "diagnose", "doctor", "clinical", "replace"],
        "answer": (
            "No. ChildGrowth AI is an educational and clinical decision-support screening tool, "
            "not a medical diagnosis. Only a qualified pediatrician, developmental specialist, "
            "or licensed clinician can provide a formal diagnosis or treatment plan."
        ),
    },
    {
        "question": "Why is the screening limited to ages 2 to 12?",
        "keywords": ["age", "range", "2", "12", "years", "limit", "supported"],
        "answer": (
            "Our Random Forest model and clinical questionnaire were trained and validated on "
            "developmental data for children aged 2 to 12 years. Using the child's exact profile "
            "age within this range ensures accurate, age-appropriate screening insights."
        ),
    },
    {
        "question": "How can I understand my child's assessment report?",
        "keywords": ["understand", "assessment", "report", "pdf", "scores", "read"],
        "answer": (
            "Your assessment report summarizes the screening classification (Normal or Delayed), "
            "confidence probabilities, domain scores across speech, motor, and social-emotional "
            "areas, SHAP feature contributions, and personalized therapy recommendations. You can "
            "view it under Child Details or download the PDF report anytime."
        ),
    },
    {
        "question": "What should I do if my child's result shows Delayed?",
        "keywords": ["delayed", "next", "steps", "what", "should", "do", "help", "therapy"],
        "answer": (
            "A 'Delayed' screening flag means certain developmental areas may benefit from "
            "closer attention—it is not a diagnosis. Review the SHAP key factors and Therapy "
            "Recommendations page, and share the downloadable PDF report with a pediatrician, "
            "speech-language pathologist, or occupational therapist for a formal evaluation."
        ),
    },
    {
        "question": "Can I save my questionnaire progress and finish later?",
        "keywords": ["save", "progress", "draft", "later", "resume", "incomplete", "sections"],
        "answer": (
            "Yes! Each of the five questionnaire sections saves automatically as a draft when "
            "you click Save & Continue, so you can resume right where you left off."
        ),
    },
]


def get_chatbot_catalog() -> Dict[str, Any]:
    """Return landing page categories, suggested questions, and FAQs."""
    return {
        "categories": DEVELOPMENT_CATEGORIES,
        "suggested_questions": SUGGESTED_QUESTIONS,
        "faqs": FAQS,
    }


# ─────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "to", "of",
    "in", "on", "at", "for", "with", "about", "and", "or", "my", "our", "your",
    "me", "i", "we", "you", "it", "this", "that", "can", "could", "would", "should",
    "do", "does", "did", "what", "how", "why", "when", "where", "which", "who",
    "please", "tell", "explain", "child", "childs", "kid", "kids",
}


def _tokenize(text: str) -> set:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return {tok for tok in cleaned.split() if tok and tok not in _STOPWORDS}


def _age_band_milestones(age: Optional[float]) -> str:
    if age is None:
        return (
            "For children aged 2–12, key milestones span early speech and gross motor balance "
            "(ages 2–3), cooperative play and early literacy/fine motor control (ages 4–5), "
            "structured attention and peer friendships (ages 6–8), and independent self-regulation "
            "and complex reasoning (ages 9–12)."
        )
    if age < 4:
        return (
            f"At age {age:g} (ages 2–3), typical milestones include using 2–4 word phrases, "
            "following simple 2-step instructions, running and kicking a ball, parallel/early "
            "interactive play, and building basic self-feeding and dressing independence."
        )
    if age < 6:
        return (
            f"At age {age:g} (ages 4–5), typical milestones include speaking in clear full "
            "sentences, taking turns and sharing with peers, hopping/balancing on one foot, "
            "holding crayons or safety scissors with control, and managing simple daily routines."
        )
    if age < 9:
        return (
            f"At age {age:g} (ages 6–8), typical milestones include sustained attention during "
            "classroom or home tasks, expressive storytelling, coordinated sports/writing skills, "
            "understanding others' feelings, and cooperating in group activities."
        )
    return (
        f"At age {age:g} (ages 9–12), typical milestones include multi-step problem solving, "
        "organized communication, strong fine-motor fluency, emotional self-regulation under "
        "frustration, and independent daily living habits."
    )


# ─────────────────────────────────────────────────
# Clinician-Aligned Specialist Referral & SHAP Helpers
# ─────────────────────────────────────────────────
_SPECIALIST_CONCERN_RULES = [
    (
        "Speech & Communication",
        ["speech", "speach", "talk", "language", "vocabulary", "comprehension", "listening", "clarity", "express", "communication"],
        ["Speech Therapist", "Speech-Language Pathologist"],
    ),
    (
        "Fine Motor & Sensory / Daily Living",
        ["fine motor", "sensory", "daily living", "hand", "writing", "crayon", "scissor", "coordination", "occupational"],
        ["Occupational Therapist"],
    ),
    (
        "Gross Motor & Physical Mobility",
        ["gross motor", "balance", "mobility", "muscle", "walk", "run", "jump", "physio", "physical"],
        ["Physiotherapist", "Physical Therapist"],
    ),
    (
        "Social, Emotional, Behavioral & Cognitive",
        ["social", "emotional", "behavior", "behaviour", "peer", "tantrum", "meltdown", "attention", "focus", "cognitive", "learning", "repetitive"],
        ["Child Psychologist", "Behavioral Therapist", "Special Educator"],
    ),
    (
        "Comprehensive Developmental Evaluation",
        ["delayed", "delay", "overall", "general", "neuro", "autism", "pdd", "screening", "result", "report"],
        ["Developmental Pediatrician", "Pediatric Neurologist", "Child Psychologist"],
    ),
]


def _identify_specialist_concern(
    query: str,
    latest_screening: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[str]]:
    """Map parent concern + optional screening profile to clinician-reviewed specialist categories."""
    q = (query or "").lower()
    for label, keywords, categories in _SPECIALIST_CONCERN_RULES:
        if any(kw in q for kw in keywords):
            return label, categories

    # If query is a generic follow-up ("which specialist can help?"), infer from latest screening scores
    if latest_screening:
        domain_checks = [
            ("Speech & Communication", ["Speech Therapist", "Speech-Language Pathologist"],
             min(float(latest_screening.get("speech_clarity_score") or 10),
                 float(latest_screening.get("comprehension_score") or 10),
                 float(latest_screening.get("expression_score") or 10))),
            ("Fine Motor & Sensory / Daily Living", ["Occupational Therapist"],
             min(float(latest_screening.get("fine_motor_skills_score") or 10),
                 float(latest_screening.get("sensory_processing_score") or 10))),
            ("Gross Motor & Physical Mobility", ["Physiotherapist", "Physical Therapist"],
             min(float(latest_screening.get("gross_motor_skills_score") or 10),
                 float(latest_screening.get("balance_score") or 10))),
            ("Social, Emotional, Behavioral & Cognitive", ["Child Psychologist", "Behavioral Therapist", "Special Educator"],
             min(float(latest_screening.get("social_interaction_score") or 10),
                 float(latest_screening.get("attention_span_score") or 10),
                 float(latest_screening.get("emotional_control_score") or 10))),
        ]
        lowest = min(domain_checks, key=lambda x: x[2])
        if lowest[2] <= 5:
            return lowest[0], lowest[1]

    return (
        "Comprehensive Developmental Evaluation",
        ["Developmental Pediatrician", "Pediatric Neurologist", "Child Psychologist", "Speech Therapist", "Occupational Therapist"],
    )


def find_matching_approved_specialists(
    query: str,
    latest_screening: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Query verified Approved specialists from the existing `doctors` table."""
    concern_label, target_categories = _identify_specialist_concern(query, latest_screening)
    try:
        all_docs = get_all_doctors()
    except Exception:
        all_docs = []

    approved_docs = [
        d for d in (all_docs or [])
        if str(d.get("approval_status", "")).strip().lower() == "approved"
    ]
    matched = []
    for doc in approved_docs:
        doc_spec = str(doc.get("speciality") or "").lower()
        if any(cat.lower() in doc_spec for cat in target_categories):
            matched.append(doc)
    return concern_label, matched, target_categories


def _parse_shap_factors(top_features_raw: Any) -> List[Dict[str, Any]]:
    """Parse stored SHAP top_features JSON into normalized dicts."""
    if not top_features_raw:
        return []
    try:
        items = json.loads(top_features_raw) if isinstance(top_features_raw, str) else top_features_raw
    except Exception:
        return []
    if not isinstance(items, list):
        return []

    parsed = []
    for item in items:
        if isinstance(item, dict):
            feat = str(item.get("feature") or item.get("name") or "").strip()
            val = item.get("shap")
            if val is None:
                val = item.get("shap_value", item.get("impact"))
            try:
                num_val = float(val) if val is not None else None
            except (TypeError, ValueError):
                num_val = None
            if feat:
                parsed.append({"feature": feat, "shap": num_val})
        elif item:
            parsed.append({"feature": str(item), "shap": None})
    return parsed


def _resolve_followup_intent(query: str, conversation_history: Optional[List[Dict[str, Any]]]) -> str:
    """Resolve conversational references ('this result', 'which specialist', 'what about this') using prior turns."""
    q = (query or "").lower().strip()
    if not conversation_history:
        return q
    followup_markers = (
        "this result", "that result", "why did it", "why did the ai", "produce this",
        "generate this", "what about this", "explain more", "what does it mean",
        "which specialist", "who can help", "specialist can help",
    )
    if not any(m in q for m in followup_markers):
        return q

    recent_text = " ".join(
        str(m.get("text") or "").lower()
        for m in conversation_history[-4:]
    )
    if "specialist" in q or "who can help" in q:
        return f"{q} specialist {recent_text[:200]}"
    if any(k in recent_text for k in ("screening", "delayed", "normal", "shap", "report", "prediction")):
        return f"{q} screening result shap report"
    return q


# ─────────────────────────────────────────────────
# Layer 1 – Database Answer
# ─────────────────────────────────────────────────
def layer1_database_answer(
    user_id: int,
    child: Optional[Dict[str, Any]],
    query: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Search existing database records (`screenings`, `recommendations`, `screening_drafts`, `children`, `doctors`)
    when the parent asks about their child's stored profile, questionnaire responses, RF+SHAP report,
    therapy recommendations, or verified specialist availability.
    """
    q_raw = (query or "").lower().strip()
    q = _resolve_followup_intent(q_raw, conversation_history)

    # Never intercept medical diagnosis/prescription or off-topic queries in Layer 1
    if any(re.search(pat, q_raw) for pat in _MEDICAL_RX_PATTERNS):
        return None

    # Allow general conceptual questions ("What is SHAP explanation?", "Why is specialist review important?")
    # to pass to Layer 2 / Layer 4 unless specifically asking about the child's own report/doctors.
    is_general_conceptual = (
        q_raw.startswith("what is shap")
        or "why is specialist review important" in q_raw
        or q_raw.startswith("how can i understand")
    )
    if is_general_conceptual:
        return None

    specialist_triggers = (
        "which specialist", "what specialist", "which doctor", "what doctor",
        "recommend a specialist", "recommend specialist", "specialist should i consult",
        "doctor should i consult", "specialist can help", "available specialist",
        "available doctor", "find a specialist", "find specialist", "who should i consult",
    )
    is_specialist_query = any(t in q_raw for t in specialist_triggers) or (
        ("specialist" in q_raw or "doctor" in q_raw)
        and any(w in q_raw for w in ("consult", "help", "recommend", "available", "speech", "motor", "social", "behavior", "attention"))
    )

    specific_q_match = re.search(r"\b(?:q|question)\s*(10|[1-9])\b", q_raw)
    is_specific_response_query = bool(specific_q_match) and any(
        w in q_raw for w in ("answer", "answered", "response", "stored", "my child", "did i", "score", "what was")
    )

    db_triggers = [
        "latest screening", "screening result", "screening report", "assessment result",
        "assessment report", "my child's report", "child's report", "report indicate",
        "prediction", "my child's score", "my child score", "child's scores",
        "recommendation", "recommendations", "therapy recommendation",
        "questionnaire status", "completed sections", "saved draft",
        "shap factor", "shap value", "top feature", "important factor",
        "why did the ai", "why did it", "influenced the result",
        "understand from these results", "explain my child's",
        "what is my child's age", "how old is my child",
        "this result", "that result",
    ]
    if not (is_specialist_query or is_specific_response_query or any(t in q for t in db_triggers)):
        return None

    if not child:
        return (
            "You do not have a child profile registered yet. Please add your child's profile "
            "first from the Dashboard so I can look up their age, questionnaire, and screening records.",
            {"source": "database", "has_child": False},
        )

    child_id = child["id"]
    child_age = child.get("age")

    if any(k in q_raw for k in ("what is my child's age", "how old is my child")):
        return (
            f"Your selected child profile is currently registered at age {child_age:g} years "
            f"(within our supported 2–12 year screening range).",
            {"source": "database", "child_id": child_id},
        )

    screenings = get_screenings_by_child(child_id)
    draft = get_screening_draft(user_id, child_id)
    latest = screenings[0] if screenings else None

    if is_specialist_query:
        concern_label, matched_docs, target_cats = find_matching_approved_specialists(q_raw, latest)
        lines = [f"Based on your concern ({concern_label}), appropriate professional categories include: {', '.join(target_cats)}."]
        if latest:
            lines.append(
                f"Context from latest screening: {latest.get('prediction')} "
                f"(recorded {str(latest.get('screened_at', ''))[:10]})."
            )
        if matched_docs:
            lines.append("Verified available specialists in our directory (for optional professional evaluation):")
            for doc in matched_docs[:5]:
                lines.append(
                    f"• Dr. {doc.get('doctor_name')} — {doc.get('speciality')} | "
                    f"Phone: {doc.get('phone') or 'N/A'} | "
                    f"Days: {doc.get('available_days') or 'N/A'} | "
                    f"Timings: {doc.get('available_time') or 'N/A'}"
                )
        else:
            lines.append(
                "No approved matching specialist is currently listed in our active directory. "
                "Please consult your primary pediatrician or check back after an administrator approves specialist profiles."
            )
        lines.append("Note: Specialist suggestions are options for professional evaluation, not a medical diagnosis.")
        return "\n".join(lines), {
            "source": "database",
            "type": "specialist_recommendation",
            "concern": concern_label,
            "matched_count": len(matched_docs),
        }

    if is_specific_response_query and specific_q_match:
        q_num = int(specific_q_match.group(1))
        q_key = f"q{q_num}"
        source_data = latest or (draft.get("responses") or {})
        if not source_data or source_data.get(q_key) is None:
            return (
                f"No stored answer for Question {q_num} (Q{q_num}) was found yet for your child. "
                "Please complete or save Section 1 of the questionnaire.",
                {"source": "database", "question": q_key, "status": "missing"},
            )
        q_label_info = next((item for item in Config.Q_LABELS if item[0] == q_key), None)
        q_text = q_label_info[1] if q_label_info else f"Question {q_num}"
        ans_text = "Yes (1)" if int(source_data.get(q_key)) == 1 else "No (0)"
        src_label = "latest completed screening" if latest else "saved questionnaire draft"
        return (
            f"From your {src_label}, for Q{q_num} (\"{q_text}\"), the stored response is: {ans_text}.",
            {"source": "database", "question": q_key, "response": ans_text},
        )

    if any(k in q_raw for k in ("draft", "progress", "questionnaire status", "completed sections")):
        completed = draft.get("completed_steps") or []
        if latest and not completed:
            return (
                f"A completed screening is already on file (recorded {str(latest.get('screened_at', ''))[:10]}). "
                f"Latest classification: {latest.get('prediction')}.",
                {"source": "database", "screening_id": latest["id"]},
            )
        if completed:
            return (
                f"Your in-progress questionnaire draft has completed sections {completed} out of 5 "
                f"(currently on Section {draft.get('current_step', 1)}).",
                {"source": "database", "completed_steps": completed},
            )
        return (
            "No completed screening or saved questionnaire draft was found for this child yet. "
            "You can start the 5-section screening from the Dashboard.",
            {"source": "database", "completed_steps": []},
        )

    if any(k in q_raw for k in ("recommendation", "recommendations", "therapy")):
        if not latest:
            return (
                "No therapy recommendations are stored yet because no screening has been completed "
                "for this child. Complete the 5-section questionnaire to generate personalized recommendations.",
                {"source": "database"},
            )
        recs = get_recommendations_by_assessment(latest["id"])
        if not recs:
            return (
                f"Your latest screening ({latest.get('prediction')}) does not have saved therapy "
                "recommendations yet. Open the assessment result page to view or generate them.",
                {"source": "database", "screening_id": latest["id"]},
            )
        lines = [
            f"Based on the latest screening ({latest.get('prediction')}, age {child_age:g} yrs), "
            "here are the stored support recommendations:"
        ]
        for r in recs[:4]:
            lines.append(
                f"• {r.get('therapy_category')} ({r.get('developmental_domain')}): "
                f"{r.get('recommendation_reason')} — Consult: {r.get('professional_to_consult')}."
            )
        return "\n".join(lines), {"source": "database", "screening_id": latest["id"], "count": len(recs)}

    # Screening Report, RF Prediction, and SHAP Factors
    if not latest:
        return (
            "There are no completed screening results in the database for this child yet. "
            "Please complete the 5-section screening questionnaire first so I can explain the RF prediction and SHAP report.",
            {"source": "database", "has_screening": False},
        )

    pred = latest.get("prediction", "Unknown")
    prob_d = latest.get("probability_delayed")
    prob_n = latest.get("probability_normal")
    prob_txt = ""
    if prob_d is not None and prob_n is not None:
        prob_txt = f" (Normal: {prob_n * 100:.1f}%, Delayed Risk: {prob_d * 100:.1f}%)"

    parts = [
        f"Latest Screening Summary (Age {child_age:g} yrs, {str(latest.get('screened_at', ''))[:10]}):",
        f"• Random Forest Classification: {pred}{prob_txt}",
        f"• Checklist Score (Q1–Q10): {latest.get('screening_score')}/10",
        (
            f"• Key Domain Scores (1–10): Comprehension {latest.get('comprehension_score')}, "
            f"Expression {latest.get('expression_score')}, Speech Clarity {latest.get('speech_clarity_score')}, "
            f"Fine Motor {latest.get('fine_motor_skills_score')}, Gross Motor {latest.get('gross_motor_skills_score')}, "
            f"Social Interaction {latest.get('social_interaction_score')}, Attention {latest.get('attention_span_score')}."
        ),
    ]
    shap_factors = _parse_shap_factors(latest.get("top_features"))
    if shap_factors:
        formatted_shap = []
        for sf in shap_factors[:4]:
            if sf["shap"] is not None:
                direction = "pushed toward Delayed risk" if sf["shap"] > 0 else "supported Normal range"
                formatted_shap.append(f"{sf['feature']} ({sf['shap']:+.3f}, {direction})")
            else:
                formatted_shap.append(sf["feature"])
        parts.append(f"• Top SHAP Factors: {', '.join(formatted_shap)}.")
        parts.append(
            "SHAP values show how strongly each questionnaire feature influenced the AI model's prediction—"
            "this reflects statistical pattern importance, not medical causation."
        )
    parts.append("Note: This screening summary is decision-support only, not a medical diagnosis.")
    return "\n".join(parts), {"source": "database", "screening_id": latest["id"]}


# ─────────────────────────────────────────────────
# Questionnaire Items & Clinical Domain Explanations
# ─────────────────────────────────────────────────
QUESTIONNAIRE_EXPLANATIONS = [
    {
        "id": "q1",
        "title": "Question 1: Peer Social Interaction & Shared Activities",
        "question": "Does the child interact and participate in activities with other children?",
        "triggers": [
            "interact and participate in activities with other children",
            "interact and participate",
            "participate in activities with other children",
            "interact with other children",
            "question 1",
            "q1 meaning",
            "q1 question",
        ],
        "explanation": (
            "Question 1 evaluates peer social engagement, interest in other children, and cooperative play.\n\n"
            "• What this assesses: Whether your child notices, approaches, and comfortably joins other children during free or structured activities.\n"
            "• Developmental context (around age 3): Children shift from parallel play (playing side-by-side with separate toys) to interactive cooperative play (sharing toys, imitating actions, taking turns).\n"
            "• How to score in screening:\n"
            "  - Yes (1): Your child shows natural interest in peers, accepts or initiates play, and enjoys participating with other children.\n"
            "  - No (0): Your child consistently avoids or ignores peers, plays strictly alone, or shows distress/resistance when other children engage with them."
        ),
    },
    {
        "id": "q2",
        "title": "Question 2: Vocabulary Range & Word Usage",
        "question": "Does the child use an age-appropriate range of words when communicating?",
        "triggers": [
            "range of words when communicating",
            "age-appropriate range of words",
            "range of words",
            "vocabulary range",
            "question 2",
            "q2 meaning",
            "q2 question",
        ],
        "explanation": (
            "Question 2 evaluates expressive vocabulary size and the variety of words used in daily communication.\n\n"
            "• What this assesses: Whether the child uses a growing vocabulary of nouns, verbs, and descriptive words appropriate for their age.\n"
            "• Developmental context: By age 2, children typically use 50+ single words; by age 3, 200–500+ words in 3–4 word sentences; by age 4–5, they speak in complex sentences and ask curious questions.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Vocabulary breadth aligns with expected age milestones.\n"
            "  - No (0): The child uses very few words, relies mainly on gestures/sounds, or shows significant vocabulary delay."
        ),
    },
    {
        "id": "q3",
        "title": "Question 3: Sustained Attention & Task Focus",
        "question": "Can the child maintain attention during an activity or conversation?",
        "triggers": [
            "maintain attention during an activity or conversation",
            "maintain attention during an activity",
            "maintain attention",
            "attention and focus",
            "question 3",
            "q3 meaning",
            "q3 question",
        ],
        "explanation": (
            "Question 3 evaluates the child's ability to sustain focus on an engaging activity, story, game, or conversation.\n\n"
            "• What this assesses: Concentration and resistance to immediate distraction during age-appropriate tasks.\n"
            "• Developmental context: At age 2–3, attention is naturally 3–8 minutes on a single activity; by age 5–7, children can focus 15–20 minutes on structured learning or play.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Can stay engaged in an activity or back-and-forth conversation for a typical duration.\n"
            "  - No (0): Shows an extremely fleeting attention span, constantly moves rapidly between objects, or cannot focus even on favorite activities."
        ),
    },
    {
        "id": "q4",
        "title": "Question 4: Instruction Adherence & Cooperation",
        "question": "Can the child cooperate and follow instructions during activities?",
        "triggers": [
            "cooperate and follow instructions during activities",
            "cooperate and follow instructions",
            "instruction adherence",
            "question 4",
            "q4 meaning",
            "q4 question",
        ],
        "explanation": (
            "Question 4 evaluates cooperation with parents or teachers and following structured activity guidelines.\n\n"
            "• What this assesses: Listening comprehension combined with willingness to collaborate and follow rules.\n"
            "• Developmental context: Toddlers (2–3 yrs) follow simple 1-to-2 step directions ('Put the blocks in the box'); older children (4–12 yrs) follow multi-step group rules and game guidelines.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Cooperates with basic guided steps and routine requests.\n"
            "  - No (0): Consistently ignores, opposes, or cannot follow basic structured directions."
        ),
    },
    {
        "id": "q5",
        "title": "Question 5: Functional Expressive Communication",
        "question": "Can the child express their needs, thoughts, or feelings appropriately?",
        "triggers": [
            "express their needs, thoughts, or feelings appropriately",
            "express their needs thoughts or feelings",
            "express their needs",
            "expressive communication",
            "question 5",
            "q5 meaning",
            "q5 question",
        ],
        "explanation": (
            "Question 5 evaluates how the child communicates functional needs (hunger, thirst, bathroom, pain) and emotional states.\n\n"
            "• What this assesses: Whether the child uses spoken words, clear phrases, or meaningful communication gestures rather than relying entirely on crying or tantrums.\n"
            "• Developmental context: Around age 3, children express basic feelings ('I am happy', 'No want that'); older children describe thoughts and reasoning.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Effectively communicates desires, thoughts, or distress through words or functional signs.\n"
            "  - No (0): Unable to express needs, frequently resulting in extreme frustration or distress."
        ),
    },
    {
        "id": "q6",
        "title": "Question 6: Daily Living & Physical Independence",
        "question": "Can the child perform age-appropriate daily and physical activities independently?",
        "triggers": [
            "perform age-appropriate daily and physical activities independently",
            "daily and physical activities independently",
            "daily living activities independently",
            "independent activities",
            "question 6",
            "q6 meaning",
            "q6 question",
        ],
        "explanation": (
            "Question 6 evaluates self-help independence in routine daily activities.\n\n"
            "• What this assesses: Dressing, self-feeding, hand washing, toileting readiness, and independent physical navigation.\n"
            "• Developmental context: 2–3 year-olds can use a spoon, drink from a cup, and pull off socks/shoes; 4–6 year-olds manage full dressing, hand washing, and simple chores.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Shows age-expected independence in routine tasks.\n"
            "  - No (0): Exhibits heavy dependence on caregivers for basic activities typical for their age."
        ),
    },
    {
        "id": "q7",
        "title": "Question 7: Adult & Caregiver Social Interaction",
        "question": "Does the child interact appropriately with parents, caregivers, or other people?",
        "triggers": [
            "interact appropriately with parents, caregivers, or other people",
            "interact appropriately with parents",
            "interact with parents or caregivers",
            "adult interaction",
            "question 7",
            "q7 meaning",
            "q7 question",
        ],
        "explanation": (
            "Question 7 evaluates emotional attachment, eye contact, reciprocal warmth, and interaction with trusted adults.\n\n"
            "• What this assesses: Social responsiveness—seeking comfort when hurt, making eye contact, sharing smiles, and greeting familiar caregivers.\n"
            "• Developmental context: Across all ages (2–12), children naturally look to caregivers for reassurance, comfort, and positive interaction.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Demonstrates warm, connected social interaction with parents and caregivers.\n"
            "  - No (0): Consistently avoids eye contact, ignores caregiver presence, or does not seek comfort when distressed."
        ),
    },
    {
        "id": "q8",
        "title": "Question 8: Receptive Language & Simple Instructions",
        "question": "Does the child understand and follow simple instructions given by others?",
        "triggers": [
            "understand and follow simple instructions given by others",
            "understand and follow simple instructions",
            "receptive comprehension",
            "question 8",
            "q8 meaning",
            "q8 question",
        ],
        "explanation": (
            "Question 8 evaluates verbal understanding (receptive language) without requiring physical demonstration.\n\n"
            "• What this assesses: Whether the child understands the spoken meaning of everyday phrases and commands.\n"
            "• Developmental context: Around age 2–3, children understand 'Pick up the ball' or 'Come here'; by age 4–5, they understand multi-clause requests ('Wash your hands and sit at the table').\n"
            "• How to score in screening:\n"
            "  - Yes (1): Comprehends and responds to simple verbal instructions.\n"
            "  - No (0): Appears not to understand spoken words, needing physical steering or continuous demonstrations."
        ),
    },
    {
        "id": "q9",
        "title": "Question 9: Auditory Listening & Responsiveness",
        "question": "Does the child listen and respond appropriately when spoken to?",
        "triggers": [
            "listen and respond appropriately when spoken to",
            "listen and respond appropriately",
            "auditory listening response",
            "question 9",
            "q9 meaning",
            "q9 question",
        ],
        "explanation": (
            "Question 9 evaluates auditory attention and responsiveness when someone speaks directly to the child.\n\n"
            "• What this assesses: Turning the head, making eye contact, acknowledging their name, or verbally replying when spoken to.\n"
            "• Developmental context: Children should pause what they are doing and acknowledge being addressed.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Consistently notices and responds when addressed.\n"
            "  - No (0): Frequently acts as though they do not hear, fails to turn to their name, or ignores direct speech (with normal hearing)."
        ),
    },
    {
        "id": "q10",
        "title": "Question 10: Speech Clarity & Articulation",
        "question": "Is the child's speech generally clear and understandable?",
        "triggers": [
            "speech generally clear and understandable",
            "speech clear and understandable",
            "speech clarity and articulation",
            "generally clear and understandable",
            "question 10",
            "q10 meaning",
            "q10 question",
        ],
        "explanation": (
            "Question 10 evaluates speech sound articulation and intelligibility to listeners.\n\n"
            "• What this assesses: How easily parents, teachers, and unfamiliar listeners understand what the child says.\n"
            "• Developmental milestones by age:\n"
            "  - Age 2: ~50% of speech understood by family.\n"
            "  - Age 3: ~75% of speech understood by familiar adults.\n"
            "  - Age 4+: ~100% of speech understood, even by strangers.\n"
            "• How to score in screening:\n"
            "  - Yes (1): Speech clarity is age-appropriate.\n"
            "  - No (0): Speech is very unclear, mostly unintelligible sounds, or child has significant articulation difficulties."
        ),
    },
]

DOMAIN_SCORE_EXPLANATIONS = [
    {
        "triggers": ["comprehension score", "receptive language score"],
        "title": "Comprehension Score (Scale 1–10)",
        "explanation": "Comprehension Score (1–10) measures the child's ability to understand spoken words, concepts, questions, and daily instructions. A score of 7–10 indicates strong comprehension, while 1–4 suggests receptive language difficulty that may benefit from speech-language therapy.",
    },
    {
        "triggers": ["expression score", "expressive language score"],
        "title": "Expression Score (Scale 1–10)",
        "explanation": "Expression Score (1–10) measures the child's ability to communicate thoughts, feelings, and sentences verbally or with functional communication systems.",
    },
    {
        "triggers": ["speech clarity score", "articulation score"],
        "title": "Speech Clarity Score (Scale 1–10)",
        "explanation": "Speech Clarity Score (1–10) assesses pronunciation and intelligibility. Higher scores (7–10) mean speech is easily understood; lower scores (1–4) suggest speech-sound articulation challenges.",
    },
    {
        "triggers": ["vocabulary score", "vocabulary breadth"],
        "title": "Vocabulary Score (Scale 1–10)",
        "explanation": "Vocabulary Score (1–10) evaluates the variety and number of words the child understands and uses in daily life.",
    },
    {
        "triggers": ["listening skill score", "listening score"],
        "title": "Listening Skill Score (Scale 1–10)",
        "explanation": "Listening Skill Score (1–10) evaluates auditory attention—processing spoken instructions and filtering out background distractions.",
    },
    {
        "triggers": ["attention span score", "attention span"],
        "title": "Attention Span Score (Scale 1–10)",
        "explanation": "Attention Span Score (1–10) reflects how long the child can concentrate on a game, puzzle, or lesson without losing focus.",
    },
    {
        "triggers": ["social interaction score"],
        "title": "Social Interaction Score (Scale 1–10)",
        "explanation": "Social Interaction Score (1–10) measures sociability, reciprocal emotional connection, sharing, and peer engagement.",
    },
    {
        "triggers": ["gross motor skills score", "gross motor score", "gross motor"],
        "title": "Gross Motor Skills Score (Scale 1–10)",
        "explanation": "Gross Motor Skills (1–10) evaluate large muscle coordination—walking, running, jumping, climbing stairs, and dynamic physical balance.",
    },
    {
        "triggers": ["fine motor skills score", "fine motor score", "fine motor"],
        "title": "Fine Motor Skills Score (Scale 1–10)",
        "explanation": "Fine Motor Skills (1–10) measure hand and finger dexterity—holding crayons, using safety scissors, threading beads, and manipulating small objects.",
    },
    {
        "triggers": ["coordination score", "hand-eye coordination score", "hand eye coordination"],
        "title": "Coordination & Hand-Eye Coordination (Scale 1–10)",
        "explanation": "Coordination (1–10) assesses bilateral body movement and hand-eye visual targeting during play, sports, and tool use.",
    },
    {
        "triggers": ["sensory processing score", "sensory processing", "sensory regulation"],
        "title": "Sensory Processing Score (Scale 1–10)",
        "explanation": "Sensory Processing (1–10) assesses how the child reacts to sounds, textures, lights, and physical sensations. Lower scores can indicate sensory defensiveness or sensory-seeking behavior.",
    },
    {
        "triggers": ["behavioral regulation score", "behavior regulation"],
        "title": "Behavioral Regulation Score (Scale 1–10)",
        "explanation": "Behavioral Regulation (1–10) measures self-control, patience, and adapting to limits or transitions without extreme distress.",
    },
    {
        "triggers": ["emotional control score", "emotional regulation"],
        "title": "Emotional Control Score (Scale 1–10)",
        "explanation": "Emotional Control (1–10) evaluates how the child manages big emotions (frustration, anger, sadness) and recovers from disappointment.",
    },
    {
        "triggers": ["repetitive behavior score", "repetitive behavior"],
        "title": "Repetitive Behavior Score (Scale 1–10)",
        "explanation": "Repetitive Behavior (1–10) evaluates the presence and intensity of stereotyped movements (such as hand flapping or rocking) or rigid, repetitive routines.",
    },
]


# ─────────────────────────────────────────────────
# Layer 2 – Local Answers
# ─────────────────────────────────────────────────
def layer2_local_answers(
    query: str,
    child_age: Optional[float] = None,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Search locally stored predefined answers for core concepts, questionnaire items, and milestones."""
    q = (query or "").lower().strip()

    # 1. Questionnaire Questions (Q1 to Q10)
    for q_item in QUESTIONNAIRE_EXPLANATIONS:
        if any(trig in q for trig in q_item["triggers"]):
            return q_item["explanation"], {"topic": q_item["id"], "type": "questionnaire_item"}

    # 2. Clinical Domain Scores (Section 2, 3, 4)
    for d_item in DOMAIN_SCORE_EXPLANATIONS:
        if any(trig in q for trig in d_item["triggers"]):
            return d_item["explanation"], {"topic": d_item["title"], "type": "domain_score"}

    if "what does normal or delayed mean" in q or ("normal" in q and "delayed" in q and "mean" in q):
        return (
            "In ChildGrowth AI, 'Normal' means the child's current questionnaire patterns align "
            "with expected developmental progress for their age. 'Delayed' means the model detected "
            "patterns suggesting one or more domains (such as speech, motor, or social regulation) "
            "may benefit from closer evaluation by a specialist. Neither label is a medical diagnosis.",
            {"topic": "normal_vs_delayed"},
        )

    if "shap" in q and any(w in q for w in ("what is", "explain", "meaning", "how does")):
        return (
            "SHAP (SHapley Additive exPlanations) shows how much each questionnaire item or "
            "developmental domain score pushed the Random Forest prediction toward 'Normal' or "
            "'Delayed'. It makes every screening result transparent so parents and clinicians "
            "can see the specific strengths and areas needing attention.",
            {"topic": "shap_explanation"},
        )

    if "developmental milestone" in q or "milestones for my child" in q:
        return (
            _age_band_milestones(child_age)
            + "\n\nRemember that every child develops at their own pace. If you notice persistent "
            "challenges, consider completing the 5-section screening or consulting a pediatrician.",
            {"topic": "milestones", "age": child_age},
        )

    if "what is communication development" in q or ("communication development" in q and "support" in q):
        return (
            "Communication development covers how a child understands language (receptive comprehension, "
            "listening skills) and expresses thoughts, feelings, and needs (vocabulary, speech clarity, "
            "and expressive language). At home, daily interactive reading, asking open-ended questions, "
            "and patient conversational turn-taking strongly support communication growth.",
            {"topic": "communication_development"},
        )

    if "social and emotional development" in q or "social development skills" in q:
        return (
            "Social and emotional development includes peer interaction, sharing, group participation, "
            "emotional control, behavioral regulation, and sensory comfort. Structured playdates, "
            "naming feelings together, and predictable daily routines help children ages 2–12 build "
            "confidence and self-regulation.",
            {"topic": "social_emotional_development"},
        )

    if "cognitive" in q and ("support" in q or "what is" in q):
        return (
            "Cognitive development involves attention span, comprehension, memory, and problem-solving. "
            "Age-appropriate puzzles, step-by-step games, reading together, and breaking tasks into "
            "clear instructions help strengthen focus and reasoning.",
            {"topic": "cognitive_development"},
        )

    if "motor development" in q or ("motor" in q and "activities" in q):
        return (
            "Motor development includes gross motor skills (running, balance, coordination, mobility) "
            "and fine motor skills (hand-eye coordination, pencil/scissor control, independent dressing "
            "and eating). Active outdoor play, obstacle courses, playdough, and building blocks "
            "are great ways to practice both.",
            {"topic": "motor_development"},
        )

    if "why is specialist review important" in q:
        return (
            "AI screening highlights patterns and potential risk areas, but only qualified specialists "
            "(such as pediatricians, speech-language pathologists, occupational therapists, or child "
            "psychologists) can perform clinical evaluations, rule out underlying causes, and design "
            "an individualized support plan.",
            {"topic": "specialist_review"},
        )

    return None


# ─────────────────────────────────────────────────
# Layer 3 – Scope Rejection
# ─────────────────────────────────────────────────
_OFF_TOPIC_KEYWORDS = {
    "weather", "forecast", "stock", "crypto", "bitcoin", "football", "cricket",
    "movie", "netflix", "recipe", "cook", "programming", "python code", "javascript",
    "sql query", "politics", "election", "horoscope", "lottery", "math homework",
    "car repair", "flight", "hotel", "restaurant",
}

_MEDICAL_RX_PATTERNS = [
    r"\bprescribe\b", r"\bprescription\b", r"\bdosage\b", r"\bmg\b",
    r"\bmedication\b", r"\bmedicine\b", r"\bdiagnose\b", r"\bmedical diagnosis\b",
]

_CHILD_DEV_KEYWORDS = {
    "child", "kid", "development", "developmental", "milestone", "milestones",
    "speech", "talk", "language", "vocabulary", "comprehension", "listening",
    "motor", "walk", "run", "balance", "coordination", "hand", "writing",
    "social", "emotional", "behavior", "behaviour", "sensory", "peer", "play",
    "attention", "focus", "cognitive", "learning", "school", "screening",
    "questionnaire", "shap", "random forest", "normal", "delayed", "therapy",
    "specialist", "pediatrician", "report", "assessment", "autism", "pdd",
    "tantrum", "sleep", "routine", "daily living", "reading", "communication",
}


def layer3_scope_rejection(query: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Ensure the query relates to child development (ages 2–12) or ChildGrowth AI.
    Politely reject off-topic queries, out-of-range ages (<2 or >12), or requests
    for medical diagnoses/prescriptions.
    """
    q = (query or "").lower().strip()
    if not q:
        return (
            "Please enter a question about your child's development (ages 2–12) or their screening report.",
            {"reason": "empty_query"},
        )

    # Medical diagnosis / prescription guard
    if any(re.search(pat, q) for pat in _MEDICAL_RX_PATTERNS):
        return (
            "I cannot provide medical diagnoses or prescribe medications or dosages. "
            "ChildGrowth AI offers educational developmental guidance and screening support only. "
            "Please consult a licensed pediatrician or qualified clinician for medical evaluation.",
            {"reason": "medical_restriction"},
        )

    # Explicit out-of-range age check (e.g., infant < 2 or teen > 12)
    age_match = re.search(r"\b(\d{1,2})\s*(?:year|yr|years|yrs)\s*old\b|\bage\s*(\d{1,2})\b", q)
    if age_match:
        age_num = int(age_match.group(1) or age_match.group(2))
        if age_num < 2 or age_num > 12:
            return (
                f"ChildGrowth AI is specifically designed for children aged 2 to 12 years. "
                f"For guidance regarding age {age_num}, please consult a pediatrician or "
                "age-specific clinical resource.",
                {"reason": "age_out_of_range", "mentioned_age": age_num},
            )
    if any(w in q for w in ("newborn", "infant", "baby", "toddler 6 months", "teenager", "adult")):
        return (
            "ChildGrowth AI supports developmental guidance and screening strictly for children "
            "aged 2 to 12 years. For infants under 2 or teenagers/adults, please consult a healthcare provider.",
            {"reason": "age_group_out_of_range"},
        )

    # Off-topic check
    tokens = _tokenize(q)
    has_child_topic = any(kw in q for kw in _CHILD_DEV_KEYWORDS)
    if any(off in q for off in _OFF_TOPIC_KEYWORDS) and not has_child_topic:
        return (
            "I'm your ChildGrowth AI Assistant, focused on child development (ages 2–12), "
            "milestones, screening results, and therapy support. I can't help with unrelated topics—"
            "feel free to ask anything about your child's speech, motor, social, or cognitive growth!",
            {"reason": "off_topic"},
        )

    # Catch clearly non-child-development short queries with zero domain overlap
    if not has_child_topic and len(tokens) >= 2 and any(
        w in tokens for w in {"capital", "president", "movie", "song", "game", "code", "java", "python", "price"}
    ):
        return (
            "I can only answer questions related to child development (ages 2–12) and your "
            "ChildGrowth AI screening assessment. How can I help with your child's development today?",
            {"reason": "off_topic"},
        )

    return None


# ─────────────────────────────────────────────────
# Layer 4 – Local FAQ Match
# ─────────────────────────────────────────────────
def layer4_local_faq_match(
    query: str,
    threshold: float = FAQ_MATCH_THRESHOLD,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Match query against curated FAQs using exact + fuzzy token overlap (typo-tolerant).
    Returns answer if similarity >= threshold.
    """
    q_tokens = _tokenize(query)
    if not q_tokens:
        return None

    best_score = 0.0
    best_faq = None

    for faq in FAQS:
        faq_tokens = _tokenize(faq["question"]) | set(faq["keywords"])
        if not faq_tokens:
            continue

        matched_q_tokens = set(q_tokens & faq_tokens)
        # Light typo tolerance for tokens >= 4 characters
        for qt in q_tokens - matched_q_tokens:
            if len(qt) >= 4 and difflib.get_close_matches(qt, faq_tokens, n=1, cutoff=0.8):
                matched_q_tokens.add(qt)

        overlap = len(matched_q_tokens)
        # Weighted recall + Jaccard blend so short natural queries match cleanly
        recall = overlap / max(1, len(q_tokens))
        jaccard = overlap / max(1, len(q_tokens | faq_tokens))
        score = 0.65 * recall + 0.35 * jaccard
        if score > best_score:
            best_score = score
            best_faq = faq

    if best_faq and best_score >= threshold:
        return best_faq["answer"], {
            "matched_question": best_faq["question"],
            "similarity": round(best_score, 3),
            "threshold": threshold,
        }
    return None


# ─────────────────────────────────────────────────
# Layer 5 – Gemini API
# ─────────────────────────────────────────────────
def validate_gemini_response(text: str) -> Tuple[bool, str]:
    """
    Validate Gemini response before displaying it:
    - Reject empty responses
    - Block medical diagnoses or medication prescriptions
    """
    if not text or not text.strip():
        return False, ""

    cleaned = text.strip()
    lower = cleaned.lower()

    unsafe_phrases = [
        "i diagnose", "your child has autism", "your child is diagnosed",
        "prescribe ", "take ", "milligrams", " mg ", "dosage of",
    ]
    if any(p in lower for p in unsafe_phrases):
        return (
            True,
            "Based on your child's age and developmental context, supportive home routines and "
            "targeted skill-building activities can help. Please note that ChildGrowth AI cannot "
            "provide a medical diagnosis or prescribe treatments—for a formal clinical evaluation, "
            "please consult a licensed pediatrician or developmental specialist.",
        )

    return True, cleaned


def layer5_gemini_answer(
    query: str,
    child: Optional[Dict[str, Any]],
    questionnaire_context: Dict[str, Any],
    api_key: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Send child age, relevant questionnaire responses, RF+SHAP summary, verified specialist records,
    conversation history, and parent query to Gemini API, then validate the response.
    """
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    child_age = child.get("age") if child else None

    if not key:
        return (
            _safe_fallback_response(query, child_age, questionnaire_context),
            {"provider": "fallback", "reason": "missing_api_key"},
        )

    # Strip any PII; pass only age, relevant sections, RF+SHAP, approved specialists, and recent turns
    safe_context: Dict[str, Any] = {
        "child_age_years": child_age,
        "questionnaire_source": questionnaire_context.get("source_type"),
        "relevant_sections": questionnaire_context.get("sections", {}),
    }

    screening_summary = questionnaire_context.get("screening_summary")
    if screening_summary:
        safe_context["rf_screening_summary"] = {
            "prediction": screening_summary.get("prediction"),
            "probability_delayed": screening_summary.get("probability_delayed"),
            "probability_normal": screening_summary.get("probability_normal"),
            "screening_score": screening_summary.get("screening_score"),
            "shap_factors": _parse_shap_factors(screening_summary.get("top_features_raw")),
        }

    q_low = (query or "").lower()
    if any(w in q_low for w in ("specialist", "doctor", "consult", "therapy", "therapist")):
        concern_label, matched_docs, _ = find_matching_approved_specialists(query, screening_summary)
        safe_context["verified_approved_specialists"] = [
            {
                "doctor_name": d.get("doctor_name"),
                "speciality": d.get("speciality"),
                "phone": d.get("phone"),
                "available_days": d.get("available_days"),
                "available_time": d.get("available_time"),
            }
            for d in matched_docs[:5]
        ]
        safe_context["specialist_concern_category"] = concern_label

    if conversation_history:
        safe_context["recent_conversation"] = [
            {"role": m.get("role"), "text": str(m.get("text") or "")[:350]}
            for m in conversation_history[-4:]
        ]

    system_instruction = (
        "You are an AI Child Development Assistant for children aged 2–12 on the ChildGrowth AI platform.\n"
        "STRICT RULES:\n"
        "1. Communicate in simple, clear, warm, parent-friendly language.\n"
        "2. Tailor answers to the child's exact age, stored questionnaire responses, RF screening result, and SHAP factors when provided.\n"
        "3. Never invent or assume missing questionnaire scores, predictions, SHAP values, or specialist details.\n"
        "4. Explain SHAP values as statistical model feature importance, never as medical causation or diagnosis.\n"
        "5. Never diagnose conditions (such as autism or ADHD) or prescribe medications/dosages.\n"
        "6. Only recommend specialists from `verified_approved_specialists` if present; if empty, state clearly that none are currently listed.\n"
        "7. Avoid repeatedly asking for information already present in context. Keep responses concise and practical."
    )

    user_prompt = (
        f"{system_instruction}\n\n"
        f"Trusted Child Context (no PII):\n{json.dumps(safe_context, indent=2)}\n\n"
        f"Parent Question: {query}"
    )

    payload = {
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 512,
        },
    }

    last_status = None
    for model_name in GEMINI_CANDIDATE_MODELS:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={key}"
        )
        try:
            resp = requests.post(url, json=payload, timeout=GEMINI_TIMEOUT_SECONDS)
            last_status = resp.status_code
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                raw_text = ""
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    raw_text = "".join(p.get("text", "") for p in parts)

                ok, validated = validate_gemini_response(raw_text)
                if ok and validated:
                    return validated, {"provider": "gemini", "model": model_name}
        except (requests.RequestException, Exception):
            continue

    return (
        _safe_fallback_response(query, child_age, questionnaire_context),
        {"provider": "fallback", "status_code": last_status or "timeout"},
    )


def _safe_fallback_response(
    query: str,
    child_age: Optional[float],
    questionnaire_context: Dict[str, Any],
) -> str:
    age_str = f"a {child_age:g}-year-old child" if child_age is not None else "children aged 2–12"
    q_low = (query or "").lower()

    if any(k in q_low for k in ("interact", "participate", "peer", "friend", "social", "play")):
        return (
            f"For {age_str}, peer interaction typically shifts toward cooperative play, "
            "taking turns, and sharing activities. If your child is hesitant with other children, start "
            "with small one-on-one play sessions with a familiar peer, use turn-taking games (like "
            "passing a ball or building a shared block tower), and offer gentle praise when they engage. "
            "If social avoidance is persistent across settings, consider discussing it with a pediatric specialist."
        )

    if any(k in q_low for k in ("speech", "word", "talk", "vocabulary", "language", "pronounce", "clarity", "read")):
        return (
            f"For supporting communication and language development for {age_str}: engage in daily shared storybook reading, "
            "ask open-ended questions ('What happened next?'), repeat words with clear pronunciation, "
            "and give your child extra time to formulate sentences without interrupting. If speech clarity "
            "remains difficult for family members to understand, a pediatric speech-language evaluation is recommended."
        )

    if any(k in q_low for k in ("motor", "hand", "walk", "balance", "draw", "scissor", "write")):
        return (
            f"For physical and motor growth for {age_str}: promote outdoor play (running, climbing, balance beams) "
            "for gross motor stamina, and hands-on activities (playdough, threading beads, child-safe scissors, "
            "crayons) for fine motor dexterity and finger strength. An occupational therapist can provide "
            "individualized exercises if difficulties persist."
        )

    if any(k in q_low for k in ("tantrum", "anger", "frustrat", "behavior", "sensory", "meltdown")):
        return (
            f"For emotional and behavioral regulation for {age_str}: establish predictable daily routines, "
            "give advance 2-minute transition warnings, use simple visual schedules, and help your child name "
            "their feelings ('I see you feel frustrated'). Provide a calm, quiet corner with sensory comfort items "
            "when overstimulated."
        )

    return (
        f"For child development for {age_str}: consistent daily routines, interactive back-and-forth play, "
        "and positive reinforcement provide the best foundation for cognitive, motor, and social milestones. "
        "Review your child's 5-section questionnaire scores on the Dashboard for tailored domain insights, "
        "and consult a pediatrician if you have specific clinical concerns."
    )


# ─────────────────────────────────────────────────
# Orchestrator: Layer 1 -> Layer 2 -> Layer 3 -> Layer 4 -> (Context) -> Layer 5
# ─────────────────────────────────────────────────
def process_chatbot_query(
    user_id: int,
    child_id: Optional[int],
    query: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute the exact five-layer pipeline for an authenticated parent.
    Validates parent-child ownership on the backend.
    """
    cleaned_query = (query or "").strip()

    # Resolve child securely (parent-child ownership check)
    child = None
    if child_id is not None:
        child = get_child_by_id(int(child_id), user_id)
        if not child:
            raise PermissionError("Child profile not found or access denied.")
    else:
        children = get_children_by_user(user_id)
        child = children[0] if children else None

    child_age = child.get("age") if child else None
    resolved_child_id = child.get("id") if child else None

    # Layer 1 – Database Answer
    l1 = layer1_database_answer(user_id, child, cleaned_query, conversation_history=conversation_history)
    if l1:
        reply, meta = l1
        return {
            "reply": reply,
            "layer": "Layer 1 – Database Answer",
            "layer_number": 1,
            "child_id": resolved_child_id,
            "child_age": child_age,
            "relevant_sections": [],
            "meta": meta,
        }

    # Layer 2 – Local Answers
    l2 = layer2_local_answers(cleaned_query, child_age=child_age)
    if l2:
        reply, meta = l2
        return {
            "reply": reply,
            "layer": "Layer 2 – Local Answers",
            "layer_number": 2,
            "child_id": resolved_child_id,
            "child_age": child_age,
            "relevant_sections": [],
            "meta": meta,
        }

    # Layer 3 – Scope Rejection
    l3 = layer3_scope_rejection(cleaned_query)
    if l3:
        reply, meta = l3
        return {
            "reply": reply,
            "layer": "Layer 3 – Scope Rejection",
            "layer_number": 3,
            "child_id": resolved_child_id,
            "child_age": child_age,
            "relevant_sections": [],
            "meta": meta,
        }

    # Layer 4 – Local FAQ Match
    l4 = layer4_local_faq_match(cleaned_query)
    if l4:
        reply, meta = l4
        return {
            "reply": reply,
            "layer": "Layer 4 – Local FAQ Match",
            "layer_number": 4,
            "child_id": resolved_child_id,
            "child_age": child_age,
            "relevant_sections": [],
            "meta": meta,
        }

    # Shared Questionnaire Context Retrieval (invoked only when needed for Layer 5)
    q_context = retrieve_relevant_questionnaire_context(user_id, child, cleaned_query)

    # Layer 5 – Gemini API
    reply, meta = layer5_gemini_answer(
        cleaned_query,
        child,
        q_context,
        conversation_history=conversation_history,
    )
    return {
        "reply": reply,
        "layer": "Layer 5 – Gemini API",
        "layer_number": 5,
        "child_id": resolved_child_id,
        "child_age": child_age,
        "relevant_sections": q_context.get("relevant_sections", []),
        "meta": meta,
    }
