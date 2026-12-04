"""
questionnaire_context.py
========================
Shared Questionnaire Context Retrieval Service for ChildGrowth AI Chatbot.

Reuses existing database records (`screenings` and `screening_drafts`) and
`Config` section definitions to extract only the questionnaire sections
relevant to a parent's query without inventing missing values.
"""

from typing import Dict, Any, List, Optional, Tuple
from config import Config
from database.database import (
    get_screenings_by_child,
    get_screening_draft,
)

SECTION_KEYWORDS: Dict[int, Tuple[str, List[str]]] = {
    1: (
        "Behavioral Screening Checklist (Q1–Q10)",
        [
            "checklist", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10",
            "question 1", "question 2", "question 3", "question 4", "question 5",
            "question 6", "question 7", "question 8", "question 9", "question 10",
            "screening score", "question", "yes", "no", "general", "overall",
            "milestone", "screening", "assessment", "section 1",
        ],
    ),
    2: (
        "Cognitive, Speech & Communication (Scale 1–10)",
        [
            "speech", "speach", "talk", "talking", "word", "words", "vocabulary", "language",
            "speak", "speaking", "pronunciation", "clarity", "comprehension",
            "understand", "understanding", "listen", "listening", "express",
            "expression", "communicate", "communication", "attention", "focus",
            "concentrate", "cognitive", "learning", "memory", "section 2",
        ],
    ),
    3: (
        "Motor Skills & Physical Development (Scale 1–10)",
        [
            "motor", "walk", "walking", "run", "running", "jump", "jumping",
            "balance", "coordination", "hand", "hands", "finger", "write",
            "writing", "pencil", "draw", "drawing", "gross motor", "fine motor",
            "muscle", "strength", "mobility", "physical", "dress", "dressing",
            "eat", "eating", "daily living", "hygiene", "clumsy", "section 3",
        ],
    ),
    4: (
        "Social, Emotional & Sensory Regulation (Scale 1–10)",
        [
            "social", "friend", "friends", "peer", "peers", "play", "playing",
            "share", "sharing", "group", "cooperate", "cooperation", "emotion",
            "emotional", "anger", "tantrum", "frustration", "behavior", "behaviour",
            "behavioral", "sensory", "sound", "sounds", "texture", "noise",
            "repetitive", "stimming", "meltdown", "eye contact", "shy", "anxiety", "section 4",
        ],
    ),
    5: (
        "Clinical Background & Decision Setting",
        [
            "family", "history", "pdd", "autism", "previous", "prior",
            "background", "threshold", "risk", "delayed", "normal", "result",
            "prediction", "probability", "shap", "report", "specialist", "therapy",
            "doctor", "section 5", "why", "factor", "factors",
        ],
    ),
}


def identify_relevant_sections(query: str) -> List[int]:
    """
    Identify which of the 5 questionnaire sections are relevant to the query.
    Returns a sorted list of section numbers (1..5). If no specific section
    matches, returns [1, 2, 3, 4] (all developmental response sections)
    when completed data exists so general questions still have context.
    """
    q_lower = (query or "").lower()
    matched: List[int] = []
    for sec_num, (_, keywords) in SECTION_KEYWORDS.items():
        if any(kw in q_lower for kw in keywords):
            matched.append(sec_num)

    if not matched:
        return [1, 2, 3, 4]
    return sorted(set(matched))


def _extract_section_1(source: Dict[str, Any]) -> Dict[str, Any]:
    items = []
    for key, question_text, short_label in Config.Q_LABELS:
        val = source.get(key)
        if val is not None and str(val).strip() != "":
            try:
                int_val = int(val)
                items.append({
                    "item": short_label,
                    "question": question_text,
                    "response": "Yes" if int_val == 1 else "No",
                })
            except (ValueError, TypeError):
                continue
    if not items and source.get("screening_score") is None:
        return {"status": "not_completed", "items": []}
    return {
        "status": "available",
        "screening_score": source.get("screening_score"),
        "items": items,
    }


def _extract_score_section(source: Dict[str, Any], score_map: Dict[str, tuple]) -> Dict[str, Any]:
    scores = {}
    for field, (label, _, _, _, _) in score_map.items():
        val = source.get(field)
        if val is not None and str(val).strip() != "":
            try:
                scores[label] = float(val) if not float(val).is_integer() else int(float(val))
            except (ValueError, TypeError):
                continue
    if not scores:
        return {"status": "not_completed", "scores": {}}
    return {"status": "available", "scores": scores}


def _extract_section_5(source: Dict[str, Any]) -> Dict[str, Any]:
    fields = {}
    if source.get("family_member_with_pdd") is not None:
        fields["family_member_with_pdd"] = "Yes" if int(source["family_member_with_pdd"]) == 1 else "No"
    if source.get("previous_screening") is not None:
        fields["previous_screening"] = "Yes" if int(source["previous_screening"]) == 1 else "No"
    if source.get("prediction"):
        fields["latest_prediction"] = source["prediction"]
    if source.get("probability_delayed") is not None:
        fields["probability_delayed_pct"] = round(float(source["probability_delayed"]) * 100, 1)
    if not fields:
        return {"status": "not_completed", "details": {}}
    return {"status": "available", "details": fields}


def retrieve_relevant_questionnaire_context(
    user_id: int,
    child: Optional[Dict[str, Any]],
    query: str,
) -> Dict[str, Any]:
    """
    Retrieve existing five-section questionnaire responses for `child`
    (verified to belong to `user_id`) and extract only the sections
    relevant to `query`. Never invents missing values.
    """
    if not child:
        return {
            "has_child": False,
            "child_age": None,
            "source_type": "none",
            "relevant_sections": [],
            "sections": {},
        }

    child_id = child["id"]
    relevant_section_nums = identify_relevant_sections(query)

    # Prefer latest completed screening; fall back to in-progress draft responses
    screenings = get_screenings_by_child(child_id)
    latest_screening = screenings[0] if screenings else None
    draft = get_screening_draft(user_id, child_id)
    draft_responses = draft.get("responses") or {}

    if latest_screening:
        source_data = latest_screening
        source_type = "completed_screening"
    elif draft_responses:
        source_data = draft_responses
        source_type = "in_progress_draft"
    else:
        source_data = {}
        source_type = "none"

    extracted_sections: Dict[str, Any] = {}
    for sec_num in relevant_section_nums:
        sec_title = SECTION_KEYWORDS[sec_num][0]
        if not source_data:
            extracted_sections[sec_title] = {"status": "not_completed"}
            continue
        if sec_num == 1:
            extracted_sections[sec_title] = _extract_section_1(source_data)
        elif sec_num == 2:
            extracted_sections[sec_title] = _extract_score_section(source_data, Config.ASSESSMENT_SCORES)
        elif sec_num == 3:
            extracted_sections[sec_title] = _extract_score_section(source_data, Config.MOTOR_SCORES)
        elif sec_num == 4:
            extracted_sections[sec_title] = _extract_score_section(source_data, Config.BEHAVIORAL_SCORES)
        elif sec_num == 5:
            extracted_sections[sec_title] = _extract_section_5(source_data)

    screening_summary = None
    if latest_screening:
        screening_summary = {
            "screening_id": latest_screening.get("id"),
            "prediction": latest_screening.get("prediction"),
            "probability_delayed": latest_screening.get("probability_delayed"),
            "probability_normal": latest_screening.get("probability_normal"),
            "screening_score": latest_screening.get("screening_score"),
            "threshold_used": latest_screening.get("threshold_used"),
            "top_features_raw": latest_screening.get("top_features"),
            "screened_at": latest_screening.get("screened_at"),
        }

    return {
        "has_child": True,
        "child_age": child.get("age"),
        "source_type": source_type,
        "screened_at": latest_screening.get("screened_at") if latest_screening else None,
        "completed_draft_steps": draft.get("completed_steps") or [],
        "relevant_sections": relevant_section_nums,
        "sections": extracted_sections,
        "screening_summary": screening_summary,
    }
