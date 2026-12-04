"""
developmental_domain_analysis.py
================================
Module: Developmental Domain Analysis Engine
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

Analyzes actual screening responses, behavioral items (Q1–Q10), and clinical metric scores
across five validated developmental domains:
1. Speech and Communication
2. Fine Motor Skills
3. Gross Motor Skills
4. Social Interaction
5. Sensory and Daily Living Skills

Adheres to clinical safety:
- Calculates domain-level scores from observed questionnaire responses.
- Handles missing or partial responses gracefully without inventing clinical data.
- Flags domains with insufficient data instead of guessing.
"""

from typing import Dict, Any, List, Optional


# Exact questionnaire and metric mapping to 5 developmental domains
DOMAIN_DEFINITIONS = {
    "speech_and_communication": {
        "name": "Speech and Communication",
        "description": "Receptive comprehension, expressive language, vocabulary breadth, and speech clarity.",
        "q_items": [
            ("q2", "Does the child use an age-appropriate range of words when communicating?", "Expressive Vocabulary"),
            ("q5", "Can the child express their needs, thoughts, or feelings appropriately?", "Functional Expression"),
            ("q8", "Does the child understand and follow simple instructions given by others?", "Receptive Comprehension"),
            ("q9", "Does the child listen and respond appropriately when spoken to?", "Auditory Listening Response"),
            ("q10", "Is the child's speech generally clear and understandable?", "Speech Articulation & Clarity")
        ],
        "score_items": [
            ("comprehension_score", "Comprehension Score", 1, 10),
            ("vocabulary_score", "Vocabulary Score", 1, 10),
            ("listening_skill_score", "Listening Skill Score", 1, 10),
            ("expression_score", "Expression Score", 1, 10),
            ("speech_clarity_score", "Speech Clarity Score", 1, 10)
        ]
    },
    "fine_motor_skills": {
        "name": "Fine Motor Skills",
        "description": "Finger dexterity, hand-eye coordination, tool use, grasping, and manipulation.",
        "q_items": [],
        "score_items": [
            ("fine_motor_skills_score", "Fine Motor Skills", 1, 10),
            ("hand_eye_coordination_score", "Hand-Eye Coordination", 1, 10),
            ("coordination_score", "Bilateral Movement Coordination", 1, 10)
        ]
    },
    "gross_motor_skills": {
        "name": "Gross Motor Skills",
        "description": "Locomotion, muscular strength, dynamic balance, posture, and large-muscle mobility.",
        "q_items": [],
        "score_items": [
            ("gross_motor_skills_score", "Gross Motor Skills", 1, 10),
            ("balance_score", "Postural Balance", 1, 10),
            ("mobility_score", "Locomotion & Mobility", 1, 10),
            ("muscle_strength_score", "Muscular Strength & Tone", 1, 10)
        ]
    },
    "social_interaction": {
        "name": "Social Interaction",
        "description": "Peer socialization, reciprocal engagement with caregivers, group participation, and cooperative play.",
        "q_items": [
            ("q1", "Does the child interact and participate in activities with other children?", "Peer Interaction & Play"),
            ("q4", "Can the child cooperate and follow instructions during activities?", "Cooperation & Adherence"),
            ("q7", "Does the child interact appropriately with parents, caregivers, or other people?", "Caregiver Reciprocity")
        ],
        "score_items": [
            ("social_interaction_score", "Social Interaction Score", 1, 10),
            ("peer_interaction_score", "Peer Interaction Score", 1, 10),
            ("group_participation_score", "Group Participation Score", 1, 10),
            ("cooperation_score", "Cooperative Willingness Score", 1, 10)
        ]
    },
    "sensory_and_daily_living": {
        "name": "Sensory and Daily Living Skills",
        "description": "Independent daily routines, attention sustenance, sensory modulation, and emotional regulation.",
        "q_items": [
            ("q3", "Can the child maintain attention during an activity or conversation?", "Attention & Focus"),
            ("q6", "Can the child perform age-appropriate daily and physical activities independently?", "Independent Daily Activities")
        ],
        "score_items": [
            ("daily_living_skills_score", "Daily Living Independence", 1, 10),
            ("sensory_processing_score", "Sensory Processing", 1, 10),
            ("attention_span_score", "Attention Span", 1, 10),
            ("behavioral_regulation_score", "Behavioral Regulation", 1, 10),
            ("emotional_control_score", "Emotional Control", 1, 10),
            ("repetitive_behavior_score", "Repetitive Behavior Modulation", 1, 10, True) # inverted score
        ]
    }
}


def analyze_child_developmental_domains(assessment_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyzes assessment data across 5 developmental domains.

    Args:
        assessment_data: Dictionary containing questionnaire (q1..q10) and domain scores.

    Returns:
        Dictionary containing:
        - domains: Dict of analyzed domains with scores, status, concerns, and strengths.
        - overall_concern_count: Number of domains showing significant or mild concerns.
        - highest_concern_domain: Domain with the lowest score.
        - summary_text: Narrative summary of developmental findings.
    """
    domain_results = {}
    total_valid_domains = 0
    domains_with_concern = []

    for domain_key, defn in DOMAIN_DEFINITIONS.items():
        evaluated_values = []
        identified_concerns = []
        identified_strengths = []

        # 1. Evaluate binary questionnaire items (0 = concern, 1 = typical)
        for q_key, q_text, label in defn["q_items"]:
            if q_key in assessment_data and assessment_data[q_key] is not None:
                try:
                    val = int(assessment_data[q_key])
                    # Map binary to 1.0 (emerging/atypical) or 10.0 (proficient/typical)
                    scaled_val = 10.0 if val == 1 else 1.0
                    evaluated_values.append(scaled_val)

                    if val == 0:
                        identified_concerns.append({
                            "type": "questionnaire_observation",
                            "key": q_key,
                            "label": label,
                            "detail": f"Observation indicated difficulty: '{q_text}' (Response: No)",
                            "severity": "high"
                        })
                    else:
                        identified_strengths.append({
                            "key": q_key,
                            "label": label,
                            "detail": f"Observed strength: '{label}' achieved consistently."
                        })
                except (ValueError, TypeError):
                    pass # Ignore unparseable values, do not invent data

        # 2. Evaluate continuous metric scores (1 to 10)
        for item in defn["score_items"]:
            score_key = item[0]
            label = item[1]
            min_v, max_v = item[2], item[3]
            is_inverted = len(item) > 4 and item[4] is True

            if score_key in assessment_data and assessment_data[score_key] is not None:
                try:
                    raw_val = float(assessment_data[score_key])
                    # Ensure within bounds
                    bounded_val = max(min_v, min(max_v, raw_val))

                    # If inverted (e.g. repetitive behavior: 1-2 typical, 10 high concern)
                    # Convert to competence score: competence = 11 - raw_val
                    effective_val = (11.0 - bounded_val) if is_inverted else bounded_val
                    evaluated_values.append(effective_val)

                    if effective_val < 5.0:
                        severity = "significant" if effective_val < 4.0 else "moderate"
                        identified_concerns.append({
                            "type": "clinical_score",
                            "key": score_key,
                            "label": label,
                            "score": raw_val,
                            "detail": f"Lower score in {label}: {raw_val:.1f} / 10",
                            "severity": severity
                        })
                    elif effective_val >= 7.0:
                        identified_strengths.append({
                            "key": score_key,
                            "label": label,
                            "score": raw_val,
                            "detail": f"Age-appropriate milestone in {label}: {raw_val:.1f} / 10"
                        })
                except (ValueError, TypeError):
                    pass

        # 3. Compute domain score and clinical status
        if evaluated_values:
            avg_score = sum(evaluated_values) / len(evaluated_values)
            rounded_score = round(avg_score, 1)

            if rounded_score >= 7.0 and len(identified_concerns) == 0:
                status = "Age-Appropriate / Typical"
                severity_level = "typical"
                badge_class = "success"
            elif rounded_score >= 5.5 and len(identified_concerns) <= 1:
                status = "Mild Concern / Emerging"
                severity_level = "mild"
                badge_class = "warning"
                domains_with_concern.append(domain_key)
            elif rounded_score >= 4.0:
                status = "Moderate Developmental Concern"
                severity_level = "moderate"
                badge_class = "danger"
                domains_with_concern.append(domain_key)
            else:
                status = "Significant Developmental Concern"
                severity_level = "significant"
                badge_class = "danger"
                domains_with_concern.append(domain_key)

            total_valid_domains += 1
            domain_results[domain_key] = {
                "name": defn["name"],
                "description": defn["description"],
                "score": rounded_score,
                "status": status,
                "severity_level": severity_level,
                "badge_class": badge_class,
                "items_evaluated": len(evaluated_values),
                "has_concern": severity_level in ("mild", "moderate", "significant"),
                "concerns": identified_concerns,
                "strengths": identified_strengths
            }
        else:
            # Missing responses / no data provided for this domain
            domain_results[domain_key] = {
                "name": defn["name"],
                "description": defn["description"],
                "score": None,
                "status": "Insufficient Data",
                "severity_level": "unknown",
                "badge_class": "secondary",
                "items_evaluated": 0,
                "has_concern": False,
                "concerns": [],
                "strengths": []
            }

    # Find highest concern domain (lowest valid score)
    valid_scored = [(k, v["score"]) for k, v in domain_results.items() if v["score"] is not None]
    if valid_scored:
        highest_concern_domain = min(valid_scored, key=lambda x: x[1])[0]
    else:
        highest_concern_domain = None

    return {
        "domains": domain_results,
        "total_valid_domains": total_valid_domains,
        "overall_concern_count": len(domains_with_concern),
        "highest_concern_domain": highest_concern_domain,
        "has_developmental_concerns": len(domains_with_concern) > 0
    }
