"""
ai_therapy_recommender.py
=========================
Module: AI-Based Personalized Therapy Recommendation Engine
Project: Explainable AI for Child Development Prediction Using Random Forest and SHAP

Integrates clinical decision-support rules, developmental domain analytics,
Random Forest predictive risk, and SHAP local attributions to produce evidence-grounded,
ranked therapy recommendations.

Key Principles & Clinical Safety:
- Does NOT diagnose or prescribe treatment.
- Connects observed developmental variations to vetted therapeutic modalities.
- Ranks recommendations by clinical domain severity, SHAP impact, and child age.
- Provides comprehensive explanations, support goals, and professional referral paths.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
from utils.developmental_domain_analysis import (
    analyze_child_developmental_domains,
    DOMAIN_DEFINITIONS
)


# Clinician-Reviewed Knowledge Base of Support Categories
THERAPY_KNOWLEDGE_BASE = {
    "Speech and Language Therapy": {
        "category": "Speech and Language Therapy",
        "domain_key": "speech_and_communication",
        "professional": "Licensed Speech-Language Pathologist (SLP) / Pediatric Speech Therapist",
        "summary": "Specialized therapeutic intervention focusing on receptive language comprehension, expressive vocabulary, speech sound articulation, and functional communication.",
        "goals": [
            "Enhance expressive vocabulary, word combinations, and sentence structure.",
            "Improve speech intelligibility, phonological articulation, and clarity.",
            "Strengthen auditory listening comprehension and ability to follow multi-step verbal directions.",
            "Support non-verbal and pragmatic communication skills for daily interaction."
        ],
        "next_steps": [
            "Schedule a comprehensive Speech and Language Evaluation with a licensed SLP.",
            "Practice shared interactive reading and back-and-forth conversational turn-taking at home.",
            "Encourage child to express needs using verbal prompts, gestures, or visual cue cards."
        ]
    },
    "Occupational Therapy": {
        "category": "Occupational Therapy",
        "domain_key": "fine_motor_skills",
        "secondary_domain_key": "sensory_and_daily_living",
        "professional": "Pediatric Occupational Therapist (OTR/L)",
        "summary": "Therapeutic support dedicated to enhancing fine motor dexterity, bilateral hand coordination, sensory processing modulation, and independent daily living routines.",
        "goals": [
            "Develop mature pincer grasp, hand strength, and pre-writing utensil control.",
            "Improve bilateral hand-eye coordination for tool manipulation and puzzles.",
            "Foster independence in daily life activities (dressing, self-feeding, hygiene).",
            "Promote sensory modulation and self-calming strategies for sensory sensitivities."
        ],
        "next_steps": [
            "Request a pediatric Occupational Therapy evaluation, including a sensory profile assessment.",
            "Introduce therapeutic fine motor play (playdough, threading beads, safety scissors, pegboards).",
            "Establish consistent, structured visual routines for daily self-care tasks."
        ]
    },
    "Physiotherapy": {
        "category": "Physiotherapy",
        "domain_key": "gross_motor_skills",
        "professional": "Pediatric Physical Therapist / Physiotherapist (PT)",
        "summary": "Physical therapy aimed at optimizing large muscle function, dynamic balance, postural endurance, gait coordination, and gross motor exploration.",
        "goals": [
            "Strengthen postural core muscle groups and enhance physical stamina.",
            "Improve static and dynamic balance during walking, running, and climbing.",
            "Refine bilateral gross motor coordination for age-appropriate playground activities.",
            "Facilitate safe navigation of stairs, uneven surfaces, and physical transitions."
        ],
        "next_steps": [
            "Consult a pediatric physiotherapist for gross motor milestone assessment.",
            "Encourage supervised physical play (balancing beams, obstacle courses, kicking balls).",
            "Ensure safe, supportive footwear and opportunities for active outdoor play."
        ]
    },
    "Social Communication Support": {
        "category": "Social Communication Support",
        "domain_key": "social_interaction",
        "professional": "Child Psychologist / Developmental Behavioral Specialist / BCBA",
        "summary": "Evidence-informed behavioral and developmental guidance aimed at building peer engagement, reciprocal play, emotional regulation, and group participation.",
        "goals": [
            "Foster reciprocal social interaction, joint attention, and conversational exchange.",
            "Develop cooperative play skills, turn-taking, and peer collaboration.",
            "Build emotional self-regulation and healthy coping mechanisms for frustration.",
            "Enhance comfort and active participation in structured social and group activities."
        ],
        "next_steps": [
            "Explore structured, small-group play activities or social-communication therapy sessions.",
            "Utilize social narratives (social stories) and visual schedules to prepare for transitions.",
            "Model empathetic peer interactions and praise cooperative behaviors during family play."
        ]
    },
    "Comprehensive Developmental Assessment": {
        "category": "Comprehensive Developmental Assessment",
        "domain_key": "multiple_domains",
        "professional": "Developmental-Behavioral Pediatrician / Multidisciplinary Child Development Team",
        "summary": "In-depth, multidisciplinary evaluation across speech, motor, cognitive, and behavioral spheres to establish an overarching clinical picture and early intervention roadmap.",
        "goals": [
            "Perform standardized neurodevelopmental testing across all developmental axes.",
            "Identify underlying developmental etiologies, co-occurring variations, or medical factors.",
            "Formulate an Individualized Family Service Plan (IFSP) or comprehensive early intervention roadmap.",
            "Coordinate interdisciplinary care among pediatric subspecialists and therapists."
        ],
        "next_steps": [
            "Discuss screening results with the child's primary pediatrician and request a specialist referral.",
            "Compile assessment reports, medical history, and teacher/caregiver milestone observations.",
            "Contact local Early Intervention services or specialized developmental pediatric clinics."
        ]
    },
    "Routine Developmental Monitoring & Enrichment": {
        "category": "Routine Developmental Monitoring & Enrichment",
        "domain_key": "enrichment",
        "professional": "Primary Care Pediatrician / Early Childhood Educator",
        "summary": "Proactive developmental enrichment and milestone tracking for children demonstrating age-appropriate milestones across evaluated areas.",
        "goals": [
            "Continue age-appropriate cognitive, communicative, and physical stimulation.",
            "Maintain regular developmental surveillance at pediatric well-child checkups.",
            "Promote well-rounded play, social interactions, and active exploration."
        ],
        "next_steps": [
            "Maintain scheduled routine pediatric well-child visits.",
            "Continue daily parent-child interactive play, language-rich conversations, and outdoor exploration.",
            "Retake screening periodically as the child reaches subsequent age milestones."
        ]
    },
    "Further Developmental Assessment Required (Insufficient Data)": {
        "category": "Further Developmental Assessment Required (Insufficient Data)",
        "domain_key": "insufficient_data",
        "professional": "Qualified Pediatrician / Child-Development Professional",
        "summary": "Screening information provided is incomplete or insufficient to reliably evaluate developmental domains.",
        "goals": [
            "Complete all behavioral screening items (Q1-Q10) and developmental domain observations.",
            "Obtain a structured baseline evaluation across speech, motor, social, and daily living skills.",
            "Review developmental history and caregiver observations with a qualified clinician."
        ],
        "next_steps": [
            "Consult a qualified pediatrician or child-development professional for an in-person screening.",
            "Gather observations from parents, caregivers, or early childhood educators across daily routines.",
            "Retake the screening once complete developmental observations are available."
        ]
    }
}


# Mapping from full dataset question strings (lowercased) to q1..q10
QUESTION_TEXT_TO_QKEY = {
    "does the child interact and participate in activities with other children?": "q1",
    "does the child use an age-appropriate range of words when communicating?": "q2",
    "can the child maintain attention during an activity or conversation?": "q3",
    "can the child cooperate and follow instructions during activities?": "q4",
    "can the child express their needs, thoughts, or feelings appropriately?": "q5",
    "can the child perform age-appropriate daily and physical activities independently?": "q6",
    "does the child interact appropriately with parents, caregivers, or other people?": "q7",
    "does the child understand and follow simple instructions given by others?": "q8",
    "does the child listen and respond appropriately when spoken to?": "q9",
    "is the child's speech generally clear and understandable?": "q10",
}


def _extract_shap_features(shap_contributions: Any) -> Dict[str, float]:
    """
    Extract and normalize local SHAP contributions into a lookup dictionary.
    Maps both exact lowercased feature names and full Q1-Q10 question strings to q1..q10.
    Ignores global 'importance'-only entries that lack local 'shap_value' or 'impact'.
    """
    shap_dict: Dict[str, float] = {}
    if isinstance(shap_contributions, list):
        for item in shap_contributions:
            if not isinstance(item, dict):
                continue
            fname = item.get("feature") or item.get("name")
            val = None
            if "shap_value" in item and item["shap_value"] is not None:
                val = item["shap_value"]
            elif "impact" in item and item["impact"] is not None:
                val = item["impact"]
            if fname and val is not None:
                try:
                    fval = float(val)
                    key_lower = str(fname).strip().lower()
                    shap_dict[key_lower] = fval
                    if key_lower in QUESTION_TEXT_TO_QKEY:
                        shap_dict[QUESTION_TEXT_TO_QKEY[key_lower]] = fval
                except (ValueError, TypeError):
                    pass
    elif isinstance(shap_contributions, dict):
        for k, v in shap_contributions.items():
            if v is None:
                continue
            try:
                fval = float(v)
                key_lower = str(k).strip().lower()
                shap_dict[key_lower] = fval
                if key_lower in QUESTION_TEXT_TO_QKEY:
                    shap_dict[QUESTION_TEXT_TO_QKEY[key_lower]] = fval
            except (ValueError, TypeError):
                pass
    return shap_dict


def _analyze_age_and_history(
    child_age: Optional[float],
    assessment_history: Optional[List[Dict[str, Any]]],
    current_assessment_id: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Derive non-prescriptive age context and chronological assessment trend signals.
    """
    age_note = ""
    early_intervention_boost = 0.0
    if child_age is not None:
        if child_age < 3.0:
            early_intervention_boost = 0.5
            age_note = (
                f"At age {child_age:.1f} years, early childhood is a particularly responsive window "
                f"for foundational developmental support."
            )
        elif child_age >= 4.0:
            age_note = (
                f"At age {child_age:.1f} years, targeted support helps strengthen preschool and "
                f"school-readiness skills."
            )
        else:
            age_note = (
                f"At age {child_age:.1f} years, structured play-based guidance aligns well with "
                f"emerging developmental milestones."
            )

    prior_records: List[Dict[str, Any]] = []
    if isinstance(assessment_history, list):
        for rec in assessment_history:
            if not isinstance(rec, dict):
                continue
            if current_assessment_id is not None and rec.get("id") == current_assessment_id:
                continue
            prior_records.append(rec)

    prior_delayed_count = sum(1 for r in prior_records if r.get("prediction") == "Delayed")
    history_note = ""
    history_boost = 0.0
    if prior_records:
        if prior_delayed_count > 0:
            history_boost = 1.5
            history_note = (
                f"Previous screening history ({len(prior_records)} prior record(s), "
                f"{prior_delayed_count} flagged Delayed) shows recurring concerns, elevating priority."
            )
        else:
            history_note = (
                f"Compared with {len(prior_records)} prior screening record(s), current observations "
                f"highlight newly emerging areas to monitor."
            )

    return {
        "age_note": age_note,
        "early_intervention_boost": early_intervention_boost,
        "prior_count": len(prior_records),
        "prior_delayed_count": prior_delayed_count,
        "history_boost": history_boost,
        "history_note": history_note,
    }


def generate_ai_therapy_recommendations(
    assessment_data: Dict[str, Any],
    prediction_result: Optional[str] = None,
    probability_delayed: Optional[float] = None,
    shap_contributions: Optional[Any] = None,
    child_age: Optional[float] = None,
    assessment_history: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Main recommendation engine function.

    Analyzes multi-source child assessment telemetry and produces prioritized,
    clinically rationalized therapy recommendations.

    Args:
        assessment_data: Dictionary of Q1..Q10 and domain metric scores.
        prediction_result: 'Delayed' or 'Normal' (from Random Forest model).
        probability_delayed: Confidence probability for delayed class.
        shap_contributions: SHAP local attribution list/dict.
        child_age: Age of the child in years.
        assessment_history: Optional list of previous screening records.

    Returns:
        Structured recommendation payload containing:
        - recommendations: List of ranked recommendation objects.
        - developmental_analysis: Complete domain analysis findings.
        - total_recommendations: Count of generated recommendations.
        - clinical_disclaimer: Standard mandatory safety notice.
    """
    # 1. Perform Developmental Domain Analysis
    domain_analysis = analyze_child_developmental_domains(assessment_data)
    domains = domain_analysis["domains"]
    shap_map = _extract_shap_features(shap_contributions)

    # Resolve child age safely
    resolved_age: Optional[float] = None
    raw_age = child_age if child_age is not None else assessment_data.get("age")
    if raw_age is not None:
        try:
            resolved_age = float(raw_age)
        except (ValueError, TypeError):
            resolved_age = None

    age_hist = _analyze_age_and_history(
        child_age=resolved_age,
        assessment_history=assessment_history,
        current_assessment_id=assessment_data.get("id")
    )

    # Candidate scoring dictionary
    candidates: List[Dict[str, Any]] = []

    # -------------------------------------------------------------
    # Evaluate Candidate A: Speech and Language Therapy
    # -------------------------------------------------------------
    speech_domain = domains.get("speech_and_communication", {})
    speech_score = speech_domain.get("score")
    speech_concerns = speech_domain.get("concerns", [])

    # Check for relevant SHAP impacts
    speech_shap_keys = ["comprehension_score", "vocabulary_score", "listening_skill_score",
                        "expression_score", "speech_clarity_score", "q2", "q5", "q8", "q9", "q10"]
    speech_shap_weight = sum(shap_map.get(k, 0.0) for k in speech_shap_keys if shap_map.get(k, 0.0) > 0)

    if speech_domain.get("has_concern") or len(speech_concerns) > 0 or speech_shap_weight > 0.05:
        # Determine priority weight
        deficit = max(0.0, 7.0 - (speech_score if speech_score is not None else 5.0))
        priority_weight = deficit * 2.0 + len(speech_concerns) * 1.5 + speech_shap_weight * 5.0

        obs_notes = [c["detail"] for c in speech_concerns]
        if not obs_notes:
            obs_notes = ["Early speech and communicative variations noted during milestone review."]

        reason = (
            f"Screening identified notable communicative indicators across expressive and receptive language "
            f"(Domain Score: {speech_score if speech_score is not None else 'N/A'}/10). "
            f"Targeted speech-language therapy assists children in expanding vocabulary breadth, functional phrase usage, "
            f"and conversational intelligibility during early development."
        )

        candidates.append({
            "category": "Speech and Language Therapy",
            "domain_key": "speech_and_communication",
            "priority_weight": priority_weight,
            "concern_identified": "Speech, Language Comprehension, and Communication Variations",
            "observations": obs_notes,
            "reason": reason,
            "goals": THERAPY_KNOWLEDGE_BASE["Speech and Language Therapy"]["goals"],
            "professional": THERAPY_KNOWLEDGE_BASE["Speech and Language Therapy"]["professional"],
            "next_steps": THERAPY_KNOWLEDGE_BASE["Speech and Language Therapy"]["next_steps"],
            "domain_score": speech_score,
            "domain_status": speech_domain.get("status")
        })

    # -------------------------------------------------------------
    # Evaluate Candidate B: Occupational Therapy
    # -------------------------------------------------------------
    fine_motor_domain = domains.get("fine_motor_skills", {})
    sensory_domain = domains.get("sensory_and_daily_living", {})

    fm_score = fine_motor_domain.get("score")
    fm_concerns = fine_motor_domain.get("concerns", [])
    sensory_score = sensory_domain.get("score")
    sensory_concerns = sensory_domain.get("concerns", [])

    ot_shap_keys = ["fine_motor_skills_score", "hand_eye_coordination_score", "daily_living_skills_score",
                    "sensory_processing_score", "coordination_score", "q6"]
    ot_shap_weight = sum(shap_map.get(k, 0.0) for k in ot_shap_keys if shap_map.get(k, 0.0) > 0)

    has_fm_concern = fine_motor_domain.get("has_concern") or len(fm_concerns) > 0
    has_sensory_concern = sensory_domain.get("has_concern") or len(sensory_concerns) > 0

    if has_fm_concern or has_sensory_concern or ot_shap_weight > 0.05:
        deficit_fm = max(0.0, 7.0 - (fm_score if fm_score is not None else 5.0))
        deficit_sensory = max(0.0, 7.0 - (sensory_score if sensory_score is not None else 5.0))
        priority_weight = (deficit_fm * 2.0) + (deficit_sensory * 1.5) + (len(fm_concerns) + len(sensory_concerns)) * 1.2 + ot_shap_weight * 5.0

        obs_notes = [c["detail"] for c in fm_concerns] + [c["detail"] for c in sensory_concerns]
        if not obs_notes:
            obs_notes = ["Fine motor manipulation or sensory/daily living independence milestones warrant support."]

        reason = (
            f"Assessment responses indicate developmental needs in fine motor dexterity "
            f"(Score: {fm_score if fm_score is not None else 'N/A'}/10) or sensory and daily routine independence "
            f"(Score: {sensory_score if sensory_score is not None else 'N/A'}/10). "
            f"Occupational therapy strengthens hand muscles, hand-eye coordination, and sensory modulation for school and home routines."
        )

        candidates.append({
            "category": "Occupational Therapy",
            "domain_key": "fine_motor_skills",
            "priority_weight": priority_weight,
            "concern_identified": "Fine Motor Dexterity, Tool Manipulation & Daily Living Skills",
            "observations": obs_notes,
            "reason": reason,
            "goals": THERAPY_KNOWLEDGE_BASE["Occupational Therapy"]["goals"],
            "professional": THERAPY_KNOWLEDGE_BASE["Occupational Therapy"]["professional"],
            "next_steps": THERAPY_KNOWLEDGE_BASE["Occupational Therapy"]["next_steps"],
            "domain_score": fm_score or sensory_score,
            "domain_status": fine_motor_domain.get("status")
        })

    # -------------------------------------------------------------
    # Evaluate Candidate C: Physiotherapy
    # -------------------------------------------------------------
    gross_motor_domain = domains.get("gross_motor_skills", {})
    gm_score = gross_motor_domain.get("score")
    gm_concerns = gross_motor_domain.get("concerns", [])

    pt_shap_keys = ["gross_motor_skills_score", "balance_score", "muscle_strength_score", "mobility_score"]
    pt_shap_weight = sum(shap_map.get(k, 0.0) for k in pt_shap_keys if shap_map.get(k, 0.0) > 0)

    if gross_motor_domain.get("has_concern") or len(gm_concerns) > 0 or pt_shap_weight > 0.05:
        deficit_gm = max(0.0, 7.0 - (gm_score if gm_score is not None else 5.0))
        priority_weight = deficit_gm * 2.0 + len(gm_concerns) * 1.5 + pt_shap_weight * 5.0

        obs_notes = [c["detail"] for c in gm_concerns]
        if not obs_notes:
            obs_notes = ["Gross motor locomotion and physical coordination variations noted."]

        reason = (
            f"Evaluation observations reflect emerging physical balance, motor coordination, or muscular stamina "
            f"(Gross Motor Domain Score: {gm_score if gm_score is not None else 'N/A'}/10). "
            f"Pediatric physical therapy provides guided motor exercises to promote postural stability and safe physical agility."
        )

        candidates.append({
            "category": "Physiotherapy",
            "domain_key": "gross_motor_skills",
            "priority_weight": priority_weight,
            "concern_identified": "Gross Motor Control, Dynamic Balance & Muscular Tone",
            "observations": obs_notes,
            "reason": reason,
            "goals": THERAPY_KNOWLEDGE_BASE["Physiotherapy"]["goals"],
            "professional": THERAPY_KNOWLEDGE_BASE["Physiotherapy"]["professional"],
            "next_steps": THERAPY_KNOWLEDGE_BASE["Physiotherapy"]["next_steps"],
            "domain_score": gm_score,
            "domain_status": gross_motor_domain.get("status")
        })

    # -------------------------------------------------------------
    # Evaluate Candidate D: Social Communication Support
    # -------------------------------------------------------------
    social_domain = domains.get("social_interaction", {})
    social_score = social_domain.get("score")
    social_concerns = social_domain.get("concerns", [])

    social_shap_keys = ["social_interaction_score", "peer_interaction_score", "group_participation_score",
                        "cooperation_score", "q1", "q4", "q7"]
    social_shap_weight = sum(shap_map.get(k, 0.0) for k in social_shap_keys if shap_map.get(k, 0.0) > 0)

    if social_domain.get("has_concern") or len(social_concerns) > 0 or social_shap_weight > 0.05:
        deficit_social = max(0.0, 7.0 - (social_score if social_score is not None else 5.0))
        priority_weight = deficit_social * 2.0 + len(social_concerns) * 1.5 + social_shap_weight * 5.0

        obs_notes = [c["detail"] for c in social_concerns]
        if not obs_notes:
            obs_notes = ["Peer engagement or reciprocal collaborative interaction challenges reported."]

        reason = (
            f"Screening observations highlight opportunities to strengthen reciprocal social interaction, "
            f"peer play participation, and cooperative engagement (Domain Score: {social_score if social_score is not None else 'N/A'}/10). "
            f"Developmental social support assists children in interpreting social cues and participating positively in group activities."
        )

        candidates.append({
            "category": "Social Communication Support",
            "domain_key": "social_interaction",
            "priority_weight": priority_weight,
            "concern_identified": "Social Interaction Reciprocity & Peer Collaboration",
            "observations": obs_notes,
            "reason": reason,
            "goals": THERAPY_KNOWLEDGE_BASE["Social Communication Support"]["goals"],
            "professional": THERAPY_KNOWLEDGE_BASE["Social Communication Support"]["professional"],
            "next_steps": THERAPY_KNOWLEDGE_BASE["Social Communication Support"]["next_steps"],
            "domain_score": social_score,
            "domain_status": social_domain.get("status")
        })

    # -------------------------------------------------------------
    # Evaluate Candidate E: Comprehensive Developmental Assessment
    # -------------------------------------------------------------
    is_delayed = (prediction_result == "Delayed") or (probability_delayed is not None and probability_delayed >= 0.50)
    has_multiple_concerns = domain_analysis["overall_concern_count"] >= 2
    has_family_history = int(assessment_data.get("family_member_with_pdd", 0)) == 1

    if is_delayed or has_multiple_concerns or has_family_history:
        # High-level assessment is prioritized when global delay or cross-domain patterns emerge
        priority_weight = 8.0
        if is_delayed:
            priority_weight += 5.0
        if has_multiple_concerns:
            priority_weight += 3.0 * domain_analysis["overall_concern_count"]
        if has_family_history:
            priority_weight += 2.0

        observations = []
        if is_delayed:
            prob_pct = f"{(probability_delayed * 100):.1f}%" if probability_delayed is not None else "High"
            observations.append(f"Random Forest model classified screening as Delayed (Delay Confidence: {prob_pct}).")
        if has_multiple_concerns:
            observations.append(f"Multiple developmental domains ({domain_analysis['overall_concern_count']} areas) flagged mild-to-significant concerns.")
        if has_family_history:
            observations.append("Clinical history records a family background of PDD / Autism spectrum condition.")

        reason = (
            "Because early screening indicates developmental variations across multiple milestone areas, "
            "a multidisciplinary clinical assessment is strongly recommended to establish a holistic developmental profile "
            "and craft an individualized early intervention roadmap."
        )

        candidates.append({
            "category": "Comprehensive Developmental Assessment",
            "domain_key": "multiple_domains",
            "priority_weight": priority_weight,
            "concern_identified": "Cross-Domain Milestone Variations & Early Screening Indicators",
            "observations": observations,
            "reason": reason,
            "goals": THERAPY_KNOWLEDGE_BASE["Comprehensive Developmental Assessment"]["goals"],
            "professional": THERAPY_KNOWLEDGE_BASE["Comprehensive Developmental Assessment"]["professional"],
            "next_steps": THERAPY_KNOWLEDGE_BASE["Comprehensive Developmental Assessment"]["next_steps"],
            "domain_score": None,
            "domain_status": "Multidisciplinary Review Indicated"
        })

    # -------------------------------------------------------------
    # Insufficient Information vs. No Concerns Identified
    # -------------------------------------------------------------
    if not candidates:
        if domain_analysis.get("total_valid_domains", 0) == 0:
            kb_insuff = THERAPY_KNOWLEDGE_BASE["Further Developmental Assessment Required (Insufficient Data)"]
            reason = (
                "The screening record contains insufficient or missing questionnaire and domain score "
                "responses to evaluate developmental milestones reliably. Because key developmental "
                "indicators were not provided, typical development cannot be assumed, and consultation "
                "with a qualified pediatrician or child-development professional is recommended."
            )
            candidates.append({
                "category": kb_insuff["category"],
                "domain_key": kb_insuff["domain_key"],
                "priority_weight": 10.0,
                "concern_identified": "Insufficient Assessment Information for Reliable Screening",
                "observations": [
                    "No valid developmental domain scores or questionnaire responses (Q1-Q10) were available for analysis."
                ],
                "reason": reason,
                "goals": kb_insuff["goals"],
                "professional": kb_insuff["professional"],
                "next_steps": kb_insuff["next_steps"],
                "domain_score": None,
                "domain_status": "Insufficient Data"
            })
        else:
            reason = (
                "Assessment observations align with expected neurotypical developmental milestones for the child's age group. "
                "Routine developmental surveillance and stimulating home play activities support ongoing healthy growth."
            )
            candidates.append({
                "category": "Routine Developmental Monitoring & Enrichment",
                "domain_key": "enrichment",
                "priority_weight": 1.0,
                "concern_identified": "None Identified (Age-Appropriate Milestone Profile)",
                "observations": ["All evaluated developmental domain milestones fall within typical age-expected limits."],
                "reason": reason,
                "goals": THERAPY_KNOWLEDGE_BASE["Routine Developmental Monitoring & Enrichment"]["goals"],
                "professional": THERAPY_KNOWLEDGE_BASE["Routine Developmental Monitoring & Enrichment"]["professional"],
                "next_steps": THERAPY_KNOWLEDGE_BASE["Routine Developmental Monitoring & Enrichment"]["next_steps"],
                "domain_score": 8.5,
                "domain_status": "Age-Appropriate / Typical"
            })
    else:
        # Apply age-context & longitudinal assessment history adjustments to identified support options
        for cand in candidates:
            if cand["domain_key"] not in ("enrichment", "insufficient_data"):
                cand["priority_weight"] += age_hist["early_intervention_boost"] + age_hist["history_boost"]
                extra_notes = []
                if age_hist["age_note"]:
                    extra_notes.append(age_hist["age_note"])
                if age_hist["history_note"]:
                    extra_notes.append(age_hist["history_note"])
                if extra_notes:
                    cand["reason"] = cand["reason"] + " " + " ".join(extra_notes)
                    if age_hist["history_note"]:
                        cand["observations"].append(age_hist["history_note"])

    # Sort candidates by priority weight descending
    candidates.sort(key=lambda x: x["priority_weight"], reverse=True)

    # Assign final rank
    final_recommendations = []
    for rank, cand in enumerate(candidates, start=1):
        cand["recommendation_rank"] = rank
        final_recommendations.append(cand)

    clinical_disclaimer = (
        "AI-generated therapy suggestions are educational decision-support information "
        "based on screening observations. They are not a medical diagnosis or treatment "
        "prescription. Consult a qualified pediatrician or child-development professional "
        "before starting any therapy."
    )

    return {
        "recommendations": final_recommendations,
        "developmental_analysis": domain_analysis,
        "total_recommendations": len(final_recommendations),
        "clinical_disclaimer": clinical_disclaimer,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
