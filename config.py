"""
config.py
=========
Application Configuration
Project: Explainable AI for Child Development Prediction
"""

import os
import math

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # Flask secret key
    SECRET_KEY = os.environ.get("SECRET_KEY", "child_dev_ai_secret_key_2026_mca_project")

    # Session protection
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # Database
    DATABASE_PATH = os.path.join(BASE_DIR, "database", "child_development.db")

    # Model & Feature Artifacts
    MODEL_PATH             = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")
    PREPROCESSING_PATH     = os.path.join(BASE_DIR, "models", "preprocessing_pipeline.pkl")
    FEATURES_PATH          = os.path.join(BASE_DIR, "data", "processed", "selected_features.json")
    SHAP_VALUES_PATH       = os.path.join(BASE_DIR, "data", "processed", "shap_values.npy")
    SHAP_SUMMARY_PATH      = os.path.join(BASE_DIR, "data", "processed", "shap_summary.json")
    MODEL_METADATA_PATH    = os.path.join(BASE_DIR, "models", "model_metadata.json")

    # Directories
    PLOTS_DIR   = os.path.join(BASE_DIR, "static", "plots")
    REPORTS_DIR = os.path.join(BASE_DIR, "reports", "generated_reports")

    # App thresholds
    OPTIMAL_THRESHOLD = 0.33    # Youden's J optimal threshold
    DEFAULT_THRESHOLD = 0.50    # Standard decision threshold

    # Supported screening age range (dataset support: 2 to 12 years inclusive)
    MIN_SCREENING_AGE = 2.0
    MAX_SCREENING_AGE = 12.0
    AGE_VALIDATION_ERROR = (
        "Screening is available only for children aged 2 to 12 years, "
        "based on the supported dataset age range."
    )

    @classmethod
    def validate_screening_age(cls, raw_age):
        """
        Validate that an age value is finite and within [MIN_SCREENING_AGE, MAX_SCREENING_AGE].
        Returns (is_valid, age_float_or_none, error_message_or_none).
        """
        if raw_age is None or isinstance(raw_age, bool) or str(raw_age).strip() == "":
            return False, None, cls.AGE_VALIDATION_ERROR
        try:
            age_f = float(str(raw_age).strip())
        except (ValueError, TypeError):
            return False, None, cls.AGE_VALIDATION_ERROR
        if not math.isfinite(age_f) or age_f < cls.MIN_SCREENING_AGE or age_f > cls.MAX_SCREENING_AGE:
            return False, None, cls.AGE_VALIDATION_ERROR
        return True, age_f, None

    # Target label mapping
    LABEL_MAP = {0: "Normal", 1: "Delayed"}
    LABEL_MAP_STR = {"Normal": 0, "Delayed": 1}

    # 10 Questionnaire items (exact dataset column names)
    Q_ITEMS = [
        "Does the child interact and participate in activities with other children?",
        "Does the child use an age-appropriate range of words when communicating?",
        "Can the child maintain attention during an activity or conversation?",
        "Can the child cooperate and follow instructions during activities?",
        "Can the child express their needs, thoughts, or feelings appropriately?",
        "Can the child perform age-appropriate daily and physical activities independently?",
        "Does the child interact appropriately with parents, caregivers, or other people?",
        "Does the child understand and follow simple instructions given by others?",
        "Does the child listen and respond appropriately when spoken to?",
        "Is the child's speech generally clear and understandable?",
    ]

    # Display labels for UI
    Q_LABELS = [
        ("q1", "Does the child interact and participate in activities with other children?", "Social interaction with peers"),
        ("q2", "Does the child use an age-appropriate range of words when communicating?", "Vocabulary range"),
        ("q3", "Can the child maintain attention during an activity or conversation?", "Attention and focus"),
        ("q4", "Can the child cooperate and follow instructions during activities?", "Instruction adherence"),
        ("q5", "Can the child express their needs, thoughts, or feelings appropriately?", "Expressive communication"),
        ("q6", "Can the child perform age-appropriate daily and physical activities independently?", "Independent activities"),
        ("q7", "Does the child interact appropriately with parents, caregivers, or other people?", "Adult interaction"),
        ("q8", "Does the child understand and follow simple instructions given by others?", "Receptive comprehension"),
        ("q9", "Does the child listen and respond appropriately when spoken to?", "Auditory listening response"),
        ("q10", "Is the child's speech generally clear and understandable?", "Speech clarity and articulation")
    ]

    # Clinical Developmental Domains (1 to 10 scale)
    ASSESSMENT_SCORES = {
        "comprehension_score":       ("Comprehension Score", "Ability to understand language and concepts", 1, 10, 5),
        "expression_score":          ("Expression Score", "Ability to express feelings and verbal communication", 1, 10, 5),
        "attention_span_score":      ("Attention Span Score", "Capacity to sustain focus on tasks", 1, 10, 5),
        "speech_clarity_score":      ("Speech Clarity Score", "Pronunciation and intelligibility", 1, 10, 5),
        "vocabulary_score":          ("Vocabulary Score", "Word knowledge and usage breadth", 1, 10, 5),
        "social_interaction_score":  ("Social Interaction Score", "Sociability and emotional reciprocity", 1, 10, 5),
        "listening_skill_score":     ("Listening Skill Score", "Auditory attention and comprehension", 1, 10, 5),
    }

    MOTOR_SCORES = {
        "gross_motor_skills_score":     ("Gross Motor Skills", "Walking, running, jumping, large muscle skills", 1, 10, 5),
        "fine_motor_skills_score":      ("Fine Motor Skills", "Finger agility, holding small objects, writing", 1, 10, 5),
        "coordination_score":           ("Coordination", "Bilateral body movement control", 1, 10, 5),
        "hand_eye_coordination_score":  ("Hand-Eye Coordination", "Visual targeting with hands", 1, 10, 5),
        "muscle_strength_score":        ("Muscle Strength", "Physical stamina and muscular tone", 1, 10, 5),
        "daily_living_skills_score":    ("Daily Living Skills", "Dressing, eating, hygiene independence", 1, 10, 5),
        "mobility_score":               ("Mobility", "Movement flexibility across settings", 1, 10, 5),
        "balance_score":                ("Balance", "Physical stability when stationary or moving", 1, 10, 5),
    }

    BEHAVIORAL_SCORES = {
        "sensory_processing_score":     ("Sensory Processing", "Reaction to sounds, textures, and sensory stimuli", 1, 10, 5),
        "peer_interaction_score":       ("Peer Interaction", "Play and communication with peers", 1, 10, 5),
        "group_participation_score":    ("Group Participation", "Joining and following group activities", 1, 10, 5),
        "cooperation_score":            ("Cooperation", "Willingness to collaborate and share", 1, 10, 5),
        "behavioral_regulation_score":  ("Behavioral Regulation", "Self-management in challenging situations", 1, 10, 5),
        "emotional_control_score":      ("Emotional Control", "Mood stability and managing frustration", 1, 10, 5),
        "repetitive_behavior_score":    ("Repetitive Behavior", "Presence of stereotyped or repetitive actions", 1, 10, 2),
    }
