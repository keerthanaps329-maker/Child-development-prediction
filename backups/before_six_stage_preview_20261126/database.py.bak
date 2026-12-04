

"""
database.py
===========
SQLite Database Module
Project: Explainable AI for Child Development Prediction

Schema:
  users      — registered users (parent / clinician)
  children   — child profiles linked to a user
  screenings — screening results per child
"""

import os
import json
import sqlite3
import hashlib
import secrets
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "database", "child_development.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


# ─────────────────────────────────────────────────
# Connection helper
# ─────────────────────────────────────────────────
def get_connection():
    """Return a SQLite connection with row_factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ─────────────────────────────────────────────────
# Schema creation
# ─────────────────────────────────────────────────
CREATE_USERS = """
CREATE TABLE IF NOT EXISTS users (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT    NOT NULL,
    email        TEXT    NOT NULL UNIQUE,
    password_hash TEXT   NOT NULL,
    role         TEXT    DEFAULT 'parent',
    account_type TEXT    DEFAULT 'genuine',
    created_at   TEXT    DEFAULT (datetime('now','localtime'))
);
"""

CREATE_CHILDREN = """
CREATE TABLE IF NOT EXISTS children (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name         TEXT    NOT NULL,
    age          REAL    NOT NULL,
    gender       TEXT    NOT NULL,
    dob          TEXT,
    notes        TEXT,
    created_at   TEXT    DEFAULT (datetime('now','localtime'))
);
"""

CREATE_SCREENINGS = """
CREATE TABLE IF NOT EXISTS screenings (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id                INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    user_id                 INTEGER NOT NULL REFERENCES users(id),

    -- Questionnaire binary items (0 or 1)
    q1  INTEGER, q2  INTEGER, q3  INTEGER, q4  INTEGER, q5  INTEGER,
    q6  INTEGER, q7  INTEGER, q8  INTEGER, q9  INTEGER, q10 INTEGER,
    screening_score         REAL,

    -- Assessment scores (1–10)
    comprehension_score     REAL,
    vocabulary_score        REAL,
    listening_skill_score   REAL,
    expression_score        REAL,
    speech_clarity_score    REAL,
    social_interaction_score REAL,
    attention_span_score    REAL,

    -- Motor scores (1–10)
    coordination_score          REAL,
    fine_motor_skills_score     REAL,
    hand_eye_coordination_score REAL,
    gross_motor_skills_score    REAL,
    muscle_strength_score       REAL,
    daily_living_skills_score   REAL,
    mobility_score              REAL,
    balance_score               REAL,

    -- Behavioral scores (1–10)
    sensory_processing_score    REAL,
    peer_interaction_score      REAL,
    group_participation_score   REAL,
    cooperation_score           REAL,
    behavioral_regulation_score REAL,
    emotional_control_score     REAL,
    repetitive_behavior_score   REAL,

    -- Demographic
    family_member_with_pdd  INTEGER,
    previous_screening      INTEGER,
    gender_encoded          INTEGER,

    -- Prediction output
    prediction              TEXT,
    probability_delayed     REAL,
    probability_normal      REAL,
    threshold_used          REAL,
    top_features            TEXT,   -- JSON string of top SHAP features

    screened_at TEXT DEFAULT (datetime('now','localtime'))
);
"""

CREATE_ADMINS = """
CREATE TABLE IF NOT EXISTS admins (
    admin_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    role          TEXT    DEFAULT 'admin',
    account_type  TEXT    DEFAULT 'genuine',
    created_at    TEXT    DEFAULT (datetime('now','localtime'))
);
"""

CREATE_RECOMMENDATIONS = """
CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id                   INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    assessment_id              INTEGER NOT NULL REFERENCES screenings(id) ON DELETE CASCADE,
    therapy_category           TEXT    NOT NULL,
    recommendation_reason      TEXT    NOT NULL,
    developmental_domain       TEXT    NOT NULL,
    recommendation_rank        INTEGER NOT NULL,
    expected_goals             TEXT,
    professional_to_consult    TEXT,
    suggested_next_steps       TEXT,
    professional_review_status TEXT    DEFAULT 'Pending Review',
    created_at                 TEXT    DEFAULT (datetime('now','localtime'))
);
"""

CREATE_SCREENING_DRAFTS = """
CREATE TABLE IF NOT EXISTS screening_drafts (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id               INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    child_id              INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    current_step          INTEGER NOT NULL DEFAULT 1,
    highest_unlocked_step INTEGER NOT NULL DEFAULT 1,
    completed_steps       TEXT    NOT NULL DEFAULT '[]',
    responses_json        TEXT    NOT NULL DEFAULT '{}',
    updated_at            TEXT    DEFAULT (datetime('now','localtime')),
    UNIQUE(user_id, child_id)
);
"""

CREATE_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_children_user_id ON children(user_id);
CREATE INDEX IF NOT EXISTS idx_screenings_child_id ON screenings(child_id);
CREATE INDEX IF NOT EXISTS idx_screenings_user_id ON screenings(user_id);
CREATE INDEX IF NOT EXISTS idx_screenings_prediction ON screenings(prediction);
CREATE INDEX IF NOT EXISTS idx_admins_username ON admins(username);
CREATE INDEX IF NOT EXISTS idx_users_account_type ON users(account_type);
CREATE INDEX IF NOT EXISTS idx_recommendations_assessment_id ON recommendations(assessment_id);
CREATE INDEX IF NOT EXISTS idx_recommendations_child_id ON recommendations(child_id);
"""


def init_db():
    """Create all tables and indexes if they don't exist, and migrate schema."""
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute(CREATE_USERS)
    cur.execute(CREATE_CHILDREN)
    cur.execute(CREATE_SCREENINGS)
    cur.execute(CREATE_ADMINS)
    cur.execute(CREATE_RECOMMENDATIONS)
    cur.execute(CREATE_SCREENING_DRAFTS)

    # Schema migration: ensure account_type column exists
    user_cols = [c[1] for c in cur.execute("PRAGMA table_info(users)").fetchall()]
    if "account_type" not in user_cols:
        cur.execute("ALTER TABLE users ADD COLUMN account_type TEXT DEFAULT 'genuine'")

    admin_cols = [c[1] for c in cur.execute("PRAGMA table_info(admins)").fetchall()]
    if "account_type" not in admin_cols:
        cur.execute("ALTER TABLE admins ADD COLUMN account_type TEXT DEFAULT 'genuine'")

    cur.executescript(CREATE_INDEXES)

    # Tag automated test fixtures reliably based on reserved test domains and prefixes
    cur.execute("UPDATE users SET account_type = 'test' WHERE email LIKE '%@example.com' AND (account_type = 'genuine' OR account_type IS NULL)")
    cur.execute("UPDATE admins SET account_type = 'test' WHERE username LIKE '%test%' AND (account_type = 'genuine' OR account_type IS NULL)")

    # Optional initial administrator via environment variables
    env_admin_user = os.environ.get("ADMIN_USERNAME")
    env_admin_pass = os.environ.get("ADMIN_PASSWORD")
    if env_admin_user and env_admin_pass:
        existing = cur.execute("SELECT admin_id FROM admins WHERE username = ?", (env_admin_user.strip(),)).fetchone()
        if not existing:
            cur.execute(
                "INSERT INTO admins (username, password_hash, role, account_type) VALUES (?, ?, 'admin', 'genuine')",
                (env_admin_user.strip(), hash_password(env_admin_pass))
            )

    conn.commit()
    conn.close()
    print("✅ Database initialized:", DB_PATH)


# ─────────────────────────────────────────────────
# Password helpers
# ─────────────────────────────────────────────────
def hash_password(password: str) -> str:
    """Hash password using SHA-256 with a random salt."""
    salt = secrets.token_hex(16)
    hashed = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}:{hashed}"


def check_password(password: str, stored_hash: str) -> bool:
    """Verify a password against its stored hash."""
    try:
        salt, hashed = stored_hash.split(":", 1)
        return hashlib.sha256((salt + password).encode()).hexdigest() == hashed
    except Exception:
        return False


# ─────────────────────────────────────────────────
# User operations
# ─────────────────────────────────────────────────
def create_user(name: str, email: str, password: str, role: str = "parent", account_type: str = "genuine") -> dict:
    """Register a new user. Returns user dict or raises ValueError."""
    clean_email = email.strip().lower()
    clean_name  = name.strip()

    # Automatic test domain isolation: standard RFC 2606 test domains (@example.com) are isolated
    if clean_email.endswith("@example.com") or clean_email.endswith("@test.com"):
        account_type = "test"

    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO users (name, email, password_hash, role, account_type) VALUES (?, ?, ?, ?, ?)",
            (clean_name, clean_email, hash_password(password), role, account_type)
        )
        conn.commit()
        user = get_user_by_email(clean_email)
        return user
    except sqlite3.IntegrityError:
        raise ValueError("Email already registered.")
    finally:
        conn.close()


def get_user_by_email(email: str):
    """Return user dict by email or None."""
    conn = get_connection()
    row  = conn.execute(
        "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: int):
    """Return user dict by ID or None."""
    conn = get_connection()
    row  = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def authenticate_user(email: str, password: str):
    """Return user dict if credentials are valid, else None."""
    user = get_user_by_email(email)
    if user and check_password(password, user["password_hash"]):
        return user
    return None


# ─────────────────────────────────────────────────
# Child operations
# ─────────────────────────────────────────────────
def add_child(user_id: int, name: str, age: float, gender: str,
              dob: str = None, notes: str = None) -> int:
    """Add a child profile. Returns the new child ID."""
    conn = get_connection()
    cur  = conn.execute(
        "INSERT INTO children (user_id, name, age, gender, dob, notes) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, name.strip(), age, gender, dob, notes)
    )
    conn.commit()
    child_id = cur.lastrowid
    conn.close()
    return child_id


def get_children_by_user(user_id: int) -> list:
    """Return all children for a user."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM children WHERE user_id = ? ORDER BY created_at DESC", (user_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_child_by_id(child_id: int, user_id: int = None):
    """Return child dict (optionally verify ownership)."""
    conn = get_connection()
    if user_id:
        row = conn.execute(
            "SELECT * FROM children WHERE id = ? AND user_id = ?", (child_id, user_id)
        ).fetchone()
    else:
        row = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_child(child_id: int, user_id: int, name: str, age: float,
                 gender: str, dob: str = None, notes: str = None):
    conn = get_connection()
    conn.execute(
        """UPDATE children SET name=?, age=?, gender=?, dob=?, notes=?
           WHERE id=? AND user_id=?""",
        (name, age, gender, dob, notes, child_id, user_id)
    )
    conn.commit()
    conn.close()


def delete_child(child_id: int, user_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM children WHERE id=? AND user_id=?", (child_id, user_id))
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────────
# Screening operations
# ─────────────────────────────────────────────────
def save_screening(child_id: int, user_id: int, data: dict) -> int:
    """Save a screening result. Returns new screening ID."""
    conn = get_connection()
    cur  = conn.execute("""
        INSERT INTO screenings (
            child_id, user_id,
            q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, screening_score,
            comprehension_score, vocabulary_score, listening_skill_score,
            expression_score, speech_clarity_score, social_interaction_score,
            attention_span_score,
            coordination_score, fine_motor_skills_score, hand_eye_coordination_score,
            gross_motor_skills_score, muscle_strength_score, daily_living_skills_score,
            mobility_score, balance_score,
            sensory_processing_score, peer_interaction_score, group_participation_score,
            cooperation_score, behavioral_regulation_score, emotional_control_score,
            repetitive_behavior_score,
            family_member_with_pdd, previous_screening, gender_encoded,
            prediction, probability_delayed, probability_normal,
            threshold_used, top_features
        ) VALUES (
            ?,?,  ?,?,?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,
            ?,?,?,
            ?,?,?,?,?
        )
    """, (
        child_id, user_id,
        data.get("q1"), data.get("q2"), data.get("q3"), data.get("q4"),
        data.get("q5"), data.get("q6"), data.get("q7"), data.get("q8"),
        data.get("q9"), data.get("q10"), data.get("screening_score"),
        data.get("comprehension_score"), data.get("vocabulary_score"),
        data.get("listening_skill_score"), data.get("expression_score"),
        data.get("speech_clarity_score"), data.get("social_interaction_score"),
        data.get("attention_span_score"),
        data.get("coordination_score"), data.get("fine_motor_skills_score"),
        data.get("hand_eye_coordination_score"), data.get("gross_motor_skills_score"),
        data.get("muscle_strength_score"), data.get("daily_living_skills_score"),
        data.get("mobility_score"), data.get("balance_score"),
        data.get("sensory_processing_score"), data.get("peer_interaction_score"),
        data.get("group_participation_score"), data.get("cooperation_score"),
        data.get("behavioral_regulation_score"), data.get("emotional_control_score"),
        data.get("repetitive_behavior_score"),
        data.get("family_member_with_pdd"), data.get("previous_screening"),
        data.get("gender_encoded"),
        data.get("prediction"), data.get("probability_delayed"),
        data.get("probability_normal"), data.get("threshold_used"),
        data.get("top_features")
    ))
    conn.commit()
    sid = cur.lastrowid
    conn.close()
    return sid


def get_screenings_by_child(child_id: int) -> list:
    """Return all screenings for a child, newest first."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM screenings WHERE child_id = ? ORDER BY screened_at DESC", (child_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_screening_by_id(screening_id: int):
    conn = get_connection()
    row  = conn.execute("SELECT * FROM screenings WHERE id = ?", (screening_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_screenings_for_user(user_id: int) -> list:
    """Return all screenings made by this user, with child name."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT s.*, c.name AS child_name, c.age AS child_age, c.gender AS child_gender
        FROM screenings s
        JOIN children c ON s.child_id = c.id
        WHERE s.user_id = ?
        ORDER BY s.screened_at DESC
    """, (user_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_dashboard_stats(user_id: int) -> dict:
    """Return summary statistics for the user's dashboard."""
    conn = get_connection()
    total_children  = conn.execute(
        "SELECT COUNT(*) FROM children WHERE user_id=?", (user_id,)
    ).fetchone()[0]
    total_screenings = conn.execute(
        "SELECT COUNT(*) FROM screenings WHERE user_id=?", (user_id,)
    ).fetchone()[0]
    delayed_count = conn.execute(
        "SELECT COUNT(*) FROM screenings WHERE user_id=? AND prediction='Delayed'", (user_id,)
    ).fetchone()[0]
    normal_count  = conn.execute(
        "SELECT COUNT(*) FROM screenings WHERE user_id=? AND prediction='Normal'", (user_id,)
    ).fetchone()[0]
    recent = conn.execute("""
        SELECT s.screened_at, s.prediction, c.name AS child_name
        FROM screenings s JOIN children c ON s.child_id=c.id
        WHERE s.user_id=? ORDER BY s.screened_at DESC LIMIT 5
    """, (user_id,)).fetchall()
    conn.close()
    return {
        "total_children":   total_children,
        "total_screenings": total_screenings,
        "delayed_count":    delayed_count,
        "normal_count":     normal_count,
        "recent_screenings": [dict(r) for r in recent]
    }


# ─────────────────────────────────────────────────
# Administrator Operations
# ─────────────────────────────────────────────────
def create_admin(username: str, password: str, role: str = "admin", account_type: str = "genuine") -> dict:
    """Create a new administrator account. Returns admin dict or raises ValueError."""
    username = username.strip()
    if len(username) < 3:
        raise ValueError("Admin username must be at least 3 characters.")
    if len(password) < 6:
        raise ValueError("Admin password must be at least 6 characters.")
    if "test" in username.lower() or "fixture" in username.lower():
        account_type = "test"

    conn = get_connection()
    try:
        cur = conn.execute(
            "INSERT INTO admins (username, password_hash, role, account_type) VALUES (?, ?, ?, ?)",
            (username, hash_password(password), role, account_type)
        )
        conn.commit()
        admin_id = cur.lastrowid
        row = conn.execute("SELECT admin_id, username, role, account_type, created_at FROM admins WHERE admin_id = ?", (admin_id,)).fetchone()
        return dict(row)
    except sqlite3.IntegrityError:
        raise ValueError(f"Admin username '{username}' already exists.")
    finally:
        conn.close()


def get_admin_by_username(username: str):
    """Return admin dict by username or None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM admins WHERE username = ?", (username.strip(),)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_admin_by_id(admin_id: int):
    """Return admin dict by admin_id or None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT admin_id, username, role, account_type, created_at FROM admins WHERE admin_id = ?", (admin_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def authenticate_admin(username: str, password: str):
    """Verify administrator credentials. Returns admin dict if valid, else None."""
    admin = get_admin_by_username(username)
    if admin and check_password(password, admin["password_hash"]):
        # Do not expose password hash in session
        return {
            "admin_id": admin["admin_id"],
            "username": admin["username"],
            "role": admin["role"],
            "account_type": admin.get("account_type", "genuine"),
            "created_at": admin["created_at"]
        }
    return None


def get_admin_dashboard_stats(include_test: bool = False) -> dict:
    """Return platform-wide metrics, counters, and Chart.js aggregation data based strictly on genuine records."""
    conn = get_connection()

    account_filter = "" if include_test else " AND u.account_type = 'genuine'"

    total_parents = conn.execute(
        f"SELECT COUNT(*) FROM users u WHERE u.role != 'admin'{account_filter}"
    ).fetchone()[0]

    total_children = conn.execute(f"""
        SELECT COUNT(*) FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE u.role != 'admin'{account_filter}
    """).fetchone()[0]

    total_assessments = conn.execute(f"""
        SELECT COUNT(*) FROM screenings s
        JOIN users u ON s.user_id = u.id
        WHERE u.role != 'admin'{account_filter}
    """).fetchone()[0]

    total_normal = conn.execute(f"""
        SELECT COUNT(*) FROM screenings s
        JOIN users u ON s.user_id = u.id
        WHERE s.prediction = 'Normal' AND u.role != 'admin'{account_filter}
    """).fetchone()[0]

    total_delayed = conn.execute(f"""
        SELECT COUNT(*) FROM screenings s
        JOIN users u ON s.user_id = u.id
        WHERE s.prediction = 'Delayed' AND u.role != 'admin'{account_filter}
    """).fetchone()[0]

    # Parent registration timeline (grouped by date)
    reg_rows = conn.execute(f"""
        SELECT substr(u.created_at, 1, 10) AS reg_date, COUNT(*) AS count
        FROM users u WHERE u.role != 'admin'{account_filter}
        GROUP BY reg_date ORDER BY reg_date ASC LIMIT 14
    """).fetchall()

    # Child age distribution (genuine parents only)
    age_under_2 = conn.execute(f"""
        SELECT COUNT(*) FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age < 2.0 AND u.role != 'admin'{account_filter}
    """).fetchone()[0]

    age_2_to_3  = conn.execute(f"""
        SELECT COUNT(*) FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age >= 2.0 AND c.age < 4.0 AND u.role != 'admin'{account_filter}
    """).fetchone()[0]

    age_4_to_6  = conn.execute(f"""
        SELECT COUNT(*) FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age >= 4.0 AND c.age < 7.0 AND u.role != 'admin'{account_filter}
    """).fetchone()[0]

    age_7_plus  = conn.execute(f"""
        SELECT COUNT(*) FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age >= 7.0 AND u.role != 'admin'{account_filter}
    """).fetchone()[0]

    # Assessment timeline (grouped by date)
    assess_rows = conn.execute(f"""
        SELECT substr(s.screened_at, 1, 10) AS assess_date, COUNT(*) AS count
        FROM screenings s
        JOIN users u ON s.user_id = u.id
        WHERE u.role != 'admin'{account_filter}
        GROUP BY assess_date ORDER BY assess_date ASC LIMIT 14
    """).fetchall()

    # Recent assessments with names (genuine only)
    recent_assessments = conn.execute(f"""
        SELECT s.id, s.screened_at, s.prediction, s.probability_normal, s.probability_delayed,
               c.name AS child_name, c.age AS child_age,
               u.name AS parent_name
        FROM screenings s
        JOIN children c ON s.child_id = c.id
        JOIN users u ON s.user_id = u.id
        WHERE u.role != 'admin'{account_filter}
        ORDER BY s.screened_at DESC LIMIT 6
    """).fetchall()

    conn.close()

    return {
        "total_parents": total_parents,
        "total_children": total_children,
        "total_assessments": total_assessments,
        "total_normal": total_normal,
        "total_delayed": total_delayed,
        "registration_stats": {
            "labels": [r["reg_date"] for r in reg_rows] if reg_rows else ["Today"],
            "data": [r["count"] for r in reg_rows] if reg_rows else [total_parents]
        },
        "age_distribution": {
            "labels": ["Under 2 yrs", "2–3 yrs", "4–6 yrs", "7+ yrs"],
            "data": [age_under_2, age_2_to_3, age_4_to_6, age_7_plus]
        },
        "assessment_stats": {
            "labels": [r["assess_date"] for r in assess_rows] if assess_rows else ["Today"],
            "data": [r["count"] for r in assess_rows] if assess_rows else [total_assessments]
        },
        "prediction_distribution": {
            "labels": ["Normal", "Delayed"],
            "data": [total_normal, total_delayed]
        },
        "recent_assessments": [dict(r) for r in recent_assessments]
    }


def get_all_parents(search_query: str = None, include_test: bool = False) -> list:
    """Return all genuine registered parent accounts with child counts. Excludes passwords and test accounts."""
    conn = get_connection()
    where_clauses = ["u.role != 'admin'"]
    params = []

    if not include_test:
        where_clauses.append("u.account_type = 'genuine'")

    if search_query:
        pattern = f"%{search_query.strip().lower()}%"
        where_clauses.append("(LOWER(u.name) LIKE ? OR LOWER(u.email) LIKE ?)")
        params.extend([pattern, pattern])

    where_sql = " AND ".join(where_clauses)
    sql = f"""
        SELECT u.id, u.name, u.email, u.role, u.account_type, u.created_at,
               COUNT(DISTINCT c.id) AS child_count,
               COUNT(DISTINCT s.id) AS screening_count
        FROM users u
        LEFT JOIN children c ON u.id = c.user_id
        LEFT JOIN screenings s ON u.id = s.user_id
        WHERE {where_sql}
        GROUP BY u.id
        ORDER BY u.created_at DESC
    """
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_parent_details_admin(parent_id: int):
    """Return complete parent dossier with associated children and assessment history."""
    conn = get_connection()
    user_row = conn.execute(
        "SELECT id, name, email, role, account_type, created_at FROM users WHERE id = ?", (parent_id,)
    ).fetchone()
    if not user_row:
        conn.close()
        return None

    children = conn.execute("""
        SELECT c.*, COUNT(s.id) AS screening_count
        FROM children c
        LEFT JOIN screenings s ON c.id = s.child_id
        WHERE c.user_id = ?
        GROUP BY c.id
        ORDER BY c.created_at DESC
    """, (parent_id,)).fetchall()

    screenings = conn.execute("""
        SELECT s.id, s.screened_at, s.prediction, s.probability_normal, s.probability_delayed,
               s.screening_score, c.name AS child_name, c.id AS child_id
        FROM screenings s
        JOIN children c ON s.child_id = c.id
        WHERE s.user_id = ?
        ORDER BY s.screened_at DESC
    """, (parent_id,)).fetchall()

    conn.close()
    return {
        "parent": dict(user_row),
        "children": [dict(c) for c in children],
        "screenings": [dict(s) for s in screenings]
    }


def get_all_children_admin(search_query: str = None, min_age: float = None, max_age: float = None, gender: str = None, include_test: bool = False) -> list:
    """Return all registered children linked to genuine parent accounts with filter parameters."""
    conn = get_connection()
    sql = """
        SELECT c.id, c.name, c.age, c.gender, c.dob, c.notes, c.created_at,
               u.id AS parent_id, u.name AS parent_name, u.email AS parent_email, u.account_type AS parent_account_type,
               COUNT(s.id) AS screening_count
        FROM children c
        JOIN users u ON c.user_id = u.id
        LEFT JOIN screenings s ON c.id = s.child_id
        WHERE u.role != 'admin'
    """
    params = []
    if not include_test:
        sql += " AND u.account_type = 'genuine'"

    if search_query:
        q = f"%{search_query.strip().lower()}%"
        sql += " AND (LOWER(c.name) LIKE ? OR CAST(c.id AS TEXT) = ?)"
        params.extend([q, search_query.strip()])
    if min_age is not None:
        try:
            sql += " AND c.age >= ?"
            params.append(float(min_age))
        except (ValueError, TypeError):
            pass
    if max_age is not None:
        try:
            sql += " AND c.age <= ?"
            params.append(float(max_age))
        except (ValueError, TypeError):
            pass
    if gender and gender.strip() in ["Male", "Female"]:
        sql += " AND c.gender = ?"
        params.append(gender.strip())

    sql += " GROUP BY c.id ORDER BY c.created_at DESC"
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_child_details_admin(child_id: int):
    """Return child profile, parent identity, and all screenings for this child."""
    conn = get_connection()
    child_row = conn.execute("""
        SELECT c.*, u.id AS parent_id, u.name AS parent_name, u.email AS parent_email, u.account_type AS parent_account_type, u.created_at AS parent_registered_at
        FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.id = ?
    """, (child_id,)).fetchone()
    if not child_row:
        conn.close()
        return None

    screenings = conn.execute("""
        SELECT * FROM screenings
        WHERE child_id = ?
        ORDER BY screened_at DESC
    """, (child_id,)).fetchall()

    conn.close()
    return {
        "child": dict(child_row),
        "screenings": [dict(s) for s in screenings]
    }


def get_all_assessments_admin(search_query: str = None, status_filter: str = None, include_test: bool = False) -> list:
    """Return comprehensive list of assessment records linked to genuine parent accounts."""
    conn = get_connection()
    sql = """
        SELECT s.id, s.screened_at, s.prediction, s.probability_delayed, s.probability_normal,
               s.screening_score, s.threshold_used,
               c.id AS child_id, c.name AS child_name, c.age AS child_age, c.gender AS child_gender,
               u.id AS parent_id, u.name AS parent_name, u.email AS parent_email
        FROM screenings s
        JOIN children c ON s.child_id = c.id
        JOIN users u ON s.user_id = u.id
        WHERE u.role != 'admin'
    """
    params = []
    if not include_test:
        sql += " AND u.account_type = 'genuine'"

    if search_query:
        pattern = f"%{search_query.strip().lower()}%"
        sql += " AND (LOWER(c.name) LIKE ? OR LOWER(u.name) LIKE ? OR LOWER(u.email) LIKE ? OR CAST(s.id AS TEXT) = ?)"
        params.extend([pattern, pattern, pattern, search_query.strip()])
    if status_filter and status_filter.strip() in ["Normal", "Delayed"]:
        sql += " AND s.prediction = ?"
        params.append(status_filter.strip())

    sql += " ORDER BY s.screened_at DESC"
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_assessment_details_admin(screening_id: int):
    """Return detailed assessment information, joined with child and parent metadata."""
    conn = get_connection()
    row = conn.execute("""
        SELECT s.*,
               c.name AS child_name, c.age AS child_age, c.gender AS child_gender, c.dob AS child_dob, c.notes AS child_notes,
               u.id AS parent_id, u.name AS parent_name, u.email AS parent_email, u.account_type AS parent_account_type, u.created_at AS parent_registered_at
        FROM screenings s
        JOIN children c ON s.child_id = c.id
        JOIN users u ON s.user_id = u.id
        WHERE s.id = ?
    """, (screening_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


# ─────────────────────────────────────────────────
# Recommendation Operations
# ─────────────────────────────────────────────────
def save_recommendations(child_id: int, assessment_id: int, recommendations: list) -> list:
    """Save a list of therapy recommendations for an assessment. Replaces prior recommendations for this assessment."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM recommendations WHERE assessment_id = ?", (assessment_id,))
        for r in recommendations:
            cur.execute("""
                INSERT INTO recommendations (
                    child_id, assessment_id, therapy_category, recommendation_reason,
                    developmental_domain, recommendation_rank, expected_goals,
                    professional_to_consult, suggested_next_steps, professional_review_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                child_id,
                assessment_id,
                r.get("category", "General Support"),
                r.get("reason", ""),
                r.get("domain_key", "general"),
                int(r.get("recommendation_rank", 1)),
                json.dumps(r.get("goals", [])),
                r.get("professional", ""),
                json.dumps(r.get("next_steps", [])),
                r.get("professional_review_status", "Pending Review")
            ))
        conn.commit()
    finally:
        conn.close()
    return get_recommendations_by_assessment(assessment_id)


def get_recommendations_by_assessment(assessment_id: int) -> list:
    """Retrieve all recommendations for a given screening assessment, ordered by rank."""
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT * FROM recommendations
            WHERE assessment_id = ?
            ORDER BY recommendation_rank ASC
        """, (assessment_id,)).fetchall()
        recs = []
        for row in rows:
            d = dict(row)
            try:
                d["expected_goals_list"] = json.loads(d["expected_goals"]) if d.get("expected_goals") else []
            except Exception:
                d["expected_goals_list"] = []
            try:
                d["suggested_next_steps_list"] = json.loads(d["suggested_next_steps"]) if d.get("suggested_next_steps") else []
            except Exception:
                d["suggested_next_steps_list"] = []
            recs.append(d)
        return recs
    finally:
        conn.close()


def get_all_recommendations_admin(include_test: bool = False) -> list:
    """Retrieve recommendations across all assessments for admin oversight."""
    conn = get_connection()
    try:
        test_filter = "" if include_test else "WHERE u.account_type = 'genuine'"
        query = f"""
            SELECT r.*, c.name as child_name, c.age as child_age, u.name as parent_name,
                   s.prediction, s.probability_delayed, s.screened_at
            FROM recommendations r
            JOIN children c ON r.child_id = c.id
            JOIN users u ON c.user_id = u.id
            JOIN screenings s ON r.assessment_id = s.id
            {test_filter}
            ORDER BY r.created_at DESC, r.recommendation_rank ASC
        """
        rows = conn.execute(query).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            try:
                d["expected_goals_list"] = json.loads(d["expected_goals"]) if d.get("expected_goals") else []
            except Exception:
                d["expected_goals_list"] = []
            try:
                d["suggested_next_steps_list"] = json.loads(d["suggested_next_steps"]) if d.get("suggested_next_steps") else []
            except Exception:
                d["suggested_next_steps_list"] = []
            results.append(d)
        return results
    finally:
        conn.close()


def update_recommendation_review_status(recommendation_id: int, new_status: str) -> bool:
    """Update clinical/professional review status of a recommendation."""
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE recommendations SET professional_review_status = ? WHERE recommendation_id = ?",
            (new_status, recommendation_id)
        )
        conn.commit()
        return True
    finally:
        conn.close()


# ─────────────────────────────────────────────────
# Screening Draft (Multi-Step Wizard) Operations
# ─────────────────────────────────────────────────
def get_screening_draft(user_id: int, child_id: int) -> dict:
    """Retrieve saved multi-step screening draft for (user_id, child_id) or default state."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM screening_drafts WHERE user_id = ? AND child_id = ?",
            (user_id, child_id)
        ).fetchone()
        if not row:
            return {
                "user_id": user_id,
                "child_id": child_id,
                "current_step": 1,
                "highest_unlocked_step": 1,
                "completed_steps": [],
                "responses": {},
            }
        d = dict(row)
        try:
            d["completed_steps"] = json.loads(d.get("completed_steps") or "[]")
        except Exception:
            d["completed_steps"] = []
        try:
            d["responses"] = json.loads(d.get("responses_json") or "{}")
        except Exception:
            d["responses"] = {}
        return d
    finally:
        conn.close()


def upsert_screening_draft(
    user_id: int,
    child_id: int,
    current_step: int,
    highest_unlocked_step: int,
    completed_steps: list,
    responses: dict,
) -> dict:
    """Create or update a multi-step screening draft without duplicating rows."""
    conn = get_connection()
    try:
        conn.execute("""
            INSERT INTO screening_drafts (
                user_id, child_id, current_step, highest_unlocked_step,
                completed_steps, responses_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, datetime('now','localtime'))
            ON CONFLICT(user_id, child_id) DO UPDATE SET
                current_step = excluded.current_step,
                highest_unlocked_step = excluded.highest_unlocked_step,
                completed_steps = excluded.completed_steps,
                responses_json = excluded.responses_json,
                updated_at = datetime('now','localtime')
        """, (
            user_id,
            child_id,
            int(current_step),
            int(highest_unlocked_step),
            json.dumps(sorted(set(int(s) for s in completed_steps))),
            json.dumps(responses),
        ))
        conn.commit()
    finally:
        conn.close()
    return get_screening_draft(user_id, child_id)


def delete_screening_draft(user_id: int, child_id: int) -> None:
    """Remove draft after final screening submission."""
    conn = get_connection()
    try:
        conn.execute(
            "DELETE FROM screening_drafts WHERE user_id = ? AND child_id = ?",
            (user_id, child_id)
        )
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────
# Standalone init
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
