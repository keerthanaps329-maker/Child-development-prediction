


"""
database.py
===========
PostgreSQL Database Module
Project: Explainable AI for Child Development Prediction

Schema:
  users      — registered users (parent / clinician)
  children   — child profiles linked to a user
  screenings — screening results per child
  admins     — administrator accounts
  recommendations — therapy recommendations
  screening_drafts — multi-step wizard progress
"""

import os
import json
import hashlib
import secrets
from datetime import datetime

import psycopg
from psycopg import Connection, Cursor
import datetime as _dt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────────
# Load .env file (no python-dotenv dependency)
# ─────────────────────────────────────────────────
_env_path = os.path.join(BASE_DIR, ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

# PostgreSQL connection string (supports Render DATABASE_URL or individual DB_* vars)
_database_url = os.environ.get("DATABASE_URL", "").strip()
if _database_url.startswith("postgres://"):
    _database_url = "postgresql://" + _database_url[len("postgres://"):]

PG_DSN = _database_url or (
    f"host={os.environ.get('DB_HOST', 'localhost')} "
    f"port={os.environ.get('DB_PORT', '5432')} "
    f"dbname={os.environ.get('DB_NAME', 'child_development_db')} "
    f"user={os.environ.get('DB_USER', 'postgres')} "
    f"password={os.environ.get('DB_PASSWORD', '')}"
)

# Keep for reference / fallback
DB_PATH = os.path.join(BASE_DIR, "database", "child_development.db")


# ─────────────────────────────────────────────────
# Row & Connection Compatibility Layer
# ─────────────────────────────────────────────────
class Row(dict):
    """
    Dictionary-like row object that supports:
    - row['col_name'] (dictionary access)
    - row[0] (integer index access like SQLite sqlite3.Row)
    - formats datetime/date values to strings 'YYYY-MM-DD HH:MM:SS' / 'YYYY-MM-DD'
      preserving exact compatibility with templates slicing dates ([:10], [:16])
    """
    def __init__(self, col_names, values):
        formatted_values = []
        for v in values:
            if isinstance(v, _dt.datetime):
                formatted_values.append(v.strftime("%Y-%m-%d %H:%M:%S"))
            elif isinstance(v, _dt.date):
                formatted_values.append(v.strftime("%Y-%m-%d"))
            else:
                formatted_values.append(v)
        super().__init__(zip(col_names, formatted_values))
        self._values = formatted_values

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


def smart_row_factory(cursor):
    col_names = [col.name for col in cursor.description] if cursor.description else []
    def make_row(values):
        return Row(col_names, values)
    return make_row


class CompatibleCursor(Cursor):
    def execute(self, query, params=None, **kwargs):
        if isinstance(query, str) and params is not None and "?" in query:
            query = query.replace("?", "%s")
        return super().execute(query, params, **kwargs)

    def executemany(self, query, params_seq, **kwargs):
        if isinstance(query, str) and "?" in query:
            query = query.replace("?", "%s")
        return super().executemany(query, params_seq, **kwargs)


class CompatibleConnection(Connection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cursor_factory = CompatibleCursor

    def execute(self, query, params=None, **kwargs):
        if isinstance(query, str) and params is not None and "?" in query:
            query = query.replace("?", "%s")
        return super().execute(query, params, **kwargs)


# ─────────────────────────────────────────────────
# Connection helper
# ─────────────────────────────────────────────────
def get_connection():
    """Return a PostgreSQL connection with compatible row and cursor factories."""
    conn = CompatibleConnection.connect(PG_DSN, row_factory=smart_row_factory)
    return conn


# ─────────────────────────────────────────────────
# Schema creation
# ─────────────────────────────────────────────────
CREATE_USERS = """
CREATE TABLE IF NOT EXISTS users (
    id              SERIAL PRIMARY KEY,
    name            TEXT    NOT NULL,
    email           TEXT    NOT NULL UNIQUE,
    password_hash   TEXT    NOT NULL,
    role            TEXT    DEFAULT 'parent',
    account_type    TEXT    DEFAULT 'genuine',
    created_at      TIMESTAMP DEFAULT NOW()
);
"""

CREATE_CHILDREN = """
CREATE TABLE IF NOT EXISTS children (
    id              SERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name            TEXT    NOT NULL,
    age             REAL    NOT NULL,
    gender          TEXT    NOT NULL,
    dob             TEXT,
    notes           TEXT,
    created_at      TIMESTAMP DEFAULT NOW(),
    updated_at      TIMESTAMP DEFAULT NOW()
);
"""

CREATE_SCREENINGS = """
CREATE TABLE IF NOT EXISTS screenings (
    id                          SERIAL PRIMARY KEY,
    child_id                    INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    user_id                     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,

    q1  INTEGER, q2  INTEGER, q3  INTEGER, q4  INTEGER, q5  INTEGER,
    q6  INTEGER, q7  INTEGER, q8  INTEGER, q9  INTEGER, q10 INTEGER,
    screening_score             REAL,

    comprehension_score         REAL,
    vocabulary_score            REAL,
    listening_skill_score       REAL,
    expression_score            REAL,
    speech_clarity_score        REAL,
    social_interaction_score    REAL,
    attention_span_score        REAL,

    coordination_score          REAL,
    fine_motor_skills_score     REAL,
    hand_eye_coordination_score REAL,
    gross_motor_skills_score    REAL,
    muscle_strength_score       REAL,
    daily_living_skills_score   REAL,
    mobility_score              REAL,
    balance_score               REAL,

    sensory_processing_score    REAL,
    peer_interaction_score      REAL,
    group_participation_score   REAL,
    cooperation_score           REAL,
    behavioral_regulation_score REAL,
    emotional_control_score     REAL,
    repetitive_behavior_score   REAL,

    family_member_with_pdd      INTEGER,
    previous_screening          INTEGER,
    gender_encoded              INTEGER,

    prediction                  TEXT,
    probability_delayed         REAL,
    probability_normal          REAL,
    threshold_used              REAL,
    top_features                TEXT,

    screened_at                 TIMESTAMP DEFAULT NOW()
);
"""

CREATE_ADMINS = """
CREATE TABLE IF NOT EXISTS admins (
    admin_id        SERIAL PRIMARY KEY,
    username        TEXT    NOT NULL UNIQUE,
    password_hash   TEXT    NOT NULL,
    role            TEXT    DEFAULT 'admin',
    account_type    TEXT    DEFAULT 'genuine',
    created_at      TIMESTAMP DEFAULT NOW()
);
"""

CREATE_RECOMMENDATIONS = """
CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id           SERIAL PRIMARY KEY,
    child_id                    INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    assessment_id               INTEGER NOT NULL REFERENCES screenings(id) ON DELETE CASCADE,
    therapy_category            TEXT    NOT NULL,
    recommendation_reason       TEXT    NOT NULL,
    developmental_domain        TEXT    NOT NULL,
    recommendation_rank         INTEGER NOT NULL,
    expected_goals              TEXT,
    professional_to_consult     TEXT,
    suggested_next_steps        TEXT,
    professional_review_status  TEXT    DEFAULT 'Pending Review',
    created_at                  TIMESTAMP DEFAULT NOW()
);
"""

CREATE_SCREENING_DRAFTS = """
CREATE TABLE IF NOT EXISTS screening_drafts (
    id                      SERIAL PRIMARY KEY,
    user_id                 INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    child_id                INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    current_step            INTEGER NOT NULL DEFAULT 1,
    highest_unlocked_step   INTEGER NOT NULL DEFAULT 1,
    completed_steps         TEXT    NOT NULL DEFAULT '[]',
    responses_json          TEXT    NOT NULL DEFAULT '{}',
    updated_at              TIMESTAMP DEFAULT NOW(),
    UNIQUE(user_id, child_id)
);
"""

CREATE_DOCTORS = """
CREATE TABLE IF NOT EXISTS doctors (
    doctor_id       SERIAL PRIMARY KEY,
    doctor_name     TEXT    NOT NULL,
    speciality      TEXT    NOT NULL,
    email           TEXT,
    phone           TEXT,
    available_days  TEXT,
    available_time  TEXT,
    approval_status TEXT    NOT NULL DEFAULT 'Pending',
    created_at      TIMESTAMP DEFAULT NOW(),
    updated_at      TIMESTAMP DEFAULT NOW()
);
"""

CREATE_DOCTOR_AVAILABLE_DAYS = """
CREATE TABLE IF NOT EXISTS doctor_available_days (
    id              SERIAL PRIMARY KEY,
    doctor_id       INTEGER NOT NULL REFERENCES doctors(doctor_id) ON DELETE CASCADE,
    day_of_week     TEXT    NOT NULL,
    UNIQUE(doctor_id, day_of_week)
);
"""

CREATE_PASSWORD_RESET_OTPS = """
CREATE TABLE IF NOT EXISTS password_reset_otps (
    id                SERIAL PRIMARY KEY,
    user_id           INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    otp_hash          TEXT    NOT NULL,
    reset_token_hash  TEXT    NOT NULL,
    attempts          INTEGER NOT NULL DEFAULT 0,
    max_attempts      INTEGER NOT NULL DEFAULT 5,
    used              BOOLEAN NOT NULL DEFAULT FALSE,
    expires_at        TIMESTAMP NOT NULL,
    created_at        TIMESTAMP DEFAULT NOW()
);
"""

CREATE_CHILD_DELETION_REQUESTS = """
CREATE TABLE IF NOT EXISTS child_deletion_requests (
    request_id        SERIAL PRIMARY KEY,
    child_id          INTEGER REFERENCES children(id) ON DELETE SET NULL,
    child_name        TEXT    NOT NULL,
    parent_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    request_status    TEXT    NOT NULL DEFAULT 'Pending',
    requested_at      TIMESTAMP DEFAULT NOW(),
    reviewed_at       TIMESTAMP,
    reviewed_by       INTEGER REFERENCES admins(admin_id) ON DELETE SET NULL,
    rejection_reason  TEXT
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
    """Create all tables and indexes if they don't exist, and ensure schema is up to date."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(CREATE_USERS)
    cur.execute(CREATE_CHILDREN)
    cur.execute(CREATE_SCREENINGS)
    cur.execute(CREATE_ADMINS)
    cur.execute(CREATE_RECOMMENDATIONS)
    cur.execute(CREATE_SCREENING_DRAFTS)
    cur.execute(CREATE_DOCTORS)

    # Migrate legacy doctors table columns if created before doctor_id/doctor_name/approval_status
    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name = 'doctors'
    """)
    doc_cols = {r["column_name"] for r in cur.fetchall()}
    if "id" in doc_cols and "doctor_id" not in doc_cols:
        cur.execute("ALTER TABLE doctors RENAME COLUMN id TO doctor_id")
    if "name" in doc_cols and "doctor_name" not in doc_cols:
        cur.execute("ALTER TABLE doctors RENAME COLUMN name TO doctor_name")
    if "approval_status" not in doc_cols:
        cur.execute("ALTER TABLE doctors ADD COLUMN approval_status TEXT NOT NULL DEFAULT 'Pending'")
    if "updated_at" not in doc_cols:
        cur.execute("ALTER TABLE doctors ADD COLUMN updated_at TIMESTAMP DEFAULT NOW()")

    cur.execute(CREATE_DOCTOR_AVAILABLE_DAYS)
    cur.execute(CREATE_PASSWORD_RESET_OTPS)
    cur.execute(CREATE_CHILD_DELETION_REQUESTS)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doctors_approval_status ON doctors(approval_status)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doctor_days_doctor_id ON doctor_available_days(doctor_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pwd_reset_user_id ON password_reset_otps(user_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_child_del_parent_id ON child_deletion_requests(parent_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_child_del_status ON child_deletion_requests(request_status)")
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_pending_child_del ON child_deletion_requests(child_id) WHERE request_status = 'Pending'")

    # Ensure children.updated_at exists for legacy databases
    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name = 'children' AND column_name = 'updated_at'
    """)
    if not cur.fetchone():
        cur.execute("ALTER TABLE children ADD COLUMN updated_at TIMESTAMP DEFAULT NOW()")

    # Execute each index statement separately (PostgreSQL doesn't support executescript)
    for idx_sql in CREATE_INDEXES.strip().split(";"):
        idx_sql = idx_sql.strip()
        if idx_sql:
            cur.execute(idx_sql)

    # Schema migration: ensure account_type column exists
    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name = 'users' AND column_name = 'account_type'
    """)
    if not cur.fetchone():
        cur.execute("ALTER TABLE users ADD COLUMN account_type TEXT DEFAULT 'genuine'")

    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name = 'admins' AND column_name = 'account_type'
    """)
    if not cur.fetchone():
        cur.execute("ALTER TABLE admins ADD COLUMN account_type TEXT DEFAULT 'genuine'")

    # Tag automated test fixtures reliably based on reserved test domains and prefixes
    cur.execute("UPDATE users SET account_type = 'test' WHERE email LIKE '%%@example.com' AND (account_type = 'genuine' OR account_type IS NULL)")
    cur.execute("UPDATE admins SET account_type = 'test' WHERE username LIKE '%%test%%' AND (account_type = 'genuine' OR account_type IS NULL)")

    # Optional initial administrator via environment variables
    env_admin_user = os.environ.get("ADMIN_USERNAME")
    env_admin_pass = os.environ.get("ADMIN_PASSWORD")
    if env_admin_user and env_admin_pass:
        cur.execute("SELECT admin_id FROM admins WHERE username = %s", (env_admin_user.strip(),))
        existing = cur.fetchone()
        if not existing:
            cur.execute(
                "INSERT INTO admins (username, password_hash, role, account_type) VALUES (%s, %s, 'admin', 'genuine')",
                (env_admin_user.strip(), hash_password(env_admin_pass))
            )

    conn.commit()
    conn.close()
    print("✅ Database initialized: PostgreSQL →", os.environ.get("DB_NAME", "child_development_db"))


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
            "INSERT INTO users (name, email, password_hash, role, account_type) VALUES (%s, %s, %s, %s, %s)",
            (clean_name, clean_email, hash_password(password), role, account_type)
        )
        conn.commit()
        user = get_user_by_email(clean_email)
        return user
    except psycopg.errors.UniqueViolation:
        conn.rollback()
        raise ValueError("Email already registered.")
    finally:
        conn.close()


def get_user_by_email(email: str):
    """Return user dict by email or None."""
    conn = get_connection()
    row  = conn.execute(
        "SELECT * FROM users WHERE email = %s", (email.strip().lower(),)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: int):
    """Return user dict by ID or None."""
    conn = get_connection()
    row  = conn.execute("SELECT * FROM users WHERE id = %s", (user_id,)).fetchone()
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
        "INSERT INTO children (user_id, name, age, gender, dob, notes) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
        (user_id, name.strip(), age, gender, dob, notes)
    )
    row = cur.fetchone()
    child_id = row["id"]
    conn.commit()
    conn.close()
    return child_id


def get_children_by_user(user_id: int) -> list:
    """Return all children for a user."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM children WHERE user_id = %s ORDER BY created_at DESC", (user_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_child_by_id(child_id: int, user_id: int = None):
    """Return child dict (optionally verify ownership)."""
    conn = get_connection()
    if user_id:
        row = conn.execute(
            "SELECT * FROM children WHERE id = %s AND user_id = %s", (child_id, user_id)
        ).fetchone()
    else:
        row = conn.execute("SELECT * FROM children WHERE id = %s", (child_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_child(child_id: int, user_id: int, name: str, age: float,
                 gender: str, dob: str = None, notes: str = None):
    conn = get_connection()
    conn.execute(
        """UPDATE children SET name=%s, age=%s, gender=%s, dob=%s, notes=%s, updated_at=NOW()
           WHERE id=%s AND user_id=%s""",
        (name, age, gender, dob, notes, child_id, user_id)
    )
    conn.commit()
    conn.close()


def delete_child(child_id: int, user_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM children WHERE id=%s AND user_id=%s", (child_id, user_id))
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
            %s,%s,  %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
            %s,%s,%s,%s,%s,%s,%s,
            %s,%s,%s,%s,%s,%s,%s,%s,
            %s,%s,%s,%s,%s,%s,%s,
            %s,%s,%s,
            %s,%s,%s,%s,%s
        ) RETURNING id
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
    row = cur.fetchone()
    sid = row["id"]
    conn.commit()
    conn.close()
    return sid


def get_screenings_by_child(child_id: int) -> list:
    """Return all screenings for a child, newest first."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM screenings WHERE child_id = %s ORDER BY screened_at DESC", (child_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_screening_by_id(screening_id: int):
    conn = get_connection()
    row  = conn.execute("SELECT * FROM screenings WHERE id = %s", (screening_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_screenings_for_user(user_id: int) -> list:
    """Return all screenings made by this user, with child name."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT s.*, c.name AS child_name, c.age AS child_age, c.gender AS child_gender
        FROM screenings s
        JOIN children c ON s.child_id = c.id
        WHERE s.user_id = %s
        ORDER BY s.screened_at DESC
    """, (user_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_dashboard_stats(user_id: int) -> dict:
    """Return summary statistics for the user's dashboard."""
    conn = get_connection()
    total_children  = conn.execute(
        "SELECT COUNT(*) AS cnt FROM children WHERE user_id=%s", (user_id,)
    ).fetchone()["cnt"]
    total_screenings = conn.execute(
        "SELECT COUNT(*) AS cnt FROM screenings WHERE user_id=%s", (user_id,)
    ).fetchone()["cnt"]
    delayed_count = conn.execute(
        "SELECT COUNT(*) AS cnt FROM screenings WHERE user_id=%s AND prediction='Delayed'", (user_id,)
    ).fetchone()["cnt"]
    normal_count  = conn.execute(
        "SELECT COUNT(*) AS cnt FROM screenings WHERE user_id=%s AND prediction='Normal'", (user_id,)
    ).fetchone()["cnt"]
    recent = conn.execute("""
        SELECT s.screened_at, s.prediction, c.name AS child_name
        FROM screenings s JOIN children c ON s.child_id=c.id
        WHERE s.user_id=%s ORDER BY s.screened_at DESC LIMIT 5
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
            "INSERT INTO admins (username, password_hash, role, account_type) VALUES (%s, %s, %s, %s) RETURNING admin_id",
            (username, hash_password(password), role, account_type)
        )
        row = cur.fetchone()
        admin_id = row["admin_id"]
        conn.commit()
        result = conn.execute("SELECT admin_id, username, role, account_type, created_at FROM admins WHERE admin_id = %s", (admin_id,)).fetchone()
        return dict(result)
    except psycopg.errors.UniqueViolation:
        conn.rollback()
        raise ValueError(f"Admin username '{username}' already exists.")
    finally:
        conn.close()


def get_admin_by_username(username: str):
    """Return admin dict by username or None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM admins WHERE username = %s", (username.strip(),)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_admin_by_id(admin_id: int):
    """Return admin dict by admin_id or None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT admin_id, username, role, account_type, created_at FROM admins WHERE admin_id = %s", (admin_id,)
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
        f"SELECT COUNT(*) AS cnt FROM users u WHERE u.role != 'admin'{account_filter}"
    ).fetchone()["cnt"]

    total_children = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    total_assessments = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM screenings s
        JOIN users u ON s.user_id = u.id
        WHERE u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    total_normal = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM screenings s
        JOIN users u ON s.user_id = u.id
        WHERE s.prediction = 'Normal' AND u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    total_delayed = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM screenings s
        JOIN users u ON s.user_id = u.id
        WHERE s.prediction = 'Delayed' AND u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    # Parent registration timeline (grouped by date)
    reg_rows = conn.execute(f"""
        SELECT TO_CHAR(u.created_at, 'YYYY-MM-DD') AS reg_date, COUNT(*) AS count
        FROM users u WHERE u.role != 'admin'{account_filter}
        GROUP BY reg_date ORDER BY reg_date ASC LIMIT 14
    """).fetchall()

    # Child age distribution (genuine parents only)
    age_under_2 = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age < 2.0 AND u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    age_2_to_3  = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age >= 2.0 AND c.age < 4.0 AND u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    age_4_to_6  = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age >= 4.0 AND c.age < 7.0 AND u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    age_7_plus  = conn.execute(f"""
        SELECT COUNT(*) AS cnt FROM children c
        JOIN users u ON c.user_id = u.id
        WHERE c.age >= 7.0 AND u.role != 'admin'{account_filter}
    """).fetchone()["cnt"]

    # Assessment timeline (grouped by date)
    assess_rows = conn.execute(f"""
        SELECT TO_CHAR(s.screened_at, 'YYYY-MM-DD') AS assess_date, COUNT(*) AS count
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
        where_clauses.append("(LOWER(u.name) ILIKE %s OR LOWER(u.email) ILIKE %s)")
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
        GROUP BY u.id, u.name, u.email, u.role, u.account_type, u.created_at
        ORDER BY u.created_at DESC
    """
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_parent_details_admin(parent_id: int):
    """Return complete parent dossier with associated children and assessment history."""
    conn = get_connection()
    user_row = conn.execute(
        "SELECT id, name, email, role, account_type, created_at FROM users WHERE id = %s", (parent_id,)
    ).fetchone()
    if not user_row:
        conn.close()
        return None

    children = conn.execute("""
        SELECT c.*, COUNT(s.id) AS screening_count
        FROM children c
        LEFT JOIN screenings s ON c.id = s.child_id
        WHERE c.user_id = %s
        GROUP BY c.id, c.user_id, c.name, c.age, c.gender, c.dob, c.notes, c.created_at
        ORDER BY c.created_at DESC
    """, (parent_id,)).fetchall()

    screenings = conn.execute("""
        SELECT s.id, s.screened_at, s.prediction, s.probability_normal, s.probability_delayed,
               s.screening_score, c.name AS child_name, c.id AS child_id
        FROM screenings s
        JOIN children c ON s.child_id = c.id
        WHERE s.user_id = %s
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
        sql += " AND (LOWER(c.name) ILIKE %s OR CAST(c.id AS TEXT) = %s)"
        params.extend([q, search_query.strip()])
    if min_age is not None:
        try:
            sql += " AND c.age >= %s"
            params.append(float(min_age))
        except (ValueError, TypeError):
            pass
    if max_age is not None:
        try:
            sql += " AND c.age <= %s"
            params.append(float(max_age))
        except (ValueError, TypeError):
            pass
    if gender and gender.strip() in ["Male", "Female"]:
        sql += " AND c.gender = %s"
        params.append(gender.strip())

    sql += " GROUP BY c.id, c.name, c.age, c.gender, c.dob, c.notes, c.created_at, u.id, u.name, u.email, u.account_type ORDER BY c.created_at DESC"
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
        WHERE c.id = %s
    """, (child_id,)).fetchone()
    if not child_row:
        conn.close()
        return None

    screenings = conn.execute("""
        SELECT * FROM screenings
        WHERE child_id = %s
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
        sql += " AND (LOWER(c.name) ILIKE %s OR LOWER(u.name) ILIKE %s OR LOWER(u.email) ILIKE %s OR CAST(s.id AS TEXT) = %s)"
        params.extend([pattern, pattern, pattern, search_query.strip()])
    if status_filter and status_filter.strip() in ["Normal", "Delayed"]:
        sql += " AND s.prediction = %s"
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
        WHERE s.id = %s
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
        cur.execute("DELETE FROM recommendations WHERE assessment_id = %s", (assessment_id,))
        for r in recommendations:
            cur.execute("""
                INSERT INTO recommendations (
                    child_id, assessment_id, therapy_category, recommendation_reason,
                    developmental_domain, recommendation_rank, expected_goals,
                    professional_to_consult, suggested_next_steps, professional_review_status
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
            WHERE assessment_id = %s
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
            "UPDATE recommendations SET professional_review_status = %s WHERE recommendation_id = %s",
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
            "SELECT * FROM screening_drafts WHERE user_id = %s AND child_id = %s",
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
            ) VALUES (%s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT(user_id, child_id) DO UPDATE SET
                current_step = EXCLUDED.current_step,
                highest_unlocked_step = EXCLUDED.highest_unlocked_step,
                completed_steps = EXCLUDED.completed_steps,
                responses_json = EXCLUDED.responses_json,
                updated_at = NOW()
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
            "DELETE FROM screening_drafts WHERE user_id = %s AND child_id = %s",
            (user_id, child_id)
        )
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────
# Doctor operations
# ─────────────────────────────────────────────────
def _sync_doctor_days(conn, doctor_id: int, days_list: list) -> None:
    """Replace normalized available days for a doctor."""
    conn.execute("DELETE FROM doctor_available_days WHERE doctor_id = %s", (int(doctor_id),))
    for day in days_list:
        clean_day = day.strip()
        if clean_day:
            conn.execute(
                """INSERT INTO doctor_available_days (doctor_id, day_of_week)
                   VALUES (%s, %s) ON CONFLICT (doctor_id, day_of_week) DO NOTHING""",
                (int(doctor_id), clean_day),
            )


def get_all_doctors() -> list:
    """Return all registered doctors ordered by doctor_id, including normalized days."""
    conn = get_connection()
    try:
        rows = conn.execute("SELECT * FROM doctors ORDER BY doctor_id ASC").fetchall()
        doctors = [dict(r) for r in rows]
        day_rows = conn.execute(
            "SELECT doctor_id, day_of_week FROM doctor_available_days ORDER BY id ASC"
        ).fetchall()
        days_map = {}
        for dr in day_rows:
            days_map.setdefault(dr["doctor_id"], []).append(dr["day_of_week"])
        for d in doctors:
            did = d["doctor_id"]
            if did in days_map and days_map[did]:
                d["days_list"] = days_map[did]
                d["available_days"] = ", ".join(days_map[did])
            else:
                d["days_list"] = [
                    x.strip() for x in (d.get("available_days") or "").split(",") if x.strip()
                ]
        return doctors
    finally:
        conn.close()


def get_doctor_by_name(name: str):
    """Return a doctor matching doctor_name (case-insensitive), or None."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM doctors WHERE LOWER(TRIM(doctor_name)) = LOWER(TRIM(%s)) LIMIT 1",
            (name,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def find_duplicate_doctor(doctor_name: str, email: str = "", phone: str = "",
                          exclude_doctor_id: int = None):
    """Check for duplicate doctor by email, phone, or doctor_name. Returns (doctor_dict, reason) or (None, None)."""
    conn = get_connection()
    try:
        params_exclude = int(exclude_doctor_id) if exclude_doctor_id else -1
        if email and email.strip():
            row = conn.execute(
                """SELECT * FROM doctors
                   WHERE LOWER(TRIM(email)) = LOWER(TRIM(%s)) AND doctor_id != %s
                   LIMIT 1""",
                (email.strip(), params_exclude),
            ).fetchone()
            if row:
                return dict(row), "matching email address"
        if phone and phone.strip():
            row = conn.execute(
                """SELECT * FROM doctors
                   WHERE TRIM(phone) = TRIM(%s) AND doctor_id != %s
                   LIMIT 1""",
                (phone.strip(), params_exclude),
            ).fetchone()
            if row:
                return dict(row), "matching phone number"
        if doctor_name and doctor_name.strip():
            row = conn.execute(
                """SELECT * FROM doctors
                   WHERE LOWER(TRIM(doctor_name)) = LOWER(TRIM(%s)) AND doctor_id != %s
                   LIMIT 1""",
                (doctor_name.strip(), params_exclude),
            ).fetchone()
            if row:
                return dict(row), "matching doctor name"
        return None, None
    finally:
        conn.close()


def add_doctor(doctor_name: str, speciality: str, email: str = "", phone: str = "",
               available_days: str = "", available_time: str = "",
               days_list: list = None, approval_status: str = "Pending") -> int:
    """Insert a new doctor and normalized available days. Returns new doctor_id."""
    if days_list is None:
        days_list = [x.strip() for x in (available_days or "").split(",") if x.strip()]
    days_str = ", ".join(days_list) if days_list else available_days
    conn = get_connection()
    try:
        cur = conn.execute(
            """INSERT INTO doctors
               (doctor_name, speciality, email, phone, available_days, available_time, approval_status)
               VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING doctor_id""",
            (doctor_name, speciality, email, phone, days_str, available_time, approval_status),
        )
        doc_id = cur.fetchone()["doctor_id"]
        _sync_doctor_days(conn, doc_id, days_list)
        conn.commit()
        return doc_id
    finally:
        conn.close()


def update_doctor(doctor_id: int, doctor_name: str, speciality: str, email: str = "", phone: str = "",
                  available_days: str = "", available_time: str = "", days_list: list = None) -> None:
    """Update an existing doctor record and normalized available days."""
    if days_list is None:
        days_list = [x.strip() for x in (available_days or "").split(",") if x.strip()]
    days_str = ", ".join(days_list) if days_list else available_days
    conn = get_connection()
    try:
        conn.execute(
            """UPDATE doctors
               SET doctor_name=%s, speciality=%s, email=%s, phone=%s,
                   available_days=%s, available_time=%s, updated_at=NOW()
               WHERE doctor_id=%s""",
            (doctor_name, speciality, email, phone, days_str, available_time, int(doctor_id)),
        )
        _sync_doctor_days(conn, int(doctor_id), days_list)
        conn.commit()
    finally:
        conn.close()


def update_doctor_approval_status(doctor_id: int, approval_status: str) -> None:
    """Update a doctor's admin approval status ('Pending', 'Approved', or 'Rejected')."""
    if approval_status not in ("Pending", "Approved", "Rejected"):
        raise ValueError(f"Invalid approval status: {approval_status}")
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE doctors SET approval_status=%s, updated_at=NOW() WHERE doctor_id=%s",
            (approval_status, int(doctor_id)),
        )
        conn.commit()
    finally:
        conn.close()


def delete_doctor(doctor_id: int) -> None:
    """Delete a doctor record by doctor_id."""
    conn = get_connection()
    try:
        conn.execute("DELETE FROM doctors WHERE doctor_id = %s", (int(doctor_id),))
        conn.commit()
    finally:
        conn.close()


# ─────────────────────────────────────────────────
# Password Reset OTP Operations
# ─────────────────────────────────────────────────
def _hash_reset_secret(secret_val: str) -> str:
    """Return SHA-256 hex digest for OTP / reset token storage."""
    return hashlib.sha256(secret_val.encode("utf-8")).hexdigest()


def cleanup_expired_password_resets() -> None:
    """Delete expired or already-used password reset records."""
    conn = get_connection()
    try:
        conn.execute("DELETE FROM password_reset_otps WHERE expires_at < NOW() OR used = TRUE")
        conn.commit()
    finally:
        conn.close()


def create_password_reset_otp(user_id: int, otp_plain: str, reset_token_plain: str, ttl_minutes: int = 10) -> None:
    """Store a time-limited, single-use hashed OTP and reset token for user_id."""
    conn = get_connection()
    try:
        conn.execute(
            "DELETE FROM password_reset_otps WHERE expires_at < NOW() OR used = TRUE OR user_id = %s",
            (int(user_id),),
        )
        conn.execute(
            """INSERT INTO password_reset_otps (user_id, otp_hash, reset_token_hash, expires_at)
               VALUES (%s, %s, %s, NOW() + (%s || ' minutes')::INTERVAL)""",
            (int(user_id), _hash_reset_secret(otp_plain), _hash_reset_secret(reset_token_plain), str(int(ttl_minutes))),
        )
        conn.commit()
    finally:
        conn.close()


def verify_password_reset_otp(email: str, otp_plain: str, reset_token_plain: str = None):
    """
    Verify OTP for the given email. Enforces expiry, single-use, and max attempts.
    Returns (True, user_id) on success, or (False, reason_message) on failure.
    """
    user = get_user_by_email(email)
    if not user:
        return False, "Invalid or expired verification code."

    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT * FROM password_reset_otps
               WHERE user_id = %s AND used = FALSE
               ORDER BY created_at DESC LIMIT 1""",
            (user["id"],),
        ).fetchone()
        if not row:
            return False, "Invalid or expired verification code."

        rec = dict(row)
        now_row = conn.execute("SELECT NOW() AS now_ts").fetchone()
        now_ts = now_row["now_ts"]
        if rec["expires_at"] < now_ts:
            conn.execute("UPDATE password_reset_otps SET used = TRUE WHERE id = %s", (rec["id"],))
            conn.commit()
            return False, "Verification code has expired. Please request a new one."

        if rec["attempts"] >= rec["max_attempts"]:
            conn.execute("UPDATE password_reset_otps SET used = TRUE WHERE id = %s", (rec["id"],))
            conn.commit()
            return False, "Too many incorrect attempts. Please request a new verification code."

        if _hash_reset_secret(otp_plain.strip()) != rec["otp_hash"]:
            conn.execute("UPDATE password_reset_otps SET attempts = attempts + 1 WHERE id = %s", (rec["id"],))
            conn.commit()
            return False, "Incorrect verification code."

        if reset_token_plain:
            conn.execute(
                "UPDATE password_reset_otps SET reset_token_hash = %s WHERE id = %s",
                (_hash_reset_secret(reset_token_plain), rec["id"]),
            )
            conn.commit()

        return True, user["id"]
    finally:
        conn.close()


def update_user_password(user_id: int, new_password: str) -> None:
    """Hash new_password with hash_password() and update existing user's password_hash."""
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE users SET password_hash = %s WHERE id = %s",
            (hash_password(new_password), int(user_id)),
        )
        conn.commit()
    finally:
        conn.close()


def consume_password_reset_and_update_password(user_id: int, reset_token_plain: str, new_password: str) -> bool:
    """
    Validate unused, unexpired reset_token for user_id, hash new_password with hash_password(),
    update existing users.password_hash, and mark the reset record as used.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT * FROM password_reset_otps
               WHERE user_id = %s AND reset_token_hash = %s AND used = FALSE AND expires_at >= NOW()
               ORDER BY created_at DESC LIMIT 1""",
            (int(user_id), _hash_reset_secret(reset_token_plain)),
        ).fetchone()
        if not row:
            return False

        new_hash = hash_password(new_password)
        conn.execute("UPDATE users SET password_hash = %s WHERE id = %s", (new_hash, int(user_id)))
        conn.execute("UPDATE password_reset_otps SET used = TRUE WHERE id = %s", (row["id"],))
        conn.commit()
        return True
    finally:
        conn.close()


# ─────────────────────────────────────────────────
# Child Account Deletion Requests (Admin Approval)
# ─────────────────────────────────────────────────
def create_child_deletion_request(child_id: int, parent_id: int):
    """Create a Pending deletion request for a child owned by parent_id."""
    child = get_child_by_id(int(child_id), int(parent_id))
    if not child:
        return False, "Child profile not found or access denied."

    conn = get_connection()
    try:
        existing = conn.execute(
            """SELECT request_id FROM child_deletion_requests
               WHERE child_id = %s AND request_status = 'Pending' LIMIT 1""",
            (int(child_id),),
        ).fetchone()
        if existing:
            return False, "A deletion request for this child is already pending admin approval."

        cur = conn.execute(
            """INSERT INTO child_deletion_requests (child_id, child_name, parent_id, request_status)
               VALUES (%s, %s, %s, 'Pending') RETURNING request_id""",
            (int(child_id), child["name"], int(parent_id)),
        )
        req_id = cur.fetchone()["request_id"]
        conn.commit()
        return True, req_id
    except psycopg.errors.UniqueViolation:
        conn.rollback()
        return False, "A deletion request for this child is already pending admin approval."
    finally:
        conn.close()


def cancel_child_deletion_request(request_id: int, parent_id: int) -> bool:
    """Allow the owning parent to cancel a Pending deletion request."""
    conn = get_connection()
    try:
        cur = conn.execute(
            """DELETE FROM child_deletion_requests
               WHERE request_id = %s AND parent_id = %s AND request_status = 'Pending'""",
            (int(request_id), int(parent_id)),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_latest_deletion_request_for_child(child_id: int, parent_id: int):
    """Return the latest deletion request dict for child_id owned by parent_id, or None."""
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT * FROM child_deletion_requests
               WHERE child_id = %s AND parent_id = %s
               ORDER BY requested_at DESC LIMIT 1""",
            (int(child_id), int(parent_id)),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_child_deletion_requests_for_parent(parent_id: int) -> list:
    """Return all deletion requests submitted by parent_id."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT * FROM child_deletion_requests
               WHERE parent_id = %s
               ORDER BY requested_at DESC""",
            (int(parent_id),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_all_child_deletion_requests_admin() -> list:
    """Return all child deletion requests with parent and admin reviewer details."""
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT r.*,
                   u.name AS parent_name,
                   u.email AS parent_email,
                   a.username AS reviewed_by_username
            FROM child_deletion_requests r
            JOIN users u ON r.parent_id = u.id
            LEFT JOIN admins a ON r.reviewed_by = a.admin_id
            ORDER BY CASE WHEN r.request_status = 'Pending' THEN 0 ELSE 1 END,
                     r.requested_at DESC
        """).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def approve_child_deletion_request(request_id: int, admin_id: int):
    """
    Transactionally approve a Pending child deletion request:
    verify status is Pending, mark Approved with admin_id & timestamp, and delete the child
    (cascading screenings/recommendations/drafts per FK constraints).
    """
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM child_deletion_requests WHERE request_id = %s FOR UPDATE",
            (int(request_id),),
        ).fetchone()
        if not row:
            return False, "Deletion request not found."
        req = dict(row)
        if req["request_status"] != "Pending":
            return False, f"Request has already been {req['request_status'].lower()}."

        conn.execute(
            """UPDATE child_deletion_requests
               SET request_status = 'Approved', reviewed_at = NOW(), reviewed_by = %s
               WHERE request_id = %s""",
            (int(admin_id), int(request_id)),
        )
        if req["child_id"] is not None:
            conn.execute(
                "DELETE FROM children WHERE id = %s AND user_id = %s",
                (int(req["child_id"]), int(req["parent_id"])),
            )
        conn.commit()
        return True, f"Deletion request for '{req['child_name']}' approved and child profile removed."
    except Exception as exc:
        conn.rollback()
        return False, f"Failed to approve deletion request: {exc}"
    finally:
        conn.close()


def reject_child_deletion_request(request_id: int, admin_id: int, rejection_reason: str = ""):
    """Reject a Pending child deletion request while preserving the child profile and records."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM child_deletion_requests WHERE request_id = %s FOR UPDATE",
            (int(request_id),),
        ).fetchone()
        if not row:
            return False, "Deletion request not found."
        req = dict(row)
        if req["request_status"] != "Pending":
            return False, f"Request has already been {req['request_status'].lower()}."

        conn.execute(
            """UPDATE child_deletion_requests
               SET request_status = 'Rejected', reviewed_at = NOW(), reviewed_by = %s, rejection_reason = %s
               WHERE request_id = %s""",
            (int(admin_id), (rejection_reason or "").strip() or None, int(request_id)),
        )
        conn.commit()
        return True, f"Deletion request for '{req['child_name']}' rejected; child profile preserved."
    except Exception as exc:
        conn.rollback()
        return False, f"Failed to reject deletion request: {exc}"
    finally:
        conn.close()


# ─────────────────────────────────────────────────
# Standalone init
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
