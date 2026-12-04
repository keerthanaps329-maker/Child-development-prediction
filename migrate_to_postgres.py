"""
migrate_to_postgres.py
======================
One-time migration script: creates PostgreSQL schema matching the existing
SQLite database, copies all rows, resets sequences, and verifies counts.

Usage:  python migrate_to_postgres.py

Requires:
  - .env file with DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
  - psycopg[binary] installed
  - Original SQLite database at database/child_development.db
"""

import os, sys, json, sqlite3

# ------------------------------------------------------------------
# 0. Configuration
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SQLITE_PATH = os.path.join(BASE_DIR, "database", "child_development.db")

# Load .env manually (no dependency on python-dotenv)
env_path = os.path.join(BASE_DIR, ".env")
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

import psycopg

PG_DSN = (
    f"host={os.environ['DB_HOST']} "
    f"port={os.environ['DB_PORT']} "
    f"dbname={os.environ['DB_NAME']} "
    f"user={os.environ['DB_USER']} "
    f"password={os.environ['DB_PASSWORD']}"
)

# ------------------------------------------------------------------
# 1. PostgreSQL Schema (translated from SQLite)
# ------------------------------------------------------------------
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
    created_at      TIMESTAMP DEFAULT NOW()
);
"""

CREATE_SCREENINGS = """
CREATE TABLE IF NOT EXISTS screenings (
    id                          SERIAL PRIMARY KEY,
    child_id                    INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    user_id                     INTEGER NOT NULL REFERENCES users(id),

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

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_children_user_id ON children(user_id);",
    "CREATE INDEX IF NOT EXISTS idx_screenings_child_id ON screenings(child_id);",
    "CREATE INDEX IF NOT EXISTS idx_screenings_user_id ON screenings(user_id);",
    "CREATE INDEX IF NOT EXISTS idx_screenings_prediction ON screenings(prediction);",
    "CREATE INDEX IF NOT EXISTS idx_admins_username ON admins(username);",
    "CREATE INDEX IF NOT EXISTS idx_users_account_type ON users(account_type);",
    "CREATE INDEX IF NOT EXISTS idx_recommendations_assessment_id ON recommendations(assessment_id);",
    "CREATE INDEX IF NOT EXISTS idx_recommendations_child_id ON recommendations(child_id);",
]


def create_schema(pg_conn):
    """Create all tables and indexes in PostgreSQL."""
    cur = pg_conn.cursor()
    for ddl in [CREATE_USERS, CREATE_CHILDREN, CREATE_SCREENINGS,
                CREATE_ADMINS, CREATE_RECOMMENDATIONS, CREATE_SCREENING_DRAFTS]:
        cur.execute(ddl)
    for idx_sql in CREATE_INDEXES:
        cur.execute(idx_sql)
    pg_conn.commit()
    print("  Schema created: 6 tables + 8 indexes")


# ------------------------------------------------------------------
# 2. Data migration helpers
# ------------------------------------------------------------------
def get_sqlite_rows(sqlite_conn, table, columns):
    """Read all rows from an SQLite table as list of tuples."""
    col_list = ", ".join(columns)
    rows = sqlite_conn.execute(f"SELECT {col_list} FROM {table} ORDER BY {columns[0]}").fetchall()
    return [tuple(row) for row in rows]


def insert_pg_rows(pg_conn, table, columns, rows):
    """Bulk insert rows into PostgreSQL."""
    if not rows:
        return 0
    placeholders = ", ".join(["%s"] * len(columns))
    col_list = ", ".join(columns)
    sql = f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
    cur = pg_conn.cursor()
    cur.executemany(sql, rows)
    pg_conn.commit()
    return len(rows)


def reset_sequence(pg_conn, table, pk_col, seq_name):
    """Reset PostgreSQL SERIAL sequence to max(pk) + 1."""
    cur = pg_conn.cursor()
    cur.execute(f"SELECT COALESCE(MAX({pk_col}), 0) FROM {table}")
    max_id = cur.fetchone()[0]
    if max_id > 0:
        cur.execute(f"SELECT setval('{seq_name}', {max_id})")
    pg_conn.commit()
    return max_id


def convert_timestamp(val):
    """Convert SQLite text timestamp to something PostgreSQL accepts."""
    if val is None:
        return None
    # SQLite stores as 'YYYY-MM-DD HH:MM:SS' — PostgreSQL accepts this directly
    return str(val)


# ------------------------------------------------------------------
# 3. Main migration
# ------------------------------------------------------------------
def migrate():
    print("=" * 60)
    print("  SQLite → PostgreSQL Migration")
    print("=" * 60)

    # Connect to both databases
    print("\n[1] Connecting to SQLite:", SQLITE_PATH)
    sqlite_conn = sqlite3.connect(SQLITE_PATH)
    sqlite_conn.row_factory = sqlite3.Row

    print("[2] Connecting to PostgreSQL:", os.environ["DB_NAME"])
    pg_conn = psycopg.connect(PG_DSN)

    # Create schema
    print("\n[3] Creating PostgreSQL schema...")
    create_schema(pg_conn)

    # Migrate each table
    results = {}
    errors = []

    # --- users ---
    print("\n[4] Migrating users...")
    user_cols = ["id", "name", "email", "password_hash", "role", "account_type", "created_at"]
    user_rows = get_sqlite_rows(sqlite_conn, "users", user_cols)

    # Detect orphan user_ids referenced by children/screenings but absent in users table
    sqlite_cur = sqlite_conn.cursor()
    child_uids = set(r[0] for r in sqlite_cur.execute("SELECT DISTINCT user_id FROM children").fetchall())
    screen_uids = set(r[0] for r in sqlite_cur.execute("SELECT DISTINCT user_id FROM screenings").fetchall())
    existing_uids = set(r[0] for r in sqlite_cur.execute("SELECT id FROM users").fetchall())
    orphan_uids = (child_uids | screen_uids) - existing_uids

    if orphan_uids:
        print(f"  Found {len(orphan_uids)} orphan user_ids: {sorted(orphan_uids)}")
        print("  Creating placeholder test users to maintain FK integrity...")
        for uid in sorted(orphan_uids):
            placeholder = (
                uid,
                f"Deleted Test User {uid}",
                f"deleted_test_{uid}@example.com",
                "placeholder:no_login",
                "parent",
                "test",
                "2026-01-01 00:00:00"
            )
            user_rows.append(placeholder)

    inserted = insert_pg_rows(pg_conn, "users", user_cols, user_rows)
    max_id = reset_sequence(pg_conn, "users", "id", "users_id_seq")
    results["users"] = {"sqlite": len(user_rows), "pg": inserted, "seq_reset_to": max_id}
    print(f"  users: {len(user_rows)} rows migrated (incl. {len(orphan_uids)} placeholders), sequence reset to {max_id}")

    # --- children ---
    print("[5] Migrating children...")
    child_cols = ["id", "user_id", "name", "age", "gender", "dob", "notes", "created_at"]
    child_rows = get_sqlite_rows(sqlite_conn, "children", child_cols)
    inserted = insert_pg_rows(pg_conn, "children", child_cols, child_rows)
    max_id = reset_sequence(pg_conn, "children", "id", "children_id_seq")
    results["children"] = {"sqlite": len(child_rows), "pg": inserted, "seq_reset_to": max_id}
    print(f"  children: {len(child_rows)} rows migrated, sequence reset to {max_id}")

    # --- screenings ---
    print("[6] Migrating screenings...")
    screening_cols = [
        "id", "child_id", "user_id",
        "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10",
        "screening_score",
        "comprehension_score", "vocabulary_score", "listening_skill_score",
        "expression_score", "speech_clarity_score", "social_interaction_score",
        "attention_span_score",
        "coordination_score", "fine_motor_skills_score", "hand_eye_coordination_score",
        "gross_motor_skills_score", "muscle_strength_score", "daily_living_skills_score",
        "mobility_score", "balance_score",
        "sensory_processing_score", "peer_interaction_score", "group_participation_score",
        "cooperation_score", "behavioral_regulation_score", "emotional_control_score",
        "repetitive_behavior_score",
        "family_member_with_pdd", "previous_screening", "gender_encoded",
        "prediction", "probability_delayed", "probability_normal",
        "threshold_used", "top_features", "screened_at"
    ]
    screening_rows = get_sqlite_rows(sqlite_conn, "screenings", screening_cols)
    inserted = insert_pg_rows(pg_conn, "screenings", screening_cols, screening_rows)
    max_id = reset_sequence(pg_conn, "screenings", "id", "screenings_id_seq")
    results["screenings"] = {"sqlite": len(screening_rows), "pg": inserted, "seq_reset_to": max_id}
    print(f"  screenings: {len(screening_rows)} rows migrated, sequence reset to {max_id}")

    # --- admins ---
    print("[7] Migrating admins...")
    admin_cols = ["admin_id", "username", "password_hash", "role", "account_type", "created_at"]
    admin_rows = get_sqlite_rows(sqlite_conn, "admins", admin_cols)
    inserted = insert_pg_rows(pg_conn, "admins", admin_cols, admin_rows)
    max_id = reset_sequence(pg_conn, "admins", "admin_id", "admins_admin_id_seq")
    results["admins"] = {"sqlite": len(admin_rows), "pg": inserted, "seq_reset_to": max_id}
    print(f"  admins: {len(admin_rows)} rows migrated, sequence reset to {max_id}")

    # --- recommendations ---
    print("[8] Migrating recommendations...")
    rec_cols = [
        "recommendation_id", "child_id", "assessment_id",
        "therapy_category", "recommendation_reason", "developmental_domain",
        "recommendation_rank", "expected_goals", "professional_to_consult",
        "suggested_next_steps", "professional_review_status", "created_at"
    ]
    rec_rows = get_sqlite_rows(sqlite_conn, "recommendations", rec_cols)
    inserted = insert_pg_rows(pg_conn, "recommendations", rec_cols, rec_rows)
    max_id = reset_sequence(pg_conn, "recommendations", "recommendation_id", "recommendations_recommendation_id_seq")
    results["recommendations"] = {"sqlite": len(rec_rows), "pg": inserted, "seq_reset_to": max_id}
    print(f"  recommendations: {len(rec_rows)} rows migrated, sequence reset to {max_id}")

    # --- screening_drafts ---
    print("[9] Migrating screening_drafts...")
    draft_cols = [
        "id", "user_id", "child_id", "current_step", "highest_unlocked_step",
        "completed_steps", "responses_json", "updated_at"
    ]
    draft_rows = get_sqlite_rows(sqlite_conn, "screening_drafts", draft_cols)
    inserted = insert_pg_rows(pg_conn, "screening_drafts", draft_cols, draft_rows)
    max_id = reset_sequence(pg_conn, "screening_drafts", "id", "screening_drafts_id_seq")
    results["screening_drafts"] = {"sqlite": len(draft_rows), "pg": inserted, "seq_reset_to": max_id}
    print(f"  screening_drafts: {len(draft_rows)} rows migrated, sequence reset to {max_id}")

    # ------------------------------------------------------------------
    # 4. Verification
    # ------------------------------------------------------------------
    print("\n[10] Verifying migration...")
    pg_cur = pg_conn.cursor()
    all_ok = True
    for table, info in results.items():
        pk = "admin_id" if table == "admins" else "recommendation_id" if table == "recommendations" else "id"
        pg_cur.execute(f"SELECT COUNT(*) FROM {table}")
        pg_count = pg_cur.fetchone()[0]
        match = pg_count == info["sqlite"]
        status = "OK" if match else "MISMATCH"
        if not match:
            all_ok = False
            errors.append(f"{table}: SQLite={info['sqlite']}, PG={pg_count}")
        print(f"  {table}: SQLite={info['sqlite']}, PostgreSQL={pg_count} [{status}]")

    # Verify FK relationships
    print("\n[11] Verifying foreign key relationships...")
    # children -> users
    pg_cur.execute("SELECT COUNT(*) FROM children c WHERE NOT EXISTS (SELECT 1 FROM users u WHERE u.id = c.user_id)")
    orphan_children = pg_cur.fetchone()[0]
    print(f"  children with missing user: {orphan_children} {'OK' if orphan_children == 0 else 'PROBLEM'}")

    # screenings -> children
    pg_cur.execute("SELECT COUNT(*) FROM screenings s WHERE NOT EXISTS (SELECT 1 FROM children c WHERE c.id = s.child_id)")
    orphan_screenings = pg_cur.fetchone()[0]
    print(f"  screenings with missing child: {orphan_screenings} {'OK' if orphan_screenings == 0 else 'PROBLEM'}")

    # recommendations -> screenings
    pg_cur.execute("SELECT COUNT(*) FROM recommendations r WHERE NOT EXISTS (SELECT 1 FROM screenings s WHERE s.id = r.assessment_id)")
    orphan_recs = pg_cur.fetchone()[0]
    print(f"  recommendations with missing screening: {orphan_recs} {'OK' if orphan_recs == 0 else 'PROBLEM'}")

    if orphan_children > 0 or orphan_screenings > 0 or orphan_recs > 0:
        all_ok = False

    sqlite_conn.close()
    pg_conn.close()

    # Summary
    print("\n" + "=" * 60)
    if all_ok:
        print("  MIGRATION SUCCESSFUL — All tables and relationships verified")
    else:
        print("  MIGRATION COMPLETED WITH ISSUES:")
        for err in errors:
            print(f"    - {err}")
    print("=" * 60)

    return results, errors


if __name__ == "__main__":
    migrate()
