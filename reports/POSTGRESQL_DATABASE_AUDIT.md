# PostgreSQL Database Integration — Phase 1 Audit Report

**Project:** Explainable AI for Child Development Prediction  
**Audit Date:** 2026-11-26  
**Phase:** 1 — Inspect Only (no code or data changes made)  
**Status:** ✅ Audit Complete — Awaiting Approval for Phase 2

---

## 1. Project Overview

| Property | Value |
|---|---|
| Framework | Flask 3.1.3 |
| Current Database | SQLite 3 |
| DB File Location | `f:\Help by Praveen\Child_Development_AI\database\child_development.db` |
| Database Access Layer | **Raw `sqlite3` module** (no ORM — custom `database/database.py`) |
| Password Hashing | SHA-256 with random salt (`secrets.token_hex(16)`) |
| ML Model | Random Forest (joblib pkl) — untouched |
| SHAP | `shap` library — untouched |

---

## 2. Database File

| Property | Detail |
|---|---|
| **File** | `database/child_development.db` |
| **Path** | `f:\Help by Praveen\Child_Development_AI\database\child_development.db` |
| **Configured in** | `config.py` → `Config.DATABASE_PATH` |
| **Connection code** | `database/database.py` → `get_connection()` function |
| **Connection string** | `sqlite3.connect(DB_PATH)` with `row_factory = sqlite3.Row` and `PRAGMA foreign_keys = ON` |

---

## 3. All Tables — Schema Detail

### 3.1 `users` — Registered Parent Accounts

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | |
| `name` | TEXT | NOT NULL | Display name |
| `email` | TEXT | NOT NULL UNIQUE | Lowercased on insert |
| `password_hash` | TEXT | NOT NULL | `salt:sha256_hex` format |
| `role` | TEXT | DEFAULT `'parent'` | Currently always `'parent'` |
| `account_type` | TEXT | DEFAULT `'genuine'` | `'genuine'` or `'test'` |
| `created_at` | TEXT | DEFAULT `datetime('now','localtime')` | String timestamp |

**Indexes:** `idx_users_account_type`, UNIQUE on `email`  
**Row counts:** 11 total (3 genuine, 8 test)  
**AUTOINCREMENT seq:** 283 (next id will be 284)

---

### 3.2 `children` — Child Profiles

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | |
| `user_id` | INTEGER | NOT NULL FK → `users(id)` ON DELETE CASCADE | Parent owner |
| `name` | TEXT | NOT NULL | |
| `age` | REAL | NOT NULL | Float years (2.0 – 12.0) |
| `gender` | TEXT | NOT NULL | `'Male'` or `'Female'` |
| `dob` | TEXT | nullable | ISO date string |
| `notes` | TEXT | nullable | Free text |
| `created_at` | TEXT | DEFAULT `datetime('now','localtime')` | |

**Indexes:** `idx_children_user_id`  
**Row counts:** 79 total  
**AUTOINCREMENT seq:** 306

---

### 3.3 `screenings` — Assessment Records (45 columns)

This is the central data table. Each row is one complete 5-section questionnaire submission with ML prediction output.

| Column Group | Columns | Type | Notes |
|---|---|---|---|
| **IDs** | `id`, `child_id`, `user_id` | INTEGER | PKs and FKs |
| **Questionnaire (Section 1)** | `q1`–`q10` | INTEGER | Binary 0 or 1 |
| **Screening score** | `screening_score` | REAL | Sum of q1–q10 |
| **Cognitive scores (Section 2)** | `comprehension_score`, `vocabulary_score`, `listening_skill_score`, `expression_score`, `speech_clarity_score`, `social_interaction_score`, `attention_span_score` | REAL | 1–10 scale |
| **Motor scores (Section 3)** | `coordination_score`, `fine_motor_skills_score`, `hand_eye_coordination_score`, `gross_motor_skills_score`, `muscle_strength_score`, `daily_living_skills_score`, `mobility_score`, `balance_score` | REAL | 1–10 scale |
| **Behavioral scores (Section 4)** | `sensory_processing_score`, `peer_interaction_score`, `group_participation_score`, `cooperation_score`, `behavioral_regulation_score`, `emotional_control_score`, `repetitive_behavior_score` | REAL | 1–10 scale |
| **Demographics (Section 5)** | `family_member_with_pdd`, `previous_screening`, `gender_encoded` | INTEGER | 0 or 1 |
| **Prediction output** | `prediction`, `probability_delayed`, `probability_normal`, `threshold_used` | TEXT/REAL | From Random Forest |
| **SHAP output** | `top_features` | TEXT | JSON string of SHAP contributions |
| **Timestamp** | `screened_at` | TEXT | Localtime datetime string |

**Foreign keys:** `child_id → children(id)` ON DELETE CASCADE; `user_id → users(id)`  
**Indexes:** `idx_screenings_child_id`, `idx_screenings_user_id`, `idx_screenings_prediction`  
**Row counts:** 81 total  
**AUTOINCREMENT seq:** 195

---

### 3.4 `admins` — Administrator Accounts

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `admin_id` | INTEGER | PRIMARY KEY AUTOINCREMENT | Different PK name from users |
| `username` | TEXT | NOT NULL UNIQUE | |
| `password_hash` | TEXT | NOT NULL | Same `salt:sha256` format |
| `role` | TEXT | DEFAULT `'admin'` | |
| `account_type` | TEXT | DEFAULT `'genuine'` | `'genuine'` or `'test'` |
| `created_at` | TEXT | DEFAULT `datetime('now','localtime')` | |

**Indexes:** `idx_admins_username`, UNIQUE on `username`  
**Row counts:** 2 total (1 genuine — username: `admin`)  
**AUTOINCREMENT seq:** 33

---

### 3.5 `recommendations` — Therapy Recommendations

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `recommendation_id` | INTEGER | PRIMARY KEY AUTOINCREMENT | |
| `child_id` | INTEGER | NOT NULL FK → `children(id)` ON DELETE CASCADE | |
| `assessment_id` | INTEGER | NOT NULL FK → `screenings(id)` ON DELETE CASCADE | Links to screening |
| `therapy_category` | TEXT | NOT NULL | e.g., `'Speech Therapy'` |
| `recommendation_reason` | TEXT | NOT NULL | Clinical rationale |
| `developmental_domain` | TEXT | NOT NULL | Domain key string |
| `recommendation_rank` | INTEGER | NOT NULL | Priority rank (1 = highest) |
| `expected_goals` | TEXT | nullable | JSON array string |
| `professional_to_consult` | TEXT | nullable | Still stored in DB (UI-hidden) |
| `suggested_next_steps` | TEXT | nullable | JSON array string |
| `professional_review_status` | TEXT | DEFAULT `'Pending Review'` | Admin review state |
| `created_at` | TEXT | DEFAULT `datetime('now','localtime')` | |

**Indexes:** `idx_recommendations_child_id`, `idx_recommendations_assessment_id`  
**Row counts:** 130 total  
**AUTOINCREMENT seq:** 252

---

### 3.6 `screening_drafts` — Multi-Step Form Progress

| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | |
| `user_id` | INTEGER | NOT NULL FK → `users(id)` ON DELETE CASCADE | |
| `child_id` | INTEGER | NOT NULL FK → `children(id)` ON DELETE CASCADE | |
| `current_step` | INTEGER | NOT NULL DEFAULT 1 | Active wizard step |
| `highest_unlocked_step` | INTEGER | NOT NULL DEFAULT 1 | Max step reached |
| `completed_steps` | TEXT | NOT NULL DEFAULT `'[]'` | JSON int array |
| `responses_json` | TEXT | NOT NULL DEFAULT `'{}'` | All form values as JSON |
| `updated_at` | TEXT | DEFAULT `datetime('now','localtime')` | |

**Unique constraint:** `(user_id, child_id)` — one draft per child per user  
**Row counts:** 1 (1 active draft)  
**AUTOINCREMENT seq:** 438

---

## 4. Entity-Relationship Diagram

```mermaid
erDiagram
    users {
        INTEGER id PK
        TEXT name
        TEXT email
        TEXT password_hash
        TEXT role
        TEXT account_type
        TEXT created_at
    }
    children {
        INTEGER id PK
        INTEGER user_id FK
        TEXT name
        REAL age
        TEXT gender
        TEXT dob
        TEXT notes
        TEXT created_at
    }
    screenings {
        INTEGER id PK
        INTEGER child_id FK
        INTEGER user_id FK
        INTEGER q1_to_q10
        REAL screening_score
        REAL cognitive_scores
        REAL motor_scores
        REAL behavioral_scores
        INTEGER demographics
        TEXT prediction
        REAL probability_delayed
        REAL probability_normal
        REAL threshold_used
        TEXT top_features
        TEXT screened_at
    }
    admins {
        INTEGER admin_id PK
        TEXT username
        TEXT password_hash
        TEXT role
        TEXT account_type
        TEXT created_at
    }
    recommendations {
        INTEGER recommendation_id PK
        INTEGER child_id FK
        INTEGER assessment_id FK
        TEXT therapy_category
        TEXT recommendation_reason
        TEXT developmental_domain
        INTEGER recommendation_rank
        TEXT expected_goals
        TEXT suggested_next_steps
        TEXT professional_review_status
        TEXT created_at
    }
    screening_drafts {
        INTEGER id PK
        INTEGER user_id FK
        INTEGER child_id FK
        INTEGER current_step
        INTEGER highest_unlocked_step
        TEXT completed_steps
        TEXT responses_json
        TEXT updated_at
    }

    users ||--o{ children : "owns"
    users ||--o{ screenings : "submits"
    users ||--o{ screening_drafts : "drafts"
    children ||--o{ screenings : "assessed by"
    children ||--o{ recommendations : "receives"
    children ||--o{ screening_drafts : "has draft"
    screenings ||--o{ recommendations : "generates"
```

---

## 5. Data Access Layer Analysis

### 5.1 Database Module: `database/database.py`

**Type:** Pure raw `sqlite3` — no ORM (not SQLAlchemy, not Django ORM)  
**Pattern:** Each function opens its own connection, executes SQL, commits, closes  
**Parameterization:** All queries use `?` placeholders (safe from SQL injection)

#### All Public Functions

| Function | Purpose | Tables Touched |
|---|---|---|
| `init_db()` | Create all tables + indexes + schema migration | All |
| `get_connection()` | Return sqlite3 connection with row_factory | — |
| `hash_password(password)` | SHA-256 + random salt hashing | — |
| `check_password(password, stored)` | Verify password against hash | — |
| `create_user(name, email, password, role, account_type)` | Register new parent | `users` |
| `get_user_by_email(email)` | Fetch user by email | `users` |
| `get_user_by_id(user_id)` | Fetch user by PK | `users` |
| `authenticate_user(email, password)` | Login verification | `users` |
| `add_child(user_id, name, age, gender, dob, notes)` | Create child profile | `children` |
| `get_children_by_user(user_id)` | List children for user | `children` |
| `get_child_by_id(child_id, user_id)` | Fetch child (optionally verify ownership) | `children` |
| `update_child(child_id, user_id, ...)` | Edit child profile | `children` |
| `delete_child(child_id, user_id)` | Delete child + cascades | `children`, `screenings`, `recommendations`, `screening_drafts` |
| `save_screening(child_id, user_id, data)` | Persist full 45-column screening + prediction | `screenings` |
| `get_screenings_by_child(child_id)` | Screening history for child | `screenings` |
| `get_screening_by_id(screening_id)` | Single screening by PK | `screenings` |
| `get_all_screenings_for_user(user_id)` | All screenings with child info (JOIN) | `screenings`, `children` |
| `get_dashboard_stats(user_id)` | Parent dashboard stats + recent 5 | `children`, `screenings` |
| `create_admin(username, password, role, account_type)` | Create admin account | `admins` |
| `get_admin_by_username(username)` | Fetch admin by username | `admins` |
| `get_admin_by_id(admin_id)` | Fetch admin by PK | `admins` |
| `authenticate_admin(username, password)` | Admin login verification | `admins` |
| `get_admin_dashboard_stats(include_test)` | Platform-wide stats + Chart.js data | `users`, `children`, `screenings` |
| `get_all_parents(search_query, include_test)` | Parent list with counts | `users`, `children`, `screenings` |
| `get_parent_details_admin(parent_id)` | Full parent dossier | `users`, `children`, `screenings` |
| `get_all_children_admin(search, age, gender, include_test)` | Children list with filters | `children`, `users`, `screenings` |
| `get_child_details_admin(child_id)` | Child + parent + screenings | `children`, `users`, `screenings` |
| `get_all_assessments_admin(search, status, include_test)` | Assessment list with filters | `screenings`, `children`, `users` |
| `get_assessment_details_admin(screening_id)` | Full assessment dossier | `screenings`, `children`, `users` |
| `save_recommendations(child_id, assessment_id, recs)` | Upsert therapy recs (delete + re-insert) | `recommendations` |
| `get_recommendations_by_assessment(assessment_id)` | Recs for one assessment | `recommendations` |
| `get_all_recommendations_admin(include_test)` | All recs across platform | `recommendations`, `children`, `users`, `screenings` |
| `update_recommendation_review_status(rec_id, status)` | Admin approves/rejects rec | `recommendations` |
| `get_screening_draft(user_id, child_id)` | Retrieve draft state | `screening_drafts` |
| `upsert_screening_draft(user_id, child_id, ...)` | Save/update draft (INSERT OR UPDATE) | `screening_drafts` |
| `delete_screening_draft(user_id, child_id)` | Remove draft after final submission | `screening_drafts` |

---

### 5.2 How Each Feature Saves Data

| Feature | Route(s) in `app.py` | DB Function Called | Tables Written |
|---|---|---|---|
| **Registration** | `POST /register` | `create_user()` | `users` |
| **Login** | `POST /login` | `authenticate_user()` | — (read only) |
| **Admin Login** | `POST /admin/login` | `authenticate_admin()` | — (read only) |
| **Add Child** | `POST /child/add`, `/child-details` | `add_child()` | `children` |
| **Edit Child** | `POST /child/<id>/edit` | `update_child()` | `children` |
| **Delete Child** | `POST /child/<id>/delete` | `delete_child()` | `children` (cascades) |
| **Questionnaire step save** | `POST /questionnaire/<id>/step/<step>` | `upsert_screening_draft()` | `screening_drafts` |
| **Final submission + predict** | Step 5 submit / `POST /predict` | `save_screening()` → `save_recommendations()` → `delete_screening_draft()` | `screenings`, `recommendations`, `screening_drafts` |
| **View result** | `GET /result/<id>` | `get_screening_by_id()`, `get_recommendations_by_assessment()` | — (read only, may insert recs) |
| **Therapy portal** | `GET /therapy-recommendations/<id>` | `get_recommendations_by_assessment()` | — (read only, may insert recs) |
| **Report / PDF** | `GET /report/<id>` | `get_screening_by_id()`, `get_recommendations_by_assessment()` | — (read only) |
| **Admin update rec status** | `POST /admin/recommendations/<id>/status` | `update_recommendation_review_status()` | `recommendations` |

---

## 6. Data Volume Summary

| Table | Total Rows | Genuine Rows | Test/Automated Rows | AUTOINCREMENT Seq |
|---|---|---|---|---|
| `users` | 11 | **3** | 8 | 283 |
| `children` | 79 | **5** | 74 | 306 |
| `screenings` | 81 | **10** | 71 | 195 |
| `admins` | 2 | **1** | 1 | 33 |
| `recommendations` | 130 | ~20 (estimated) | ~110 | 252 |
| `screening_drafts` | 1 | 1 | 0 | 438 |

> **Note:** All rows will be migrated to PostgreSQL. AUTOINCREMENT sequences will be reset to match the current max IDs to prevent collisions.

---

## 7. SQLite-Specific Patterns That Need PostgreSQL Adaptation

| SQLite Pattern | PostgreSQL Equivalent | Location in Code |
|---|---|---|
| `INTEGER PRIMARY KEY AUTOINCREMENT` | `SERIAL` or `BIGSERIAL` or `GENERATED ALWAYS AS IDENTITY` | All tables |
| `datetime('now','localtime')` | `NOW()` or `CURRENT_TIMESTAMP` | All `created_at`/`screened_at`/`updated_at` defaults |
| `?` placeholders | `%s` placeholders (psycopg3 uses `%s`) | Every SQL query in `database.py` |
| `ON CONFLICT(user_id, child_id) DO UPDATE` (UPSERT) | `ON CONFLICT(user_id, child_id) DO UPDATE SET ...` — same syntax in PostgreSQL 9.5+ ✅ | `upsert_screening_draft()` |
| `PRAGMA foreign_keys = ON` | Enabled by default in PostgreSQL ✅ | `get_connection()` |
| `PRAGMA table_info(t)` | `information_schema.columns` | `init_db()` migration check |
| `LIKE` case-insensitive | Use `ILIKE` in PostgreSQL | Search queries in admin functions |
| `substr(col, 1, 10)` | `SUBSTRING(col FROM 1 FOR 10)` or `LEFT(col, 10)` | Date grouping in `get_admin_dashboard_stats()` |
| `CAST(col AS TEXT)` | `CAST(col AS TEXT)` — same ✅ | Admin search queries |
| `sqlite3.IntegrityError` | `psycopg.errors.UniqueViolation` | `create_user()`, `create_admin()` |

---

## 8. Environment & Configuration

| Property | Current State |
|---|---|
| `.env` file | **Does not exist** — no .env file present |
| `SECRET_KEY` | Hardcoded fallback in `config.py` (should move to .env) |
| `DATABASE_PATH` | Hardcoded path in `config.py` |
| PostgreSQL credentials | **Not configured yet** |
| `requirements.txt` | Missing `psycopg`, `Flask-SQLAlchemy`, `Flask-Migrate` (all three just installed) |
| DB driver installed | `psycopg[binary]` 3.3.9 ✅ |
| Flask-SQLAlchemy installed | 3.1.1 ✅ |
| Flask-Migrate installed | 4.1.0 ✅ |

> **Note:** The project does NOT use Flask-SQLAlchemy or Flask-Migrate anywhere yet. The existing `database/database.py` uses raw `sqlite3`. Phases 2–4 will switch it to raw `psycopg` to avoid rewriting every query while maintaining the same function signatures.

---

## 9. Proposed Migration Strategy (for Phases 2–4 approval)

### Approach Recommended: **psycopg3 raw driver — drop-in replacement**

**Why not Flask-SQLAlchemy ORM?**  
The entire data access layer is 1,023 lines of custom raw SQL functions with 35 public functions. Converting to ORM would require rewriting every query and all templates that consume `dict` row results. That is unnecessary risk.

**Recommended approach:**
- Replace `sqlite3` with `psycopg` (psycopg3) in `database/database.py` only
- Adapt placeholders (`?` → `%s`)
- Adapt timestamp defaults (`datetime('now','localtime')` → `NOW()`)
- Adapt `LIKE` → `ILIKE` for case-insensitive admin searches
- Adapt `IntegrityError` import
- Store connection string in a `.env` file
- Keep all 35 function signatures 100% identical — `app.py` and all templates require zero changes

**Flask-SQLAlchemy and Flask-Migrate are installed** and will be available for future use if needed but are not required for this migration.

---

## 10. PostgreSQL Connection Plan

**Target database:** `child_development_db` (as specified by user)  
**Target host:** `localhost` (local Windows PostgreSQL installation)  
**Default port:** `5432`

Credentials will be stored in:
```
f:\Help by Praveen\Child_Development_AI\.env
```

**`.env` structure (no passwords shown here):**
```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=child_development_db
DB_USER=<your_postgres_username>
DB_PASSWORD=<your_postgres_password>
SECRET_KEY=<your_flask_secret_key>
```

`.env` will be added to `.gitignore`.

---

## 11. Files That Will Be Changed in Phases 2–4

| File | Change | Phase |
|---|---|---|
| `database/database.py` | Switch from `sqlite3` to `psycopg`, adapt SQL syntax | 4 |
| `config.py` | Add `DATABASE_URL` from env, keep `DATABASE_PATH` for SQLite backup | 4 |
| `.env` *(new file)* | Postgres credentials and SECRET_KEY | 2 |
| `.gitignore` *(new or updated)* | Add `.env`, backup db | 2 |
| `requirements.txt` | Add `psycopg[binary]`, `python-dotenv` | 4 |

**Files that will NOT be changed:**
- `app.py` — all 35 function calls remain identical
- All templates (`templates/`) — zero changes
- All models (`models/`) — Random Forest, predict.py untouched
- SHAP (`explainability/`) — untouched
- Tests (`tests/`) — only DB connection switches; test logic unchanged
- `static/` — untouched
- Original SQLite file — preserved, never deleted

---

## 12. Rollback Plan

If PostgreSQL migration fails at any stage:

1. `.env` → switch `DB_BACKEND=sqlite`  
2. `database/database.py` → revert to SQLite version (original preserved at `backups/database_sqlite_backup.py`)  
3. Original SQLite database at `database/child_development.db` is never deleted  
4. Flask server restart restores full functionality from SQLite

---

## 13. Pre-Migration Checklist (Needs User Input)

Before Phase 2 begins, please confirm:

| Item | Status |
|---|---|
| PostgreSQL installed on Windows | ✅ Confirmed by user |
| Database name `child_development_db` exists (or should be created) | ❓ Please confirm |
| PostgreSQL username | ❓ Please provide (will store in `.env` only) |
| PostgreSQL password | ❓ Please provide (will store in `.env` only) |
| PostgreSQL port | Assumed `5432` — confirm if different |
| `child_development_db` database already created? | ❓ Or should we create it? |
| Migrate ALL rows (genuine + test) or only genuine rows? | ❓ **Recommended: migrate ALL** (test accounts do not hurt PostgreSQL) |

---

## 14. Summary

| Aspect | Finding |
|---|---|
| DB technology | SQLite 3, raw `sqlite3` module, 35 custom functions |
| Total tables | 6 application tables + `sqlite_sequence` |
| Total rows to migrate | ~304 rows across 6 tables |
| Genuine production records | 3 users, 1 admin, 5 children, 10 screenings, ~20 recommendations, 1 draft |
| Migration complexity | **Low-Medium** — same SQL, adapter-level changes only |
| Risk to ML model | **Zero** — model files are not in the database |
| Risk to existing UI | **Zero** — all 35 function signatures unchanged |
| Estimated migration time | ~2 hours (Phase 2–4 combined) |

---

*Phase 1 Audit completed. No code or database changes were made. Waiting for your approval to proceed with Phase 2: Backup and PostgreSQL Connection Setup.*
