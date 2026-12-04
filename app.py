"""
app.py
======
Flask Web Application — Explainable AI for Child Development Prediction
MCA Project by Keerthana P S

Routes:
  /                   → Home / Landing page
  /register           → User registration
  /login              → User login
  /logout             → Logout
  /dashboard          → User dashboard (after login)
  /profile            → User profile
  /child/add          → Add a child
  /child/<id>         → View child details & screening history
  /child/<id>/edit    → Edit child profile
  /child/<id>/delete  → Delete child
  /questionnaire/<id> → Screening questionnaire for child <id>
  /result/<id>        → Prediction result page
  /report/<id>        → Download/view PDF report
"""

import os
import re
import sys
import json
import time
import shutil
import secrets
import smtplib
from email.message import EmailMessage
from functools import wraps
from datetime import datetime
from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash, jsonify, send_file)

# Project root on sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from config import Config
from database.database import (
    init_db, authenticate_user, create_user, get_user_by_id, get_user_by_email,
    add_child, get_children_by_user, get_child_by_id, update_child, delete_child,
    save_screening, get_screenings_by_child, get_screening_by_id,
    get_all_screenings_for_user, get_dashboard_stats,
    create_admin, get_admin_by_username, get_admin_by_id, authenticate_admin,
    get_admin_dashboard_stats, get_all_parents, get_parent_details_admin,
    get_all_children_admin, get_child_details_admin,
    get_all_assessments_admin, get_assessment_details_admin,
    save_recommendations, get_recommendations_by_assessment,
    get_all_recommendations_admin, update_recommendation_review_status,
    get_screening_draft, upsert_screening_draft, delete_screening_draft,
    get_all_doctors, get_doctor_by_name, find_duplicate_doctor,
    add_doctor, update_doctor, update_doctor_approval_status, delete_doctor,
    create_password_reset_otp, verify_password_reset_otp,
    consume_password_reset_and_update_password, update_user_password,
    create_child_deletion_request, cancel_child_deletion_request,
    get_latest_deletion_request_for_child, get_child_deletion_requests_for_parent,
    get_all_child_deletion_requests_admin, approve_child_deletion_request,
    reject_child_deletion_request
)
from models.predict import predict_single
from utils.helpers import generate_pdf_report
from utils.developmental_domain_analysis import analyze_child_developmental_domains
from utils.ai_therapy_recommender import generate_ai_therapy_recommendations
from utils.chatbot import process_chatbot_query, get_chatbot_catalog

# ─────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = Config.SECRET_KEY
app.config["TEMPLATES_AUTO_RELOAD"] = True

# Initialise DB on startup
init_db()


# ─────────────────────────────────────────────────
# Auth decorators
# ─────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "admin_id" not in session or session.get("admin_role") != "admin":
            flash("Administrator access required. Please sign in.", "warning")
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)
    return decorated


def current_user():
    """Return current logged-in user dict or None."""
    uid = session.get("user_id")
    return get_user_by_id(uid) if uid else None


def current_admin():
    """Return current logged-in admin dict or None."""
    aid = session.get("admin_id")
    return get_admin_by_id(aid) if aid else None


# ─────────────────────────────────────────────────
# Context processor — inject user & admin into templates
# ─────────────────────────────────────────────────
@app.context_processor
def inject_user():
    user = current_user()
    chatbot_children = []
    chatbot_selected_child = None
    chatbot_history = []
    sidebar_first_child = None
    sidebar_latest_screening_id = None
    if user:
        chatbot_children = get_children_by_user(user["id"])
        if chatbot_children:
            chatbot_selected_child = chatbot_children[0]
            sidebar_first_child = chatbot_children[0]
            try:
                screenings = get_screenings_by_child(sidebar_first_child["id"])
                if screenings:
                    sidebar_latest_screening_id = screenings[0]["id"]
            except Exception:
                pass
        hkey = str(chatbot_selected_child["id"]) if chatbot_selected_child else "default"
        chatbot_history = session.get("chatbot_history", {}).get(hkey, [])
    return {
        "current_user": user,
        "current_admin": current_admin(),
        "chatbot_children": chatbot_children,
        "chatbot_selected_child": chatbot_selected_child,
        "chatbot_history": chatbot_history,
        "sidebar_first_child": sidebar_first_child,
        "sidebar_latest_screening_id": sidebar_latest_screening_id,
    }


# ─────────────────────────────────────────────────
# HOME
# ─────────────────────────────────────────────────
@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return render_template("index.html")


# ─────────────────────────────────────────────────
# AUTH — Register
# ─────────────────────────────────────────────────
@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")

        errors = []
        if not name:
            errors.append("Name is required.")
        if not email or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            errors.append("Please enter a valid email address.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm:
            errors.append("Passwords do not match.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("register.html", form=request.form)

        if get_user_by_email(email):
            flash("An account with this email already exists. Please log in using your existing account.", "warning")
            return render_template("register.html", form=request.form, existing_account=True)

        try:
            user = create_user(name, email, password)
            session["user_id"]   = user["id"]
            session["user_name"] = user["name"]
            flash(f"Welcome, {name}! Account created successfully.", "success")
            return redirect(url_for("dashboard"))
        except ValueError:
            flash("An account with this email already exists. Please log in using your existing account.", "warning")
            return render_template("register.html", form=request.form, existing_account=True)

    return render_template("register.html", form={})


# ─────────────────────────────────────────────────
# AUTH — Login
# ─────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        user = authenticate_user(email, password)
        if user:
            session["user_id"]   = user["id"]
            session["user_name"] = user["name"]
            flash(f"Welcome back, {user['name']}!", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")


# ─────────────────────────────────────────────────
# AUTH — Forgot Password (OTP Verification + Reset)
# ─────────────────────────────────────────────────
_RESET_RATE_LIMIT: dict = {}
_WEAK_PASSWORDS = {"123456", "password", "qwerty", "000000", "111111", "12345678", "abcdef"}


def _check_reset_rate_limit(bucket_key: str, max_calls: int = 5, window_sec: int = 300) -> bool:
    """Sliding-window rate limiter for password reset requests and OTP attempts."""
    now = time.time()
    timestamps = [t for t in _RESET_RATE_LIMIT.get(bucket_key, []) if now - t < window_sec]
    if len(timestamps) >= max_calls:
        _RESET_RATE_LIMIT[bucket_key] = timestamps
        return False
    timestamps.append(now)
    _RESET_RATE_LIMIT[bucket_key] = timestamps
    return True


def _validate_new_password(password: str, confirm: str) -> str:
    """Validate new password strength (consistent with registration policy) and confirmation match."""
    if not password or not password.strip():
        return "New password is required."
    if len(password) < 6:
        return "Password must be at least 6 characters."
    if password.strip().lower() in _WEAK_PASSWORDS:
        return "Please choose a stronger password (avoid common sequences)."
    if password != confirm:
        return "New password and confirm password do not match."
    return ""


def _send_reset_otp_email(to_email: str, otp_code: str) -> bool:
    """Send 6-digit password reset OTP via configured SMTP server."""
    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_pass = os.environ.get("SMTP_PASS", "").strip()
    smtp_from = os.environ.get("SMTP_FROM", smtp_user or "noreply@childgrowthai.local").strip()

    if not smtp_host:
        return False

    msg = EmailMessage()
    msg["Subject"] = "ChildGrowth AI — Password Reset Verification Code"
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(
        f"Hello,\n\n"
        f"Your 6-digit verification code to reset your ChildGrowth AI password is: {otp_code}\n\n"
        f"This code expires in 10 minutes and can only be used once.\n"
        f"If you did not request a password reset, you can safely ignore this email.\n"
    )

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            server.starttls()
            if smtp_user and smtp_pass:
                server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True
    except Exception:
        return False


@app.route("/api/forgot-password/request", methods=["POST"])
def api_forgot_password_request():
    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()

    if not email or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return jsonify({"error": "Please enter a valid email address."}), 400

    client_ip = request.remote_addr or "unknown"
    if not _check_reset_rate_limit(f"req:{client_ip}:{email}", max_calls=5, window_sec=300):
        return jsonify({"error": "Too many reset requests. Please wait a few minutes before trying again."}), 429

    user = get_user_by_email(email)
    if user:
        otp_code = f"{secrets.randbelow(900000) + 100000}"
        temp_token = secrets.token_urlsafe(32)
        create_password_reset_otp(user["id"], otp_code, temp_token, ttl_minutes=10)
        sent = _send_reset_otp_email(email, otp_code)
        if not sent and os.environ.get("SMTP_HOST", "").strip():
            return jsonify({"error": "Unable to deliver verification email right now. Please try again later."}), 502

    # Generic anti-enumeration response
    return jsonify({
        "success": True,
        "message": "If an account is registered with this email, a 6-digit verification code has been sent.",
    })


@app.route("/api/forgot-password/verify-otp", methods=["POST"])
def api_forgot_password_verify_otp():
    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    otp = (payload.get("otp") or "").strip()

    if not email or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return jsonify({"error": "Please enter a valid email address."}), 400
    if not re.fullmatch(r"\d{6}", otp):
        return jsonify({"error": "Please enter the 6-digit verification code."}), 400

    client_ip = request.remote_addr or "unknown"
    if not _check_reset_rate_limit(f"verify:{client_ip}:{email}", max_calls=10, window_sec=300):
        return jsonify({"error": "Too many verification attempts. Please wait and try again."}), 429

    verified_token = secrets.token_urlsafe(32)
    ok, result = verify_password_reset_otp(email, otp, reset_token_plain=verified_token)
    if not ok:
        return jsonify({"error": result}), 400

    session["pwd_reset_user_id"] = result
    session["pwd_reset_token"] = verified_token
    session.modified = True
    return jsonify({
        "verified": True,
        "message": "Identity verified. You may now set your new password.",
    })


@app.route("/api/forgot-password/reset", methods=["POST"])
def api_forgot_password_reset():
    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    new_password = payload.get("new_password") or ""
    confirm_password = payload.get("confirm_password") or ""

    err = _validate_new_password(new_password, confirm_password)
    if err:
        return jsonify({"error": err}), 400

    verified_uid = session.get("pwd_reset_user_id")
    verified_token = session.get("pwd_reset_token")
    if verified_uid and verified_token:
        updated = consume_password_reset_and_update_password(verified_uid, verified_token, new_password)
        if not updated:
            session.pop("pwd_reset_user_id", None)
            session.pop("pwd_reset_token", None)
            return jsonify({"error": "Your reset session has expired or already been used. Please try again."}), 400
    else:
        if not email or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return jsonify({"error": "Please enter a valid registered email address."}), 400
        user = get_user_by_email(email)
        if not user:
            return jsonify({"error": "No registered parent account found with that email address."}), 404
        update_user_password(user["id"], new_password)

    # Invalidate existing session after password change
    session.clear()
    return jsonify({
        "success": True,
        "message": "Your password has been changed successfully. Please log in with your new password.",
    })

# ─────────────────────────────────────────────────
# ADMIN AUTH — Login
# ─────────────────────────────────────────────────


# ─────────────────────────────────────────────────
# AUTH — Logout
# ─────────────────────────────────────────────────
@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ─────────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────────
@app.route("/dashboard")
@login_required
def dashboard():
    uid      = session["user_id"]
    children = get_children_by_user(uid)
    stats    = get_dashboard_stats(uid)
    recent   = get_all_screenings_for_user(uid)[:10]
    deletion_requests = get_child_deletion_requests_for_parent(uid)
    deletion_map = {}
    for dr in deletion_requests:
        cid = dr.get("child_id")
        if cid is not None and cid not in deletion_map:
            deletion_map[cid] = dr
    return render_template("dashboard.html",
                           children=children,
                           stats=stats,
                           recent_screenings=recent,
                           deletion_map=deletion_map)


# ─────────────────────────────────────────────────
# PROFILE
# ─────────────────────────────────────────────────
@app.route("/profile")
@login_required
def profile():
    user = current_user()
    return render_template("profile.html", user=user)


# ─────────────────────────────────────────────────
# CHILD — Add / Details
# ─────────────────────────────────────────────────
@app.route("/child-details", methods=["GET", "POST"])
@app.route("/child/add", methods=["GET", "POST"])
@login_required
def add_child_route():
    if request.method == "POST":
        name   = request.form.get("name", "").strip()
        age    = request.form.get("age", "")
        gender = request.form.get("gender", "")
        dob    = request.form.get("dob", "") or None
        notes  = request.form.get("notes", "") or None

        errors = []
        if not name:   errors.append("Child's name is required.")
        if not gender: errors.append("Gender is required.")
        if not age or str(age).strip() == "":
            errors.append("Age is required.")
            age_f = None
        else:
            age_ok, age_f, age_err = Config.validate_screening_age(age)
            if not age_ok:
                errors.append(age_err)

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("child_details.html", mode="add", form=request.form)

        child_id = add_child(session["user_id"], name, age_f, gender, dob, notes)
        flash(f"Child profile for {name} created.", "success")
        return redirect(url_for("view_child", child_id=child_id))

    return render_template("child_details.html", mode="add", form={})


# ─────────────────────────────────────────────────
# CHILD — View
# ─────────────────────────────────────────────────
@app.route("/child/<int:child_id>")
@login_required
def view_child(child_id):
    child = get_child_by_id(child_id, session["user_id"])
    if not child:
        flash("Child not found.", "danger")
        return redirect(url_for("dashboard"))
    screenings = get_screenings_by_child(child_id)
    deletion_request = get_latest_deletion_request_for_child(child_id, session["user_id"])
    return render_template("child_details.html",
                           mode="view",
                           child=child,
                           screenings=screenings,
                           deletion_request=deletion_request)


# ─────────────────────────────────────────────────
# CHILD — Edit
# ─────────────────────────────────────────────────
@app.route("/child/<int:child_id>/edit", methods=["GET", "POST"])
@login_required
def edit_child(child_id):
    child = get_child_by_id(child_id, session["user_id"])
    if not child:
        flash("Child not found.", "danger")
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name   = request.form.get("name", "").strip()
        age    = request.form.get("age", "")
        gender = request.form.get("gender", "")
        dob    = request.form.get("dob", "") or None
        notes  = request.form.get("notes", "") or None

        errors = []
        if not name:   errors.append("Child's name is required.")
        if not gender: errors.append("Gender is required.")
        if not age or str(age).strip() == "":
            errors.append("Age is required.")
            age_f = None
        else:
            age_ok, age_f, age_err = Config.validate_screening_age(age)
            if not age_ok:
                errors.append(age_err)

        if errors:
            for e in errors:
                flash(e, "danger")
            preview_child = {**child, "name": name or child["name"], "age": age, "gender": gender or child["gender"], "dob": dob, "notes": notes}
            return render_template("child_details.html", mode="edit", child=preview_child, form=request.form)

        update_child(child_id, session["user_id"], name, age_f, gender, dob, notes)
        flash("Child profile updated.", "success")
        return redirect(url_for("view_child", child_id=child_id))

    return render_template("child_details.html", mode="edit", child=child, form=child)


# ─────────────────────────────────────────────────
# CHILD — Account Deletion Request (Admin Approval Required)
# ─────────────────────────────────────────────────
@app.route("/child/<int:child_id>/request-deletion", methods=["POST"])
@app.route("/child/<int:child_id>/delete", methods=["POST"])
@login_required
def delete_child_route(child_id):
    ok, result = create_child_deletion_request(child_id, session["user_id"])
    if ok:
        flash("Your child account deletion request has been submitted and is awaiting admin approval.", "info")
    else:
        flash(result, "warning")
    return redirect(url_for("view_child", child_id=child_id))


@app.route("/child/deletion-request/<int:request_id>/cancel", methods=["POST"])
@login_required
def cancel_child_deletion_route(request_id):
    child_id = request.form.get("child_id")
    if cancel_child_deletion_request(request_id, session["user_id"]):
        flash("Child account deletion request cancelled.", "info")
    else:
        flash("Unable to cancel deletion request.", "warning")
    if child_id:
        try:
            return redirect(url_for("view_child", child_id=int(child_id)))
        except ValueError:
            pass
    return redirect(url_for("dashboard"))


# ─────────────────────────────────────────────────
# 7. QUESTIONNAIRE (5-STEP WIZARD) & 8. PREDICT
# ─────────────────────────────────────────────────
SECTION_META = {
    1: "Behavioral Screening Checklist (Q1–Q10)",
    2: "Cognitive, Speech & Communication (Scale 1–10)",
    3: "Motor Skills & Physical Development (Scale 1–10)",
    4: "Social, Emotional & Sensory Regulation (Scale 1–10)",
    5: "Clinical Background & Decision Setting",
}


def _validate_score_fields(score_items: dict, form_data: dict, cleaned: dict, errors: list):
    """
    Validate scores for numerical questions in Sections 2–4.
    Strictly accepts integer values from 1 to 10.
    Rejects empty, non-integer, and out-of-range inputs.
    """
    for field, (label, _, min_v, max_v, _) in score_items.items():
        raw = form_data.get(field)
        if raw is None or str(raw).strip() == "":
            errors.append(f"Please provide an integer score between {min_v} and {max_v} for {label}.")
            continue
        raw_str = str(raw).strip()
        try:
            val_f = float(raw_str)
            if not val_f.is_integer():
                errors.append(f"{label} must be a whole integer between {min_v} and {max_v}.")
            else:
                val = int(val_f)
                if val < min_v or val > max_v:
                    errors.append(f"{label} must be between {min_v} and {max_v}.")
                else:
                    cleaned[field] = val
        except (ValueError, TypeError):
            errors.append(f"Invalid score for {label}. Must be an integer between {min_v} and {max_v}.")


def _validate_questionnaire_step(step: int, form_data: dict):
    """
    Validate a single questionnaire section (1..5) strictly without inventing missing values.
    Returns (cleaned_dict, errors_list).
    """
    cleaned = {}
    errors = []

    if step == 1:
        for i in range(1, 11):
            key = f"q{i}"
            raw = form_data.get(key)
            if raw not in ("0", "1", 0, 1):
                errors.append(f"Please select Yes (1) or No (0) for Question {i}.")
            else:
                cleaned[key] = int(raw)
    elif step == 2:
        _validate_score_fields(Config.ASSESSMENT_SCORES, form_data, cleaned, errors)
    elif step == 3:
        _validate_score_fields(Config.MOTOR_SCORES, form_data, cleaned, errors)
    elif step == 4:
        _validate_score_fields(Config.BEHAVIORAL_SCORES, form_data, cleaned, errors)
    elif step == 5:
        cleaned["family_member_with_pdd"] = 1 if str(form_data.get("family_member_with_pdd", "0")) == "1" else 0
        cleaned["previous_screening"] = 1 if str(form_data.get("previous_screening", "0")) == "1" else 0
        raw_thresh = form_data.get("threshold")
        if raw_thresh is not None and str(raw_thresh).strip() != "":
            try:
                t_val = float(raw_thresh)
                if t_val not in (0.50, 0.33):
                    errors.append("AI Decision Threshold must be 0.50 or 0.33.")
                else:
                    cleaned["threshold"] = t_val
            except (ValueError, TypeError):
                errors.append("Invalid AI Decision Threshold.")

    return cleaned, errors


@app.route("/questionnaire", methods=["GET"])
@app.route("/questionnaire/<int:child_id>", methods=["GET", "POST"])
@login_required
def questionnaire(child_id=None):
    uid = session["user_id"]
    children = get_children_by_user(uid)
    if not children:
        flash("Please register a child profile before starting the screening questionnaire.", "warning")
        return redirect(url_for("add_child_route"))

    if child_id is None:
        child_id_param = request.args.get("child_id")
        if child_id_param:
            try:
                child_id = int(child_id_param)
            except ValueError:
                child_id = children[0]["id"]
        else:
            child_id = children[0]["id"]

    child = get_child_by_id(child_id, uid)
    if not child:
        flash("Child not found.", "danger")
        return redirect(url_for("dashboard"))

    age_ok, _, age_err = Config.validate_screening_age(child.get("age"))
    if not age_ok:
        flash(age_err, "danger")
        return redirect(url_for("view_child", child_id=child["id"]))

    if request.method == "POST":
        return handle_prediction_submission(child_id, child)

    draft = get_screening_draft(uid, child_id)
    highest_unlocked = max(1, min(5, int(draft.get("highest_unlocked_step", 1))))
    completed_steps = [int(s) for s in draft.get("completed_steps", [])]
    saved_responses = draft.get("responses", {})

    req_step_raw = request.args.get("step")
    if req_step_raw is not None:
        try:
            req_step = int(req_step_raw)
        except ValueError:
            return redirect(url_for("questionnaire", child_id=child_id, step=highest_unlocked))
        if req_step < 1 or req_step > 5:
            return redirect(url_for("questionnaire", child_id=child_id, step=highest_unlocked))
        if req_step > highest_unlocked:
            flash(f"Section {req_step} is locked. Please complete Section {highest_unlocked} first.", "warning")
            return redirect(url_for("questionnaire", child_id=child_id, step=highest_unlocked))
        active_step = req_step
    else:
        active_step = max(1, min(highest_unlocked, int(draft.get("current_step", 1))))

    return render_template(
        "questionnaire.html",
        child=child,
        children=children,
        config=Config,
        default_threshold=Config.DEFAULT_THRESHOLD,
        active_step=active_step,
        highest_unlocked_step=highest_unlocked,
        completed_steps=completed_steps,
        saved_responses=saved_responses,
        section_meta=SECTION_META,
    )


@app.route("/questionnaire/<int:child_id>/step/<int:step>", methods=["GET", "POST"])
@login_required
def questionnaire_step(child_id: int, step: int):
    uid = session["user_id"]
    children = get_children_by_user(uid)
    child = get_child_by_id(child_id, uid)
    if not child:
        flash("Child not found.", "danger")
        return redirect(url_for("dashboard"))

    age_ok, _, age_err = Config.validate_screening_age(child.get("age"))
    if not age_ok:
        flash(age_err, "danger")
        return redirect(url_for("view_child", child_id=child["id"]))

    draft = get_screening_draft(uid, child_id)
    highest_unlocked = max(1, min(5, int(draft.get("highest_unlocked_step", 1))))
    completed_steps = [int(s) for s in draft.get("completed_steps", [])]
    saved_responses = dict(draft.get("responses", {}))

    if step < 1 or step > 5:
        flash("Invalid questionnaire section.", "danger")
        return redirect(url_for("questionnaire", child_id=child_id, step=highest_unlocked))

    if step > highest_unlocked:
        flash(f"Section {step} is locked. Please complete Section {highest_unlocked} first.", "warning")
        return redirect(url_for("questionnaire", child_id=child_id, step=highest_unlocked))

    if request.method == "GET":
        return redirect(url_for("questionnaire", child_id=child_id, step=step))

    action = request.form.get("action", "save_and_continue")

    # Handle Previous Section navigation without forcing incomplete current step validation
    if action == "previous" and step > 1:
        prev_step = step - 1
        upsert_screening_draft(
            uid, child_id,
            current_step=prev_step,
            highest_unlocked_step=highest_unlocked,
            completed_steps=completed_steps,
            responses=saved_responses,
        )
        return redirect(url_for("questionnaire", child_id=child_id, step=prev_step))

    # Validate current section responses
    cleaned, errors = _validate_questionnaire_step(step, request.form)
    if errors:
        for err in errors:
            flash(err, "danger")
        # Preserve entered inputs on validation failure without persisting invalid draft state
        merged_preview = {**saved_responses}
        for k, v in request.form.items():
            if k not in ("action", "csrf_token"):
                merged_preview[k] = v
        return render_template(
            "questionnaire.html",
            child=child,
            children=children,
            config=Config,
            default_threshold=Config.DEFAULT_THRESHOLD,
            active_step=step,
            highest_unlocked_step=highest_unlocked,
            completed_steps=completed_steps,
            saved_responses=merged_preview,
            section_meta=SECTION_META,
        ), 400

    # Detect if an already-completed earlier section was edited -> invalidate subsequent completions
    changed_earlier = False
    if step in completed_steps and step < 5:
        for k, new_val in cleaned.items():
            if k in saved_responses and str(saved_responses[k]) != str(new_val):
                changed_earlier = True
                break

    saved_responses.update(cleaned)

    if changed_earlier:
        new_completed = [s for s in completed_steps if s < step] + [step]
        new_highest = min(5, step + 1)
        flash("Earlier section updated. Please review subsequent sections before final submission.", "info")
    else:
        new_completed = sorted(set(completed_steps + [step]))
        new_highest = max(highest_unlocked, min(5, step + 1))

    if step < 5:
        next_step = step + 1
        upsert_screening_draft(
            uid, child_id,
            current_step=next_step,
            highest_unlocked_step=new_highest,
            completed_steps=new_completed,
            responses=saved_responses,
        )
        return redirect(url_for("questionnaire", child_id=child_id, step=next_step))

    # Step 5: Final submission check — all 5 sections must be completed
    if action == "submit_final":
        if not all(s in new_completed for s in (1, 2, 3, 4, 5)):
            missing = [s for s in (1, 2, 3, 4, 5) if s not in new_completed]
            flash(f"Please complete all 5 sections before submitting. Pending section(s): {missing}.", "warning")
            first_missing = missing[0]
            upsert_screening_draft(
                uid, child_id,
                current_step=first_missing,
                highest_unlocked_step=max(first_missing, new_highest),
                completed_steps=new_completed,
                responses=saved_responses,
            )
            return redirect(url_for("questionnaire", child_id=child_id, step=first_missing))

        # All 5 sections completed: run ML pipeline once and clear draft
        resp = handle_prediction_submission(child_id, child, form_override=saved_responses)
        delete_screening_draft(uid, child_id)
        return resp

    # Save Step 5 without submitting yet
    upsert_screening_draft(
        uid, child_id,
        current_step=5,
        highest_unlocked_step=5,
        completed_steps=new_completed,
        responses=saved_responses,
    )
    return redirect(url_for("questionnaire", child_id=child_id, step=5))


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "GET":
        return redirect(url_for("questionnaire"))

    child_id = request.form.get("child_id")
    if not child_id:
        flash("No child specified for assessment.", "danger")
        return redirect(url_for("questionnaire"))

    child = get_child_by_id(int(child_id), session["user_id"])
    if not child:
        flash("Child profile not found.", "danger")
        return redirect(url_for("dashboard"))

    age_ok, _, age_err = Config.validate_screening_age(child.get("age"))
    if not age_ok:
        flash(age_err, "danger")
        return redirect(url_for("view_child", child_id=int(child_id)))

    # Enforce complete 5-section validation on direct /predict POST
    all_errors = []
    for s in (1, 2, 3, 4):
        _, errs = _validate_questionnaire_step(s, request.form)
        all_errors.extend(errs)
    if all_errors:
        for e in all_errors[:5]:
            flash(e, "danger")
        return redirect(url_for("questionnaire", child_id=int(child_id)))

    return handle_prediction_submission(int(child_id), child)


def handle_prediction_submission(child_id, child, form_override=None):
    age_ok, validated_age, age_err = Config.validate_screening_age(child.get("age") if child else None)
    if not age_ok:
        flash(age_err, "danger")
        return redirect(url_for("view_child", child_id=child_id))

    f = form_override if form_override is not None else request.form

    # ── Collect Q-items (0 or 1) ──
    q_vals = {}
    for i in range(1, 11):
        q_vals[f"q{i}"] = int(f.get(f"q{i}", 0))

    # Auto-calculate screening score
    q_vals["screening_score"] = sum(q_vals.values())

    # ── Assessment scores ──
    assessment = {
        "comprehension_score":       float(f.get("comprehension_score", 5)),
        "vocabulary_score":          float(f.get("vocabulary_score", 5)),
        "listening_skill_score":     float(f.get("listening_skill_score", 5)),
        "expression_score":          float(f.get("expression_score", 5)),
        "speech_clarity_score":      float(f.get("speech_clarity_score", 5)),
        "social_interaction_score":  float(f.get("social_interaction_score", 5)),
        "attention_span_score":      float(f.get("attention_span_score", 5)),
    }

    # ── Motor scores ──
    motor = {
        "coordination_score":           float(f.get("coordination_score", 5)),
        "fine_motor_skills_score":      float(f.get("fine_motor_skills_score", 5)),
        "hand_eye_coordination_score":  float(f.get("hand_eye_coordination_score", 5)),
        "gross_motor_skills_score":     float(f.get("gross_motor_skills_score", 5)),
        "muscle_strength_score":        float(f.get("muscle_strength_score", 5)),
        "daily_living_skills_score":    float(f.get("daily_living_skills_score", 5)),
        "mobility_score":               float(f.get("mobility_score", 5)),
        "balance_score":                float(f.get("balance_score", 5)),
    }

    # ── Behavioral scores ──
    behavioral = {
        "sensory_processing_score":     float(f.get("sensory_processing_score", 5)),
        "peer_interaction_score":       float(f.get("peer_interaction_score", 5)),
        "group_participation_score":    float(f.get("group_participation_score", 5)),
        "cooperation_score":            float(f.get("cooperation_score", 5)),
        "behavioral_regulation_score":  float(f.get("behavioral_regulation_score", 5)),
        "emotional_control_score":      float(f.get("emotional_control_score", 5)),
        "repetitive_behavior_score":    float(f.get("repetitive_behavior_score", 2)),
    }

    # ── Demographic (from child profile + form) ──
    gender_encoded = 1 if child["gender"].lower() == "male" else 0
    demographic = {
        "age":                   validated_age,
        "gender_encoded":        gender_encoded,
        "family_member_with_pdd": int(f.get("family_member_with_pdd", 0)),
        "previous_screening":     int(f.get("previous_screening", 0)),
    }

    # ── Merge all ──
    form_data = {**q_vals, **assessment, **motor, **behavioral, **demographic}

    # ── Predict ──
    threshold = float(f.get("threshold", Config.DEFAULT_THRESHOLD))
    try:
        result_data = predict_single(form_data, threshold=threshold)
    except ValueError as e:
        flash(str(e), "danger")
        return redirect(url_for("view_child", child_id=child_id))

    # ── Save to DB ──
    local_shap_contribs = (
        result_data.get("positive_contributions", []) +
        result_data.get("negative_contributions", [])
    )
    db_data = {**form_data,
               "prediction":          result_data["prediction"],
               "probability_delayed": result_data["probability_delayed"],
               "probability_normal":  result_data["probability_normal"],
               "threshold_used":      threshold,
               "top_features":        json.dumps(local_shap_contribs or result_data["top_features"])}
    screening_id = save_screening(child_id, session["user_id"], db_data)

    # Associate individual SHAP waterfall plot uniquely with this screening_id
    latest_plot = os.path.join(Config.PLOTS_DIR, "individual_shap_latest.png")
    screening_plot = os.path.join(Config.PLOTS_DIR, f"individual_shap_{screening_id}.png")
    if os.path.exists(latest_plot):
        try:
            shutil.copy2(latest_plot, screening_plot)
        except Exception as e:
            print(f"Warning: Failed to copy individual SHAP plot for screening {screening_id}: {e}")

    # ── AI-Based Personalized Therapy Recommendation Generation ──
    try:
        prior_history = get_screenings_by_child(child_id)
        rec_res = generate_ai_therapy_recommendations(
            assessment_data={**form_data, "id": screening_id},
            prediction_result=result_data["prediction"],
            probability_delayed=result_data["probability_delayed"],
            shap_contributions=result_data.get("positive_contributions", []),
            child_age=child["age"],
            assessment_history=prior_history
        )
        save_recommendations(child_id, screening_id, rec_res.get("recommendations", []))
    except Exception as e:
        print(f"Warning: Failed to generate/save therapy recommendations on submission: {e}")

    flash(f"Assessment complete. Predicted Status: {result_data['prediction']}", "success")
    return redirect(url_for("result", screening_id=screening_id))


# ─────────────────────────────────────────────────
# 9. RESULT
# ─────────────────────────────────────────────────
@app.route("/result")
@app.route("/result/<int:screening_id>")
@login_required
def result(screening_id=None):
    if screening_id is None:
        sid = request.args.get("screening_id")
        if sid:
            try:
                screening_id = int(sid)
            except ValueError:
                pass

    if not screening_id:
        flash("Please select a screening result to view.", "info")
        return redirect(url_for("dashboard"))

    screening = get_screening_by_id(screening_id)
    is_admin = session.get("admin_role") == "admin" and "admin_id" in session
    if not screening or (screening["user_id"] != session.get("user_id") and not is_admin):
        flash("Result not found.", "danger")
        return redirect(url_for("dashboard"))

    child = get_child_by_id(screening["child_id"])

    # Parse top_features JSON
    top_features = []
    if screening.get("top_features"):
        try:
            top_features = json.loads(screening["top_features"])
        except Exception:
            pass

    # Retrieve or generate recommendations & domain analysis
    recommendations = get_recommendations_by_assessment(screening_id)
    domain_analysis = analyze_child_developmental_domains(screening)
    if not recommendations:
        age_ok, validated_age, _ = Config.validate_screening_age(child.get("age") if child else None)
        if age_ok:
            try:
                prior_history = get_screenings_by_child(screening["child_id"])
                rec_res = generate_ai_therapy_recommendations(
                    assessment_data=screening,
                    prediction_result=screening.get("prediction"),
                    probability_delayed=screening.get("probability_delayed"),
                    shap_contributions=top_features,
                    child_age=validated_age,
                    assessment_history=prior_history
                )
                recommendations = save_recommendations(screening["child_id"], screening_id, rec_res.get("recommendations", []))
            except Exception as e:
                recommendations = []

    return render_template("result.html",
                           screening=screening,
                           child=child,
                           top_features=top_features,
                           domain_analysis=domain_analysis,
                           recommendations=recommendations)


# ─────────────────────────────────────────────────
# 9.1 THERAPY RECOMMENDATIONS PORTAL
# ─────────────────────────────────────────────────
@app.route("/therapy-recommendations/<int:assessment_id>")
@login_required
def therapy_recommendations(assessment_id: int):
    screening = get_screening_by_id(assessment_id)
    if not screening:
        flash("Assessment record not found.", "danger")
        return redirect(url_for("dashboard"))

    is_admin = session.get("admin_role") == "admin" and "admin_id" in session
    if not is_admin and screening["user_id"] != session.get("user_id"):
        flash("Unauthorized access to assessment recommendations.", "danger")
        return redirect(url_for("dashboard"))

    child = get_child_by_id(screening["child_id"])

    # Parse top_features
    top_features = []
    if screening.get("top_features"):
        try:
            top_features = json.loads(screening["top_features"])
        except Exception:
            pass

    domain_analysis = analyze_child_developmental_domains(screening)
    recommendations = get_recommendations_by_assessment(assessment_id)

    if not recommendations:
        age_ok, validated_age, age_err = Config.validate_screening_age(child.get("age") if child else None)
        if not age_ok:
            flash(age_err, "warning")
        else:
            try:
                prior_history = get_screenings_by_child(screening["child_id"])
                rec_res = generate_ai_therapy_recommendations(
                    assessment_data=screening,
                    prediction_result=screening.get("prediction"),
                    probability_delayed=screening.get("probability_delayed"),
                    shap_contributions=top_features,
                    child_age=validated_age,
                    assessment_history=prior_history
                )
                recommendations = save_recommendations(screening["child_id"], assessment_id, rec_res.get("recommendations", []))
            except Exception as e:
                recommendations = []

    return render_template(
        "therapy_recommendations.html",
        screening=screening,
        child=child,
        domain_analysis=domain_analysis,
        recommendations=recommendations,
        is_admin=is_admin
    )


# ─────────────────────────────────────────────────
# 11. REPORT — PDF download & HTML report
# ─────────────────────────────────────────────────
@app.route("/report")
@app.route("/report/<int:screening_id>")
@login_required
def report(screening_id=None):
    if screening_id is None:
        sid = request.args.get("screening_id")
        if sid:
            try:
                screening_id = int(sid)
            except ValueError:
                pass

    if not screening_id:
        flash("Please select an assessment to view its clinical report.", "info")
        return redirect(url_for("dashboard"))

    screening = get_screening_by_id(screening_id)
    is_admin = session.get("admin_role") == "admin" and "admin_id" in session
    if not screening or (screening["user_id"] != session.get("user_id") and not is_admin):
        flash("Screening not found.", "danger")
        return redirect(url_for("admin_dashboard" if is_admin else "dashboard"))

    child = get_child_by_id(screening["child_id"])
    user  = get_user_by_id(screening["user_id"]) if is_admin else current_user()

    top_features = []
    if screening.get("top_features"):
        try:
            top_features = json.loads(screening["top_features"])
        except Exception:
            pass

    recommendations = get_recommendations_by_assessment(screening_id)
    domain_analysis = analyze_child_developmental_domains(screening)

    # If format=pdf requested
    if request.args.get("format") == "pdf":
        pdf_path = generate_pdf_report(
            screening, child, user, top_features,
            recommendations=recommendations,
            domain_analysis=domain_analysis
        )
        if pdf_path and os.path.exists(pdf_path):
            return send_file(pdf_path, as_attachment=True,
                             download_name=f"screening_report_{child['name'].replace(' ', '_')}_{screening_id}.pdf")

    # Render HTML report
    return render_template("report.html",
                           screening=screening,
                           child=child,
                           user=user,
                           top_features=top_features,
                           domain_analysis=domain_analysis,
                           recommendations=recommendations)


# ─────────────────────────────────────────────────
# 10. ADMINISTRATIVE PORTAL CONTROLLERS
# ─────────────────────────────────────────────────

# Admin Login
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if "admin_id" in session and session.get("admin_role") == "admin":
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Please provide both username and password.", "danger")
            return render_template("admin/login.html", username=username)

        admin = authenticate_admin(username, password)
        if admin:
            session["admin_id"] = admin["admin_id"]
            session["admin_username"] = admin["username"]
            session["admin_role"] = admin["role"]
            flash(f"Welcome, Administrator {admin['username']}!", "success")
            return redirect(url_for("admin_dashboard"))
        else:
            flash("Invalid admin username or password.", "danger")
            return render_template("admin/login.html", username=username)

    return render_template("admin/login.html")


# Admin Logout
@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_id", None)
    session.pop("admin_username", None)
    session.pop("admin_role", None)
    flash("Administrator logged out successfully.", "info")
    return redirect(url_for("admin_login"))

# Admin Executive Dashboard
@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    include_test = request.args.get("include_test") == "1"
    stats = get_admin_dashboard_stats(include_test=include_test)
    return render_template("admin/dashboard.html", stats=stats, include_test=include_test)


# Admin Parent Management
@app.route("/admin/parents")
@admin_required
def admin_parents():
    query = request.args.get("q", "").strip()
    include_test = request.args.get("include_test") == "1"
    parents = get_all_parents(search_query=query if query else None, include_test=include_test)
    return render_template("admin/parents.html", parents=parents, search_query=query, include_test=include_test)


# Admin Parent Detail Dossier
@app.route("/admin/parents/<int:parent_id>")
@admin_required
def admin_parent_detail(parent_id):
    data = get_parent_details_admin(parent_id)
    if not data:
        flash("Parent account not found.", "danger")
        return redirect(url_for("admin_parents"))
    return render_template("admin/parent_detail.html",
                           parent=data["parent"],
                           children=data["children"],
                           screenings=data["screenings"])


# Admin Child Management
@app.route("/admin/children")
@admin_required
def admin_children():
    query = request.args.get("q", "").strip()
    min_age = request.args.get("min_age", "").strip()
    max_age = request.args.get("max_age", "").strip()
    gender = request.args.get("gender", "").strip()
    include_test = request.args.get("include_test") == "1"

    children = get_all_children_admin(
        search_query=query if query else None,
        min_age=min_age if min_age else None,
        max_age=max_age if max_age else None,
        gender=gender if gender else None,
        include_test=include_test
    )
    return render_template("admin/children.html",
                           children=children,
                           search_query=query,
                           min_age=min_age,
                           max_age=max_age,
                           gender=gender,
                           include_test=include_test)


# Admin Child Detail Dossier
@app.route("/admin/children/<int:child_id>")
@admin_required
def admin_child_detail(child_id):
    data = get_child_details_admin(child_id)
    if not data:
        flash("Child profile not found.", "danger")
        return redirect(url_for("admin_children"))
    return render_template("admin/child_detail.html",
                           child=data["child"],
                           screenings=data["screenings"])


# Admin Assessment Records
@app.route("/admin/assessments")
@admin_required
def admin_assessments():
    query = request.args.get("q", "").strip()
    status = request.args.get("status", "").strip()
    include_test = request.args.get("include_test") == "1"
    assessments = get_all_assessments_admin(
        search_query=query if query else None,
        status_filter=status if status else None,
        include_test=include_test
    )
    return render_template("admin/assessments.html",
                           assessments=assessments,
                           search_query=query,
                           status_filter=status,
                           include_test=include_test)


# Admin Prediction & SHAP Deep Inspection
@app.route("/admin/prediction/<int:screening_id>")
@admin_required
def admin_prediction_details(screening_id):
    screening = get_assessment_details_admin(screening_id)
    if not screening:
        flash("Screening assessment record not found.", "danger")
        return redirect(url_for("admin_assessments"))

    child = {
        "id": screening["child_id"],
        "name": screening["child_name"],
        "age": screening["child_age"],
        "gender": screening["child_gender"],
        "dob": screening.get("child_dob"),
        "notes": screening.get("child_notes")
    }
    parent = {
        "id": screening["parent_id"],
        "name": screening["parent_name"],
        "email": screening["parent_email"]
    }

    # Generate or retrieve exact SHAP waterfall plot and positive/negative contributions
    plot_filename = f"screening_{screening_id}_shap_waterfall.png"
    plot_path = os.path.join(Config.PLOTS_DIR, plot_filename)
    positive_contribs = []
    negative_contribs = []

    try:
        # Re-compute local SHAP explanation dynamically using existing trained model without retraining
        res = predict_single(dict(screening),
                             threshold=screening.get("threshold_used", Config.DEFAULT_THRESHOLD),
                             generate_shap=True,
                             screening_id=screening_id)
        individual_plot_url = res.get("individual_plot_url")
        positive_contribs = res.get("positive_contributions", [])
        negative_contribs = res.get("negative_contributions", [])
    except Exception as e:
        individual_plot_url = plot_filename if os.path.exists(plot_path) else None

    return render_template("admin/prediction_details.html",
                           screening=screening,
                           child=child,
                           parent=parent,
                           individual_plot_url=individual_plot_url,
                           positive_contributions=positive_contribs,
                           negative_contributions=negative_contribs)


# Admin Therapy Recommendations Oversight
@app.route("/admin/recommendations")
def admin_recommendations():
    if "admin_id" not in session or session.get("admin_role") != "admin":
        flash("Administrator access required.", "danger")
        return redirect(url_for("admin_login"))

    include_test = request.args.get("include_test") == "1"
    recommendations = get_all_recommendations_admin(include_test=include_test)
    return render_template("admin/recommendations.html",
                           recommendations=recommendations,
                           include_test=include_test)


@app.route("/admin/recommendations/<int:rec_id>/status", methods=["POST"])
def admin_update_recommendation_status(rec_id: int):
    if "admin_id" not in session or session.get("admin_role") != "admin":
        return jsonify({"error": "Unauthorized"}), 403

    status = request.form.get("status", "Approved")
    success = update_recommendation_review_status(rec_id, status)
    if success:
        flash(f"Recommendation #{rec_id} review status updated to '{status}'.", "success")
    else:
        flash("Failed to update status.", "danger")
    return redirect(request.referrer or url_for("admin_recommendations"))


# ─────────────────────────────────────────────────
# API — Model info (JSON)
# ─────────────────────────────────────────────────
@app.route("/api/model-info")
def api_model_info():
    try:
        with open(Config.MODEL_METADATA_PATH) as f:
            meta = json.load(f)
        return jsonify(meta)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/shap-summary")
def api_shap_summary():
    try:
        with open(Config.SHAP_SUMMARY_PATH) as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────
# CHATBOT — Child Development Assistant (Ages 2–12)
# ─────────────────────────────────────────────────
@app.route("/chatbot")
@app.route("/chatbot/<int:child_id>")
@login_required
def chatbot_page(child_id=None):
    uid = session["user_id"]
    children = get_children_by_user(uid)

    selected_child = None
    if children:
        if child_id is not None:
            selected_child = get_child_by_id(child_id, uid)
            if not selected_child:
                flash("Child profile not found or access denied.", "danger")
                return redirect(url_for("chatbot_page"))
        else:
            req_cid = request.args.get("child_id")
            if req_cid:
                try:
                    selected_child = get_child_by_id(int(req_cid), uid)
                except (ValueError, TypeError):
                    selected_child = None
            if not selected_child:
                selected_child = children[0]

    history_map = session.get("chatbot_history", {})
    history_key = str(selected_child["id"]) if selected_child else "default"
    chat_history = history_map.get(history_key, [])

    return render_template(
        "chatbot.html",
        children=children,
        selected_child=selected_child,
        catalog=get_chatbot_catalog(),
        chat_history=chat_history,
    )


@app.route("/api/chatbot/message", methods=["POST"])
def api_chatbot_message():
    if "user_id" not in session:
        return jsonify({"error": "Authentication required."}), 401

    uid = session["user_id"]
    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    raw_child_id = payload.get("child_id")

    child_id = None
    if raw_child_id is not None and str(raw_child_id).strip() != "":
        try:
            child_id = int(raw_child_id)
        except (ValueError, TypeError):
            return jsonify({"error": "Invalid child_id."}), 400

    history_map = dict(session.get("chatbot_history", {}))
    pre_hkey = str(child_id) if child_id is not None else "default"
    recent_history = list(history_map.get(pre_hkey, []))[-6:]
    if not recent_history and child_id is None:
        # Check first child's key if default wasn't populated
        user_children = get_children_by_user(uid)
        if user_children:
            recent_history = list(history_map.get(str(user_children[0]["id"]), []))[-6:]

    try:
        result = process_chatbot_query(uid, child_id, query, conversation_history=recent_history)
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except Exception:
        return jsonify({
            "error": "Unable to process your question right now. Please try again."
        }), 500

    timestamp = datetime.now().strftime("%I:%M %p").lstrip("0")
    result["timestamp"] = timestamp

    # Persist conversation history in active session
    history_map = dict(session.get("chatbot_history", {}))
    hkey = str(result.get("child_id") or "default")
    msgs = list(history_map.get(hkey, []))
    msgs.append({"role": "user", "text": query, "timestamp": timestamp})
    msgs.append({
        "role": "assistant",
        "text": result["reply"],
        "layer": result["layer"],
        "relevant_sections": result.get("relevant_sections", []),
        "timestamp": timestamp,
    })
    history_map[hkey] = msgs[-30:]
    session["chatbot_history"] = history_map
    session.modified = True

    return jsonify(result)


@app.route("/api/chatbot/reset", methods=["POST"])
def api_chatbot_reset():
    if "user_id" not in session:
        return jsonify({"error": "Authentication required."}), 401

    payload = request.get_json(silent=True) or {}
    hkey = str(payload.get("child_id") or "default")
    history_map = dict(session.get("chatbot_history", {}))
    history_map.pop(hkey, None)
    session["chatbot_history"] = history_map
    session.modified = True
    return jsonify({"status": "cleared"})


# ─────────────────────────────────────────────────
# ASSESSMENT HISTORY
# ─────────────────────────────────────────────────
@app.route("/assessment-history")
def assessment_history():
    if "user_id" not in session:
        return redirect(url_for("index"))
    user_id = session["user_id"]
    children = get_children_by_user(user_id)
    # Build {child_id: child} map and collect all screenings grouped by child
    child_map = {c["id"]: c for c in children}
    all_screenings = []
    for child in children:
        screenings = get_screenings_by_child(child["id"])
        for s in screenings:
            s["child"] = child
        all_screenings.extend(screenings)
    # Sort newest first
    all_screenings.sort(key=lambda s: s.get("screened_at", ""), reverse=True)
    return render_template(
        "assessment_history.html",
        children=children,
        all_screenings=all_screenings,
    )


# ─────────────────────────────────────────────────
# ADMIN — DOCTORS
# ─────────────────────────────────────────────────
def _format_time_range(start_time: str, end_time: str) -> str:
    """Format 24h HH:MM start/end inputs into 'HH:MM AM - HH:MM PM'."""
    try:
        s_dt = datetime.strptime(start_time.strip(), "%H:%M")
        e_dt = datetime.strptime(end_time.strip(), "%H:%M")
        if e_dt <= s_dt:
            return ""
        return f"{s_dt.strftime('%I:%M %p')} - {e_dt.strftime('%I:%M %p')}"
    except ValueError:
        return ""


@app.route("/admin/doctors", methods=["GET", "POST"])
def admin_doctors():
    if "admin_id" not in session:
        return redirect(url_for("admin_login"))

    # Migrate any legacy session-stored doctors into the database once
    legacy_doctors = session.pop("doctors_list", None)
    if legacy_doctors:
        session.modified = True
        for ld in legacy_doctors:
            lname = (ld.get("doctor_name") or ld.get("name") or "").strip()
            lspec = (ld.get("speciality") or "").strip()
            if lname and lspec and not get_doctor_by_name(lname):
                add_doctor(
                    lname,
                    lspec,
                    (ld.get("email") or "").strip(),
                    (ld.get("phone") or "").strip(),
                    (ld.get("available_days") or "").strip(),
                    (ld.get("available_time") or "").strip(),
                )

    error = None

    if request.method == "POST":
        action = request.form.get("action")
        if action in ("add", "edit"):
            doc_id      = request.form.get("doc_id")
            doctor_name = (request.form.get("doctor_name") or request.form.get("name") or "").strip()
            spec_list   = [s.strip() for s in request.form.getlist("speciality") if s.strip()]
            custom_spec = request.form.get("custom_speciality", "").strip()
            if custom_spec:
                spec_list.append(custom_spec)
            speciality  = ", ".join(dict.fromkeys(spec_list))
            email       = request.form.get("email", "").strip()
            phone       = request.form.get("phone", "").strip()
            days_list   = [d.strip() for d in request.form.getlist("available_days") if d.strip()]
            start_time  = request.form.get("start_time", "").strip()
            end_time    = request.form.get("end_time", "").strip()
            available_time = _format_time_range(start_time, end_time) if (start_time and end_time) else request.form.get("available_time", "").strip()

            if not doctor_name or not speciality or not email or not phone or not days_list:
                error = "Doctor Name, Speciality, Email, Phone, and at least one Available Day are required."
            elif not re.fullmatch(r"\d{10}", phone):
                error = "Phone number must be exactly 10 digits."
            elif (start_time or end_time) and not available_time:
                error = "End Time must be later than Start Time."
            elif not available_time:
                error = "Available Start Time and End Time are required."
            else:
                exclude_id = int(doc_id) if (action == "edit" and doc_id) else None
                dup, reason = find_duplicate_doctor(doctor_name, email, phone, exclude_doctor_id=exclude_id)
                if dup:
                    error = f"Duplicate doctor detected ({reason}): Dr. {dup['doctor_name']} already exists (Status: {dup['approval_status']})."
                elif action == "add":
                    add_doctor(
                        doctor_name,
                        speciality,
                        email,
                        phone,
                        ", ".join(days_list),
                        available_time,
                        days_list=days_list,
                        approval_status="Pending",
                    )
                    flash(f"Dr. {doctor_name} added with status 'Pending' approval.", "success")
                    return redirect(url_for("admin_doctors"))
                else:
                    update_doctor(
                        int(doc_id),
                        doctor_name,
                        speciality,
                        email,
                        phone,
                        ", ".join(days_list),
                        available_time,
                        days_list=days_list,
                    )
                    flash(f"Dr. {doctor_name} updated successfully.", "success")
                    return redirect(url_for("admin_doctors"))

        elif action in ("approve", "reject", "pending"):
            doc_id = request.form.get("doc_id")
            status_map = {"approve": "Approved", "reject": "Rejected", "pending": "Pending"}
            if doc_id:
                update_doctor_approval_status(int(doc_id), status_map[action])
                flash(f"Doctor status updated to {status_map[action]}.", "success")
            return redirect(url_for("admin_doctors"))

        elif action == "delete":
            doc_id = request.form.get("doc_id")
            if doc_id:
                delete_doctor(int(doc_id))
                flash("Doctor removed.", "success")
            return redirect(url_for("admin_doctors"))

    doctors = get_all_doctors()
    return render_template("admin/doctors.html", doctors=doctors, error=error, success=None)


# ─────────────────────────────────────────────────
# ADMIN — CHILD DELETION REQUESTS
# ─────────────────────────────────────────────────
@app.route("/admin/deletion-requests")
@admin_required
def admin_deletion_requests():
    requests_list = get_all_child_deletion_requests_admin()
    pending_requests = [r for r in requests_list if r["request_status"] == "Pending"]
    processed_requests = [r for r in requests_list if r["request_status"] != "Pending"]
    return render_template(
        "admin/deletion_requests.html",
        pending_requests=pending_requests,
        processed_requests=processed_requests,
    )


@app.route("/admin/deletion-requests/<int:request_id>/approve", methods=["POST"])
@admin_required
def admin_approve_deletion_request(request_id):
    ok, msg = approve_child_deletion_request(request_id, session["admin_id"])
    flash(msg, "success" if ok else "warning")
    return redirect(url_for("admin_deletion_requests"))


@app.route("/admin/deletion-requests/<int:request_id>/reject", methods=["POST"])
@admin_required
def admin_reject_deletion_request(request_id):
    reason = request.form.get("rejection_reason", "").strip()
    ok, msg = reject_child_deletion_request(request_id, session["admin_id"], reason)
    flash(msg, "info" if ok else "warning")
    return redirect(url_for("admin_deletion_requests"))


# ─────────────────────────────────────────────────
# Error handlers
# ─────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return render_template("index.html",
                           error="Page not found (404)"), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("index.html",
                           error=f"Server error: {e}"), 500


# ─────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Child Development AI — Flask Application")
    print("  URL: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)
