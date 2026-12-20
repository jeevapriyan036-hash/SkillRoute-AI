"""
SkillRoute AI — Flask Web Application Entry Point.

Serves the modern SaaS career recommendation interface and RESTful JSON API
backed by a genuine Scikit-learn DecisionTreeClassifier (Joblib) and SQLite.
"""

from __future__ import annotations

import csv
import io
import os
import secrets
import sys
from functools import wraps
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.career_data import (
    CAREER_CATEGORIES,
    CAREER_INFO,
    SKILL_LABELS,
    TECHNICAL_INTERESTS,
    WORK_ENVIRONMENTS,
    get_career_meta,
)
from backend.ml_service import get_ml_service
from database.db import (
    create_student,
    delete_prediction,
    get_latest_prediction,
    get_prediction_by_id,
    get_skill_progress_map,
    get_student_by_email,
    get_student_by_id,
    get_student_predictions,
    get_student_skill_progress,
    get_student_stats,
    init_db,
    list_demo_students,
    save_assessment_and_prediction,
    update_student_profile,
    upsert_skill_improvement,
    verify_student_credentials,
)
from database.seed_data import seed_database
from model.train_model import TREE_PNG_PATH

NUMERIC_FIELDS = [
    ("math_score", "Mathematics Score"),
    ("programming_score", "Programming Knowledge"),
    ("communication_score", "Communication Skills"),
    ("problem_solving_score", "Problem-Solving Ability"),
    ("analytical_score", "Analytical Thinking"),
    ("creativity_score", "Creativity"),
    ("academic_score", "Academic Performance"),
    ("teamwork_score", "Teamwork Ability"),
]


def create_app() -> Flask:
    template_dir = ROOT_DIR / "frontend" / "templates"
    static_dir = ROOT_DIR / "frontend" / "static"

    app = Flask(
        __name__,
        template_folder=str(template_dir),
        static_folder=str(static_dir),
    )
    app.config["SECRET_KEY"] = os.environ.get("SKILLROUTE_SECRET_KEY") or secrets.token_hex(24)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    # Ensure database and demo accounts are initialized on startup
    init_db()
    seed_database()

    # -------------------- Helpers --------------------

    def get_current_student() -> dict[str, Any] | None:
        sid = session.get("student_id")
        if not sid:
            return None
        student = get_student_by_id(int(sid))
        if not student:
            session.clear()
        return student

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not get_current_student():
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Authentication required. Please sign in."}), 401
                return redirect(url_for("login_page"))
            return view(*args, **kwargs)
        return wrapped

    def validate_assessment_payload(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        cleaned: dict[str, Any] = {}
        for key, label in NUMERIC_FIELDS:
            raw = payload.get(key)
            if raw is None or str(raw).strip() == "":
                return None, f"{label} is required."
            try:
                val = float(raw)
            except (ValueError, TypeError):
                return None, f"{label} must be a valid number."
            if val < 0 or val > 100:
                return None, f"{label} must be between 0 and 100."
            cleaned[key] = round(val, 1)

        interest = str(payload.get("technical_interest", "")).strip()
        if interest not in TECHNICAL_INTERESTS:
            return None, "Please select a valid Technical Interest."
        cleaned["technical_interest"] = interest

        env = str(payload.get("work_environment", "")).strip()
        if env not in WORK_ENVIRONMENTS:
            return None, "Please select a valid Preferred Working Environment."
        cleaned["work_environment"] = env

        label = str(payload.get("label", "Career Assessment")).strip()
        cleaned["label"] = label[:80] if label else "Career Assessment"
        return cleaned, None

    @app.context_processor
    def inject_globals():
        return {
            "current_student": get_current_student(),
            "career_categories": CAREER_CATEGORIES,
            "career_info": CAREER_INFO,
            "technical_interests": TECHNICAL_INTERESTS,
            "work_environments": WORK_ENVIRONMENTS,
            "skill_labels": SKILL_LABELS,
        }

    # -------------------- Auth Routes --------------------

    @app.route("/login", methods=["GET", "POST"])
    def login_page():
        if get_current_student():
            return redirect(url_for("dashboard_page"))

        error = None
        if request.method == "POST":
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            if not email or not password:
                error = "Please enter both email and password."
            else:
                student = verify_student_credentials(email, password)
                if student:
                    session["student_id"] = student["id"]
                    flash(f"Welcome back, {student['full_name']}!", "success")
                    return redirect(url_for("dashboard_page"))
                error = "Invalid email or password. Try a demo account below."

        return render_template("login.html", mode="login", error=error, demo_students=list_demo_students())

    @app.route("/register", methods=["GET", "POST"])
    def register_page():
        if get_current_student():
            return redirect(url_for("dashboard_page"))

        error = None
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            department = request.form.get("department", "Computer Science").strip()
            semester = request.form.get("semester", "Semester 6").strip()
            institution = request.form.get("institution", "Engineering College").strip()

            if len(full_name) < 2:
                error = "Please enter your full name."
            elif "@" not in email or "." not in email:
                error = "Please enter a valid email address."
            elif len(password) < 6:
                error = "Password must be at least 6 characters long."
            elif get_student_by_email(email):
                error = "An account with this email already exists."
            else:
                sid = create_student(
                    full_name=full_name,
                    email=email,
                    password=password,
                    department=department,
                    semester=semester,
                    institution=institution,
                    avatar_color="#6366f1",
                )
                session["student_id"] = sid
                flash("Account created! Complete your first assessment to get started.", "success")
                return redirect(url_for("assessment_page"))

        return render_template("login.html", mode="register", error=error, demo_students=list_demo_students())

    @app.route("/demo-login/<email>")
    def demo_login(email: str):
        allowed = {"aarav@skillroute.ai", "priya@skillroute.ai", "rohan@skillroute.ai"}
        if email.lower() not in allowed:
            flash("Invalid demo account selected.", "danger")
            return redirect(url_for("login_page"))
        student = get_student_by_email(email)
        if not student:
            flash("Demo account not found.", "danger")
            return redirect(url_for("login_page"))
        session["student_id"] = student["id"]
        flash(f"Signed in as demo student {student['full_name']}.", "success")
        return redirect(url_for("dashboard_page"))

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("login_page"))

    # -------------------- Page Routes --------------------

    @app.route("/")
    def index():
        if get_current_student():
            return redirect(url_for("dashboard_page"))
        return redirect(url_for("login_page"))

    @app.route("/dashboard")
    @login_required
    def dashboard_page():
        student = get_current_student()
        ml = get_ml_service()
        stats = get_student_stats(student["id"])
        history = get_student_predictions(student["id"])
        latest = history[0] if history else None
        skill_fit = None
        roadmap_summary = None
        recent_progress = get_student_skill_progress(student["id"])[:5]

        if latest:
            skill_fit = ml.compute_skill_fit(latest, latest["predicted_career"])
            prog_map = get_skill_progress_map(student["id"])
            rm = ml.build_roadmap(latest, latest["predicted_career"], prog_map)
            roadmap_summary = {
                "career": rm["career"],
                "completion_pct": rm["completion_pct"],
                "completed_items": rm["completed_items"],
                "total_items": rm["total_items"],
                "top_gaps": rm["top_gaps"],
            }

        return render_template(
            "dashboard.html",
            active_page="dashboard",
            stats=stats,
            latest=latest,
            history=history,
            skill_fit=skill_fit,
            roadmap_summary=roadmap_summary,
            recent_progress=recent_progress,
            model_metrics=ml.metrics,
        )

    @app.route("/assessment")
    @login_required
    def assessment_page():
        student = get_current_student()
        latest = get_latest_prediction(student["id"])
        return render_template("assessment.html", active_page="assessment", latest=latest)

    @app.route("/prediction")
    @app.route("/prediction/<int:prediction_id>")
    @login_required
    def prediction_page(prediction_id: int | None = None):
        student = get_current_student()
        ml = get_ml_service()
        if prediction_id:
            record = get_prediction_by_id(prediction_id, student["id"])
            if not record:
                flash("Prediction record not found.", "warning")
                return redirect(url_for("prediction_page"))
        else:
            record = get_latest_prediction(student["id"])

        pred_meta = get_career_meta(record["predicted_career"]) if record else None
        global_importance = ml.metrics.get("feature_importance", [])
        default_compare_b = "Data Science"
        if record and record["predicted_career"] == "Data Science":
            default_compare_b = "AI and Machine Learning"
        elif record and len(record.get("top_3", [])) > 1:
            default_compare_b = record["top_3"][1]["career"]

        return render_template(
            "prediction.html",
            active_page="prediction",
            record=record,
            pred_meta=pred_meta,
            global_importance=global_importance,
            default_compare_b=default_compare_b,
            model_metrics=ml.metrics,
        )

    @app.route("/skill-gap")
    @login_required
    def skill_gap_page():
        student = get_current_student()
        ml = get_ml_service()
        latest = get_latest_prediction(student["id"])
        selected_career = request.args.get("career")
        if not selected_career or selected_career not in CAREER_CATEGORIES:
            selected_career = latest["predicted_career"] if latest else CAREER_CATEGORIES[0]

        gap_data = ml.compute_skill_fit(latest, selected_career) if latest else None
        career_meta = get_career_meta(selected_career)
        return render_template(
            "skill_gap.html",
            active_page="skill_gap",
            latest=latest,
            selected_career=selected_career,
            gap_data=gap_data,
            career_meta=career_meta,
        )

    @app.route("/roadmap")
    @login_required
    def roadmap_page():
        student = get_current_student()
        ml = get_ml_service()
        latest = get_latest_prediction(student["id"])
        selected_career = request.args.get("career")
        if not selected_career or selected_career not in CAREER_CATEGORIES:
            selected_career = latest["predicted_career"] if latest else CAREER_CATEGORIES[0]

        prog_map = get_skill_progress_map(student["id"])
        roadmap = ml.build_roadmap(latest, selected_career, prog_map) if latest else None
        return render_template(
            "roadmap.html",
            active_page="roadmap",
            latest=latest,
            selected_career=selected_career,
            roadmap=roadmap,
        )

    @app.route("/model-performance")
    @login_required
    def model_performance_page():
        ml = get_ml_service()
        return render_template(
            "model_performance.html",
            active_page="model_performance",
            metrics=ml.metrics,
            tree_structure=ml.tree_structure,
        )

    @app.route("/model-tree-image")
    @login_required
    def model_tree_image():
        if not TREE_PNG_PATH.exists():
            get_ml_service().retrain(regenerate_data=False)
        return send_file(str(TREE_PNG_PATH), mimetype="image/png")

    @app.route("/history")
    @login_required
    def history_page():
        student = get_current_student()
        history = get_student_predictions(student["id"])
        return render_template("history.html", active_page="history", history=history)

    @app.route("/history/export")
    @login_required
    def export_history_csv():
        student = get_current_student()
        history = get_student_predictions(student["id"])
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "Date",
                "Assessment Label",
                "Predicted Career",
                "Confidence (%)",
                "Math",
                "Programming",
                "Communication",
                "Problem Solving",
                "Analytical",
                "Creativity",
                "Academic",
                "Teamwork",
                "Technical Interest",
                "Work Environment",
            ]
        )
        for row in history:
            writer.writerow(
                [
                    row["created_at"],
                    row["label"],
                    row["predicted_career"],
                    row["confidence"],
                    row["math_score"],
                    row["programming_score"],
                    row["communication_score"],
                    row["problem_solving_score"],
                    row["analytical_score"],
                    row["creativity_score"],
                    row["academic_score"],
                    row["teamwork_score"],
                    row["technical_interest"],
                    row["work_environment"],
                ]
            )
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=skillroute_prediction_history.csv"},
        )

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile_page():
        student = get_current_student()
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            department = request.form.get("department", "").strip()
            semester = request.form.get("semester", "").strip()
            institution = request.form.get("institution", "").strip()
            bio = request.form.get("bio", "").strip()
            avatar_color = request.form.get("avatar_color", "#6366f1").strip()

            if len(full_name) < 2:
                flash("Full name must be at least 2 characters.", "danger")
            else:
                update_student_profile(
                    student["id"], full_name, department, semester, institution, bio, avatar_color
                )
                flash("Profile updated successfully.", "success")
                return redirect(url_for("profile_page"))

        stats = get_student_stats(student["id"])
        latest = get_latest_prediction(student["id"])
        return render_template("profile.html", active_page="profile", stats=stats, latest=latest)

    # -------------------- REST API Endpoints --------------------

    @app.route("/api/assess", methods=["POST"])
    @login_required
    def api_assess():
        """Validate assessment input, run real Decision Tree prediction, save to SQLite."""
        student = get_current_student()
        payload = request.get_json(silent=True) or {}
        cleaned, error = validate_assessment_payload(payload)
        if error:
            return jsonify({"error": error}), 400

        ml = get_ml_service()
        prediction = ml.predict(cleaned)
        assessment_id, prediction_id = save_assessment_and_prediction(
            student_id=student["id"],
            assessment_data=cleaned,
            prediction_result=prediction,
        )
        return jsonify(
            {
                "success": True,
                "assessment_id": assessment_id,
                "prediction_id": prediction_id,
                "prediction": prediction,
                "redirect_url": url_for("prediction_page", prediction_id=prediction_id),
            }
        ), 201

    @app.route("/api/predict", methods=["POST"])
    @login_required
    def api_predict_what_if():
        """Run a real-time What-If Decision Tree prediction without persisting to DB."""
        payload = request.get_json(silent=True) or {}
        cleaned, error = validate_assessment_payload(payload)
        if error:
            return jsonify({"error": error}), 400
        ml = get_ml_service()
        return jsonify(ml.predict(cleaned))

    @app.route("/api/compare", methods=["POST"])
    @login_required
    def api_compare_careers():
        """Compare two career categories using real model probabilities + skill fit."""
        payload = request.get_json(silent=True) or {}
        career_a = str(payload.get("career_a", "")).strip()
        career_b = str(payload.get("career_b", "")).strip()
        if career_a not in CAREER_CATEGORIES or career_b not in CAREER_CATEGORIES:
            return jsonify({"error": "Please choose two valid career categories."}), 400

        scores_payload = payload.get("assessment")
        if scores_payload:
            cleaned, error = validate_assessment_payload(scores_payload)
            if error:
                return jsonify({"error": error}), 400
        else:
            student = get_current_student()
            latest = get_latest_prediction(student["id"])
            if not latest:
                return jsonify({"error": "Please complete an assessment first."}), 400
            cleaned = latest

        ml = get_ml_service()
        return jsonify(ml.compare_careers(cleaned, career_a, career_b))

    @app.route("/api/skill-gap")
    @login_required
    def api_skill_gap():
        """Return dynamic skill gap analysis for any selected career."""
        student = get_current_student()
        latest = get_latest_prediction(student["id"])
        if not latest:
            return jsonify({"error": "No assessment found."}), 404
        career = request.args.get("career", latest["predicted_career"])
        if career not in CAREER_CATEGORIES:
            return jsonify({"error": "Invalid career category."}), 400
        ml = get_ml_service()
        return jsonify(
            {
                "analysis": ml.compute_skill_fit(latest, career),
                "meta": get_career_meta(career),
            }
        )

    @app.route("/api/roadmap/progress", methods=["POST"])
    @login_required
    def api_update_roadmap_progress():
        """Persist student's roadmap topic status/notes into SQLite."""
        student = get_current_student()
        payload = request.get_json(silent=True) or {}
        career = str(payload.get("career_category", "")).strip()
        item_key = str(payload.get("item_key", "")).strip()
        skill_name = str(payload.get("skill_name", "")).strip()
        topic_title = str(payload.get("topic_title", "")).strip()
        phase = int(payload.get("phase", 1))
        status = str(payload.get("status", "pending")).strip()
        notes = str(payload.get("notes", "")).strip()

        if career not in CAREER_CATEGORIES or not item_key or not topic_title:
            return jsonify({"error": "Missing required roadmap item fields."}), 400
        if status not in ("pending", "in_progress", "completed"):
            return jsonify({"error": "Invalid status value."}), 400

        saved = upsert_skill_improvement(
            student_id=student["id"],
            career_category=career,
            item_key=item_key,
            skill_name=skill_name,
            topic_title=topic_title,
            phase=phase,
            status=status,
            notes=notes,
        )
        ml = get_ml_service()
        latest = get_latest_prediction(student["id"])
        summary = None
        if latest:
            rm = ml.build_roadmap(latest, career, get_skill_progress_map(student["id"]))
            summary = {
                "completed_items": rm["completed_items"],
                "in_progress_items": rm["in_progress_items"],
                "total_items": rm["total_items"],
                "completion_pct": rm["completion_pct"],
                "phases": [
                    {
                        "phase": p["phase"],
                        "completed_count": p["completed_count"],
                        "total_count": p["total_count"],
                        "completion_pct": p["completion_pct"],
                    }
                    for p in rm["phases"]
                ],
            }
        return jsonify({"success": True, "item": saved, "summary": summary})

    @app.route("/api/history/<int:prediction_id>", methods=["DELETE"])
    @login_required
    def api_delete_history(prediction_id: int):
        student = get_current_student()
        deleted = delete_prediction(prediction_id, student["id"])
        if not deleted:
            return jsonify({"error": "Record not found."}), 404
        return jsonify({"success": True})

    @app.route("/api/model/metrics")
    @login_required
    def api_model_metrics():
        ml = get_ml_service()
        return jsonify({"metrics": ml.metrics, "tree": ml.tree_structure})

    @app.route("/api/model/retrain", methods=["POST"])
    @login_required
    def api_retrain_model():
        """Retrain the DecisionTreeClassifier live and hot-reload Joblib artifacts."""
        payload = request.get_json(silent=True) or {}
        regen = bool(payload.get("regenerate_data", False))
        try:
            ml = get_ml_service()
            metrics = ml.retrain(regenerate_data=regen)
            return jsonify({"success": True, "metrics": metrics, "tree": ml.tree_structure})
        except Exception as exc:
            return jsonify({"error": f"Retraining failed: {exc}"}), 500

    # -------------------- Error Handlers --------------------

    @app.errorhandler(404)
    def not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "API endpoint not found."}), 404
        return render_template("error.html", code=404, message="The page you're looking for could not be found."), 404

    @app.errorhandler(500)
    def server_error(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return render_template("error.html", code=500, message="Something went wrong on the server. Please try again."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
