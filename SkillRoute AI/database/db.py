"""
SQLite Database Layer for SkillRoute AI.

Stores:
- students: account profiles with hashed passwords
- assessments: all 10 student assessment inputs + timestamp
- predictions: genuine Decision Tree predictions, confidence, probabilities & paths
- skill_improvements: roadmap topic progress & skill improvement records
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from werkzeug.security import check_password_hash, generate_password_hash

DB_PATH = Path(__file__).resolve().parent / "skillroute.db"


def get_connection() -> sqlite3.Connection:
    """Create a SQLite connection with row dictionary access and FK enforcement."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Initialize database schema if tables do not already exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                department TEXT DEFAULT 'Computer Science',
                semester TEXT DEFAULT 'Semester 6',
                institution TEXT DEFAULT 'Tech Institute of Engineering',
                bio TEXT DEFAULT '',
                avatar_color TEXT DEFAULT '#6366f1',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                label TEXT DEFAULT 'Career Assessment',
                math_score REAL NOT NULL,
                programming_score REAL NOT NULL,
                communication_score REAL NOT NULL,
                problem_solving_score REAL NOT NULL,
                analytical_score REAL NOT NULL,
                creativity_score REAL NOT NULL,
                technical_interest TEXT NOT NULL,
                work_environment TEXT NOT NULL,
                academic_score REAL NOT NULL,
                teamwork_score REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                assessment_id INTEGER NOT NULL UNIQUE,
                predicted_career TEXT NOT NULL,
                confidence REAL NOT NULL,
                top_3_json TEXT NOT NULL,
                all_probs_json TEXT NOT NULL,
                decision_path_json TEXT NOT NULL,
                local_contributions_json TEXT NOT NULL,
                model_accuracy REAL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS skill_improvements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                career_category TEXT NOT NULL,
                item_key TEXT NOT NULL,
                skill_name TEXT NOT NULL,
                topic_title TEXT NOT NULL,
                phase INTEGER DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'pending',
                notes TEXT DEFAULT '',
                updated_at TEXT NOT NULL,
                UNIQUE(student_id, career_category, item_key),
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ---------------- Student CRUD ----------------

def create_student(
    full_name: str,
    email: str,
    password: str,
    department: str = "Computer Science",
    semester: str = "Semester 6",
    institution: str = "Tech Institute of Engineering",
    bio: str = "",
    avatar_color: str = "#6366f1",
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO students
                (full_name, email, password_hash, department, semester, institution, bio, avatar_color, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                full_name.strip(),
                email.strip().lower(),
                generate_password_hash(password),
                department.strip(),
                semester.strip(),
                institution.strip(),
                bio.strip(),
                avatar_color,
                now_iso(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_student_by_email(email: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE LOWER(email) = LOWER(?)", (email.strip(),)
        ).fetchone()
        return dict(row) if row else None


def get_student_by_id(student_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d.pop("password_hash", None)
        return d


def verify_student_credentials(email: str, password: str) -> dict[str, Any] | None:
    student = get_student_by_email(email)
    if not student:
        return None
    if not check_password_hash(student["password_hash"], password):
        return None
    student.pop("password_hash", None)
    return student


def update_student_profile(
    student_id: int,
    full_name: str,
    department: str,
    semester: str,
    institution: str,
    bio: str,
    avatar_color: str = "#6366f1",
) -> dict[str, Any] | None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE students
            SET full_name = ?, department = ?, semester = ?, institution = ?, bio = ?, avatar_color = ?
            WHERE id = ?
            """,
            (
                full_name.strip(),
                department.strip(),
                semester.strip(),
                institution.strip(),
                bio.strip(),
                avatar_color,
                student_id,
            ),
        )
        conn.commit()
    return get_student_by_id(student_id)


def list_demo_students() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, full_name, email, department, semester, avatar_color FROM students ORDER BY id ASC LIMIT 6"
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------- Assessment & Prediction CRUD ----------------

def save_assessment_and_prediction(
    student_id: int,
    assessment_data: dict[str, Any],
    prediction_result: dict[str, Any],
    created_at: str | None = None,
) -> tuple[int, int]:
    ts = created_at or now_iso()
    with get_connection() as conn:
        cur_a = conn.execute(
            """
            INSERT INTO assessments (
                student_id, label, math_score, programming_score, communication_score,
                problem_solving_score, analytical_score, creativity_score,
                technical_interest, work_environment, academic_score, teamwork_score, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                assessment_data.get("label") or "Career Assessment",
                float(assessment_data["math_score"]),
                float(assessment_data["programming_score"]),
                float(assessment_data["communication_score"]),
                float(assessment_data["problem_solving_score"]),
                float(assessment_data["analytical_score"]),
                float(assessment_data["creativity_score"]),
                str(assessment_data["technical_interest"]),
                str(assessment_data["work_environment"]),
                float(assessment_data["academic_score"]),
                float(assessment_data["teamwork_score"]),
                ts,
            ),
        )
        assessment_id = int(cur_a.lastrowid)

        cur_p = conn.execute(
            """
            INSERT INTO predictions (
                student_id, assessment_id, predicted_career, confidence,
                top_3_json, all_probs_json, decision_path_json,
                local_contributions_json, model_accuracy, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                assessment_id,
                prediction_result["predicted_career"],
                float(prediction_result["confidence"]),
                json.dumps(prediction_result["top_3"]),
                json.dumps(prediction_result["all_probabilities"]),
                json.dumps(prediction_result["decision_path"]),
                json.dumps(prediction_result["local_contributions"]),
                float(prediction_result.get("model_accuracy", 0)),
                ts,
            ),
        )
        prediction_id = int(cur_p.lastrowid)
        conn.commit()
        return assessment_id, prediction_id


def _hydrate_prediction_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["top_3"] = json.loads(d.pop("top_3_json"))
    d["all_probabilities"] = json.loads(d.pop("all_probs_json"))
    d["decision_path"] = json.loads(d.pop("decision_path_json"))
    d["local_contributions"] = json.loads(d.pop("local_contributions_json"))
    return d


def get_student_predictions(student_id: int) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                p.id AS prediction_id,
                p.assessment_id,
                p.predicted_career,
                p.confidence,
                p.top_3_json,
                p.all_probs_json,
                p.decision_path_json,
                p.local_contributions_json,
                p.model_accuracy,
                p.created_at,
                a.label,
                a.math_score,
                a.programming_score,
                a.communication_score,
                a.problem_solving_score,
                a.analytical_score,
                a.creativity_score,
                a.technical_interest,
                a.work_environment,
                a.academic_score,
                a.teamwork_score
            FROM predictions p
            JOIN assessments a ON a.id = p.assessment_id
            WHERE p.student_id = ?
            ORDER BY p.created_at DESC, p.id DESC
            """,
            (student_id,),
        ).fetchall()
        return [_hydrate_prediction_row(r) for r in rows]


def get_prediction_by_id(prediction_id: int, student_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                p.id AS prediction_id,
                p.assessment_id,
                p.predicted_career,
                p.confidence,
                p.top_3_json,
                p.all_probs_json,
                p.decision_path_json,
                p.local_contributions_json,
                p.model_accuracy,
                p.created_at,
                a.label,
                a.math_score,
                a.programming_score,
                a.communication_score,
                a.problem_solving_score,
                a.analytical_score,
                a.creativity_score,
                a.technical_interest,
                a.work_environment,
                a.academic_score,
                a.teamwork_score
            FROM predictions p
            JOIN assessments a ON a.id = p.assessment_id
            WHERE p.id = ? AND p.student_id = ?
            """,
            (prediction_id, student_id),
        ).fetchone()
        return _hydrate_prediction_row(row) if row else None


def get_latest_prediction(student_id: int) -> dict[str, Any] | None:
    items = get_student_predictions(student_id)
    return items[0] if items else None


def delete_prediction(prediction_id: int, student_id: int) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT assessment_id FROM predictions WHERE id = ? AND student_id = ?",
            (prediction_id, student_id),
        ).fetchone()
        if not row:
            return False
        conn.execute("DELETE FROM assessments WHERE id = ? AND student_id = ?", (row["assessment_id"], student_id))
        conn.commit()
        return True


# ---------------- Skill Improvement Tracking ----------------

def upsert_skill_improvement(
    student_id: int,
    career_category: str,
    item_key: str,
    skill_name: str,
    topic_title: str,
    phase: int,
    status: str,
    notes: str = "",
) -> dict[str, Any]:
    ts = now_iso()
    if status not in ("pending", "in_progress", "completed"):
        status = "pending"
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO skill_improvements
                (student_id, career_category, item_key, skill_name, topic_title, phase, status, notes, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id, career_category, item_key) DO UPDATE SET
                status = excluded.status,
                notes = excluded.notes,
                skill_name = excluded.skill_name,
                topic_title = excluded.topic_title,
                phase = excluded.phase,
                updated_at = excluded.updated_at
            """,
            (student_id, career_category, item_key, skill_name, topic_title, phase, status, notes.strip(), ts),
        )
        conn.commit()
        row = conn.execute(
            """
            SELECT * FROM skill_improvements
            WHERE student_id = ? AND career_category = ? AND item_key = ?
            """,
            (student_id, career_category, item_key),
        ).fetchone()
        return dict(row)


def get_student_skill_progress(student_id: int, career_category: str | None = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        if career_category:
            rows = conn.execute(
                """
                SELECT * FROM skill_improvements
                WHERE student_id = ? AND career_category = ?
                ORDER BY phase ASC, item_key ASC
                """,
                (student_id, career_category),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM skill_improvements
                WHERE student_id = ?
                ORDER BY updated_at DESC
                """,
                (student_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_skill_progress_map(student_id: int) -> dict[str, dict[str, Any]]:
    items = get_student_skill_progress(student_id)
    return {f"{i['career_category']}::{i['item_key']}": i for i in items}


def get_student_stats(student_id: int) -> dict[str, Any]:
    with get_connection() as conn:
        total_assessments = conn.execute(
            "SELECT COUNT(*) AS c FROM assessments WHERE student_id = ?", (student_id,)
        ).fetchone()["c"]
        completed_topics = conn.execute(
            "SELECT COUNT(*) AS c FROM skill_improvements WHERE student_id = ? AND status = 'completed'",
            (student_id,),
        ).fetchone()["c"]
        in_progress_topics = conn.execute(
            "SELECT COUNT(*) AS c FROM skill_improvements WHERE student_id = ? AND status = 'in_progress'",
            (student_id,),
        ).fetchone()["c"]
        distinct_careers = conn.execute(
            "SELECT COUNT(DISTINCT predicted_career) AS c FROM predictions WHERE student_id = ?",
            (student_id,),
        ).fetchone()["c"]
        return {
            "total_assessments": int(total_assessments),
            "completed_topics": int(completed_topics),
            "in_progress_topics": int(in_progress_topics),
            "distinct_careers": int(distinct_careers),
        }
