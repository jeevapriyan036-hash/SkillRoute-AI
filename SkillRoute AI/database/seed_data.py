"""
Seed realistic demo student accounts, historical assessments, genuine Decision
Tree predictions, and skill improvement records for live demonstrations.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.ml_service import get_ml_service
from database.db import (
    create_student,
    get_student_by_email,
    init_db,
    save_assessment_and_prediction,
    upsert_skill_improvement,
)

DEMO_STUDENTS = [
    {
        "full_name": "Aarav Sharma",
        "email": "aarav@skillroute.ai",
        "password": "demo123",
        "department": "Computer Science & AI",
        "semester": "Semester 7",
        "institution": "National Institute of Technology",
        "bio": "Final-year CS student passionate about machine learning systems, Kaggle competitions, and interpretable AI.",
        "avatar_color": "#4f46e5",
        "assessments": [
            {
                "label": "Semester 5 Baseline",
                "created_at": "2026-06-12 10:15:00",
                "math_score": 76,
                "programming_score": 74,
                "communication_score": 58,
                "problem_solving_score": 78,
                "analytical_score": 79,
                "creativity_score": 60,
                "technical_interest": "Web & App Development",
                "work_environment": "Startup & Agile",
                "academic_score": 78,
                "teamwork_score": 66,
            },
            {
                "label": "Semester 6 Growth Check",
                "created_at": "2026-09-05 14:30:00",
                "math_score": 84,
                "programming_score": 82,
                "communication_score": 64,
                "problem_solving_score": 85,
                "analytical_score": 87,
                "creativity_score": 63,
                "technical_interest": "Data & Statistics",
                "work_environment": "Research & Lab",
                "academic_score": 84,
                "teamwork_score": 70,
            },
            {
                "label": "Semester 7 Latest Profile",
                "created_at": "2026-12-10 09:45:00",
                "math_score": 91,
                "programming_score": 89,
                "communication_score": 68,
                "problem_solving_score": 90,
                "analytical_score": 93,
                "creativity_score": 66,
                "technical_interest": "Artificial Intelligence & ML",
                "work_environment": "Research & Lab",
                "academic_score": 88,
                "teamwork_score": 72,
            },
        ],
        "roadmap_progress": [
            ("AI and Machine Learning", "1_1", "math_score", "Linear Algebra & Matrix Operations", 1, "completed", "Finished 3Blue1Brown series."),
            ("AI and Machine Learning", "1_2", "math_score", "Probability & Distributions", 1, "completed", "Practiced Bayes theorem problems."),
            ("AI and Machine Learning", "1_3", "math_score", "NumPy, Pandas & Clean Python", 1, "completed", "Built reusable EDA notebook."),
            ("AI and Machine Learning", "2_1", "analytical_score", "Supervised vs Unsupervised Learning", 2, "completed", "Implemented k-NN & decision trees."),
            ("AI and Machine Learning", "2_2", "analytical_score", "Decision Trees, Ensembles & SVMs", 2, "in_progress", "Currently tuning GridSearchCV."),
        ],
    },
    {
        "full_name": "Priya Nair",
        "email": "priya@skillroute.ai",
        "password": "demo123",
        "department": "Information Technology",
        "semester": "Semester 6",
        "institution": "State University of Engineering",
        "bio": "Design-minded technologist exploring human-centered product design, accessibility, and interactive web prototyping.",
        "avatar_color": "#9333ea",
        "assessments": [
            {
                "label": "Mid-Year Assessment",
                "created_at": "2026-08-18 11:20:00",
                "math_score": 56,
                "programming_score": 55,
                "communication_score": 78,
                "problem_solving_score": 70,
                "analytical_score": 64,
                "creativity_score": 86,
                "technical_interest": "Content & Marketing",
                "work_environment": "Startup & Agile",
                "academic_score": 75,
                "teamwork_score": 80,
            },
            {
                "label": "Latest Career Check",
                "created_at": "2026-12-08 16:05:00",
                "math_score": 58,
                "programming_score": 60,
                "communication_score": 85,
                "problem_solving_score": 74,
                "analytical_score": 67,
                "creativity_score": 93,
                "technical_interest": "Visual Design & UX",
                "work_environment": "Creative Studio",
                "academic_score": 78,
                "teamwork_score": 86,
            },
        ],
        "roadmap_progress": [
            ("UI/UX Design", "1_1", "creativity_score", "Typography, Contrast & Grid Systems", 1, "completed", "Created SaaS typography scale."),
            ("UI/UX Design", "1_2", "creativity_score", "Color Harmony & Accessibility", 1, "completed", "Checked WCAG AA ratios."),
            ("UI/UX Design", "2_1", "communication_score", "User Interviews & Personas", 2, "in_progress", "Interviewed 3 student users."),
        ],
    },
    {
        "full_name": "Rohan Verma",
        "email": "rohan@skillroute.ai",
        "password": "demo123",
        "department": "Cyber & Cloud Engineering",
        "semester": "Semester 7",
        "institution": "Metro Institute of Technology",
        "bio": "Security enthusiast and Linux tinkerer focusing on ethical hacking, threat detection, and cloud hardening.",
        "avatar_color": "#2563eb",
        "assessments": [
            {
                "label": "Lab Readiness Check",
                "created_at": "2026-07-22 15:00:00",
                "math_score": 72,
                "programming_score": 77,
                "communication_score": 60,
                "problem_solving_score": 83,
                "analytical_score": 82,
                "creativity_score": 50,
                "technical_interest": "Cloud & DevOps",
                "work_environment": "Corporate Enterprise",
                "academic_score": 76,
                "teamwork_score": 68,
            },
            {
                "label": "Current Security Profile",
                "created_at": "2026-12-12 13:10:00",
                "math_score": 75,
                "programming_score": 82,
                "communication_score": 64,
                "problem_solving_score": 89,
                "analytical_score": 88,
                "creativity_score": 53,
                "technical_interest": "Network & Security",
                "work_environment": "Corporate Enterprise",
                "academic_score": 80,
                "teamwork_score": 70,
            },
        ],
        "roadmap_progress": [
            ("Cybersecurity", "1_1", "analytical_score", "TCP/IP, DNS, HTTP & TLS", 1, "completed", "Wireshark lab complete."),
            ("Cybersecurity", "1_2", "analytical_score", "Linux Permissions & Processes", 1, "completed", "Finished Bandit levels 1-20."),
            ("Cybersecurity", "2_1", "problem_solving_score", "OWASP Top 10 (SQLi, XSS, CSRF)", 2, "in_progress", "Working through PortSwigger labs."),
        ],
    },
]


def seed_database() -> None:
    """Create tables and insert demo accounts using real ML predictions."""
    init_db()
    ml = get_ml_service()

    for stu in DEMO_STUDENTS:
        existing = get_student_by_email(stu["email"])
        if existing:
            continue

        student_id = create_student(
            full_name=stu["full_name"],
            email=stu["email"],
            password=stu["password"],
            department=stu["department"],
            semester=stu["semester"],
            institution=stu["institution"],
            bio=stu["bio"],
            avatar_color=stu["avatar_color"],
        )

        for assessment in stu["assessments"]:
            pred = ml.predict(assessment)
            save_assessment_and_prediction(
                student_id=student_id,
                assessment_data=assessment,
                prediction_result=pred,
                created_at=assessment["created_at"],
            )

        for career, item_key, skill_name, topic, phase, status, notes in stu["roadmap_progress"]:
            upsert_skill_improvement(
                student_id=student_id,
                career_category=career,
                item_key=item_key,
                skill_name=skill_name,
                topic_title=topic,
                phase=phase,
                status=status,
                notes=notes,
            )

    print("Database initialized and demo accounts seeded successfully.")


if __name__ == "__main__":
    seed_database()
