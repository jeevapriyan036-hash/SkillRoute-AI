"""
Realistic Student Career Dataset Generator for SkillRoute AI.

Generates a balanced, realistic dataset of 2,400 student assessments across
8 career categories. Features reflect genuine domain aptitudes and interest
patterns with controlled real-world overlap (~10-15% borderline cases) so a
DecisionTreeClassifier achieves strong, honest generalization without trivial
100% overfitting.
"""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
SAMPLES_PER_CAREER = 300

TECHNICAL_INTERESTS = [
    "Artificial Intelligence & ML",
    "Data & Statistics",
    "Web & App Development",
    "Network & Security",
    "Visual Design & UX",
    "Business & Finance",
    "Content & Marketing",
    "Cloud & DevOps",
]

WORK_ENVIRONMENTS = [
    "Research & Lab",
    "Corporate Enterprise",
    "Startup & Agile",
    "Remote & Independent",
    "Creative Studio",
    "Client-Facing & Consulting",
]

# Feature means & standard deviations per career (0-100 scale)
# Order: math, programming, communication, problem_solving, analytical,
#        creativity, academic, teamwork
CAREER_PROFILES = {
    "AI and Machine Learning": {
        "means": [90, 88, 60, 90, 92, 64, 88, 66],
        "stds":  [5.5, 5.5, 8.5, 5.5, 5.0, 9.0, 6.0, 8.5],
        "interest_probs": [0.76, 0.11, 0.04, 0.02, 0.01, 0.01, 0.01, 0.04],
        "env_probs":      [0.52, 0.14, 0.18, 0.10, 0.02, 0.04],
    },
    "Data Science": {
        "means": [87, 74, 72, 82, 89, 54, 83, 72],
        "stds":  [5.5, 6.5, 8.0, 6.0, 5.5, 8.5, 6.5, 8.0],
        "interest_probs": [0.10, 0.76, 0.03, 0.01, 0.01, 0.06, 0.01, 0.02],
        "env_probs":      [0.24, 0.38, 0.14, 0.08, 0.02, 0.14],
    },
    "Software Development": {
        "means": [76, 92, 65, 88, 78, 66, 78, 78],
        "stds":  [7.0, 5.0, 8.5, 5.5, 6.5, 8.5, 7.0, 7.5],
        "interest_probs": [0.05, 0.03, 0.78, 0.03, 0.02, 0.01, 0.01, 0.07],
        "env_probs":      [0.06, 0.22, 0.44, 0.20, 0.03, 0.05],
    },
    "Cybersecurity": {
        "means": [74, 81, 58, 89, 87, 48, 77, 62],
        "stds":  [6.5, 6.0, 8.0, 5.5, 5.5, 8.0, 6.5, 8.0],
        "interest_probs": [0.02, 0.02, 0.05, 0.80, 0.01, 0.01, 0.01, 0.08],
        "env_probs":      [0.14, 0.48, 0.12, 0.17, 0.01, 0.08],
    },
    "UI/UX Design": {
        "means": [50, 48, 82, 70, 60, 93, 74, 84],
        "stds":  [8.0, 8.5, 6.5, 7.0, 7.5, 4.5, 7.5, 6.5],
        "interest_probs": [0.01, 0.01, 0.09, 0.01, 0.80, 0.01, 0.06, 0.01],
        "env_probs":      [0.03, 0.10, 0.24, 0.14, 0.42, 0.07],
    },
    "Business Analytics": {
        "means": [80, 52, 86, 76, 86, 56, 81, 84],
        "stds":  [6.0, 7.5, 6.0, 6.5, 5.5, 8.0, 6.5, 6.5],
        "interest_probs": [0.02, 0.10, 0.02, 0.01, 0.01, 0.77, 0.05, 0.02],
        "env_probs":      [0.04, 0.44, 0.09, 0.05, 0.02, 0.36],
    },
    "Digital Marketing": {
        "means": [48, 38, 92, 62, 62, 87, 72, 86],
        "stds":  [8.5, 8.5, 4.5, 7.5, 7.5, 5.5, 7.5, 6.0],
        "interest_probs": [0.01, 0.02, 0.02, 0.01, 0.08, 0.06, 0.79, 0.01],
        "env_probs":      [0.02, 0.14, 0.24, 0.16, 0.24, 0.20],
    },
    "Cloud Computing": {
        "means": [73, 84, 66, 85, 81, 48, 79, 80],
        "stds":  [6.5, 5.5, 7.5, 5.5, 6.0, 8.0, 6.5, 6.5],
        "interest_probs": [0.02, 0.02, 0.08, 0.06, 0.01, 0.01, 0.01, 0.79],
        "env_probs":      [0.05, 0.46, 0.20, 0.18, 0.01, 0.10],
    },
}

NUMERIC_COLS = [
    "math_score",
    "programming_score",
    "communication_score",
    "problem_solving_score",
    "analytical_score",
    "creativity_score",
    "academic_score",
    "teamwork_score",
]


def generate_dataset(output_path: Path | None = None, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate and optionally save the labelled student career dataset."""
    rng = np.random.default_rng(seed)
    rows = []

    for career, cfg in CAREER_PROFILES.items():
        means = np.array(cfg["means"], dtype=float)
        stds = np.array(cfg["stds"], dtype=float)

        for _ in range(SAMPLES_PER_CAREER):
            global_factor = rng.normal(0.0, 3.0)
            scores = rng.normal(means + 0.30 * global_factor, stds)

            # Inject 4% realistic borderline/career-switcher students
            if rng.random() < 0.04:
                scores += rng.normal(0.0, 8.0, size=len(NUMERIC_COLS))

            scores = np.clip(np.round(scores, 1), 20.0, 100.0)

            interest = rng.choice(TECHNICAL_INTERESTS, p=cfg["interest_probs"])
            environment = rng.choice(WORK_ENVIRONMENTS, p=cfg["env_probs"])

            row = {col: float(val) for col, val in zip(NUMERIC_COLS, scores)}
            row["technical_interest"] = str(interest)
            row["work_environment"] = str(environment)
            row["career_category"] = career
            rows.append(row)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    ordered_cols = [
        "math_score",
        "programming_score",
        "communication_score",
        "problem_solving_score",
        "analytical_score",
        "creativity_score",
        "technical_interest",
        "work_environment",
        "academic_score",
        "teamwork_score",
        "career_category",
    ]
    df = df[ordered_cols]

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    csv_path = Path(__file__).resolve().parent / "student_career_dataset.csv"
    dataset = generate_dataset(csv_path)
    print(f"Generated dataset: {csv_path}")
    print(f"Shape: {dataset.shape}")
    print("\nClass distribution:")
    print(dataset["career_category"].value_counts().sort_index().to_string())
