"""
SkillRoute AI — Real-Time ML Inference & Explainable AI Service.

Loads the trained DecisionTreeClassifier, ColumnTransformer preprocessor, and
LabelEncoder saved via Joblib. Performs ZERO manual if-else classification:
every single prediction, confidence score, decision path, what-if simulation,
and career comparison probability comes directly from the trained model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.career_data import (
    CAREER_CATEGORIES,
    CAREER_INFO,
    SKILL_LABELS,
    get_career_meta,
)
from model.train_model import (
    LABEL_ENCODER_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    TREE_JSON_PATH,
    humanize_feature_name,
    train_pipeline,
)


class MLService:
    """Singleton-style wrapper around the Joblib-persisted Decision Tree model."""

    def __init__(self) -> None:
        self.model = None
        self.preprocessor_bundle: dict[str, Any] | None = None
        self.label_encoder = None
        self.metrics: dict[str, Any] = {}
        self.tree_structure: dict[str, Any] = {}
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load trained Joblib artifacts, training first if missing."""
        if not (MODEL_PATH.exists() and PREPROCESSOR_PATH.exists() and LABEL_ENCODER_PATH.exists()):
            train_pipeline(regenerate_data=False)

        self.model = joblib.load(MODEL_PATH)
        self.preprocessor_bundle = joblib.load(PREPROCESSOR_PATH)
        self.label_encoder = joblib.load(LABEL_ENCODER_PATH)

        if METRICS_PATH.exists():
            self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if TREE_JSON_PATH.exists():
            self.tree_structure = json.loads(TREE_JSON_PATH.read_text(encoding="utf-8"))

    def retrain(self, regenerate_data: bool = False) -> dict[str, Any]:
        """Retrain the model from scratch and hot-reload artifacts in memory."""
        metrics = train_pipeline(regenerate_data=regenerate_data)
        self.load_artifacts()
        return metrics

    def _prepare_dataframe(self, student_input: dict[str, Any]) -> pd.DataFrame:
        numeric_cols = self.preprocessor_bundle["numeric_features"]
        cat_cols = self.preprocessor_bundle["categorical_features"]
        all_cols = self.preprocessor_bundle["all_features"]

        row = {}
        for col in numeric_cols:
            row[col] = float(student_input[col])
        for col in cat_cols:
            row[col] = str(student_input[col])

        return pd.DataFrame([row], columns=all_cols)

    def _extract_decision_path(
        self, X_encoded: np.ndarray, student_input: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Trace the exact root-to-leaf path followed by the trained tree."""
        clf = self.model
        tree = clf.tree_
        feature_names = self.preprocessor_bundle["encoded_feature_names"]
        class_names = list(self.label_encoder.classes_)

        node_indicator = clf.decision_path(X_encoded)
        node_ids = node_indicator.indices[
            node_indicator.indptr[0] : node_indicator.indptr[1]
        ]

        path_steps: list[dict[str, Any]] = []
        feature_impacts: dict[str, dict[str, Any]] = {}

        for step_idx, node_id in enumerate(node_ids, start=1):
            node_id = int(node_id)
            values = tree.value[node_id][0]
            total = float(values.sum()) if values.sum() > 0 else 1.0
            probs = values / total
            majority_idx = int(np.argmax(probs))
            majority_class = class_names[majority_idx]
            node_conf = round(float(probs[majority_idx]) * 100, 1)
            samples = int(tree.n_node_samples[node_id])
            gini = round(float(tree.impurity[node_id]), 3)

            is_leaf = tree.children_left[node_id] == tree.children_right[node_id]
            if is_leaf:
                path_steps.append(
                    {
                        "step": step_idx,
                        "node_id": node_id,
                        "is_leaf": True,
                        "feature_key": None,
                        "feature_label": "Final Leaf Node",
                        "condition": f"Predicted: {majority_class}",
                        "student_value": None,
                        "threshold": None,
                        "direction": "Leaf",
                        "samples": samples,
                        "gini": gini,
                        "majority_class": majority_class,
                        "confidence": node_conf,
                    }
                )
            else:
                feat_idx = int(tree.feature[node_id])
                raw_feat = feature_names[feat_idx]
                base_key, readable_label = humanize_feature_name(raw_feat)
                threshold = round(float(tree.threshold[node_id]), 2)
                encoded_val = float(X_encoded[0, feat_idx])

                went_left = encoded_val <= tree.threshold[node_id]
                next_node = int(
                    tree.children_left[node_id]
                    if went_left
                    else tree.children_right[node_id]
                )

                # Compute probability gain for the final predicted class along this split
                next_values = tree.value[next_node][0]
                next_total = float(next_values.sum()) if next_values.sum() > 0 else 1.0
                gini_drop = max(0.0, float(tree.impurity[node_id]) - float(tree.impurity[next_node]))

                if base_key in ("technical_interest", "work_environment"):
                    chosen = str(student_input.get(base_key, ""))
                    target_cat = readable_label.split(": ", 1)[-1]
                    display_val = chosen
                    if went_left:
                        condition = f"{readable_label} is NOT selected"
                        direction = "No (≤ 0.5)"
                    else:
                        condition = f"{readable_label} IS selected"
                        direction = "Yes (> 0.5)"
                    short_label = readable_label
                    if target_cat == chosen:
                        display_val = chosen
                else:
                    display_val = f"{round(encoded_val, 1)}"
                    if went_left:
                        condition = f"{readable_label} ({display_val}) ≤ {threshold}"
                        direction = "Left (≤)"
                    else:
                        condition = f"{readable_label} ({display_val}) > {threshold}"
                        direction = "Right (>)"
                    short_label = readable_label

                path_steps.append(
                    {
                        "step": step_idx,
                        "node_id": node_id,
                        "is_leaf": False,
                        "feature_key": base_key,
                        "feature_label": short_label,
                        "condition": condition,
                        "student_value": display_val,
                        "threshold": threshold,
                        "direction": direction,
                        "samples": samples,
                        "gini": gini,
                        "gini_drop": round(gini_drop, 3),
                        "majority_class": majority_class,
                        "confidence": node_conf,
                    }
                )

                # Accumulate local contribution score (weighted impurity reduction on student's path)
                global_name = self.preprocessor_bundle["friendly_names"].get(base_key, base_key)
                if base_key not in feature_impacts:
                    feature_impacts[base_key] = {
                        "feature": base_key,
                        "label": global_name,
                        "impact_score": 0.0,
                        "splits_used": 0,
                        "student_value": student_input.get(base_key),
                    }
                feature_impacts[base_key]["impact_score"] += max(gini_drop, 0.02)
                feature_impacts[base_key]["splits_used"] += 1

        # Normalize local impact scores to percentages summing to 100
        total_impact = sum(v["impact_score"] for v in feature_impacts.values()) or 1.0
        contributions = []
        for v in feature_impacts.values():
            contributions.append(
                {
                    "feature": v["feature"],
                    "label": v["label"],
                    "impact_pct": round((v["impact_score"] / total_impact) * 100, 1),
                    "splits_used": v["splits_used"],
                    "student_value": v["student_value"],
                }
            )
        contributions.sort(key=lambda x: x["impact_pct"], reverse=True)

        return path_steps, contributions

    def predict(self, student_input: dict[str, Any]) -> dict[str, Any]:
        """Run a genuine Decision Tree prediction and return rich explainability data."""
        df = self._prepare_dataframe(student_input)
        transformer = self.preprocessor_bundle["transformer"]
        X_encoded = transformer.transform(df)

        pred_idx = int(self.model.predict(X_encoded)[0])
        proba = self.model.predict_proba(X_encoded)[0]
        class_names = list(self.label_encoder.classes_)

        predicted_career = class_names[pred_idx]
        confidence = round(float(proba[pred_idx]) * 100, 1)

        # Build full ranked probability distribution across all 8 careers
        all_probs = [
            {
                "career": cls,
                "probability": round(float(p) * 100, 1),
                "color": get_career_meta(cls)["color"],
                "icon": get_career_meta(cls)["icon"],
                "skill_fit": self.compute_skill_fit(student_input, cls)["overall_fit"],
            }
            for cls, p in zip(class_names, proba)
        ]
        all_probs.sort(key=lambda x: (x["probability"], x["skill_fit"]), reverse=True)

        decision_path, local_contributions = self._extract_decision_path(X_encoded, student_input)
        global_importance = self.metrics.get("feature_importance", [])

        return {
            "predicted_career": predicted_career,
            "confidence": confidence,
            "career_meta": get_career_meta(predicted_career),
            "top_3": all_probs[:3],
            "all_probabilities": all_probs,
            "decision_path": decision_path,
            "local_contributions": local_contributions,
            "global_feature_importance": global_importance,
            "leaf_samples": decision_path[-1]["samples"] if decision_path else 0,
            "path_length": max(0, len(decision_path) - 1),
            "model_accuracy": self.metrics.get("accuracy", 0),
        }

    def compute_skill_fit(self, student_scores: dict[str, Any], career: str) -> dict[str, Any]:
        """Compare student's 8 numeric skills against a career's required benchmarks."""
        meta = get_career_meta(career)
        required = meta["required_skills"]

        skills = []
        total_ratio = 0.0
        strong_count = 0
        moderate_count = 0
        critical_count = 0

        for key, label in SKILL_LABELS.items():
            current = round(float(student_scores.get(key, 0)), 1)
            target = float(required[key])
            gap = round(target - current, 1)  # positive means room to grow
            ratio = min(1.0, current / target) if target > 0 else 1.0
            total_ratio += ratio

            if gap <= 0:
                status = "Strong"
                severity = "success"
                strong_count += 1
            elif gap <= 12:
                status = "Moderate Gap"
                severity = "warning"
                moderate_count += 1
            else:
                status = "Critical Gap"
                severity = "danger"
                critical_count += 1

            skills.append(
                {
                    "skill_key": key,
                    "label": label,
                    "current": current,
                    "required": target,
                    "gap": max(0.0, gap),
                    "surplus": max(0.0, -gap),
                    "pct_met": round(min(100.0, (current / target) * 100), 1) if target > 0 else 100.0,
                    "status": status,
                    "severity": severity,
                    "recommended_topics": meta["skill_topics"].get(key, []),
                }
            )

        skills_sorted_by_gap = sorted(skills, key=lambda x: x["gap"], reverse=True)
        overall_fit = round((total_ratio / len(SKILL_LABELS)) * 100, 1)

        return {
            "career": career,
            "overall_fit": overall_fit,
            "strong_count": strong_count,
            "moderate_count": moderate_count,
            "critical_count": critical_count,
            "skills": skills,
            "priority_gaps": [s for s in skills_sorted_by_gap if s["gap"] > 0],
            "strengths": sorted([s for s in skills if s["gap"] <= 0], key=lambda x: x["surplus"], reverse=True),
        }

    def compare_careers(
        self, student_input: dict[str, Any], career_a: str, career_b: str
    ) -> dict[str, Any]:
        """Compare suitability for two selected careers using real model probabilities + skill fit."""
        pred = self.predict(student_input)
        prob_map = {item["career"]: item["probability"] for item in pred["all_probabilities"]}

        fit_a = self.compute_skill_fit(student_input, career_a)
        fit_b = self.compute_skill_fit(student_input, career_b)

        meta_a = get_career_meta(career_a)
        meta_b = get_career_meta(career_b)

        # Combine into balanced display score alongside raw ML probability
        prob_a = prob_map.get(career_a, 0.0)
        prob_b = prob_map.get(career_b, 0.0)

        advantages_a = []
        advantages_b = []
        for s_a, s_b in zip(fit_a["skills"], fit_b["skills"]):
            if s_a["gap"] < s_b["gap"]:
                advantages_a.append(s_a["label"])
            elif s_b["gap"] < s_a["gap"]:
                advantages_b.append(s_b["label"])

        if prob_a > prob_b:
            verdict = f"The Decision Tree strongly favors {career_a} ({prob_a}% vs {prob_b}%)."
        elif prob_b > prob_a:
            verdict = f"The Decision Tree strongly favors {career_b} ({prob_b}% vs {prob_a}%)."
        elif fit_a["overall_fit"] >= fit_b["overall_fit"]:
            verdict = (
                f"Both have {prob_a}% tree probability; {career_a} edges ahead on skill benchmark fit "
                f"({fit_a['overall_fit']}% vs {fit_b['overall_fit']}%)."
            )
        else:
            verdict = (
                f"Both have {prob_b}% tree probability; {career_b} edges ahead on skill benchmark fit "
                f"({fit_b['overall_fit']}% vs {fit_a['overall_fit']}%)."
            )

        return {
            "career_a": {
                "name": career_a,
                "meta": meta_a,
                "model_probability": prob_a,
                "skill_fit": fit_a["overall_fit"],
                "critical_gaps": fit_a["critical_count"],
                "strong_skills": fit_a["strong_count"],
                "skills": fit_a["skills"],
                "easier_skills": advantages_a[:4],
            },
            "career_b": {
                "name": career_b,
                "meta": meta_b,
                "model_probability": prob_b,
                "skill_fit": fit_b["overall_fit"],
                "critical_gaps": fit_b["critical_count"],
                "strong_skills": fit_b["strong_count"],
                "skills": fit_b["skills"],
                "easier_skills": advantages_b[:4],
            },
            "predicted_career": pred["predicted_career"],
            "verdict": verdict,
        }

    def build_roadmap(
        self,
        student_scores: dict[str, Any],
        career: str,
        existing_progress: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Generate a structured, gap-prioritized 4-phase learning roadmap."""
        meta = get_career_meta(career)
        fit = self.compute_skill_fit(student_scores, career)
        skill_map = {s["skill_key"]: s for s in fit["skills"]}
        existing_progress = existing_progress or {}

        phases = []
        total_items = 0
        completed_items = 0
        in_progress_items = 0

        for phase_cfg in meta["roadmap"]:
            focus_key = phase_cfg["focus_skill"]
            focus_skill = skill_map.get(focus_key, {})
            gap = focus_skill.get("gap", 0)
            priority = "High Priority" if gap > 12 else ("Medium Priority" if gap > 0 else "Maintain / Excel")
            priority_badge = "danger" if gap > 12 else ("warning" if gap > 0 else "success")

            items = []
            for idx, topic in enumerate(phase_cfg["topics"], start=1):
                item_key = f"{phase_cfg['phase']}_{idx}"
                prog = existing_progress.get(f"{career}::{item_key}", {})
                status = prog.get("status", "pending")
                total_items += 1
                if status == "completed":
                    completed_items += 1
                elif status == "in_progress":
                    in_progress_items += 1

                items.append(
                    {
                        "item_key": item_key,
                        "title": topic,
                        "status": status,
                        "updated_at": prog.get("updated_at"),
                        "notes": prog.get("notes", ""),
                    }
                )

            phase_done = sum(1 for i in items if i["status"] == "completed")
            phases.append(
                {
                    "phase": phase_cfg["phase"],
                    "title": phase_cfg["title"],
                    "duration": phase_cfg["duration"],
                    "focus_skill": focus_key,
                    "focus_label": SKILL_LABELS.get(focus_key, focus_key),
                    "current_score": focus_skill.get("current", 0),
                    "required_score": focus_skill.get("required", 0),
                    "gap": gap,
                    "priority": priority,
                    "priority_badge": priority_badge,
                    "project": phase_cfg["project"],
                    "resource": phase_cfg["resource"],
                    "items": items,
                    "completed_count": phase_done,
                    "total_count": len(items),
                    "completion_pct": round((phase_done / len(items)) * 100) if items else 0,
                }
            )

        # Recommend immediate top gap skills outside fixed phases
        top_gaps = fit["priority_gaps"][:3]

        return {
            "career": career,
            "meta": meta,
            "overall_fit": fit["overall_fit"],
            "phases": phases,
            "top_gaps": top_gaps,
            "total_items": total_items,
            "completed_items": completed_items,
            "in_progress_items": in_progress_items,
            "completion_pct": round((completed_items / total_items) * 100) if total_items else 0,
        }


# Shared global instance
_ml_service: MLService | None = None


def get_ml_service() -> MLService:
    global _ml_service
    if _ml_service is None:
        _ml_service = MLService()
    return _ml_service
