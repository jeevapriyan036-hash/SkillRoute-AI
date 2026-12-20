"""
SkillRoute AI — Genuine Decision Tree Classification Training Pipeline.

Steps performed:
1. Load (or generate) dataset/student_career_dataset.csv
2. Clean & validate features and target labels
3. Encode categorical features via ColumnTransformer + OneHotEncoder
4. Encode target categories via LabelEncoder
5. Stratified 80/20 train-test split
6. Tune DecisionTreeClassifier using 5-fold Stratified GridSearchCV
7. Evaluate accuracy, precision, recall, F1-score, confusion matrix & CV score
8. Extract aggregated & encoded feature importances
9. Export interactive tree JSON and high-resolution Matplotlib plot_tree PNG
10. Persist trained model, preprocessor, and label encoder using Joblib
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.generate_dataset import generate_dataset

DATASET_PATH = ROOT_DIR / "dataset" / "student_career_dataset.csv"
MODEL_DIR = ROOT_DIR / "model"
MODEL_PATH = MODEL_DIR / "decision_tree_model.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
TREE_JSON_PATH = MODEL_DIR / "tree_structure.json"
TREE_PNG_PATH = MODEL_DIR / "decision_tree.png"

NUMERIC_FEATURES = [
    "math_score",
    "programming_score",
    "communication_score",
    "problem_solving_score",
    "analytical_score",
    "creativity_score",
    "academic_score",
    "teamwork_score",
]

CATEGORICAL_FEATURES = [
    "technical_interest",
    "work_environment",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "career_category"

FRIENDLY_NAMES = {
    "math_score": "Mathematics Score",
    "programming_score": "Programming Knowledge",
    "communication_score": "Communication Skills",
    "problem_solving_score": "Problem-Solving Ability",
    "analytical_score": "Analytical Thinking",
    "creativity_score": "Creativity",
    "academic_score": "Academic Performance",
    "teamwork_score": "Teamwork Ability",
    "technical_interest": "Technical Interest",
    "work_environment": "Work Environment",
}


def humanize_feature_name(raw_name: str) -> tuple[str, str]:
    """Convert ColumnTransformer output feature name to (base_key, readable_label)."""
    if raw_name.startswith("num__"):
        base = raw_name.removeprefix("num__")
        return base, FRIENDLY_NAMES.get(base, base.replace("_", " ").title())
    if raw_name.startswith("cat__"):
        remainder = raw_name.removeprefix("cat__")
        for col in CATEGORICAL_FEATURES:
            prefix = f"{col}_"
            if remainder.startswith(prefix):
                category = remainder.removeprefix(prefix)
                return col, f"{FRIENDLY_NAMES.get(col, col)}: {category}"
        return remainder, remainder
    return raw_name, FRIENDLY_NAMES.get(raw_name, raw_name)


def serialize_tree(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    max_export_depth: int = 4,
) -> dict:
    """Serialize decision tree nodes with layout coordinates for interactive Plotly viz."""
    tree = clf.tree_
    nodes: list[dict] = []
    edges: list[dict] = []
    leaf_counter = 0

    def assign_layout(node_id: int, depth: int) -> float:
        nonlocal leaf_counter
        is_leaf = tree.children_left[node_id] == tree.children_right[node_id]
        stop_here = is_leaf or depth >= max_export_depth

        values = tree.value[node_id][0]
        total = float(values.sum()) if values.sum() > 0 else 1.0
        probs = values / total
        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = round(float(probs[pred_idx]) * 100, 1)
        samples = int(tree.n_node_samples[node_id])
        gini = round(float(tree.impurity[node_id]), 3)

        if stop_here:
            x = float(leaf_counter)
            leaf_counter += 1
            node_type = "leaf" if is_leaf else "truncated"
            label = f"{pred_class[:14]}"
            detail = f"Leaf Prediction: {pred_class}" if is_leaf else f"Subtree Majority: {pred_class}"
            feature_label = ""
            threshold = None
        else:
            left_id = int(tree.children_left[node_id])
            right_id = int(tree.children_right[node_id])
            x_left = assign_layout(left_id, depth + 1)
            x_right = assign_layout(right_id, depth + 1)
            x = (x_left + x_right) / 2.0
            feat_idx = int(tree.feature[node_id])
            raw_feat = feature_names[feat_idx]
            _, feature_label = humanize_feature_name(raw_feat)
            threshold = round(float(tree.threshold[node_id]), 2)
            node_type = "root" if node_id == 0 else "split"
            short_feat = feature_label.replace("Technical Interest: ", "Int: ").replace("Work Environment: ", "Env: ")
            if len(short_feat) > 18:
                short_feat = short_feat[:16] + ".."
            label = f"{short_feat}"
            detail = f"{feature_label} <= {threshold}"

            edges.append({"from": node_id, "to": left_id, "branch": "Yes (≤)"})
            edges.append({"from": node_id, "to": right_id, "branch": "No (>)"})

        nodes.append(
            {
                "id": int(node_id),
                "depth": int(depth),
                "x": round(x, 3),
                "y": float(-depth),
                "type": node_type,
                "label": label,
                "detail": detail,
                "feature": feature_label,
                "threshold": threshold,
                "gini": gini,
                "samples": samples,
                "predicted_class": pred_class,
                "confidence": confidence,
            }
        )
        return x

    assign_layout(0, 0)
    return {
        "max_display_depth": max_export_depth,
        "full_depth": int(clf.get_depth()),
        "total_leaves": int(clf.get_n_leaves()),
        "total_nodes": int(tree.node_count),
        "displayed_nodes": len(nodes),
        "nodes": nodes,
        "edges": edges,
    }


def export_tree_png(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    out_path: Path,
) -> None:
    """Render a publication-quality static visualization of the top 3 levels of the tree."""
    readable_features = [humanize_feature_name(f)[1] for f in feature_names]
    short_classes = [c.replace(" and Machine Learning", " / ML").replace("Software Development", "Software Dev")
                     .replace("Business Analytics", "Bus. Analytics").replace("Digital Marketing", "Dig. Marketing")
                     .replace("Cloud Computing", "Cloud") for c in class_names]

    fig, ax = plt.subplots(figsize=(22, 11), dpi=150)
    fig.patch.set_facecolor("#f8faff")
    ax.set_facecolor("#f8faff")

    plot_tree(
        clf,
        max_depth=3,
        feature_names=readable_features,
        class_names=short_classes,
        filled=True,
        rounded=True,
        fontsize=8,
        proportion=False,
        impurity=True,
        ax=ax,
    )
    ax.set_title(
        "SkillRoute AI — Trained Decision Tree Classifier (Top 3 Levels Shown)",
        fontsize=16,
        fontweight="bold",
        color="#1e1b4b",
        pad=16,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def train_pipeline(regenerate_data: bool = False) -> dict:
    """Run full training pipeline, save Joblib artifacts and evaluation metrics."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if regenerate_data or not DATASET_PATH.exists():
        print(f"[1/6] Generating realistic student career dataset -> {DATASET_PATH.name}")
        df = generate_dataset(DATASET_PATH)
    else:
        print(f"[1/6] Loading existing dataset -> {DATASET_PATH.name}")
        df = pd.read_csv(DATASET_PATH)

    # Data preprocessing & integrity checks
    missing_before = int(df.isna().sum().sum())
    if missing_before > 0:
        for col in NUMERIC_FEATURES:
            df[col] = df[col].fillna(df[col].median())
        for col in CATEGORICAL_FEATURES:
            df[col] = df[col].fillna(df[col].mode().iloc[0])
        df = df.dropna(subset=[TARGET_COL])

    X = df[ALL_FEATURES].copy()
    y_raw = df[TARGET_COL].astype(str)

    # Encode target labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = list(label_encoder.classes_)

    # Stratified train-test split BEFORE fitting preprocessor to avoid data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Fit preprocessor only on training split
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=True,
    )

    print("[2/6] Preprocessing & encoding categorical features (no data leakage)...")
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    encoded_feature_names = list(preprocessor.get_feature_names_out())

    # Hyperparameter tuning with 5-fold stratified CV
    print("[3/6] Tuning DecisionTreeClassifier with 5-fold GridSearchCV...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [6, 8, 10, 12, None],
        "min_samples_split": [4, 8, 12],
        "min_samples_leaf": [2, 4, 6],
    }

    grid = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model: DecisionTreeClassifier = grid.best_estimator_

    # Evaluate on held-out test set
    print("[4/6] Evaluating best Decision Tree model on held-out test set...")
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    train_acc = float(accuracy_score(y_train, y_train_pred))
    test_acc = float(accuracy_score(y_test, y_test_pred))
    precision_w = float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0))
    recall_w = float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0))
    precision_m = float(precision_score(y_test, y_test_pred, average="macro", zero_division=0))
    recall_m = float(recall_score(y_test, y_test_pred, average="macro", zero_division=0))
    f1_m = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))

    cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv, scoring="accuracy")
    cm = confusion_matrix(y_test, y_test_pred).tolist()
    report_dict = classification_report(
        y_test, y_test_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    # Per-class metrics list
    per_class_metrics = []
    for cls in class_names:
        entry = report_dict[cls]
        per_class_metrics.append(
            {
                "career": cls,
                "precision": round(float(entry["precision"]) * 100, 2),
                "recall": round(float(entry["recall"]) * 100, 2),
                "f1_score": round(float(entry["f1-score"]) * 100, 2),
                "support": int(entry["support"]),
            }
        )

    # Feature importances (both grouped by original 10 features and detailed encoded)
    raw_importances = best_model.feature_importances_
    grouped: dict[str, float] = {col: 0.0 for col in ALL_FEATURES}
    detailed_importances = []
    for raw_name, imp in zip(encoded_feature_names, raw_importances):
        base_key, readable = humanize_feature_name(raw_name)
        grouped[base_key] = grouped.get(base_key, 0.0) + float(imp)
        if imp > 0.001:
            detailed_importances.append(
                {
                    "raw_feature": raw_name,
                    "base_feature": base_key,
                    "label": readable,
                    "importance": round(float(imp) * 100, 2),
                }
            )
    detailed_importances.sort(key=lambda x: x["importance"], reverse=True)

    feature_importance_grouped = [
        {
            "feature": key,
            "label": FRIENDLY_NAMES.get(key, key),
            "importance": round(val * 100, 2),
        }
        for key, val in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Build metrics bundle
    metrics = {
        "model_type": "DecisionTreeClassifier (scikit-learn)",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train_raw)),
        "test_rows": int(len(X_test_raw)),
        "num_classes": int(len(class_names)),
        "num_raw_features": int(len(ALL_FEATURES)),
        "num_encoded_features": int(len(encoded_feature_names)),
        "missing_values_handled": missing_before,
        "best_params": {k: (v if v is not None else "None") for k, v in grid.best_params_.items()},
        "tree_depth": int(best_model.get_depth()),
        "tree_leaves": int(best_model.get_n_leaves()),
        "tree_nodes": int(best_model.tree_.node_count),
        "train_accuracy": round(train_acc * 100, 2),
        "accuracy": round(test_acc * 100, 2),
        "precision": round(precision_w * 100, 2),
        "recall": round(recall_w * 100, 2),
        "f1_score": round(f1_w * 100, 2),
        "macro_precision": round(precision_m * 100, 2),
        "macro_recall": round(recall_m * 100, 2),
        "macro_f1": round(f1_m * 100, 2),
        "cv_mean_accuracy": round(float(cv_scores.mean()) * 100, 2),
        "cv_std_accuracy": round(float(cv_scores.std()) * 100, 2),
        "class_names": class_names,
        "class_distribution": {
            k: int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()
        },
        "confusion_matrix": cm,
        "per_class_metrics": per_class_metrics,
        "feature_importance": feature_importance_grouped,
        "feature_importance_detailed": detailed_importances[:15],
        "text_rules_preview": export_text(
            best_model,
            feature_names=[humanize_feature_name(f)[1] for f in encoded_feature_names],
            max_depth=3,
        ),
    }

    # Export tree JSON and static PNG
    print("[5/6] Exporting interactive tree JSON & Matplotlib PNG diagram...")
    tree_data = serialize_tree(best_model, encoded_feature_names, class_names, max_export_depth=4)
    export_tree_png(best_model, encoded_feature_names, class_names, TREE_PNG_PATH)

    # Save with Joblib
    print("[6/6] Saving model, preprocessor, and label encoder with Joblib...")
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(
        {
            "transformer": preprocessor,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "all_features": ALL_FEATURES,
            "encoded_feature_names": encoded_feature_names,
            "friendly_names": FRIENDLY_NAMES,
        },
        PREPROCESSOR_PATH,
    )
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    TREE_JSON_PATH.write_text(json.dumps(tree_data, indent=2), encoding="utf-8")

    print("\n=== SkillRoute AI Training Complete ===")
    print(f"Best Params      : {metrics['best_params']}")
    print(f"Tree Depth/Leaves: {metrics['tree_depth']} depth, {metrics['tree_leaves']} leaves")
    print(f"Train Accuracy   : {metrics['train_accuracy']}%")
    print(f"Test Accuracy    : {metrics['accuracy']}%")
    print(f"Precision (W)    : {metrics['precision']}%")
    print(f"Recall (W)       : {metrics['recall']}%")
    print(f"F1-Score (W)     : {metrics['f1_score']}%")
    print(f"5-Fold CV Acc    : {metrics['cv_mean_accuracy']}% +/- {metrics['cv_std_accuracy']}%")
    print(f"Saved artifacts  : {MODEL_DIR}")
    return metrics


if __name__ == "__main__":
    regen = "--regenerate" in sys.argv
    train_pipeline(regenerate_data=regen)
