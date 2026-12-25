"""
ml/baseline.py

Trains and evaluates untuned baseline models (DummyClassifier and LogisticRegression)
using the exact same deterministic train/test split and ColumnTransformer preprocessor
as the primary Random Forest pipeline.

Saves baseline results to data/ml_baseline_results.json and updates
data/ml_evaluation_report.json under the "baseline_comparison" key if present.
"""

import json
from pathlib import Path
from typing import Any, Dict, List
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from ml.data_loader import load_and_split_data
from ml.pipeline import build_preprocessor


def evaluate_baseline_model(
    name: str,
    pipeline: Pipeline,
    X_train,
    y_train,
    X_test,
    y_test,
    is_dummy: bool = False,
) -> Dict[str, Any]:
    """
    Fits a baseline pipeline exclusively on X_train/y_train and evaluates once on X_test/y_test.
    """
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    if is_dummy:
        roc_auc = 0.5
    else:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_proba))

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[ml.baseline] {name}: "
        f"Acc={accuracy:.4%} | Prec={precision:.4%} | Rec={recall:.4%} | "
        f"F1={f1:.4%} | ROC-AUC={roc_auc:.4f}"
    )

    return {
        "model_name": name,
        "metrics": {
            "accuracy": round(accuracy, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "roc_auc": round(roc_auc, 6),
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "raw": [int(tn), int(fp), int(fn), int(tp)],
        },
    }


def run_baselines(
    baseline_out: Path = Path("data/ml_baseline_results.json"),
    eval_report_path: Path = Path("data/ml_evaluation_report.json"),
) -> Dict[str, Any]:
    """
    Runs DummyClassifier(most_frequent) and LogisticRegression(max_iter=1000, random_state=42)
    on the deterministic NIDS split and persists results to JSON.
    """
    X_train, X_test, y_train, y_test, feature_names = load_and_split_data()

    dummy_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features=feature_names)),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]
    )

    logreg_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features=feature_names)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    dummy_result = evaluate_baseline_model(
        name="DummyClassifier (most_frequent)",
        pipeline=dummy_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        is_dummy=True,
    )

    logreg_result = evaluate_baseline_model(
        name="LogisticRegression (max_iter=1000)",
        pipeline=logreg_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        is_dummy=False,
    )

    baseline_comparison = {
        "dummy_most_frequent": dummy_result,
        "logistic_regression": logreg_result,
    }

    payload: Dict[str, Any] = {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "num_features": int(len(feature_names)),
        "models": baseline_comparison,
    }

    baseline_out.parent.mkdir(parents=True, exist_ok=True)
    with open(baseline_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[ml.baseline] Saved baseline results to {baseline_out}")

    # Update evaluation report in place if it already exists
    if eval_report_path.exists():
        with open(eval_report_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)
        report_data["baseline_comparison"] = baseline_comparison
        with open(eval_report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)
        print(f"[ml.baseline] Updated baseline_comparison in {eval_report_path}")

    return payload


if __name__ == "__main__":
    run_baselines()
