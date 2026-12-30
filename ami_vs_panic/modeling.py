"""Safety-gated, patient-disjoint ML evaluation for compatible ED AMI vs. Panic cohorts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from ami_vs_panic import AMI_PANIC_PROCESSED_DIR, PROJECT_ROOT


NUMERIC_FEATURES = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_numeric", "acuity")
CATEGORICAL_FEATURES = ("gender", "arrival_transport")


def _specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def _evaluate_binary(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall_sensitivity_ami": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "specificity_panic": round(_specificity(y_true, preds), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(np.unique(y_true)) == 2 else None,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if len(np.unique(y_true)) == 2 else None,
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }


def train_and_evaluate_if_eligible(
    processed_csv: Path,
    dataset_id: str,
    min_patients_per_class: int = 20,
) -> dict[str, Any] | None:
    """Train sensitivity-prioritized, calibrated models ONLY when patient-disjoint ED counts suffice."""
    if not processed_csv.is_file():
        return None

    df = pd.read_csv(processed_csv)
    labeled = df[df["binary_ami_vs_panic_label"].isin([0, 1])].copy()
    if labeled.empty:
        return None

    pos_patients = int(labeled[labeled["binary_ami_vs_panic_label"] == 1]["subject_id"].nunique())
    neg_patients = int(labeled[labeled["binary_ami_vs_panic_label"] == 0]["subject_id"].nunique())
    if pos_patients < min_patients_per_class or neg_patients < min_patients_per_class:
        return None

    num_cols = [c for c in NUMERIC_FEATURES if c in labeled.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in labeled.columns]
    X = labeled[num_cols + cat_cols].copy()
    y = labeled["binary_ami_vs_panic_label"].astype(int).to_numpy()
    groups = labeled["subject_id"].to_numpy()

    # Patient-level train+val / test (80/20), then train / val (75/25 of 80%)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    trainval_idx, test_idx = next(gss_test.split(X, y, groups=groups))
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_rel, val_rel = next(gss_val.split(X.iloc[trainval_idx], y[trainval_idx], groups=groups[trainval_idx]))
    tr_idx, val_idx = trainval_idx[tr_rel], trainval_idx[val_rel]

    assert set(groups[tr_idx]).isdisjoint(groups[test_idx])
    assert set(groups[val_idx]).isdisjoint(groups[test_idx])

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]),
                cat_cols,
            ),
        ]
    )

    candidates: dict[str, Any] = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "svm_rbf": SVC(probability=True, class_weight="balanced", random_state=42),
    }
    try:
        from xgboost import XGBClassifier

        n_pos = max(1, int((y[tr_idx] == 1).sum()))
        n_neg = max(1, int((y[tr_idx] == 0).sum()))
        candidates["xgboost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=n_neg / n_pos,
            eval_metric="logloss",
            random_state=42,
        )
    except ImportError:
        pass

    comparisons: list[dict[str, Any]] = []
    best_model_name = ""
    best_roc = -1.0
    best_bundle: dict[str, Any] | None = None

    for name, est in candidates.items():
        pipe = Pipeline([("pre", pre), ("clf", est)])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        try:
            from sklearn.frozen import FrozenEstimator

            cal = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
            cal.fit(X.iloc[val_idx], y[val_idx])
        except ImportError:
            cal = CalibratedClassifierCV(pipe, method="sigmoid", cv="prefit")
            cal.fit(X.iloc[val_idx], y[val_idx])

        val_probs = cal.predict_proba(X.iloc[val_idx])[:, 1]
        # Threshold prioritizing high AMI sensitivity (recall >= 0.90 when feasible on val)
        thr = 0.5
        best_f1_at_sens = -1.0
        for candidate_thr in np.linspace(0.10, 0.60, 51):
            m_val = _evaluate_binary(y[val_idx], val_probs, float(candidate_thr))
            if m_val["recall_sensitivity_ami"] >= 0.90 and m_val["f1"] > best_f1_at_sens:
                best_f1_at_sens = m_val["f1"]
                thr = float(candidate_thr)

        test_probs = cal.predict_proba(X.iloc[test_idx])[:, 1]
        test_metrics = _evaluate_binary(y[test_idx], test_probs, thr)
        row = {
            "model_name": name,
            "selected_threshold": round(thr, 3),
            "validation_roc_auc": _evaluate_binary(y[val_idx], val_probs, thr)["roc_auc"],
            "test_metrics": test_metrics,
        }
        comparisons.append(row)
        val_auc = row["validation_roc_auc"] or 0.0
        if val_auc > best_roc:
            best_roc = val_auc
            best_model_name = name
            best_bundle = {"model": cal, "threshold": thr, "features": num_cols + cat_cols}

    model_dir = AMI_PANIC_PROCESSED_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    if best_bundle is not None:
        joblib.dump(best_bundle, model_dir / f"{dataset_id}_{best_model_name}.joblib")

    report = {
        "dataset_id": dataset_id,
        "selected_model": best_model_name,
        "split_counts": {
            "train_stays": int(len(tr_idx)),
            "val_stays": int(len(val_idx)),
            "test_stays": int(len(test_idx)),
            "unique_patients_total": int(labeled["subject_id"].nunique()),
        },
        "model_comparisons": comparisons,
        "clinical_safety_note": (
            "Model trained strictly for retrospective research evaluation; cannot rule out acute MI."
        ),
    }
    return report
