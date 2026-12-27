"""Training-only class imbalance comparison utilities (unweighted, class weights, fold-only SMOTE)."""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from model_training.model_zoo import build_estimator


def build_imbalance_pipeline(
    model_name: str,
    strategy: str,
    y_train: np.ndarray,
    random_state: int = 42,
    max_minority_per_fold: int | None = None,
) -> Any:
    """Create an estimator or training-only SMOTE imblearn Pipeline."""
    yt = np.asarray(y_train, dtype=int)
    pos = int((yt == 1).sum())
    neg = int((yt == 0).sum())
    minority = max_minority_per_fold if max_minority_per_fold is not None else min(pos, neg)

    if strategy == "unweighted":
        return build_estimator(model_name, random_state=random_state, class_weight=None, scale_pos_weight=1.0)

    if strategy == "class_weight":
        spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
        cw = "balanced"
        return build_estimator(model_name, random_state=random_state, class_weight=cw, scale_pos_weight=spw)

    if strategy == "smote_train_only":
        base = build_estimator(model_name, random_state=random_state, class_weight=None, scale_pos_weight=1.0)
        if minority <= 1:
            return base
        k_neighbors = min(5, max(1, minority - 1))
        return ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=random_state, k_neighbors=k_neighbors)),
                ("clf", base),
            ]
        )

    raise ValueError(f"Unsupported imbalance strategy '{strategy}'.")


def evaluate_imbalance_strategies_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str = "logistic_regression",
    strategies: tuple[str, ...] = ("unweighted", "class_weight", "smote_train_only"),
    cv_folds: int = 3,
    groups: np.ndarray | None = None,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Compare unweighted, class-weighted, and CV-fold-only SMOTE without touching val or test splits."""
    yt = np.asarray(y_train, dtype=int)
    min_class = int(min((yt == 0).sum(), (yt == 1).sum()))
    n_splits = max(2, min(cv_folds, min_class))

    if groups is not None and len(np.unique(groups)) >= n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_iter = list(cv.split(X_train, yt, groups=groups))
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_iter = list(cv.split(X_train, yt))

    fold_minority = min(int(min((yt[tr] == 0).sum(), (yt[tr] == 1).sum())) for tr, _ in split_iter)

    rows: list[dict[str, Any]] = []
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "recall": "recall",
        "precision": make_scorer(precision_score, zero_division=0),
        "balanced_accuracy": "balanced_accuracy",
    }
    for strat in strategies:
        est = build_imbalance_pipeline(
            model_name,
            strat,
            yt,
            random_state=random_state,
            max_minority_per_fold=fold_minority,
        )
        cv_res = cross_validate(est, X_train, yt, cv=split_iter, scoring=scoring, n_jobs=1)
        rows.append(
            {
                "model_name": model_name,
                "strategy": strat,
                "cv_folds": n_splits,
                "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "cv_pr_auc_mean": round(float(np.mean(cv_res["test_average_precision"])), 4),
                "cv_sensitivity_mean": round(float(np.mean(cv_res["test_recall"])), 4),
                "cv_precision_mean": round(float(np.mean(cv_res["test_precision"])), 4),
                "cv_balanced_acc_mean": round(float(np.mean(cv_res["test_balanced_accuracy"])), 4),
            }
        )
    return rows
