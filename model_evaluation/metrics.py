"""Reusable Phase 4 binary and multiclass evaluation metrics, thresholds, and bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if np.isnan(f) or np.isinf(f) else round(f, 6)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute binary clinical evaluation metrics, handling single-class / undefined cases safely."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty array.")

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    specificity = tn / (tn + fp) if (tn + fp) > 0 else None
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else None

    unique_true = np.unique(yt)
    roc_auc = None
    pr_auc = None
    if y_score is not None and len(unique_true) == 2:
        ys = np.asarray(y_score, dtype=float)
        if np.isfinite(ys).all():
            roc_auc = float(roc_auc_score(yt, ys))
            pr_auc = float(average_precision_score(yt, ys))

    mcc = float(matthews_corrcoef(yt, yp)) if len(np.unique(yp)) > 1 and len(unique_true) > 1 else 0.0

    return {
        "n_samples": int(len(yt)),
        "positive_support": int((yt == 1).sum()),
        "negative_support": int((yt == 0).sum()),
        "accuracy": _safe_float(accuracy_score(yt, yp)),
        "balanced_accuracy": _safe_float(balanced_accuracy_score(yt, yp)),
        "precision": _safe_float(precision_score(yt, yp, zero_division=0)),
        "recall_sensitivity": _safe_float(sensitivity),
        "specificity": _safe_float(specificity),
        "f1": _safe_float(f1_score(yt, yp, zero_division=0)),
        "roc_auc": _safe_float(roc_auc),
        "pr_auc": _safe_float(pr_auc),
        "mcc": _safe_float(mcc),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    labels: list[int] | None = None,
) -> dict[str, Any]:
    """Compute multiclass metrics with per-class support and safe OvR ROC-AUC."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    cls_labels = labels if labels is not None else sorted(np.unique(np.concatenate([yt, yp])).tolist())
    prec, rec, f1s, sup = precision_recall_fscore_support(yt, yp, labels=cls_labels, zero_division=0)
    per_class = {
        str(lbl): {
            "precision": _safe_float(prec[i]),
            "recall": _safe_float(rec[i]),
            "f1": _safe_float(f1s[i]),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(cls_labels)
    }

    ovr_auc = None
    if y_proba is not None and len(np.unique(yt)) == len(cls_labels) and len(cls_labels) > 2:
        try:
            ovr_auc = float(roc_auc_score(yt, y_proba, multi_class="ovr", labels=cls_labels))
        except ValueError:
            ovr_auc = None

    return {
        "n_samples": int(len(yt)),
        "accuracy": _safe_float(accuracy_score(yt, yp)),
        "balanced_accuracy": _safe_float(balanced_accuracy_score(yt, yp)),
        "macro_f1": _safe_float(f1_score(yt, yp, average="macro", zero_division=0)),
        "weighted_f1": _safe_float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "ovr_roc_auc": _safe_float(ovr_auc),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(yt, yp, labels=cls_labels).tolist(),
    }


def select_validation_threshold(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    min_sensitivity: float = 0.75,
    score_kind: str = "probability",
) -> dict[str, Any]:
    """Select an operating decision threshold STRICTLY on validation predictions.

    Prefers threshold maximizing balanced accuracy subject to recall >= min_sensitivity;
    falls back to best unconstrained balanced accuracy when sensitivity constraint is infeasible.
    """
    yv = np.asarray(y_val, dtype=int)
    scores = np.asarray(val_scores, dtype=float)
    default_thr = 0.50 if score_kind == "probability" else 0.0

    default_metrics = compute_binary_metrics(yv, (scores >= default_thr).astype(int), scores)
    if len(np.unique(scores)) <= 1 or len(np.unique(yv)) < 2:
        return {
            "selected_threshold": round(default_thr, 6),
            "default_threshold": round(default_thr, 6),
            "selection_rationale": "Constant/single-class validation scores; retained default threshold.",
            "validation_at_default": default_metrics,
            "validation_at_selected": default_metrics,
        }

    quantiles = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 37)))
    candidates = np.unique(np.append(quantiles, default_thr))

    constrained_best: tuple[float, float, dict[str, Any]] | None = None
    unconstrained_best: tuple[float, float, dict[str, Any]] | None = None

    for thr in candidates:
        preds = (scores >= thr).astype(int)
        m = compute_binary_metrics(yv, preds, scores)
        bal_acc = m["balanced_accuracy"] or 0.0
        sens = m["recall_sensitivity"] or 0.0
        # Break ties closer to default threshold
        score_tuple = (bal_acc, -abs(float(thr) - default_thr))
        if unconstrained_best is None or score_tuple > (unconstrained_best[0], -abs(unconstrained_best[1] - default_thr)):
            unconstrained_best = (bal_acc, float(thr), m)
        if sens >= min_sensitivity:
            if constrained_best is None or score_tuple > (constrained_best[0], -abs(constrained_best[1] - default_thr)):
                constrained_best = (bal_acc, float(thr), m)

    if constrained_best is not None:
        chosen_thr = constrained_best[1]
        chosen_metrics = constrained_best[2]
        rationale = (
            f"Validation balanced accuracy maximized ({chosen_metrics['balanced_accuracy']}) "
            f"subject to sensitivity >= {min_sensitivity:.2f} (research threshold only)."
        )
    else:
        assert unconstrained_best is not None
        chosen_thr = unconstrained_best[1]
        chosen_metrics = unconstrained_best[2]
        rationale = (
            f"No threshold met sensitivity >= {min_sensitivity:.2f} without collapse; "
            f"selected validation balanced-accuracy optimum ({chosen_metrics['balanced_accuracy']})."
        )

    return {
        "selected_threshold": round(chosen_thr, 6),
        "default_threshold": round(default_thr, 6),
        "selection_rationale": rationale,
        "validation_at_default": default_metrics,
        "validation_at_selected": chosen_metrics,
    }


def bootstrap_binary_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    n_resamples: int = 400,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, dict[str, float | None]]:
    """Compute bootstrap CIs on test set, clustering by patient_id when groups are provided."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    ys = np.asarray(y_score, dtype=float) if y_score is not None else None
    rng = np.random.default_rng(random_state)

    alpha = (1.0 - confidence_level) / 2.0
    metric_keys = ("accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc")
    collected: dict[str, list[float]] = {k: [] for k in metric_keys}

    if group_ids is not None and len(group_ids) == len(yt):
        # Cluster bootstrap at unique patient level so correlated recordings stay together.
        groups = np.asarray(group_ids)
        unique_g = np.unique(groups)
        group_to_idx = {g: np.where(groups == g)[0] for g in unique_g}
        for _ in range(n_resamples):
            sampled_g = rng.choice(unique_g, size=len(unique_g), replace=True)
            idx = np.concatenate([group_to_idx[g] for g in sampled_g])
            m = compute_binary_metrics(yt[idx], yp[idx], ys[idx] if ys is not None else None)
            for k in metric_keys:
                if m[k] is not None:
                    collected[k].append(float(m[k]))
    else:
        n = len(yt)
        for _ in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            m = compute_binary_metrics(yt[idx], yp[idx], ys[idx] if ys is not None else None)
            for k in metric_keys:
                if m[k] is not None:
                    collected[k].append(float(m[k]))

    intervals: dict[str, dict[str, float | None]] = {}
    for k in metric_keys:
        vals = collected[k]
        if len(vals) < 10:
            intervals[k] = {"lower": None, "upper": None}
        else:
            intervals[k] = {
                "lower": round(float(np.quantile(vals, alpha)), 4),
                "upper": round(float(np.quantile(vals, 1.0 - alpha)), 4),
            }
    return intervals
