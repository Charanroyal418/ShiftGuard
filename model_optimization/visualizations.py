"""Diagnostic charts for ML optimization: ROC, PR, Calibration, Threshold sweeps, and Confusion Matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def plot_roc_pr_calibration_threshold(
    task_id: str,
    model_label: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    frozen_threshold: float,
    out_path: Path,
) -> str:
    """Plot 2x2 diagnostic grid: ROC (Val vs Test), PR, Calibration curve, and Validation Threshold sweep."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

    # 1. ROC curves
    ax = axes[0, 0]
    if len(np.unique(y_val)) == 2:
        fpr_v, tpr_v, _ = roc_curve(y_val, val_scores)
        ax.plot(fpr_v, tpr_v, label=f"Val (AUC={roc_auc_score(y_val, val_scores):.3f})", color="#64748B", lw=1.8)
    if len(np.unique(y_test)) == 2:
        fpr_t, tpr_t, _ = roc_curve(y_test, test_scores)
        ax.plot(fpr_t, tpr_t, label=f"Test (AUC={roc_auc_score(y_test, test_scores):.3f})", color="#0F766E", lw=2.2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title(f"{task_id}: ROC Curve ({model_label})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 2. PR curves
    ax = axes[0, 1]
    if len(np.unique(y_val)) == 2:
        p_v, r_v, _ = precision_recall_curve(y_val, val_scores)
        ax.plot(r_v, p_v, label=f"Val (PR-AUC={average_precision_score(y_val, val_scores):.3f})", color="#64748B", lw=1.8)
    if len(np.unique(y_test)) == 2:
        p_t, r_t, _ = precision_recall_curve(y_test, test_scores)
        ax.plot(r_t, p_t, label=f"Test (PR-AUC={average_precision_score(y_test, test_scores):.3f})", color="#0F766E", lw=2.2)
    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall / Sensitivity")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 3. Calibration curve (test uncalibrated raw scores of candidate)
    ax = axes[1, 0]
    try:
        n_bins = min(8, max(3, len(y_test) // 6))
        prob_true, prob_pred = calibration_curve(y_test, np.clip(test_scores, 0.0, 1.0), n_bins=n_bins, strategy="quantile")
        ax.plot(prob_pred, prob_true, "o-", color="#0F766E", label="Test empirical")
    except Exception:
        pass
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Ideal")
    ax.set_title("Probability Calibration Profile")
    ax.set_xlabel("Mean Predicted Score")
    ax.set_ylabel("Empirical Positive Fraction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 4. Validation threshold trade-off
    ax = axes[1, 1]
    thrs = np.linspace(0.15, 0.85, 36)
    accs, senss, specs = [], [], []
    for t in thrs:
        yp = (val_scores >= t).astype(int)
        accs.append(float(np.mean(yp == y_val)))
        pos = y_val == 1
        neg = y_val == 0
        senss.append(float(np.mean(yp[pos] == 1)) if np.any(pos) else 0.0)
        specs.append(float(np.mean(yp[neg] == 0)) if np.any(neg) else 0.0)
    ax.plot(thrs, accs, label="Val Accuracy", color="#1E293B", lw=1.8)
    ax.plot(thrs, senss, label="Val Sensitivity", color="#DC2626", lw=1.6)
    ax.plot(thrs, specs, label="Val Specificity", color="#0F766E", lw=1.6)
    ax.axvline(frozen_threshold, color="#D97706", ls="--", lw=1.6, label=f"Frozen thr={frozen_threshold:.3f}")
    ax.set_title("Validation-Only Threshold Tradeoff")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Metric Value")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_before_after_summary(comparison_rows: list[dict[str, Any]], out_path: Path) -> str:
    """Bar chart comparing Baseline vs Optimized held-out test Balanced Accuracy & ROC-AUC."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = [r["task_id"] for r in comparison_rows]
    old_acc = [float(r.get("previous_accuracy") or 0.0) * 100.0 for r in comparison_rows]
    new_acc = [float(r.get("new_accuracy") or 0.0) * 100.0 for r in comparison_rows]
    x = np.arange(len(tasks))
    w = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - w / 2, old_acc, width=w, label="Previous Baseline Test Acc (%)", color="#94A3B8")
    ax.bar(x + w / 2, new_acc, width=w, label="Optimized Test Acc (%)", color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("ShiftGuard Model Optimization — Baseline vs. Optimized Held-Out Test Accuracy")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)
