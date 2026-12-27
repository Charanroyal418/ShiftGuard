"""Publication-quality Phase 5 reliability charts generated strictly from experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve


BG = "#F8F7F4"
INK = "#272525"
BURGUNDY = "#783744"
SLATE = "#4A5A6A"
SAGE = "#3E6B52"
BRASS = "#A07C48"


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C9C3BC")
    ax.spines["bottom"].set_color("#C9C3BC")
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(linestyle="--", alpha=0.35, color="#D4CEC7")


def plot_calibration_and_confidence(
    task_id: str,
    uncal_eval: dict[str, Any],
    cal_eval: dict[str, Any],
    cal_method: str,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    out_path: Path,
) -> str:
    """Reliability diagram (before vs after calibration) + confidence histogram."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), facecolor=BG)
    _style(ax1)
    _style(ax2)

    def _pts(eval_dict: dict[str, Any]) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for b in eval_dict["reliability_bins"]:
            if b["count"] > 0 and b["mean_pred_prob"] is not None:
                xs.append(b["mean_pred_prob"])
                ys.append(b["empirical_positive_rate"])
        return xs, ys

    ax1.plot([0, 1], [0, 1], linestyle=":", color="#8A837C", label="Perfect Calibration")
    ux, uy = _pts(uncal_eval)
    cx, cy = _pts(cal_eval)
    ax1.plot(ux, uy, marker="o", color=SLATE, label=f"Uncalibrated (ECE={uncal_eval['ece_positive_class']:.3f})")
    ax1.plot(cx, cy, marker="s", color=BURGUNDY, label=f"{cal_method} (ECE={cal_eval['ece_positive_class']:.3f})")
    ax1.set_xlabel("Mean Predicted Positive Probability")
    ax1.set_ylabel("Empirical Positive Fraction")
    ax1.set_title(f"{task_id} — Reliability Diagram")
    ax1.legend(frameon=False, fontsize=8)

    conf_raw = np.maximum(raw_probs, 1.0 - raw_probs)
    conf_cal = np.maximum(cal_probs, 1.0 - cal_probs)
    ax2.hist(conf_raw, bins=12, alpha=0.55, color=SLATE, label="Uncalibrated Confidence")
    ax2.hist(conf_cal, bins=12, alpha=0.55, color=BURGUNDY, label=f"{cal_method} Confidence")
    ax2.set_xlabel("Predicted Max Class Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title(f"{task_id} — Confidence Distribution")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_uncertainty_and_risk_coverage(
    task_id: str,
    y_eval: np.ndarray,
    cal_probs: np.ndarray,
    decision_threshold: float,
    entropy_vals: np.ndarray,
    chosen_entropy_thr: float,
    val_curve: list[dict[str, Any]],
    out_path: Path,
) -> str:
    """Plot entropy distributions (correct vs error) alongside risk-coverage trade-off curve."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), facecolor=BG)
    _style(ax1)
    _style(ax2)

    preds = (np.asarray(cal_probs) >= decision_threshold).astype(int)
    correct = np.asarray(y_eval, dtype=int) == preds
    ax1.hist(entropy_vals[correct], bins=14, alpha=0.65, color=SAGE, label=f"Correct (n={correct.sum()})")
    if (~correct).any():
        ax1.hist(entropy_vals[~correct], bins=14, alpha=0.70, color=BURGUNDY, label=f"Errors (n={(~correct).sum()})")
    ax1.axvline(chosen_entropy_thr, color="#000000", linestyle="--", label=f"Abstention Thr={chosen_entropy_thr:.3f}")
    ax1.set_xlabel("Normalized Predictive Entropy H(p)/ln(2)")
    ax1.set_ylabel("Sample Count")
    ax1.set_title(f"{task_id} — Uncertainty Distribution")
    ax1.legend(frameon=False, fontsize=8)

    covs = [r["coverage"] for r in val_curve]
    risks = [r["selective_risk_error"] for r in val_curve]
    ax2.plot(covs, risks, marker="o", markersize=4, color=BURGUNDY, linewidth=1.8)
    ax2.set_xlabel("Coverage (Fraction Accepted)")
    ax2.set_ylabel("Selective Risk (Error Rate Among Accepted)")
    ax2.set_title(f"{task_id} — Validation Risk–Coverage Curve")
    ax2.set_xlim(0.0, 1.05)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_ood_analysis(
    task_id: str,
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    maha_threshold: float,
    shift_label: str,
    out_path: Path,
) -> str:
    """Plot ID vs OOD Mahalanobis distributions and ROC curve."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), facecolor=BG)
    _style(ax1)
    _style(ax2)

    ax1.hist(id_scores, bins=20, alpha=0.6, density=True, color=SAGE, label=f"In-Distribution (n={len(id_scores)})")
    ax1.hist(ood_scores, bins=20, alpha=0.6, density=True, color=BURGUNDY, label=f"{shift_label} (n={len(ood_scores)})")
    ax1.axvline(maha_threshold, color="#000000", linestyle="--", label=f"Val 95% Thr={maha_threshold:.2f}")
    ax1.set_xlabel("Regularized Mahalanobis Distance")
    ax1.set_ylabel("Density")
    ax1.set_title(f"{task_id} — OOD Score Distribution")
    ax1.legend(frameon=False, fontsize=7.5)

    y_ood = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    s_ood = np.concatenate([id_scores, ood_scores])
    fpr, tpr, _ = roc_curve(y_ood, s_ood)
    ax2.plot(fpr, tpr, color=BURGUNDY, linewidth=2.0, label=f"Mahalanobis (AUROC={auc(fpr, tpr):.3f})")
    ax2.plot([0, 1], [0, 1], linestyle=":", color="#8A837C")
    ax2.set_xlabel("In-Distribution False Positive Rate")
    ax2.set_ylabel("OOD True Positive Rate")
    ax2.set_title(f"{task_id} — OOD Detection ROC")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_robustness_degradation(
    task_id: str,
    robustness_rows: list[dict[str, Any]],
    out_path: Path,
) -> str:
    """Plot ROC-AUC & Abstention Rate across missingness / noise stress-test severities."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['perturbation_type'].replace('_', ' ')}\n({r['severity']})" for r in robustness_rows]
    aucs = [r["perturbed_roc_auc"] or 0.0 for r in robustness_rows]
    absts = [r["abstention_rate"] for r in robustness_rows]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(7.6, 1.05 * len(labels)), 4.4), facecolor=BG)
    _style(ax)
    ax.plot(x, aucs, marker="o", color=BURGUNDY, linewidth=2.0, label="ROC-AUC under Perturbation")
    ax.bar(x, absts, width=0.42, alpha=0.35, color=SLATE, label="Abstention Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score / Rate")
    ax.set_title(f"{task_id} — Robustness & Abstention Stress Profile")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_policy_ablation(
    task_id: str,
    ablation_dict: dict[str, Any],
    out_path: Path,
) -> str:
    """Plot Coverage vs Balanced Accuracy & Error Risk across all 5 ablation stages."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "stage_1_uncalibrated_baseline",
        "stage_2_calibrated_only",
        "stage_3_uncertainty_abstention",
        "stage_4_ood_gate",
        "stage_5_combined_policy",
    ]
    names = ["1. Uncal", "2. Calibrated", "3. Unc Abstain", "4. OOD Gate", "5. Combined"]
    covs = [ablation_dict[k]["coverage"] for k in keys]
    bals = [ablation_dict[k]["balanced_accuracy"] or 0.0 for k in keys]
    errs = [ablation_dict[k]["selective_risk_error"] or 0.0 for k in keys]

    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.0, 4.1), facecolor=BG)
    _style(ax)
    ax.bar(x - w, bals, width=w, color=BURGUNDY, label="Accepted Balanced Acc")
    ax.bar(x, covs, width=w, color=SAGE, label="Coverage")
    ax.bar(x + w, errs, width=w, color=SLATE, label="Selective Error Risk")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, 1.08)
    ax.set_title(f"{task_id} — Reliability Policy Ablation")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)
