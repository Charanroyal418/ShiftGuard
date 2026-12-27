"""Publication-style matplotlib plots generated strictly from actual Phase 4 outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


BG = "#F8F7F4"
INK = "#272525"
BURGUNDY = "#783744"
SLATE = "#4A5A6A"
SAGE = "#3E6B52"
BRASS = "#A07C48"
PALETTE = [BURGUNDY, SLATE, SAGE, BRASS, "#7B679A", "#B25B4C", "#4E808E"]


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C9C3BC")
    ax.spines["bottom"].set_color("#C9C3BC")
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(linestyle="--", alpha=0.35, color="#D4CEC7")


def plot_validation_model_comparison(
    task_id: str,
    model_results: list[dict[str, Any]],
    out_path: Path,
) -> str:
    """Bar chart comparing validation ROC-AUC, PR-AUC, and Balanced Accuracy across models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [r["model_name"] for r in model_results]
    roc_vals = [r["validation_metrics"].get("roc_auc") or 0.0 for r in model_results]
    pr_vals = [r["validation_metrics"].get("pr_auc") or 0.0 for r in model_results]
    bal_vals = [r["validation_metrics"].get("balanced_accuracy") or 0.0 for r in model_results]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(7.2, 1.15 * len(names)), 4.2), facecolor=BG)
    _style_ax(ax)

    ax.bar(x - w, roc_vals, width=w, label="Validation ROC-AUC", color=BURGUNDY, alpha=0.9)
    ax.bar(x, pr_vals, width=w, label="Validation PR-AUC", color=SLATE, alpha=0.9)
    ax.bar(x + w, bal_vals, width=w, label="Validation Balanced Acc", color=SAGE, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score", color=INK)
    ax.set_title(f"{task_id} — Validation Model Comparison", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_roc_and_pr_curves(
    task_id: str,
    y_val: np.ndarray,
    val_score_map: dict[str, np.ndarray],
    selected_model_name: str,
    y_test: np.ndarray,
    selected_test_scores: np.ndarray | None,
    out_path: Path,
) -> str:
    """Side-by-side Validation ROC/PR model curves + untouched Test curve for selected model."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.2, 4.4), facecolor=BG)
    _style_ax(ax_roc)
    _style_ax(ax_pr)

    if len(np.unique(y_val)) == 2:
        for idx, (mname, scores) in enumerate(val_score_map.items()):
            if scores is None or mname == "dummy":
                continue
            color = PALETTE[idx % len(PALETTE)]
            fpr, tpr, _ = roc_curve(y_val, scores)
            roc_v = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, label=f"Val: {mname} (AUC={roc_v:.3f})", color=color, linewidth=1.6, alpha=0.85)

            prec, rec, _ = precision_recall_curve(y_val, scores)
            pr_v = auc(rec, prec)
            ax_pr.plot(rec, prec, label=f"Val: {mname} (AUC={pr_v:.3f})", color=color, linewidth=1.6, alpha=0.85)

    if selected_test_scores is not None and len(np.unique(y_test)) == 2:
        fpr_t, tpr_t, _ = roc_curve(y_test, selected_test_scores)
        ax_roc.plot(
            fpr_t,
            tpr_t,
            label=f"TEST ({selected_model_name}, AUC={auc(fpr_t, tpr_t):.3f})",
            color="#000000",
            linestyle="--",
            linewidth=2.2,
        )
        prec_t, rec_t, _ = precision_recall_curve(y_test, selected_test_scores)
        ax_pr.plot(
            rec_t,
            prec_t,
            label=f"TEST ({selected_model_name}, AUC={auc(rec_t, prec_t):.3f})",
            color="#000000",
            linestyle="--",
            linewidth=2.2,
        )

    ax_roc.plot([0, 1], [0, 1], linestyle=":", color="#99928A", linewidth=1.0)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{task_id} — ROC Curves (Val vs Selected Test)")
    ax_roc.legend(frameon=False, fontsize=7.5, loc="lower right")

    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{task_id} — Precision-Recall Curves")
    ax_pr.legend(frameon=False, fontsize=7.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_confusion_matrix_heatmap(
    task_id: str,
    model_name: str,
    cm_dict: dict[str, int],
    out_path: Path,
    split_label: str = "Untouched Test Set",
) -> str:
    """Plot annotated 2x2 confusion matrix for selected model."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]], dtype=int)

    fig, ax = plt.subplots(figsize=(4.6, 4.0), facecolor=BG)
    im = ax.imshow(mat, cmap="PuRd", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Negative (0)", "Predicted Positive (1)"], fontsize=8.5)
    ax.set_yticklabels(["Actual Negative (0)", "Actual Positive (1)"], fontsize=8.5)

    labels_txt = [["TN", "FP"], ["FN", "TP"]]
    thresh = mat.max() / 2.0 if mat.max() else 0.5
    for i in range(2):
        for j in range(2):
            color = "#FFFFFF" if mat[i, j] > thresh else INK
            ax.text(j, i, f"{labels_txt[i][j]}\n{mat[i, j]}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    ax.set_title(f"{task_id}\n{model_name} ({split_label})", fontsize=10, fontweight="bold", color=INK, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_training_times(task_id: str, model_results: list[dict[str, Any]], out_path: Path) -> str:
    """Horizontal bar chart comparing model tuning + fitting durations."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [r["model_name"] for r in model_results]
    times = [r.get("train_duration_sec", 0.0) for r in model_results]

    fig, ax = plt.subplots(figsize=(6.8, max(3.2, 0.45 * len(names))), facecolor=BG)
    _style_ax(ax)
    y = np.arange(len(names))
    ax.barh(y, times, color=SLATE, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Tuning + Training Duration (seconds)")
    ax.set_title(f"{task_id} — Training Time Comparison", fontsize=10.5, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_imbalance_comparison(task_id: str, imb_rows: list[dict[str, Any]], out_path: Path) -> str | None:
    """Plot sensitivity, precision, and PR-AUC across imbalance handling strategies on CV."""
    if not imb_rows:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strategies = [r["strategy"] for r in imb_rows]
    sens = [r["cv_sensitivity_mean"] for r in imb_rows]
    prec = [r["cv_precision_mean"] for r in imb_rows]
    prauc = [r["cv_pr_auc_mean"] for r in imb_rows]

    x = np.arange(len(strategies))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3.8), facecolor=BG)
    _style_ax(ax)
    ax.bar(x - w, sens, width=w, label="CV Sensitivity", color=BURGUNDY)
    ax.bar(x, prec, width=w, label="CV Precision", color=SLATE)
    ax.bar(x + w, prauc, width=w, label="CV PR-AUC", color=SAGE)
    ax.set_xticks(x)
    ax.set_xticklabels(strategies)
    ax.set_ylim(0.0, 1.08)
    ax.set_title(f"{task_id} — Imbalance Handling Comparison (Train CV Only)", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)
