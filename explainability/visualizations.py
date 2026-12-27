"""High-resolution Phase 6 XAI visualizations generated strictly from real model outputs (zero PII)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap


BG = "#F8F7F4"
INK = "#272525"
BURGUNDY = "#783744"
SLATE = "#4A5A6A"
SAGE = "#3E6B52"


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C9C3BC")
    ax.spines["bottom"].set_color("#C9C3BC")
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(linestyle="--", alpha=0.35, color="#D4CEC7")


def plot_global_importance_comparison(
    task_id: str,
    model_name: str,
    grouped_rows: list[dict[str, Any]],
    out_path: Path,
    top_n: int = 12,
) -> str:
    """Plot Top-N original features by Mean |SHAP| alongside summed Permutation Importance."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = grouped_rows[:top_n][::-1]
    names = [r["feature"] for r in rows]
    shaps = [r["mean_abs_shap"] for r in rows]
    perms = [max(0.0, r["permutation_importance_sum"]) for r in rows]

    y = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, max(4.0, 0.38 * len(names))), facecolor=BG, sharey=True)
    _style(ax1)
    _style(ax2)

    ax1.barh(y, shaps, color=BURGUNDY, alpha=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.set_xlabel("Mean |SHAP Attribution|")
    ax1.set_title("Grouped SHAP Importance")

    ax2.barh(y, perms, color=SLATE, alpha=0.9)
    ax2.set_xlabel("Summed Permutation Drop (ROC-AUC)")
    ax2.set_title("Permutation Importance")

    fig.suptitle(f"{task_id} ({model_name}) — Global Feature Importance (Non-Causal)", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_shap_beeswarm(
    task_id: str,
    model_name: str,
    shap_matrix: np.ndarray,
    X_sample: np.ndarray,
    transformed_names: list[str],
    out_path: Path,
    max_display: int = 12,
) -> str:
    """Generate native SHAP summary beeswarm plot on de-identified transformed inputs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.6, 5.2), facecolor=BG)
    shap.summary_plot(
        shap_matrix,
        features=X_sample,
        feature_names=transformed_names,
        max_display=max_display,
        show=False,
    )
    plt.title(f"{task_id} ({model_name}) — SHAP Summary Beeswarm", fontsize=10.5, fontweight="bold", color=INK)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close("all")
    return str(out_path)


def plot_local_feature_contributions(
    task_id: str,
    model_name: str,
    local_explanation: dict[str, Any],
    out_path: Path,
    top_n: int = 8,
) -> str:
    """Plot horizontal signed feature contribution bar chart for an ACCEPTED local record."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    contribs = (local_explanation.get("feature_contributions") or [])[:top_n][::-1]
    labels = [
        f"{c['feature']} = {c['raw_value']}" if c.get("raw_value") is not None else c["feature"]
        for c in contribs
    ]
    vals = [c["contribution"] for c in contribs]
    colors = [BURGUNDY if v > 0 else SLATE for v in vals]

    fig, ax = plt.subplots(figsize=(8.4, max(3.6, 0.44 * max(len(labels), 3))), facecolor=BG)
    _style(ax)
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, alpha=0.9)
    ax.axvline(0.0, color=INK, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(f"Signed Contribution ({local_explanation.get('output_scale', 'score')})")
    ax.set_title(
        f"{task_id} ({model_name}) — Local Attribution Example\n"
        f"Base={local_explanation.get('baseline_output')} | Cal Prob={local_explanation.get('calibrated_probability')}",
        fontsize=10,
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_pdp_and_ice(
    task_id: str,
    model_name: str,
    pdp_items: list[dict[str, Any]],
    out_path: Path,
) -> str | None:
    """Plot Partial Dependence & Individual Conditional Expectation curves for top numeric features."""
    if not pdp_items:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pdp_items)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 3.9), facecolor=BG)
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, item in enumerate(pdp_items):
        ax = axes_arr[idx]
        _style(ax)
        gx = item["grid_values"]
        for ice_line in item["individual"]:
            ax.plot(gx, ice_line, color=SLATE, alpha=0.18, linewidth=0.9)
        ax.plot(gx, item["average"], color=BURGUNDY, linewidth=2.3, label="Mean PDP")
        ax.set_xlabel(f"Standardized {item['original_feature']}")
        ax.set_ylabel("Predicted Positive Probability")
        ax.set_title(f"PDP + ICE: {item['original_feature']}")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(f"{task_id} ({model_name}) — Partial Dependence & ICE", fontsize=10.5, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_quality_and_runtime_summary(
    quality_by_task: dict[str, dict[str, Any]],
    out_path: Path,
) -> str:
    """Cross-task visualization of Top-3 masking faithfulness drop vs control and explainer runtime."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = list(quality_by_task.keys())
    top3_drops = [quality_by_task[t]["faithfulness_top3_pos_mask_mean_prob_drop"] for t in tasks]
    bot3_ctrl = [quality_by_task[t]["faithfulness_bottom3_control_abs_prob_shift"] for t in tasks]
    runtimes = [quality_by_task[t]["runtime_ms_per_sample"] for t in tasks]

    x = np.arange(len(tasks))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), facecolor=BG)
    _style(ax1)
    _style(ax2)

    w = 0.34
    ax1.bar(x - w / 2, top3_drops, width=w, color=BURGUNDY, label="Top-3 Pos Masked Prob Drop")
    ax1.bar(x + w / 2, bot3_ctrl, width=w, color=SAGE, label="Bottom-3 Control Abs Shift")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, rotation=22, ha="right", fontsize=7.5)
    ax1.set_ylabel("Mean Probability Change")
    ax1.set_title("Explanation Faithfulness Check (Masking)")
    ax1.legend(frameon=False, fontsize=8)

    ax2.bar(x, runtimes, width=0.5, color=SLATE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tasks, rotation=22, ha="right", fontsize=7.5)
    ax2.set_ylabel("Runtime (ms / sample)")
    ax2.set_title("Explainer Compute Cost")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)
