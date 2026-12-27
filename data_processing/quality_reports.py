"""Phase 3 data quality reporting and publication-style matplotlib visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_processing.feature_engineering import export_feature_documentation
from data_processing.pipeline_utils import load_phase3_config
from data_processing.schemas import PROJECT_ROOT


PRIMARY_INK = "#272525"
BURGUNDY = "#783744"
SLATE = "#5F6C7B"
SAGE = "#4F775A"
BG_CREAM = "#F8F7F4"


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C9C3BC")
    ax.spines["bottom"].set_color("#C9C3BC")
    ax.tick_params(colors=PRIMARY_INK, labelsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#D4CEC7")


def plot_missingness(
    df: pd.DataFrame,
    title: str,
    out_path: Path,
    top_n: int = 20,
) -> str | None:
    """Save horizontal bar chart of missingness percentages across features."""
    miss = (df.isna().mean() * 100.0).sort_values(ascending=False)
    miss = miss[miss > 0].head(top_n)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.2, max(3.2, 0.34 * max(len(miss), 3))), facecolor=BG_CREAM)
    _apply_clean_style(ax)
    if miss.empty:
        ax.text(0.5, 0.5, "0% missing values across audited columns", ha="center", va="center", color=SAGE, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        y_pos = np.arange(len(miss))
        ax.barh(y_pos, miss.values[::-1], color=BURGUNDY, alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(miss.index[::-1], fontsize=8.5)
        ax.set_xlabel("Missing (%)", color=PRIMARY_INK)
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#D4CEC7")
        ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=11, fontweight="bold", color=PRIMARY_INK, pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_class_distribution(
    class_balance: dict[str, dict[str, int]],
    title: str,
    out_path: Path,
) -> str:
    """Plot class balance across Train / Validation / Test splits."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    splits = [s for s in ("train", "val", "test") if s in class_balance]
    classes = sorted({c for s in splits for c in class_balance[s].keys()})

    fig, ax = plt.subplots(figsize=(6.8, 3.8), facecolor=BG_CREAM)
    _apply_clean_style(ax)
    x = np.arange(len(splits))
    width = 0.34
    colors = [SLATE, BURGUNDY, SAGE]
    for idx, cls_key in enumerate(classes):
        vals = [class_balance[s].get(cls_key, 0) for s in splits]
        offset = (idx - (len(classes) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=f"Class {cls_key}", color=colors[idx % len(colors)], alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylabel("Record Count", color=PRIMARY_INK)
    ax.set_title(title, fontsize=11, fontweight="bold", color=PRIMARY_INK, pad=10)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def plot_numeric_distributions(
    df: pd.DataFrame,
    columns: list[str],
    title: str,
    out_path: Path,
) -> str | None:
    """Plot histograms of key numeric clinical features before scaling."""
    avail = [c for c in columns if c in df.columns]
    if not avail:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cols = min(3, len(avail))
    n_rows = int(np.ceil(len(avail) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.9 * n_rows), facecolor=BG_CREAM)
    axes_arr = np.atleast_1d(axes).ravel()
    for idx, col in enumerate(avail):
        ax = axes_arr[idx]
        _apply_clean_style(ax)
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        ax.hist(vals, bins=24, color=BURGUNDY, alpha=0.82, edgecolor="#FFFFFF", linewidth=0.5)
        ax.set_title(col, fontsize=9.5, fontweight="bold", color=PRIMARY_INK)
    for j in range(len(avail), len(axes_arr)):
        axes_arr[j].set_visible(False)

    fig.suptitle(title, fontsize=11, fontweight="bold", color=PRIMARY_INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def generate_phase3_reports(
    config: dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate JSON + Markdown Phase 3 quality reports and plots from prepared artifacts."""
    root = root_dir or PROJECT_ROOT
    cfg = config or load_phase3_config(root / "configs" / "phase3_preprocessing.json")
    model_ready_root = root / cfg["paths"]["model_ready_dir"]
    reports_dir = root / cfg["paths"]["reports_dir"]
    plots_dir = root / cfg["paths"]["plots_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary_json: dict[str, Any] = {
        "datasets": {},
        "engineered_features": export_feature_documentation(),
        "plots_generated": [],
        "unsupported_or_deferred": {
            "heart_attack_vs_panic_attack": cfg["acute_panic_differentiation"],
            "echonet_dynamic": {
                "enabled": cfg["echo"]["echonet_dynamic_enabled"],
                "reason": cfg["echo"]["echonet_blocked_reason"],
            },
        },
    }

    # Generate diagnostic visualizations from interim/processed clinical tables when available.
    plot_sources = [
        (
            "uci_heart_multisite",
            root / cfg["tabular"]["uci_cleveland_csv"],
            ["age", "trestbps", "chol", "thalach", "oldpeak"],
            "UCI Heart Disease (4 Sites Combined)",
        ),
        (
            "z_alizadeh_sani_standalone",
            root / cfg["tabular"]["z_alizadeh_csv"],
            ["Age", "BMI", "BP", "PR", "EF-TTE", "LDL"],
            "Z-Alizadeh Sani Cohort (Tehran)",
        ),
        (
            "ptbxl_ecg_structured",
            root / cfg["ecg"]["ptbxl_metadata_csv"],
            ["age", "height", "weight"],
            "PTB-XL ECG Cohort",
        ),
        (
            "uci_echocardiogram_baseline",
            root / cfg["echo"]["uci_echo_csv"],
            ["age_at_heart_attack", "fractional_shortening", "epss", "lvdd", "wall_motion_index"],
            "UCI Echocardiogram Baseline",
        ),
    ]

    raw_stats: dict[str, Any] = {}
    for key, csv_path, dist_cols, label in plot_sources:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            raw_stats[key] = {
                "rows": int(len(df)),
                "cols": int(df.shape[1]),
                "missing_pct_nonzero": {
                    col: round(float(df[col].isna().mean() * 100.0), 2)
                    for col in df.columns
                    if df[col].isna().any()
                },
            }
            p_miss = plot_missingness(df, f"{label} — Missingness (%)", plots_dir / f"{key}_missingness.png")
            if p_miss:
                summary_json["plots_generated"].append(p_miss)
            p_dist = plot_numeric_distributions(df, dist_cols, f"{label} — Numeric Feature Distributions", plots_dir / f"{key}_distributions.png")
            if p_dist:
                summary_json["plots_generated"].append(p_dist)

    # Read each saved model-ready split_metadata.json and plot class distributions.
    if model_ready_root.exists():
        for bundle_dir in sorted(p for p in model_ready_root.iterdir() if p.is_dir()):
            split_file = bundle_dir / "split_metadata.json"
            feat_file = bundle_dir / "feature_names.json"
            schema_file = bundle_dir / "schema.json"
            if not split_file.exists():
                continue
            split_meta = json.loads(split_file.read_text(encoding="utf-8"))
            feat_names = json.loads(feat_file.read_text(encoding="utf-8")) if feat_file.exists() else []
            schema_info = json.loads(schema_file.read_text(encoding="utf-8")) if schema_file.exists() else {}

            key = bundle_dir.name
            entry = {
                "split_metadata": split_meta,
                "feature_count": len(feat_names),
                "schema": schema_info,
                "source_audit_stats": raw_stats.get(key, {}),
            }
            summary_json["datasets"][key] = entry

            cb = split_meta.get("class_balance")
            if isinstance(cb, dict) and {"train", "val", "test"}.intersection(cb.keys()):
                p_cls = plot_class_distribution(cb, f"{key} — Class Balance by Split", plots_dir / f"{key}_class_balance.png")
                summary_json["plots_generated"].append(p_cls)

    json_report_path = reports_dir / "phase3_data_quality_report.json"
    json_report_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Build human-readable Markdown report.
    lines = [
        "# ShiftGuard Phase 3 — Data Quality & Preprocessing Report",
        "",
        "> **Research Prototype Notice:** Preprocessing artifacts contain zero fitted test/validation statistics, preserve missingness explicitly, and exclude clinical identifiers from feature matrices.",
        "",
        "## 1. Model-Ready Datasets Summary",
        "",
        "| Dataset Bundle | Train | Val | Test | Features | Leakage Checks |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for key, info in summary_json["datasets"].items():
        sm = info["split_metadata"]
        counts = sm.get("counts", {})
        lc = sm.get("leakage_checks", {})
        lc_str = ", ".join(f"{k}={v}" for k, v in lc.items() if isinstance(v, (int, str)))
        lines.append(
            f"| `{key}` | {counts.get('train', 0)} | {counts.get('val', 0)} | {counts.get('test', 0)} | {info['feature_count']} | {lc_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Engineered Features Registry",
            "",
            "| Group | Feature | Sources | Unit | Limitations |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for feat in summary_json["engineered_features"]:
        srcs = ", ".join(feat["source_variables"])
        lines.append(
            f"| `{feat['dataset_group']}` | `{feat['feature_name']}` | {srcs} | {feat['unit']} | {feat['limitations']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Unsupported / Deferred Tasks",
            f"- **Heart Attack vs. Panic Attack Differentiation:** Disabled (`{cfg['acute_panic_differentiation']['reason']}`). See `reports/phase3/heart_attack_vs_panic_feasibility.md`.",
            f"- **Stanford EchoNet-Dynamic:** Deferred (`{cfg['echo']['echonet_blocked_reason']}`).",
            "",
            "## 4. Generated Visualizations",
        ]
    )
    for plot_path in summary_json["plots_generated"]:
        rel = Path(plot_path).name
        lines.append(f"- `reports/phase3/plots/{rel}`")

    md_report_path = reports_dir / "phase3_data_quality_report.md"
    md_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "json_report": str(json_report_path),
        "markdown_report": str(md_report_path),
        "plots_count": len(summary_json["plots_generated"]),
    }
