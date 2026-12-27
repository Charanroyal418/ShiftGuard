"""Generate consolidated Markdown model comparison reports from actual Phase 4 outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generate_phase4_markdown_report(
    summary_json_path: Path | None = None,
    out_md_path: Path | None = None,
) -> Path:
    """Create a comparison report strictly from phase4_summary.json experimental outputs."""
    src = summary_json_path or (PROJECT_ROOT / "reports" / "phase4" / "phase4_summary.json")
    if not src.is_file():
        raise FileNotFoundError(f"Phase 4 summary JSON not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))

    dst = out_md_path or (PROJECT_ROOT / "reports" / "phase4" / "phase4_comparison_report.md")
    dst.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# ShiftGuard Phase 4 — Model Training & Evaluation Comparison Report",
        "",
        f"- **Execution Mode:** `{data.get('mode', 'unknown')}`",
        "- **Research Notice:** Experimental academic prototype; raw model scores are uncalibrated and not clinically validated.",
        "",
        "## 1. Selected Models & Final Untouched Test Performance",
        "",
        "| Task | Dataset Source | Selected Model | Frozen Threshold | Test ROC-AUC (95% CI) | Test PR-AUC | Test Bal Acc | Test Sensitivity | Test Specificity | Test F1 |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for tid, tdata in data.get("supported_tasks", {}).items():
        tm = tdata["test_metrics_at_selected_threshold"]
        ci = tdata.get("test_bootstrap_95ci", {}).get("roc_auc", {})
        ci_str = f" [{ci['lower']}, {ci['upper']}]" if ci.get("lower") is not None else ""
        thr = tdata["threshold_selection"]["selected_threshold"]
        lines.append(
            f"| `{tid}` | {tdata['dataset_source']} | `{tdata['selected_model']}` | {thr:.4f} | "
            f"{tm['roc_auc']}{ci_str} | {tm['pr_auc']} | {tm['balanced_accuracy']} | "
            f"{tm['recall_sensitivity']} | {tm['specificity']} | {tm['f1']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Candidate Validation Comparison (Pre-Test Selection)",
            "",
            "| Task | Model | CV ROC-AUC | Val ROC-AUC | Val PR-AUC | Val Bal Acc | Val Sensitivity | Val Specificity | Time (s) | Status | Best Hyperparameters |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for tid, tdata in data.get("supported_tasks", {}).items():
        for cand in tdata.get("candidates", []):
            vm = cand["validation_metrics"]
            lines.append(
                f"| `{tid}` | `{cand['model_name']}` | {cand['cv_roc_auc_mean']} | {vm['roc_auc']} | {vm['pr_auc']} | "
                f"{vm['balanced_accuracy']} | {vm['recall_sensitivity']} | {vm['specificity']} | "
                f"{cand['train_duration_sec']} | `{cand['selection_status']}` | `{json.dumps(cand['best_hyperparameters'])}` |"
            )

    lines.extend(["", "## 3. External Validation & Imbalance Studies", ""])
    for tid, tdata in data.get("supported_tasks", {}).items():
        ext = tdata.get("external_validation")
        if ext:
            em = ext["metrics_at_frozen_threshold"]
            lines.append(
                f"- **External Cohort (`{tid}` -> `{ext['cohort']}`, n={ext['n_records']}):** "
                f"ROC-AUC={em['roc_auc']}, PR-AUC={em['pr_auc']}, Balanced Acc={em['balanced_accuracy']}, "
                f"Sensitivity={em['recall_sensitivity']}, Specificity={em['specificity']}, F1={em['f1']}."
            )
        imb = tdata.get("imbalance_cv_comparison") or []
        if imb:
            lines.append(f"- **Imbalance CV Comparison (`{tid}`):**")
            for row in imb:
                lines.append(
                    f"  - `{row['strategy']}` ({row['model_name']}): CV ROC-AUC={row['cv_roc_auc_mean']}, "
                    f"PR-AUC={row['cv_pr_auc_mean']}, Sensitivity={row['cv_sensitivity_mean']}, Precision={row['cv_precision_mean']}"
                )

    lines.extend(["", "## 4. Blocked & Deferred Tasks", ""])
    for tid, binfo in data.get("blocked_or_deferred_tasks", {}).items():
        lines.append(f"- **`{tid}`** (`{binfo['status']}`): {binfo['reason']}")

    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst
