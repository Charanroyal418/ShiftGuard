"""CLI entrypoint for ShiftGuard AMI vs. Panic Attack dataset download, audit, compatibility & evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ami_vs_panic import AMI_PANIC_VALIDATION_DIR
from ami_vs_panic.analyzer import run_analysis
from ami_vs_panic.downloader import run_downloads
from ami_vs_panic.modeling import train_and_evaluate_if_eligible


def _write_markdown_reports(summary: dict) -> None:
    compat = summary["compatibility"]
    audited = summary["audited_datasets"]

    lines = [
        "# AMI vs. Panic Attack — Dataset Audit & Compatibility Report",
        "",
        "> **Clinical Safety Notice:** Academic research prototype only. Never use any model or score to rule out acute myocardial infarction or dismiss possible cardiac symptoms.",
        "",
        f"- **Generated (UTC):** `{summary['generated_utc']}`",
        f"- **Cross-Dataset Pooling Allowed:** `{compat['cross_dataset_pooling_allowed']}`",
        f"- **Single-Source ED Modeling Eligible:** `{compat['modeling_eligible']}`",
        f"- **Eligibility Verdict:** {compat['eligibility_verdict']}",
        "",
        "## 1. Audited Datasets",
        "",
    ]
    for did, info in audited.items():
        lines.append(f"### `{did}`")
        lines.append(f"- **Present Locally:** `{info.get('present')}` (`{info.get('status')}`)")
        for k in (
            "total_ed_stays",
            "unique_patients",
            "confirmed_ami_stays",
            "strict_panic_disorder_stays",
            "broad_anxiety_stays_separate",
            "dual_ami_and_panic_or_anxiety_stays",
            "total_person_day_records",
            "positive_dbp_events",
            "total_records",
            "positive_mi_biomarker_records",
        ):
            if k in info and info[k] is not None:
                lines.append(f"- **{k}:** `{info[k]}`")
        lines.append("")

    lines.extend(["## 2. Cross-Dataset Compatibility Assessment", ""])
    for reason in compat["cross_dataset_incompatibility_reasons"]:
        lines.append(f"- {reason}")

    (PROJECT_ROOT / "AMI_PANIC_DATASET_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    eval_data = summary.get("model_evaluation")
    if eval_data:
        eval_lines = [
            "# AMI vs. Panic Attack — Model Evaluation Report",
            "",
            f"- **Dataset:** `{eval_data['dataset_id']}`",
            f"- **Selected Model:** `{eval_data['selected_model']}`",
            f"- **Split Counts:** `{json.dumps(eval_data['split_counts'])}`",
            "",
            "| Model | Threshold | Val ROC-AUC | Test Acc | AMI Sensitivity | Panic Specificity | F1 | Test ROC-AUC |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in eval_data["model_comparisons"]:
            tm = c["test_metrics"]
            eval_lines.append(
                f"| `{c['model_name']}` | {c['selected_threshold']} | {c['validation_roc_auc']} | "
                f"{tm['accuracy']} | {tm['recall_sensitivity_ami']} | {tm['specificity_panic']} | {tm['f1']} | {tm['roc_auc']} |"
            )
        (PROJECT_ROOT / "AMI_PANIC_MODEL_EVALUATION.md").write_text(
            "\n".join(eval_lines) + "\n",
            encoding="utf-8",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AMI vs. Panic dataset pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Audit locally available files without network download.")
    parser.add_argument("--force-download", action="store_true", help="Re-download open files.")
    parser.add_argument("--include-all-zenodo", action="store_true", help="Download all Zenodo 14184111 files (~803 MB).")
    args = parser.parse_args()

    manifest = None if args.skip_download else run_downloads(
        force=args.force_download,
        include_all_zenodo=args.include_all_zenodo,
    )
    summary = run_analysis(download_manifest=manifest)
    compat = summary["compatibility"]
    if compat["modeling_eligible"] and compat["eligible_dataset_id"]:
        ds_id = compat["eligible_dataset_id"]
        proc_rel = summary["audited_datasets"][ds_id].get("processed_path")
        if proc_rel:
            summary["model_evaluation"] = train_and_evaluate_if_eligible(
                processed_csv=PROJECT_ROOT / proc_rel,
                dataset_id=ds_id,
                min_patients_per_class=compat["min_patients_per_class_threshold"],
            )
            (AMI_PANIC_VALIDATION_DIR / "analysis_summary.json").write_text(
                json.dumps(summary, indent=2),
                encoding="utf-8",
            )

    _write_markdown_reports(summary)
    print(json.dumps(summary["compatibility"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
