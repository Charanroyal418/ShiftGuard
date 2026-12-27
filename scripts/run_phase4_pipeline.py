"""Single-command CLI executing all supported ShiftGuard Phase 4 experiments and reports."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_evaluation.reporting import generate_phase4_markdown_report
from model_training.trainer import run_all_phase4_tasks


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute complete Phase 4 training, evaluation, and reporting.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--resume", action="store_true", help="Reuse valid completed task summaries.")
    args = parser.parse_args()

    master = run_all_phase4_tasks(mode=args.mode, resume=args.resume)
    md_path = generate_phase4_markdown_report()

    concise = {
        tid: {
            "selected_model": tdata["selected_model"],
            "test_roc_auc": tdata["test_metrics_at_selected_threshold"]["roc_auc"],
            "test_pr_auc": tdata["test_metrics_at_selected_threshold"]["pr_auc"],
            "test_bal_acc": tdata["test_metrics_at_selected_threshold"]["balanced_accuracy"],
        }
        for tid, tdata in master["supported_tasks"].items()
    }
    print("=== ShiftGuard Phase 4 Complete ===")
    print(json.dumps({"supported": concise, "blocked_or_deferred": master["blocked_or_deferred_tasks"], "report": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
