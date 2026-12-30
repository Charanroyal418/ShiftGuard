"""CLI runner for ShiftGuard Phase 3 advanced ML model optimization + reliability & XAI sync."""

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

from model_optimization.phase3_optimiser import run_phase3_optimisation


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute ShiftGuard Phase 3 model optimization & reliability refresh.")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs (default: all 6 supported tasks).")
    parser.add_argument("--skip-reliability-xai", action="store_true", help="Skip refreshing Phase 5 reliability & Phase 6 XAI.")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    res = run_phase3_optimisation(tasks_filter=tasks, skip_reliability_xai=args.skip_reliability_xai)
    concise = {
        tid: {
            "selected_model": td["selected_model"],
            "candidate_label": td["selected_candidate_label"],
            "promoted_over_baseline": td["promoted_over_baseline"],
            "test_acc": (td["test_metrics_at_selected_threshold"] or {}).get("accuracy"),
            "test_bal_acc": (td["test_metrics_at_selected_threshold"] or {}).get("balanced_accuracy"),
            "test_sens": (td["test_metrics_at_selected_threshold"] or {}).get("recall_sensitivity"),
            "test_spec": (td["test_metrics_at_selected_threshold"] or {}).get("specificity"),
            "test_auc": (td["test_metrics_at_selected_threshold"] or {}).get("roc_auc"),
        }
        for tid, td in res["tasks"].items()
    }
    print("=== ShiftGuard Phase 3 Model Optimization Complete ===")
    print(json.dumps(concise, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
