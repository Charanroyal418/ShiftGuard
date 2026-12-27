"""Single-command CLI running the complete Phase 5 reliability pipeline in quick or full mode."""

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

from reliability_experiments.pipeline import run_all_phase5_reliability


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute complete Phase 5 reliability evaluation.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed Phase 5 JSON summaries.")
    args = parser.parse_args()

    master = run_all_phase5_reliability(mode=args.mode, resume=args.resume)
    concise = {
        tid: {
            "calibrator": td["calibration"]["selected_method"],
            "test_brier_before": td["calibration"]["test_before_uncalibrated"]["brier_score"],
            "test_brier_after": td["calibration"]["test_after_selected"]["brier_score"],
            "combined_coverage": td["policy_ablation_test"]["stage_5_combined_policy"]["coverage"],
            "combined_bal_acc": td["policy_ablation_test"]["stage_5_combined_policy"]["balanced_accuracy"],
        }
        for tid, td in master["supported_tasks"].items()
    }
    print("=== ShiftGuard Phase 5 Reliability Complete ===")
    print(json.dumps({"mode": args.mode, "supported": concise, "blocked_or_deferred": master["blocked_or_deferred_tasks"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
