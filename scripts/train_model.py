"""Train one model or all baseline models for a single ShiftGuard Phase 4 task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_training.task_registry import BlockedTaskError
from model_training.trainer import run_task_experiments


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate a Phase 4 prediction task.")
    parser.add_argument("--task", required=True, help="Task ID from task_registry.")
    parser.add_argument("--model", action="append", help="Optional model_name filter (repeatable).")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed task summary if valid.")
    args = parser.parse_args()

    try:
        summary = run_task_experiments(
            task_id=args.task,
            mode=args.mode,
            models_filter=args.model,
            resume=args.resume,
        )
    except BlockedTaskError as exc:
        print(f"BLOCKED_TASK: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "task_id": summary["task_id"],
                "selected_model": summary["selected_model"],
                "test_metrics": summary["test_metrics_at_selected_threshold"],
                "artifact_file": summary["selected_artifact_file"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
