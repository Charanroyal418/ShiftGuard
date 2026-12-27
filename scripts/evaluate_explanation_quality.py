"""Evaluate Phase 6 explanation quality, additivity, stability, and masking faithfulness."""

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

from explainability.pipeline import load_phase6_config, run_task_explainability


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate explanation quality & faithfulness metrics.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--recompute", action="store_true", help="Force recomputation instead of loading cached summary.")
    args = parser.parse_args()

    cfg = load_phase6_config()
    summary_p = PROJECT_ROOT / cfg["paths"]["reports_dir"] / f"{args.task}_xai.json"
    if summary_p.is_file() and not args.recompute:
        rep = json.loads(summary_p.read_text(encoding="utf-8"))
    else:
        rep = run_task_explainability(args.task, cfg=cfg, mode=args.mode, resume=False)

    print(
        json.dumps(
            {
                "task_id": args.task,
                "model_name": rep["model_name"],
                "explainer_method": rep["explainer_method"],
                "output_scale": rep["output_scale"],
                "quality_and_faithfulness": rep["quality_and_faithfulness"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
