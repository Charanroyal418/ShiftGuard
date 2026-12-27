"""Generate Phase 6 global feature importance, SHAP summary, and PDP/ICE explanations."""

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

from explainability.pipeline import load_phase6_config, run_all_phase6_xai, run_task_explainability


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate global XAI explanations for one or all supported tasks.")
    parser.add_argument("--task", default="all", help="Task ID or 'all'")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_phase6_config()
    if args.task == "all":
        master = run_all_phase6_xai(cfg=cfg, mode=args.mode, resume=args.resume)
        summary = {
            tid: {
                "explainer": rep["explainer_method"],
                "top5_grouped": [r["feature"] for r in rep["global_explanation"]["top_grouped_original_features"][:5]],
                "spearman_shap_vs_perm": rep["global_explanation"]["agreement_metrics"]["shap_vs_permutation_spearman"],
            }
            for tid, rep in master["supported_tasks"].items()
        }
        print(json.dumps(summary, indent=2))
    else:
        rep = run_task_explainability(args.task, cfg=cfg, mode=args.mode, resume=args.resume)
        print(
            json.dumps(
                {
                    "task_id": args.task,
                    "explainer": rep["explainer_method"],
                    "top10_grouped": rep["global_explanation"]["top_grouped_original_features"][:10],
                    "agreement_metrics": rep["global_explanation"]["agreement_metrics"],
                    "plots": rep["plots"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
