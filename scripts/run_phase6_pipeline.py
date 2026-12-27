"""Single-command CLI running the complete Phase 6 explainability pipeline."""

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
    parser = argparse.ArgumentParser(description="Execute complete Phase 6 Explainable AI pipeline.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed Phase 6 task JSON summaries.")
    parser.add_argument("--task", default="all", help="Specific supported task ID or 'all'.")
    args = parser.parse_args()

    cfg = load_phase6_config()
    if args.task != "all":
        rep = run_task_explainability(args.task, cfg=cfg, mode=args.mode, resume=args.resume)
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "task_id": args.task,
                    "explainer": rep["explainer_method"],
                    "quality": rep["quality_and_faithfulness"],
                },
                indent=2,
            )
        )
        return 0

    master = run_all_phase6_xai(cfg=cfg, mode=args.mode, resume=args.resume)
    concise = {
        tid: {
            "model": rep["model_name"],
            "explainer": rep["explainer_method"],
            "scale": rep["output_scale"],
            "additivity_err": rep["quality_and_faithfulness"]["additivity_max_abs_error"],
            "grouped_conservation_err": rep["quality_and_faithfulness"]["grouped_conservation_max_diff"],
            "spearman_shap_vs_perm": rep["global_explanation"]["agreement_metrics"]["shap_vs_permutation_spearman"],
            "mask_top3_drop": rep["quality_and_faithfulness"]["faithfulness_top3_pos_mask_mean_prob_drop"],
            "runtime_ms": rep["quality_and_faithfulness"]["runtime_ms_per_sample"],
        }
        for tid, rep in master["supported_tasks"].items()
    }
    print("=== ShiftGuard Phase 6 Explainability Complete ===")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "supported": concise,
                "blocked_or_deferred": {k: v["status"] for k, v in master["blocked_or_deferred_tasks"].items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
