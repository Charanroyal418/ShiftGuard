"""Run controlled robustness & synthetic stress experiments on copies of held-out data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_training.task_registry import get_task_spec
from model_training.trainer import load_phase4_config, load_task_artifacts
from reliability_experiments.inference import load_task_reliability_artifacts
from reliability_experiments.pipeline import load_phase5_config
from reliability_experiments.robustness import reconstruct_raw_test_dataframe, run_robustness_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Run robustness perturbations for one task.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    args = parser.parse_args()

    cfg = load_phase5_config()
    arts = load_task_reliability_artifacts(args.task)
    data = load_task_artifacts(get_task_spec(args.task), load_phase4_config(), PROJECT_ROOT)
    raw_df = reconstruct_raw_test_dataframe(args.task, data["raw_input_columns"], data["X_test"], arts.model_bundle.preprocessor)
    if raw_df is None:
        raise RuntimeError(f"Could not reconstruct aligned raw test rows for '{args.task}'.")
    rows = run_robustness_suite(
        args.task,
        raw_df,
        data["y_test"],
        data["raw_input_columns"],
        arts.model_bundle,
        arts.calibrator,
        arts.ood_detector,
        float(arts.policy["entropy_threshold_norm"]),
        cfg["modes"][args.mode],
        raw_numeric_cols=data["schema_info"].get("numeric_columns"),
        raw_categorical_cols=data["schema_info"].get("categorical_columns"),
        random_state=int(cfg["random_seed"]),
    )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
