"""Evaluate a saved Phase 5 reliability policy and test inference engine in a fresh process."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_training.task_registry import get_task_spec
from model_training.trainer import load_phase4_config, load_task_artifacts
from reliability_experiments.inference import ReliabilityEngine, load_task_reliability_artifacts
from reliability_experiments.robustness import reconstruct_raw_test_dataframe


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved Phase 5 reliability policy on test rows.")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()

    arts = load_task_reliability_artifacts(args.task)
    data = load_task_artifacts(get_task_spec(args.task), load_phase4_config(), PROJECT_ROOT)
    raw_df = reconstruct_raw_test_dataframe(args.task, data["raw_input_columns"], data["X_test"], arts.model_bundle.preprocessor)
    if raw_df is None:
        raise RuntimeError(f"Could not reconstruct raw test rows for '{args.task}'.")

    engine = ReliabilityEngine()
    outputs = engine.predict(args.task, raw_df)
    statuses = {}
    for row in outputs:
        st = row["prediction_status"]
        statuses[st] = statuses.get(st, 0) + 1
    print(json.dumps({"task": args.task, "n_records": len(outputs), "status_counts": statuses, "sample_decision": outputs[0]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
