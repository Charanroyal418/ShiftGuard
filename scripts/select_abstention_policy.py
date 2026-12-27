"""Select selective prediction entropy threshold strictly on validation risk-coverage curve."""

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
from reliability_experiments.selective_prediction import select_uncertainty_abstention_threshold


def main() -> int:
    parser = argparse.ArgumentParser(description="Select validation abstention threshold for one task.")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()

    cfg = load_phase5_config()
    arts = load_task_reliability_artifacts(args.task)
    data = load_task_artifacts(get_task_spec(args.task), load_phase4_config(), PROJECT_ROOT)
    val_p = arts.calibrator.predict_positive_proba(arts.model_bundle.predict_proba(data["X_val"])[:, 1])
    res = select_uncertainty_abstention_threshold(
        data["y_val"],
        val_p,
        arts.model_bundle.selected_threshold,
        min_target_coverage=float(cfg["selective_prediction"]["min_target_coverage"]),
    )
    print(json.dumps({"entropy_threshold_norm": res["entropy_threshold_norm"], "rationale": res["selection_rationale"], "val_operating_point": res["validation_selected_operating_point"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
