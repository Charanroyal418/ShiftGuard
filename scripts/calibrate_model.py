"""Fit and compare probability calibration methods on OOF(train) + validation for one task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_training.artifacts import load_trained_artifact
from model_training.task_registry import get_task_spec
from model_training.trainer import load_phase4_config, load_task_artifacts
from reliability_experiments.calibration import fit_and_compare_calibrators
from reliability_experiments.pipeline import load_phase5_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate a selected Phase 4 model.")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()

    p5_cfg = load_phase5_config()
    p4_cfg = load_phase4_config()
    spec = get_task_spec(args.task)
    data = load_task_artifacts(spec, p4_cfg, PROJECT_ROOT)
    bundle = load_trained_artifact(PROJECT_ROOT / "saved_models" / args.task / "selected_model")
    val_scores = bundle.predict_proba(data["X_val"])[:, 1]
    res = fit_and_compare_calibrators(
        bundle.estimator,
        data["X_train"],
        data["y_train"],
        val_scores,
        data["y_val"],
        oof_cv_folds=int(p5_cfg["calibration"]["oof_cv_folds"]),
        min_samples_for_isotonic=int(p5_cfg["calibration"]["min_samples_for_isotonic"]),
        n_ece_bins=int(p5_cfg["calibration"]["n_ece_bins"]),
        train_groups=data["train_groups"],
        random_state=int(p5_cfg["random_seed"]),
    )
    print(json.dumps({"task": args.task, "selected_method": res["selected_method"], "validation": res["validation_comparison"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
