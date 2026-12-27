"""Train and evaluate training-fitted OOD detectors for one task."""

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
from reliability_experiments.ood import evaluate_ood_separation, fit_ood_detectors
from reliability_experiments.pipeline import load_phase5_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit OOD detectors strictly on train and tune on val.")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()

    cfg = load_phase5_config()
    data = load_task_artifacts(get_task_spec(args.task), load_phase4_config(), PROJECT_ROOT)
    det = fit_ood_detectors(
        args.task,
        data["X_train"],
        data["X_val"],
        data["feature_names"],
        maha_quantile=float(cfg["ood"]["mahalanobis_quantile"]),
        iso_quantile=float(cfg["ood"]["isolation_forest_quantile"]),
    )
    rng = np.random.default_rng(int(cfg["random_seed"]))
    id_s = det.score_mahalanobis(data["X_test"])
    syn_s = det.score_mahalanobis(data["X_test"] + rng.normal(2.5, 0.8, size=data["X_test"].shape))
    out = {"synthetic_shift": evaluate_ood_separation(id_s, syn_s, det.mahalanobis_threshold, "SYNTHETIC_2.5SD")}
    if data["external_data"] is not None:
        ext_s = det.score_mahalanobis(data["external_data"][0])
        out["genuine_external"] = evaluate_ood_separation(id_s, ext_s, det.mahalanobis_threshold, "GENUINE_EXTERNAL_TEHRAN")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
