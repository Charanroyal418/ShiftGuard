"""Inspect saved Phase 4 models and Phase 5 reliability artifacts across tasks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_training.task_registry import list_supported_task_ids
from reliability_experiments.inference import load_task_reliability_artifacts


def main() -> int:
    summary = {}
    for tid in list_supported_task_ids(include_exploratory=True):
        try:
            arts = load_task_reliability_artifacts(tid)
            summary[tid] = {
                "status": "ready",
                "model_name": arts.model_bundle.model_name,
                "model_version": arts.model_bundle.model_version,
                "calibration_method": arts.calibrator.method_name,
                "mahalanobis_threshold": arts.ood_detector.mahalanobis_threshold,
                "conformal_enabled": arts.conformal_calibrator is not None,
                "policy_version": arts.policy.get("policy_version"),
            }
        except FileNotFoundError as exc:
            summary[tid] = {"status": "missing_phase5_artifacts", "detail": str(exc)}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
