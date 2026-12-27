"""Evaluate predictive entropy and uncertainty summary for a trained model."""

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
from reliability_experiments.uncertainty import summarize_uncertainty_distributions


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate predictive uncertainty on validation or test split.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    arts = load_task_reliability_artifacts(args.task)
    data = load_task_artifacts(get_task_spec(args.task), load_phase4_config(), PROJECT_ROOT)
    X = data[f"X_{args.split}"]
    y = data[f"y_{args.split}"]
    probs = arts.calibrator.predict_positive_proba(arts.model_bundle.predict_proba(X)[:, 1])
    preds = (probs >= arts.model_bundle.selected_threshold).astype(int)
    print(json.dumps(summarize_uncertainty_distributions(y, preds, probs), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
