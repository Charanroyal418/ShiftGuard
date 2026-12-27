"""Reload a saved ShiftGuard model artifact in a fresh process and evaluate untouched split data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_evaluation.metrics import compute_binary_metrics
from model_training.artifacts import load_trained_artifact
from model_training.task_registry import get_task_spec


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a saved Phase 4 model bundle.")
    parser.add_argument("--task", required=True, help="Task ID to evaluate.")
    parser.add_argument("--split", choices=("val", "test", "external"), default="test")
    parser.add_argument("--artifact-dir", help="Optional path to saved model bundle directory.")
    args = parser.parse_args()

    spec = get_task_spec(args.task)
    if not spec.model_ready_subdir:
        print(f"Task '{args.task}' has no model-ready artifacts ({spec.status}).", file=sys.stderr)
        return 2

    bundle_dir = Path(args.artifact_dir) if args.artifact_dir else (PROJECT_ROOT / "saved_models" / args.task / "selected_model")
    bundle = load_trained_artifact(bundle_dir)

    data_dir = PROJECT_ROOT / "datasets" / "processed" / "model_ready" / spec.model_ready_subdir
    if args.split == "external":
        X = np.load(data_dir / "X_external_z_alizadeh.npy")
        y = np.load(data_dir / "y_external_z_alizadeh.npy")
    else:
        X = np.load(data_dir / f"X_{args.split}.npy")
        y = np.load(data_dir / f"y_{args.split}.npy")

    scores = bundle.decision_score(X)
    preds = bundle.predict(X, use_selected_threshold=True)
    metrics = compute_binary_metrics(y, preds, scores)
    print(json.dumps({"metadata": bundle.get_metadata(), "split": args.split, "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
