"""Explain a single or batch patient prediction using saved Phase 5 + Phase 6 artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from explainability.engine import ExplanationEngine
from explainability.pipeline import _reconstruct_raw_train_df
from model_training.task_registry import get_task_spec
from model_training.trainer import load_phase4_config, load_task_artifacts
from reliability_experiments.inference import load_task_reliability_artifacts
from reliability_experiments.robustness import reconstruct_raw_test_dataframe


def main() -> int:
    parser = argparse.ArgumentParser(description="Explain a single or batch ShiftGuard prediction.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--input-json", default=None, help="Path to JSON file or inline JSON object/list.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--counterfactual", action="store_true")
    args = parser.parse_args()

    engine = ExplanationEngine()
    cf_ref = None

    if args.input_json:
        p = Path(args.input_json)
        payload = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(args.input_json)
    else:
        spec = get_task_spec(args.task)
        if spec.status in {"blocked_clinical_data_required", "deferred"}:
            payload = {"age": 54}
        else:
            rel_arts = load_task_reliability_artifacts(args.task)
            data = load_task_artifacts(spec, load_phase4_config(), PROJECT_ROOT)
            raw_te = reconstruct_raw_test_dataframe(
                args.task, data["raw_input_columns"], data["X_test"], rel_arts.model_bundle.preprocessor
            )
            if raw_te is None or raw_te.empty:
                raise RuntimeError(f"Could not reconstruct sample record for '{args.task}'.")
            payload = raw_te.iloc[0].to_dict()

    if args.counterfactual:
        try:
            rel_arts = load_task_reliability_artifacts(args.task)
            cf_ref = _reconstruct_raw_train_df(args.task, rel_arts.model_bundle.raw_input_columns, PROJECT_ROOT)
        except Exception:
            cf_ref = None

    res = engine.explain(
        args.task,
        payload,
        top_k=args.top_k,
        include_counterfactual=args.counterfactual,
        counterfactual_ref_df=cf_ref,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
