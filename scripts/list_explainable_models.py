"""List all ShiftGuard prediction tasks and their Phase 6 explainability compatibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_training.artifacts import load_trained_artifact
from model_training.task_registry import TASK_REGISTRY


def _expected_explainer(model_name: str) -> str:
    if model_name in {"random_forest", "decision_tree"}:
        return "TreeExplainer (probability)"
    if model_name in {"gradient_boosting", "hist_gradient_boosting", "xgboost"}:
        return "TreeExplainer (log_odds, PermutationExplainer fallback)"
    if model_name == "logistic_regression":
        return "LinearExplainer (log_odds)"
    if model_name == "dummy":
        return "prior_constant"
    return "PermutationExplainer (probability)"


def main() -> int:
    saved_root = PROJECT_ROOT / "saved_models"
    rows = []
    for spec in TASK_REGISTRY:
        tid = spec.task_id
        sel_dir = saved_root / tid / "selected_model"
        xai_dir = saved_root / tid / "explainability"
        model_ready = (sel_dir / "model_metadata.json").is_file()
        xai_ready = (xai_dir / "explainer_metadata.json").is_file()

        model_name = None
        native_imp = False
        if model_ready:
            bundle = load_trained_artifact(sel_dir)
            model_name = bundle.model_name
            est = bundle.estimator
            native_imp = hasattr(est, "feature_importances_") or hasattr(est, "coef_")

        rows.append(
            {
                "task_id": tid,
                "status": spec.status,
                "modality": spec.input_modality,
                "model_loaded": model_ready,
                "selected_model": model_name,
                "expected_shap_explainer": _expected_explainer(model_name) if model_name else "N/A",
                "native_importance_available": native_imp,
                "phase6_xai_saved": xai_ready,
                "notes": spec.blocker_details or spec.limitations[0],
            }
        )

    print(json.dumps({"tasks": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
