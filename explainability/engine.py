"""Reusable Phase 6 structured ExplanationEngine integrating SHAP, feature mapping, and Phase 5 reliability."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from data_processing.pipeline_utils import coerce_raw_df_to_fitted_schema
from explainability.counterfactuals import generate_bounded_counterfactual
from explainability.feature_mapping import build_feature_mapping_table, group_attributions_to_original
from explainability.reliability_explainer import explain_reliability_decision
from explainability.shap_explainer import ExplainerAdapter
from explainability.text_formatter import format_plain_language_explanation
from model_training.task_registry import get_task_spec
from reliability_experiments.inference import ReliabilityEngine, TaskReliabilityArtifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DISCLAIMER = (
    "Academic research prototype only — explanations describe statistical model behavior, NOT causal medical truth, "
    "clinical validation, or diagnosis. Never use to rule out acute myocardial infarction or delay urgent medical care."
)


@dataclass
class TaskExplanationArtifacts:
    """Loaded explanation adapter, feature map, and metadata for one supported task."""

    task_id: str
    adapter: ExplainerAdapter
    feature_mapping: list[dict[str, Any]]
    metadata: dict[str, Any]
    global_explanation: dict[str, Any] | None


def save_explanation_artifacts(
    xai_dir: Path,
    adapter: ExplainerAdapter,
    feature_mapping: list[dict[str, Any]],
    metadata: dict[str, Any],
    global_explanation: dict[str, Any],
) -> Path:
    """Persist privacy-safe explainer artifacts (no raw patient PII) reloadable in a fresh process."""
    xai_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(adapter, xai_dir / "explainer_adapter.joblib")
    (xai_dir / "feature_mapping.json").write_text(json.dumps(feature_mapping, indent=2), encoding="utf-8")

    meta_full = {
        **metadata,
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dependency_versions": {
            "python": platform.python_version(),
            "shap": shap.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "pii_serialized": False,
    }
    (xai_dir / "explainer_metadata.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")

    # Strip large sample matrices from global_explanation.json to keep artifact lightweight & PII-free
    clean_global = {k: v for k, v in global_explanation.items() if k not in {"shap_matrix_sample", "X_sample"}}
    (xai_dir / "global_explanation.json").write_text(json.dumps(clean_global, indent=2), encoding="utf-8")
    return xai_dir


def load_explanation_artifacts(
    task_id: str,
    saved_models_dir: Path | None = None,
) -> TaskExplanationArtifacts:
    """Load saved Phase 6 explainer adapter, mapping, and global report in a fresh Python process."""
    root = saved_models_dir or (PROJECT_ROOT / "saved_models")
    xai_dir = root / task_id / "explainability"
    adapter_p = xai_dir / "explainer_adapter.joblib"
    map_p = xai_dir / "feature_mapping.json"
    meta_p = xai_dir / "explainer_metadata.json"
    global_p = xai_dir / "global_explanation.json"

    for req in (adapter_p, map_p, meta_p):
        if not req.is_file():
            raise FileNotFoundError(f"Missing Phase 6 explanation artifact '{req}' for task '{task_id}'.")

    return TaskExplanationArtifacts(
        task_id=task_id,
        adapter=joblib.load(adapter_p),
        feature_mapping=json.loads(map_p.read_text(encoding="utf-8")),
        metadata=json.loads(meta_p.read_text(encoding="utf-8")),
        global_explanation=json.loads(global_p.read_text(encoding="utf-8")) if global_p.is_file() else None,
    )


class ExplanationEngine:
    """Structured research XAI engine combining SHAP attributions, feature mapping, and Phase 5 reliability."""

    def __init__(self, saved_models_dir: Path | None = None) -> None:
        self.saved_models_dir = Path(saved_models_dir) if saved_models_dir else (PROJECT_ROOT / "saved_models")
        self.reliability_engine = ReliabilityEngine(saved_models_dir=self.saved_models_dir)
        self._xai_cache: dict[str, TaskExplanationArtifacts] = {}

    def _get_xai(self, task_id: str) -> TaskExplanationArtifacts:
        if task_id not in self._xai_cache:
            self._xai_cache[task_id] = load_explanation_artifacts(task_id, self.saved_models_dir)
        return self._xai_cache[task_id]

    def explain_global(self, task_id: str) -> dict[str, Any]:
        """Return saved global explanation report for a supported task."""
        xai = self._get_xai(task_id)
        if xai.global_explanation is None:
            raise FileNotFoundError(f"Global explanation JSON missing for task '{task_id}'.")
        return xai.global_explanation

    def explain_reliability(
        self,
        task_id: str,
        input_data: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Return only reliability status and threshold decision explanations."""
        rel_out = self.reliability_engine.predict(task_id, input_data)
        is_single = isinstance(input_data, dict)
        policy = self._safe_load_policy(task_id)
        if is_single:
            return explain_reliability_decision(rel_out, policy)
        return [explain_reliability_decision(r, policy) for r in rel_out]

    def _safe_load_policy(self, task_id: str) -> dict[str, Any] | None:
        try:
            return self.reliability_engine._get_artifacts(task_id).policy
        except Exception:
            return None

    def _modality_status_note(self, task_id: str) -> str:
        if "ecg" in task_id.lower():
            return "Explains structured Uni-G 12-lead ECG intervals/axes/ST amplitudes and quality flags; raw WFDB signal saliency is deferred."
        if "echo" in task_id.lower():
            return "Explains structured tabular ECHO baseline measurements only; image/video Grad-CAM (EchoNet-Dynamic) is deferred pending DUA."
        return "Tabular clinical feature attribution mapped to original variables."

    def explain(
        self,
        task_id: str,
        input_data: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
        model_version: str = "selected_model",
        top_k: int = 5,
        include_counterfactual: bool = False,
        counterfactual_ref_df: pd.DataFrame | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Generate structured, JSON-serializable local + reliability explanations for 1 record or a batch."""
        is_single = isinstance(input_data, dict)

        try:
            spec = get_task_spec(task_id)
        except KeyError:
            rel_out = self.reliability_engine.predict(task_id, input_data)
            resp = self._format_non_accepted(task_id, rel_out if is_single else rel_out[0], None, model_version)
            return resp if is_single else [resp]

        if spec.status in {"blocked_clinical_data_required", "deferred"}:
            rel_out = self.reliability_engine.predict(task_id, input_data)
            resp = self._format_non_accepted(task_id, rel_out if is_single else rel_out[0], None, model_version)
            return resp if is_single else [resp]

        rel_arts: TaskReliabilityArtifacts = self.reliability_engine._get_artifacts(task_id)
        xai_arts: TaskExplanationArtifacts = self._get_xai(task_id)
        rel_out_raw = self.reliability_engine.predict(task_id, input_data)
        rel_list = [rel_out_raw] if is_single else list(rel_out_raw)
        df = pd.DataFrame([input_data] if is_single else input_data)

        # Compute SHAP values strictly on ACCEPTED records (never leak or compute attributions for INVALID/ABSTAINED records)
        accepted_idx = [i for i, r in enumerate(rel_list) if r["prediction_status"] == "ACCEPTED"]
        shap_by_idx: dict[int, tuple[np.ndarray, float, float, float]] = {}
        if accepted_idx:
            raw_cols = rel_arts.model_bundle.raw_input_columns
            df_acc = coerce_raw_df_to_fitted_schema(df.iloc[accepted_idx][raw_cols], rel_arts.model_bundle.preprocessor)
            X_t = np.asarray(rel_arts.model_bundle.preprocessor.transform(df_acc), dtype=np.float32)
            shap_out = xai_arts.adapter.explain_matrix(rel_arts.model_bundle.estimator, X_t)
            add_max = float(shap_out.get("additivity_max_abs_error", 0.0))
            add_mean = float(shap_out.get("additivity_mean_abs_error", 0.0))
            for pos, orig_i in enumerate(accepted_idx):
                shap_by_idx[orig_i] = (shap_out["shap_values"][pos], float(shap_out["base_value"]), add_max, add_mean)

        responses: list[dict[str, Any]] = []
        for idx, rel_row in enumerate(rel_list):
            status = rel_row["prediction_status"]
            if status != "ACCEPTED":
                responses.append(self._format_non_accepted(task_id, rel_row, rel_arts.policy, rel_row.get("model_version") or model_version))
                continue

            sv_row, base_val, add_max, add_mean = shap_by_idx[idx]
            raw_rec = df.iloc[idx].to_dict()
            grouped = group_attributions_to_original(sv_row, xai_arts.feature_mapping, raw_record=raw_rec, top_k=top_k)
            rel_exp = explain_reliability_decision(rel_row, rel_arts.policy)
            ranked = grouped["ranked_features"]
            pos_contribs = [c for c in ranked if float(c.get("contribution", 0.0)) > 0]
            neg_contribs = [c for c in ranked if float(c.get("contribution", 0.0)) < 0]

            cf_res = None
            if include_counterfactual and counterfactual_ref_df is not None:
                cont_cols = [
                    m["original_feature"]
                    for m in xai_arts.feature_mapping
                    if m["component_type"] == "scaled_numeric"
                ]
                cf_res = generate_bounded_counterfactual(
                    raw_record=raw_rec,
                    raw_input_columns=rel_arts.model_bundle.raw_input_columns,
                    continuous_columns=list(dict.fromkeys(cont_cols)),
                    bundle=rel_arts.model_bundle,
                    calibrator=rel_arts.calibrator,
                    ood_detector=rel_arts.ood_detector,
                    feature_bounds_df=counterfactual_ref_df,
                    decision_threshold=float(rel_arts.policy["decision_threshold"]),
                    immutable_columns={"sex", "Sex", "age", "Age", "age_at_heart_attack", "patient_id", "patient_uid"},
                )

            payload = {
                "task_id": task_id,
                "model_version": rel_arts.model_bundle.model_version,
                "explainer_version": xai_arts.metadata.get("explainer_version", "shiftguard-xai-v1.0"),
                "prediction_status": "ACCEPTED",
                "predicted_class": rel_row["predicted_class"],
                "predicted_label": rel_row["predicted_label"],
                "raw_model_output": rel_row["raw_score"],
                "calibrated_probability": rel_row["calibrated_probability"],
                "baseline_output": base_val,
                "explanation_method": xai_arts.adapter.explainer_method,
                "explained_output": xai_arts.adapter.explained_output,
                "output_scale": xai_arts.adapter.output_scale,
                "additivity_max_abs_error": add_max,
                "additivity_mean_abs_error": add_mean,
                "feature_contributions": ranked,
                "top_positive_features": pos_contribs,
                "top_negative_features": neg_contribs,
                "grouped_conservation_diff": grouped["grouping_conservation_diff"],
                "reliability_explanation": rel_exp,
                "counterfactual_exploration": cf_res,
                "modality_status": self._modality_status_note(task_id),
                "limitations": [
                    "Attributions describe statistical model behavior on transformed features, not causal physiology.",
                    RESEARCH_DISCLAIMER,
                ],
                "research_use_only": True,
            }
            payload["plain_language_summary"] = format_plain_language_explanation(payload)
            responses.append(payload)

        return responses[0] if is_single else responses

    def _format_non_accepted(
        self,
        task_id: str,
        rel_row: dict[str, Any],
        policy: dict[str, Any] | None,
        model_version: str,
    ) -> dict[str, Any]:
        rel_exp = explain_reliability_decision(rel_row, policy)
        payload = {
            "task_id": task_id,
            "model_version": rel_row.get("model_version") or model_version,
            "explainer_version": "shiftguard-xai-v1.0",
            "prediction_status": rel_row["prediction_status"],
            "predicted_class": None,
            "predicted_label": None,
            "raw_model_output": None if rel_row["prediction_status"] in {"INVALID_INPUT", "UNSUPPORTED_TASK"} else rel_row.get("raw_score"),
            "calibrated_probability": None if rel_row["prediction_status"] in {"INVALID_INPUT", "UNSUPPORTED_TASK"} else rel_row.get("calibrated_probability"),
            "baseline_output": None,
            "explanation_method": "none_withheld",
            "explained_output": "none (prediction withheld or task unsupported)",
            "output_scale": None,
            "feature_contributions": [],
            "reliability_explanation": rel_exp,
            "counterfactual_exploration": None,
            "modality_status": self._modality_status_note(task_id),
            "limitations": [RESEARCH_DISCLAIMER],
            "research_use_only": True,
        }
        payload["plain_language_summary"] = format_plain_language_explanation(payload)
        return payload
