"""Prediction, Reliability, and Explainability orchestration service (strict separation from RAG)."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.errors import ModelNotFoundError, PayloadTooLargeError, ResourceNotReadyError, VersionConflictError
from backend.app.core.logging_config import log_safe_inference_event
from backend.app.services.rag_service import RagService
from backend.app.services.registry import ShiftGuardRegistry
from model_training.task_registry import get_task_spec


logger = logging.getLogger("shiftguard.prediction_service")

TASK_EVIDENCE_QUERY_TOPICS = {
    "heart_disease_cleveland": "coronary artery disease chest pain risk assessment",
    "heart_disease_multisite": "dataset distribution shift coronary artery disease multi-hospital",
    "heart_disease_harmonized_external": "coronary artery disease external validation clinical prediction",
    "z_alizadeh_sani_cad": "coronary artery disease chest pain regional wall motion abnormality",
    "ecg_abnormality_ptbxl": "electrocardiogram ST segment T wave QRS-T angle ischemia",
    "echo_post_mi_survival_baseline": "echocardiogram post myocardial infarction wall motion survival",
}


class PredictionService:
    """Routes predictions strictly through saved Phase 4/5/6 engines without model retraining."""

    def __init__(self, settings: Settings, registry: ShiftGuardRegistry, rag_service: RagService) -> None:
        self.settings = settings
        self.registry = registry
        self.rag_service = rag_service

    def _validate_task_and_version(self, task_id: str, expected_version: str | None) -> bool:
        try:
            spec = get_task_spec(task_id)
        except KeyError as exc:
            raise ModelNotFoundError(str(exc), code="unknown_task") from exc

        if spec.status in {"blocked_clinical_data_required", "deferred"}:
            return False  # Handled gracefully with UNSUPPORTED_TASK response

        arts = self.registry.get_reliability_artifacts(task_id)
        if expected_version and arts.model_bundle.model_version != expected_version:
            raise VersionConflictError(
                f"Requested model_version '{expected_version}' does not match active loaded version '{arts.model_bundle.model_version}'.",
                code="model_version_mismatch",
            )
        return True

    def _to_structured_prediction_response(
        self,
        request_id: str,
        rel_out: dict[str, Any],
        explanation_obj: dict[str, Any] | None,
        evidence_list: list[dict[str, Any]],
    ) -> dict[str, Any]:
        from datetime import datetime, timezone

        status = rel_out["prediction_status"]
        is_accepted = status == "ACCEPTED"
        # Ensure abstained/invalid/unsupported predictions NEVER leak a class label or accepted score
        pred_cls = rel_out.get("predicted_class") if is_accepted else None
        pred_lbl = rel_out.get("predicted_label") if is_accepted else None
        model_score = rel_out.get("raw_score") if is_accepted else None
        cal_prob = rel_out.get("calibrated_probability") if is_accepted else None
        reasons = list(rel_out.get("abstention_reasons") or [])
        thresholds = dict(rel_out.get("thresholds") or {})
        ood_det = dict(rel_out.get("ood_details") or {})
        cal_method = rel_out.get("calibration_method")
        exp_count = rel_out.get("expected_feature_count")
        miss_count = rel_out.get("missing_count")

        return {
            "request_id": request_id,
            "task_id": rel_out["task_id"],
            "prediction_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "model_name": rel_out.get("model_name"),
            "model_version": rel_out.get("model_version"),
            "prediction_status": status,
            "predicted_class": pred_cls,
            "predicted_label": pred_lbl,
            "model_score": model_score,
            "calibrated_probability": cal_prob,
            "calibration": {
                "method": cal_method,
                "status": "calibrated" if cal_method and cal_method != "uncalibrated" else "uncalibrated",
            },
            "uncertainty": {
                "entropy_norm": rel_out.get("uncertainty_score"),
                "entropy_threshold_norm": thresholds.get("entropy_threshold_norm"),
                "ensemble_std": rel_out.get("ensemble_std"),
                "ensemble_disagreement_rate": rel_out.get("ensemble_disagreement_rate"),
                "conformal_set": rel_out.get("conformal_prediction_set") if is_accepted else None,
            },
            "ood_assessment": {
                "mahalanobis_distance": rel_out.get("ood_score"),
                "mahalanobis_threshold": ood_det.get("mahalanobis_threshold", thresholds.get("ood_mahalanobis_threshold")),
                "isolation_forest_score": rel_out.get("isolation_forest_score"),
                "isolation_forest_threshold": ood_det.get("isolation_forest_threshold", thresholds.get("ood_isolation_forest_threshold")),
                "is_ood_mahalanobis": ood_det.get("is_ood_mahalanobis", False),
                "is_ood_isolation_forest": ood_det.get("is_ood_isolation_forest", False),
                "is_ood_severe_mahalanobis": ood_det.get("is_ood_severe_mahalanobis", False),
                "is_ood_combined": ood_det.get("is_ood_combined", False),
                "is_ood_flagged": any(r in {"OOD_DETECTED", "OUT_OF_DISTRIBUTION"} for r in reasons),
            },
            "input_quality": {
                "status": rel_out.get("input_quality_status"),
                "missing_fraction": rel_out.get("missing_fraction"),
                "missing_count": miss_count,
                "expected_feature_count": exp_count,
                "missing_features": rel_out.get("missing_features") or [],
                "max_missing_fraction_allowed": thresholds.get("max_missing_fraction_allowed", 0.35),
                "warnings": rel_out.get("warnings") or [],
            },
            "thresholds": thresholds,
            "abstention_reasons": reasons,
            "explanation": explanation_obj,
            "evidence": evidence_list,
            "limitations": [
                rel_out.get("research_disclaimer")
                or rel_out.get("disclaimer")
                or "Academic research prototype only — NOT clinically validated."
            ],
            "research_use_only": True,
        }

    def predict_single(
        self,
        request_id: str,
        task_id: str,
        features: dict[str, Any],
        model_version: str | None = None,
        include_explanation: bool = False,
        include_evidence: bool = False,
        top_k_features: int = 5,
        evidence_top_k: int = 3,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        is_supported = self._validate_task_and_version(task_id, model_version)
        rel_out = self.registry.reliability_engine.predict(task_id, features)

        # Optional XAI step — failures must NEVER mutate prediction_status or class
        explanation_obj: dict[str, Any] | None = None
        if include_explanation:
            try:
                explanation_obj = self.registry.explanation_engine.explain(
                    task_id,
                    features,
                    top_k=top_k_features,
                )
            except Exception as exc:
                explanation_obj = {
                    "status": "unavailable",
                    "reason": f"Explanation unavailable ({type(exc).__name__}); reliability decision preserved.",
                }

        # Optional decoupled literature evidence step — NEVER changes prediction/reliability
        evidence_list: list[dict[str, Any]] = []
        if include_evidence and is_supported:
            try:
                q_str = TASK_EVIDENCE_QUERY_TOPICS.get(task_id, "cardiovascular clinical prediction reliability")
                ret = self.rag_service.search(request_id=request_id, query=q_str, top_k=evidence_top_k, method="hybrid")
                evidence_list = ret["passages"]
            except Exception:
                evidence_list = []

        resp = self._to_structured_prediction_response(request_id, rel_out, explanation_obj, evidence_list)
        log_safe_inference_event(
            logger,
            request_id=request_id,
            endpoint="/api/v1/predict",
            task_id=task_id,
            prediction_status=resp["prediction_status"],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return resp

    def predict_batch(
        self,
        request_id: str,
        task_id: str,
        records: list[dict[str, Any]],
        model_version: str | None = None,
        include_explanation: bool = False,
        top_k_features: int = 5,
    ) -> dict[str, Any]:
        if len(records) > self.settings.max_batch_size:
            raise PayloadTooLargeError(
                f"Batch size {len(records)} exceeds maximum allowed limit ({self.settings.max_batch_size}).",
                code="batch_limit_exceeded",
            )
        t0 = time.perf_counter()
        self._validate_task_and_version(task_id, model_version)

        results: list[dict[str, Any]] = []
        accepted = abstained = inv_or_err = 0

        for idx, rec in enumerate(records):
            try:
                rel_out = self.registry.reliability_engine.predict(task_id, rec)
                exp_obj = None
                if include_explanation:
                    try:
                        exp_obj = self.registry.explanation_engine.explain(task_id, rec, top_k=top_k_features)
                    except Exception as exc:
                        exp_obj = {"status": "unavailable", "reason": type(exc).__name__}

                item = self._to_structured_prediction_response(f"{request_id}-{idx}", rel_out, exp_obj, [])
                item["record_index"] = idx
                results.append(item)
                st = item["prediction_status"]
                if st == "ACCEPTED":
                    accepted += 1
                elif st == "ABSTAINED":
                    abstained += 1
                else:
                    inv_or_err += 1
            except Exception as exc:
                # Per-record isolation policy: one malformed record does not corrupt sibling records
                inv_or_err += 1
                results.append(
                    {
                        "record_index": idx,
                        "request_id": f"{request_id}-{idx}",
                        "task_id": task_id,
                        "prediction_status": "ERROR",
                        "predicted_class": None,
                        "error_code": "record_inference_failed",
                        "error_message": f"Record failed processing ({type(exc).__name__}).",
                        "research_use_only": True,
                    }
                )

        log_safe_inference_event(
            logger,
            request_id=request_id,
            endpoint="/api/v1/predict/batch",
            task_id=task_id,
            prediction_status=f"batch(n={len(records)},acc={accepted},abs={abstained},err={inv_or_err})",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "request_id": request_id,
            "task_id": task_id,
            "total_records": len(records),
            "accepted_count": accepted,
            "abstained_count": abstained,
            "invalid_or_error_count": inv_or_err,
            "batch_failure_policy": "per_record_isolation_other_records_preserved",
            "results": results,
            "research_use_only": True,
        }

    def evaluate_reliability(
        self,
        request_id: str,
        task_id: str,
        features: dict[str, Any],
        model_version: str | None = None,
    ) -> dict[str, Any]:
        is_supported = self._validate_task_and_version(task_id, model_version)
        rel_out = self.registry.reliability_engine.predict(task_id, features)
        if not is_supported:
            from explainability.reliability_explainer import explain_reliability_decision

            return {
                "request_id": request_id,
                **rel_out,
                "reliability_explanation": explain_reliability_decision(rel_out, None),
            }
        arts = self.registry.get_reliability_artifacts(task_id)
        from explainability.reliability_explainer import explain_reliability_decision

        return {
            "request_id": request_id,
            **rel_out,
            "reliability_explanation": explain_reliability_decision(rel_out, arts.policy),
        }

    def explain_prediction(
        self,
        request_id: str,
        task_id: str,
        features: dict[str, Any],
        model_version: str | None = None,
        top_k_features: int = 5,
        include_counterfactual: bool = False,
    ) -> dict[str, Any]:
        is_supported = self._validate_task_and_version(task_id, model_version)
        try:
            res = self.registry.explanation_engine.explain(
                task_id,
                features,
                top_k=top_k_features,
                include_counterfactual=False,  # Train bounds optional; API honors safe bounded defaults
            )
            if include_counterfactual and is_supported and res.get("prediction_status") == "ACCEPTED":
                res.setdefault("counterfactual_exploration", {"status": "disabled_on_online_api_unless_ref_configured"})
            return {"request_id": request_id, **res}
        except FileNotFoundError as exc:
            raise ResourceNotReadyError(str(exc), code="explanation_artifact_missing") from exc
