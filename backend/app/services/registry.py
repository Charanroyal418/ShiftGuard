"""Artifact & Retrieval Index Registry managing startup loading without retraining."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.errors import ModelNotFoundError, ResourceNotReadyError
from explainability.engine import ExplanationEngine, load_explanation_artifacts
from model_training.task_registry import TASK_REGISTRY, get_task_spec
from rag.retriever import EvidenceRetriever
from reliability_experiments.inference import ReliabilityEngine, TaskReliabilityArtifacts


logger = logging.getLogger("shiftguard.registry")


class ShiftGuardRegistry:
    """Holds preloaded Phase 4/5/6 engines and Phase 7 retrieval index cleanly."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.reliability_engine = ReliabilityEngine(saved_models_dir=settings.saved_models_dir)
        self.explanation_engine = ExplanationEngine(saved_models_dir=settings.saved_models_dir)
        p7_cfg = settings.load_phase7_json()
        allow_dl = bool((p7_cfg.get("retrieval") or {}).get("allow_embedding_download", False))
        self.retriever = EvidenceRetriever(
            index_dir=settings.evidence_index_dir,
            allow_embedding_download=allow_dl,
        )
        self.loaded_reliability: dict[str, TaskReliabilityArtifacts] = {}
        self.xai_ready_tasks: set[str] = set()
        self.startup_warnings: list[str] = []

    def startup_load(self) -> None:
        """Load saved models, reliability artifacts, XAI adapters, and retrieval index (zero training)."""
        self.loaded_reliability.clear()
        self.xai_ready_tasks.clear()
        self.startup_warnings.clear()

        for spec in TASK_REGISTRY:
            if spec.status in {"blocked_clinical_data_required", "deferred"}:
                continue
            try:
                arts = self.reliability_engine._get_artifacts(spec.task_id)
                self.loaded_reliability[spec.task_id] = arts
            except Exception as exc:
                self.startup_warnings.append(f"Task '{spec.task_id}' reliability artifact not ready: {exc}")
                continue

            try:
                load_explanation_artifacts(spec.task_id, saved_models_dir=self.settings.saved_models_dir)
                self.xai_ready_tasks.add(spec.task_id)
            except Exception as exc:
                self.startup_warnings.append(f"Task '{spec.task_id}' explainability artifact not ready: {exc}")

        if not self.retriever.load():
            self.startup_warnings.append("Phase 7 evidence retrieval index not built or empty.")

        logger.info(
            "Registry ready: models=%d xai=%d index_ready=%s warnings=%d",
            len(self.loaded_reliability),
            len(self.xai_ready_tasks),
            self.retriever.is_ready,
            len(self.startup_warnings),
        )

    def get_reliability_artifacts(self, task_id: str) -> TaskReliabilityArtifacts:
        try:
            spec = get_task_spec(task_id)
        except KeyError as exc:
            raise ModelNotFoundError(str(exc), code="unknown_task") from exc

        if spec.status in {"blocked_clinical_data_required", "deferred"}:
            raise ResourceNotReadyError(spec.blocker_details or f"Task '{task_id}' is {spec.status}.", code="unsupported_task")

        if task_id not in self.loaded_reliability:
            try:
                self.loaded_reliability[task_id] = self.reliability_engine._get_artifacts(task_id)
            except FileNotFoundError as exc:
                raise ResourceNotReadyError(
                    f"Trained model or reliability artifacts missing for task '{task_id}'.",
                    code="model_not_loaded",
                ) from exc
        return self.loaded_reliability[task_id]

    def list_tasks(self) -> list[dict[str, Any]]:
        out = []
        for spec in TASK_REGISTRY:
            arts = self.loaded_reliability.get(spec.task_id)
            out.append(
                {
                    "task_id": spec.task_id,
                    "task_name": spec.task_name,
                    "clinical_objective": spec.clinical_objective,
                    "dataset_source": spec.dataset_source,
                    "input_modality": spec.input_modality,
                    "classification_type": spec.classification_type,
                    "status": spec.status,
                    "external_validation_available": spec.external_validation_available,
                    "model_loaded": arts is not None,
                    "selected_model": arts.model_bundle.model_name if arts else None,
                    "limitations": list(spec.limitations),
                    "blocker_details": spec.blocker_details or None,
                }
            )
        return out

    def list_models(self) -> list[dict[str, Any]]:
        rows = []
        for tid, arts in self.loaded_reliability.items():
            b = arts.model_bundle
            rows.append(
                {
                    "task_id": tid,
                    "model_name": b.model_name,
                    "model_version": b.model_version,
                    "selection_status": b.selection_status,
                    "score_kind": b.score_kind,
                    "raw_input_feature_count": len(b.raw_input_columns),
                    "transformed_feature_count": len(b.transformed_feature_names),
                    "reliability_ready": True,
                    "explainability_ready": tid in self.xai_ready_tasks or (self.settings.saved_models_dir / tid / "explainability" / "explainer_adapter.joblib").is_file(),
                }
            )
        return rows

    def get_model_detail(self, model_id: str) -> dict[str, Any]:
        # Match either task_id or model_version cleanly
        target: TaskReliabilityArtifacts | None = self.loaded_reliability.get(model_id)
        if target is None:
            for arts in self.loaded_reliability.values():
                if arts.model_bundle.model_version == model_id:
                    target = arts
                    break
        if target is None:
            try:
                spec = get_task_spec(model_id)
                if spec.status in {"blocked_clinical_data_required", "deferred"}:
                    raise ResourceNotReadyError(spec.blocker_details or f"Task '{model_id}' is {spec.status}.", code="unsupported_task")
            except KeyError:
                pass
            raise ModelNotFoundError(f"No loaded model matching '{model_id}'.", code="model_not_found")

        spec = get_task_spec(target.task_id)
        b = target.model_bundle
        explainer_method = None
        xai_meta_p = self.settings.saved_models_dir / target.task_id / "explainability" / "explainer_metadata.json"
        if xai_meta_p.is_file():
            try:
                explainer_method = json.loads(xai_meta_p.read_text(encoding="utf-8")).get("explainer_method")
            except Exception:
                pass

        return {
            "task_id": target.task_id,
            "model_name": b.model_name,
            "model_version": b.model_version,
            "dataset_fingerprint": b.dataset_fingerprint,
            "selection_status": b.selection_status,
            "score_kind": b.score_kind,
            "selected_threshold": float(b.selected_threshold),
            "label_mapping": dict(b.label_mapping),
            "raw_input_columns": list(b.raw_input_columns),
            "transformed_feature_count": len(b.transformed_feature_names),
            "calibration_method": target.policy.get("calibration_method"),
            "policy_version": target.policy.get("policy_version"),
            "explainer_method": explainer_method,
            "limitations": list(spec.limitations) + [
                "Academic research prototype only — NOT clinically validated."
            ],
            "research_use_only": True,
        }
