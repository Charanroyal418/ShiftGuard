"""Shared system, task, and model registry schemas."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    environment: str
    timestamp_utc: str
    components: dict[str, Any] = {}


class ModuleStatus(BaseModel):
    name: str
    phase: int
    status: str
    note: str


class SystemStatusResponse(BaseModel):
    app_name: str
    version: str
    research_notice: str
    database_url_scheme: str
    loaded_models_count: int = 0
    retrieval_index_status: dict[str, Any] = {}
    generation_service_status: dict[str, Any] = {}
    modules: list[ModuleStatus]


class TaskSummary(BaseModel):
    task_id: str
    task_name: str
    clinical_objective: str
    dataset_source: str
    input_modality: str
    classification_type: str
    status: str
    external_validation_available: bool
    model_loaded: bool
    selected_model: str | None = None
    limitations: list[str]
    blocker_details: str | None = None


class ModelSummary(BaseModel):
    task_id: str
    model_name: str
    model_version: str
    selection_status: str
    score_kind: str
    raw_input_feature_count: int
    transformed_feature_count: int
    reliability_ready: bool
    explainability_ready: bool


class ModelDetailResponse(BaseModel):
    task_id: str
    model_name: str
    model_version: str
    dataset_fingerprint: str
    selection_status: str
    score_kind: str
    selected_threshold: float
    label_mapping: dict[str, Any]
    raw_input_columns: list[str]
    transformed_feature_count: int
    calibration_method: str | None = None
    policy_version: str | None = None
    explainer_method: str | None = None
    limitations: list[str]
    research_use_only: bool = True
