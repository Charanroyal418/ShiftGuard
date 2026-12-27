"""Task registry and loaded model metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.core.errors import ResourceNotReadyError
from backend.app.dependencies import get_registry
from backend.app.schemas.common import ModelDetailResponse, ModelSummary, TaskSummary
from backend.app.services.registry import ShiftGuardRegistry
from backend.app.services.schema_builder import (
    build_model_input_schema,
    load_model_global_explanation,
    load_model_performance_report,
)


router = APIRouter(prefix="/api/v1", tags=["Tasks & Models"])


@router.get("/tasks", response_model=list[TaskSummary])
def list_tasks(registry: ShiftGuardRegistry = Depends(get_registry)) -> list[TaskSummary]:
    return [TaskSummary(**row) for row in registry.list_tasks()]


@router.get("/models", response_model=list[ModelSummary])
def list_models(registry: ShiftGuardRegistry = Depends(get_registry)) -> list[ModelSummary]:
    return [ModelSummary(**row) for row in registry.list_models()]


@router.get("/models/active")
def active_models(registry: ShiftGuardRegistry = Depends(get_registry)) -> dict:
    models = registry.list_models()
    if not models:
        raise ResourceNotReadyError(
            "No trained ML model artifact is registered or loaded yet.",
            code="model_not_trained",
        )
    return {
        "status": "ready",
        "active_model_count": len(models),
        "models": models,
        "research_use_only": True,
    }


@router.get("/models/{model_id}", response_model=ModelDetailResponse)
def get_model_detail(
    model_id: str,
    registry: ShiftGuardRegistry = Depends(get_registry),
) -> ModelDetailResponse:
    return ModelDetailResponse(**registry.get_model_detail(model_id))


@router.get("/models/{model_id}/schema")
def get_model_input_schema(
    model_id: str,
    registry: ShiftGuardRegistry = Depends(get_registry),
) -> dict:
    detail = registry.get_model_detail(model_id)
    arts = registry.get_reliability_artifacts(detail["task_id"])
    return build_model_input_schema(arts)


@router.get("/models/{model_id}/performance")
def get_model_performance(
    model_id: str,
    registry: ShiftGuardRegistry = Depends(get_registry),
) -> dict:
    detail = registry.get_model_detail(model_id)
    try:
        return load_model_performance_report(detail["task_id"])
    except FileNotFoundError as exc:
        raise ResourceNotReadyError(str(exc), code="performance_report_missing") from exc


@router.get("/models/{model_id}/global-explanation")
def get_model_global_explanation(
    model_id: str,
    registry: ShiftGuardRegistry = Depends(get_registry),
) -> dict:
    detail = registry.get_model_detail(model_id)
    try:
        return load_model_global_explanation(detail["task_id"], saved_models_dir=registry.settings.saved_models_dir)
    except FileNotFoundError as exc:
        raise ResourceNotReadyError(str(exc), code="global_explanation_missing") from exc
