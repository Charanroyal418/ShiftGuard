"""Health and system readiness endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, Request

from backend.app.core.config import Settings, get_settings
from backend.app.dependencies import get_rag_service, get_registry
from backend.app.schemas.common import HealthResponse, ModuleStatus, SystemStatusResponse
from backend.app.services.rag_service import RagService
from backend.app.services.registry import ShiftGuardRegistry


router = APIRouter(tags=["System"])


def _build_health(settings: Settings, registry: ShiftGuardRegistry) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        components={
            "loaded_models": len(registry.loaded_reliability),
            "xai_ready_tasks": len(registry.xai_ready_tasks),
            "retrieval_index_ready": registry.retriever.is_ready,
        },
    )


@router.get("/health", response_model=HealthResponse)
def root_health_check(
    settings: Settings = Depends(get_settings),
    registry: ShiftGuardRegistry = Depends(get_registry),
) -> HealthResponse:
    return _build_health(settings, registry)


@router.get("/api/v1/health", response_model=HealthResponse)
def api_v1_health_check(
    settings: Settings = Depends(get_settings),
    registry: ShiftGuardRegistry = Depends(get_registry),
) -> HealthResponse:
    return _build_health(settings, registry)


@router.get("/api/v1/system/status", response_model=SystemStatusResponse)
def system_status(
    request: Request,
    settings: Settings = Depends(get_settings),
    registry: ShiftGuardRegistry = Depends(get_registry),
    rag_service: RagService = Depends(get_rag_service),
) -> SystemStatusResponse:
    scheme = settings.database_url.split("://", 1)[0]
    n_models = len(registry.loaded_reliability)
    idx_ready = registry.retriever.is_ready
    idx_meta = registry.retriever.metadata
    gen_stat = rag_service.generation_status()

    return SystemStatusResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        research_notice="Academic research prototype only. Not clinically validated for diagnosis or emergency triage.",
        database_url_scheme=scheme,
        loaded_models_count=n_models,
        retrieval_index_status={
            "ready": idx_ready,
            "chunk_count": idx_meta.get("chunk_count", 0),
            "document_count": idx_meta.get("document_count", 0),
            "index_version": idx_meta.get("index_version"),
            "semantic_backend": idx_meta.get("semantic_backend"),
        },
        generation_service_status=gen_stat,
        modules=[
            ModuleStatus(name="foundation_api", phase=1, status="ready", note="FastAPI v1, Pydantic schemas, SQLAlchemy & safeguards active."),
            ModuleStatus(name="dataset_inventory_audit", phase=2, status="ready" if n_models > 0 else "pending", note="Provenance manifests and schema audits verified."),
            ModuleStatus(name="heart_disease_ml", phase=4, status="ready" if n_models > 0 else "pending", note=f"{n_models} trained model(s) loaded via frozen Phase 4 bundles."),
            ModuleStatus(name="acute_mi_vs_panic_research", phase=4, status="disabled_no_paired_data", note="BLOCKED — CLINICAL DATA REQUIRED (no adjudicated AMI vs. panic dataset)."),
            ModuleStatus(name="ecg_echo_investigations", phase=5, status="ready" if "ecg_abnormality_ptbxl" in registry.loaded_reliability else "pending", note="Structured PTB-XL ECG & baseline ECHO ready; WFDB waveforms & EchoNet video deferred."),
            ModuleStatus(name="reliability_and_explainability", phase=6, status="ready" if registry.xai_ready_tasks else "pending", note=f"Phase 5 reliability & Phase 6 SHAP adapters ready for {len(registry.xai_ready_tasks)} task(s)."),
            ModuleStatus(name="rag_research_assistant", phase=7, status="ready" if idx_ready else "index_not_built", note=f"Hybrid BM25+FAISS index ready={idx_ready}; generator={gen_stat['provider']}."),
        ],
    )
