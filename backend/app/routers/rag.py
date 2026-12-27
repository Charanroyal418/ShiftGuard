"""Evidence retrieval, source provenance listing, and RAG query endpoints."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends

from backend.app.core.config import PROJECT_ROOT, Settings, get_settings

from backend.app.dependencies import get_rag_service, get_request_id
from backend.app.schemas.rag import (
    EvidenceSearchRequest,
    EvidenceSearchResponse,
    EvidenceSourcesResponse,
    RagQueryRequest,
    RagQueryResponse,
)
from backend.app.services.rag_service import RagService


router = APIRouter(prefix="/api/v1", tags=["Evidence & RAG"])


@router.get("/evidence/sources", response_model=EvidenceSourcesResponse)
def list_evidence_sources(
    rag_service: RagService = Depends(get_rag_service),
) -> EvidenceSourcesResponse:
    return EvidenceSourcesResponse(**rag_service.get_sources())


@router.get("/evaluation/rag")
def get_rag_evaluation_report(settings: Settings = Depends(get_settings)) -> dict:
    p7 = settings.load_phase7_json()
    rep_dir = PROJECT_ROOT / (p7.get("paths", {}).get("reports_dir") or "reports/phase7")
    eval_p = rep_dir / "phase7_rag_eval.json"
    if not eval_p.is_file():
        return {"status": "not_evaluated_yet", "message": "Run Phase 7 RAG evaluation to generate metrics."}
    return json.loads(eval_p.read_text(encoding="utf-8"))


@router.post("/evidence/search", response_model=EvidenceSearchResponse)
def search_evidence(
    payload: EvidenceSearchRequest,
    request_id: str = Depends(get_request_id),
    rag_service: RagService = Depends(get_rag_service),
) -> EvidenceSearchResponse:
    return EvidenceSearchResponse(
        **rag_service.search(
            request_id=request_id,
            query=payload.query,
            top_k=payload.top_k,
            method=payload.method,
            filters=payload.filters,
        )
    )


@router.post("/rag/query", response_model=RagQueryResponse)
def query_rag(
    payload: RagQueryRequest,
    request_id: str = Depends(get_request_id),
    rag_service: RagService = Depends(get_rag_service),
) -> RagQueryResponse:
    return RagQueryResponse(
        **rag_service.query_rag(
            request_id=request_id,
            query=payload.query,
            top_k=payload.top_k,
            method=payload.method,
            filters=payload.filters,
            retrieval_only=payload.retrieval_only,
        )
    )
