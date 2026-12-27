"""FastAPI dependency providers for request context, registry, and services."""

from __future__ import annotations

import uuid
from fastapi import Request

from backend.app.services.prediction_service import PredictionService
from backend.app.services.rag_service import RagService
from backend.app.services.registry import ShiftGuardRegistry


def get_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    if not rid:
        rid = f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = rid
    return rid


def get_registry(request: Request) -> ShiftGuardRegistry:
    return request.app.state.registry


def get_rag_service(request: Request) -> RagService:
    return request.app.state.rag_service


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service
