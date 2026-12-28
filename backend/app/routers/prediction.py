"""Prediction, batch inference, reliability evaluation, and XAI explanation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from backend.app.dependencies import get_prediction_service, get_request_id
from backend.app.schemas.prediction import (
    AssessmentReportPdfRequest,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplainRequest,
    PredictionRequest,
    PredictionResponse,
    ReliabilityEvaluateRequest,
)
from backend.app.services.prediction_service import PredictionService
from backend.app.services.report_pdf import build_assessment_report_pdf


router = APIRouter(prefix="/api/v1", tags=["Prediction & Reliability"])


@router.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    request_id: str = Depends(get_request_id),
    service: PredictionService = Depends(get_prediction_service),
) -> PredictionResponse:
    res = service.predict_single(
        request_id=request_id,
        task_id=payload.task_id,
        features=payload.features,
        model_version=payload.model_version,
        include_explanation=payload.include_explanation,
        include_evidence=payload.include_evidence,
        top_k_features=payload.top_k_features,
        evidence_top_k=payload.evidence_top_k,
    )
    return PredictionResponse(**res)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
    request_id: str = Depends(get_request_id),
    service: PredictionService = Depends(get_prediction_service),
) -> BatchPredictionResponse:
    res = service.predict_batch(
        request_id=request_id,
        task_id=payload.task_id,
        records=payload.records,
        model_version=payload.model_version,
        include_explanation=payload.include_explanation,
        top_k_features=payload.top_k_features,
    )
    return BatchPredictionResponse(**res)


@router.post("/reliability/evaluate")
def evaluate_reliability(
    payload: ReliabilityEvaluateRequest,
    request_id: str = Depends(get_request_id),
    service: PredictionService = Depends(get_prediction_service),
) -> dict:
    return service.evaluate_reliability(
        request_id=request_id,
        task_id=payload.task_id,
        features=payload.features,
        model_version=payload.model_version,
    )


@router.post("/explain")
def explain_prediction(
    payload: ExplainRequest,
    request_id: str = Depends(get_request_id),
    service: PredictionService = Depends(get_prediction_service),
) -> dict:
    return service.explain_prediction(
        request_id=request_id,
        task_id=payload.task_id,
        features=payload.features,
        model_version=payload.model_version,
        top_k_features=payload.top_k_features,
        include_counterfactual=payload.include_counterfactual,
    )


@router.post("/reports/assessment/pdf")
def generate_assessment_report_pdf(payload: AssessmentReportPdfRequest) -> Response:
    pdf_bytes = build_assessment_report_pdf(payload)
    safe_id = "".join(ch for ch in payload.assessment_id if ch.isalnum() or ch in {"-", "_"}) or "assessment"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="shiftguard-report-{safe_id}.pdf"',
            "Cache-Control": "no-store",
        },
    )
