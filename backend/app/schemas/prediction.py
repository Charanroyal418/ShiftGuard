"""Typed prediction, reliability, and explainability API request/response models."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


SYNTHETIC_CLEVELAND_EXAMPLE = {
    "age": 58.0,
    "sex": 1.0,
    "cp": 4.0,
    "trestbps": 140.0,
    "chol": 240.0,
    "fbs": 0.0,
    "restecg": 2.0,
    "thalach": 132.0,
    "exang": 1.0,
    "oldpeak": 1.6,
    "slope": 2.0,
    "ca": 1.0,
    "thal": 7.0,
}


class PredictionRequest(BaseModel):
    task_id: str = Field(default="heart_disease_cleveland", description="Registered ShiftGuard task identifier.")
    model_version: str | None = Field(default=None, description="Optional expected model version tag.")
    features: dict[str, Any] = Field(..., description="Structured clinical input features (synthetic example shown).")
    include_explanation: bool = Field(default=False, description="Attach Phase 6 SHAP/reliability explanation when accepted.")
    include_evidence: bool = Field(default=False, description="Attach related literature passages without altering prediction.")
    top_k_features: int = Field(default=5, ge=1, le=20)
    evidence_top_k: int = Field(default=3, ge=1, le=10)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "task_id": "heart_disease_cleveland",
                    "features": SYNTHETIC_CLEVELAND_EXAMPLE,
                    "include_explanation": True,
                    "include_evidence": True,
                    "top_k_features": 5,
                    "evidence_top_k": 3,
                }
            ]
        }
    }


class BatchPredictionRequest(BaseModel):
    task_id: str = Field(default="heart_disease_cleveland")
    model_version: str | None = None
    records: list[dict[str, Any]] = Field(..., min_length=1)
    include_explanation: bool = False
    top_k_features: int = Field(default=5, ge=1, le=20)


class ReliabilityEvaluateRequest(BaseModel):
    task_id: str = Field(default="heart_disease_cleveland")
    model_version: str | None = None
    features: dict[str, Any]


class ExplainRequest(BaseModel):
    task_id: str = Field(default="heart_disease_cleveland")
    model_version: str | None = None
    features: dict[str, Any]
    top_k_features: int = Field(default=5, ge=1, le=20)
    include_counterfactual: bool = Field(default=False)


class PredictionResponse(BaseModel):
    request_id: str
    task_id: str
    prediction_timestamp_utc: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    prediction_status: str
    predicted_class: int | None = None
    predicted_label: str | None = None
    model_score: float | None = None
    calibrated_probability: float | None = None
    calibration: dict[str, Any] = {}
    uncertainty: dict[str, Any] = {}
    ood_assessment: dict[str, Any] = {}
    input_quality: dict[str, Any] = {}
    thresholds: dict[str, Any] = {}
    abstention_reasons: list[str] = []
    explanation: dict[str, Any] | None = None
    evidence: list[dict[str, Any]] = []
    limitations: list[str] = []
    research_use_only: bool = True


class AssessmentReportPdfRequest(BaseModel):
    assessment_id: str = Field(..., min_length=1)
    timestamp_iso: str
    task_id: str
    task_name: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    submitted_features: dict[str, Any] = Field(default_factory=dict)
    feature_labels: dict[str, str] = Field(default_factory=dict)
    feature_units: dict[str, str] = Field(default_factory=dict)
    prediction: dict[str, Any]
    reliability: dict[str, Any] | None = None


class BatchPredictionResponse(BaseModel):
    request_id: str
    task_id: str
    total_records: int
    accepted_count: int
    abstained_count: int
    invalid_or_error_count: int
    batch_failure_policy: str
    results: list[dict[str, Any]]
    research_use_only: bool = True
