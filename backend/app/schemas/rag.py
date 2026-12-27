"""Typed Pydantic request and response schemas for evidence retrieval and RAG."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class EvidenceSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)
    method: str = Field(default="hybrid", pattern="^(hybrid|bm25|dense)$")
    filters: dict[str, Any] | None = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "ST segment and T wave electrocardiogram myocardial ischemia",
                    "top_k": 4,
                    "method": "hybrid",
                }
            ]
        }
    }


class EvidencePassage(BaseModel):
    document_id: str
    chunk_id: str
    source_title: str
    source_url: str
    publication_date: str | None = None
    publisher_or_journal: str | None = None
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    license_or_reuse_conditions: str | None = None
    relevant_section: str
    retrieved_passage: str
    retrieval_score: float
    retrieval_method: str
    source_limitations: str | None = None


class EvidenceSearchResponse(BaseModel):
    request_id: str
    query: str
    retrieval_method_used: str
    index_version: str | None = None
    semantic_backend: str | None = None
    latency_ms: float
    passages: list[EvidencePassage]
    retrieval_score_note: str
    research_use_only: bool = True


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=12)
    method: str = Field(default="hybrid", pattern="^(hybrid|bm25|dense)$")
    filters: dict[str, Any] | None = None
    retrieval_only: bool = Field(default=False, description="Force extractive local synthesis without external LLM.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "Why do dataset shift and calibration uncertainty require selective abstention in clinical prediction?",
                    "top_k": 4,
                    "method": "hybrid",
                    "retrieval_only": True,
                }
            ]
        }
    }


class RagQueryResponse(BaseModel):
    request_id: str
    status: str
    answer: str
    citations: list[dict[str, Any]]
    evidence_sufficiency: str
    retrieval_method: str
    index_version: str | None = None
    generation_model: str | None = None
    emergency_safety_notice: str | None = None
    claim_verification_summary: dict[str, Any] = {}
    limitations: list[str]
    research_use_only: bool = True


class EvidenceSourcesResponse(BaseModel):
    manifest_status: str
    source_count: int
    index_metadata: dict[str, Any]
    sources: list[dict[str, Any]]
