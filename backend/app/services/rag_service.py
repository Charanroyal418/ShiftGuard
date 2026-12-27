"""Service wrapping evidence provenance manifest, hybrid search, and citation-verified RAG."""

from __future__ import annotations

import json
import logging
from typing import Any

from backend.app.core.config import Settings
from backend.app.services.registry import ShiftGuardRegistry
from rag.pipeline import ShiftGuardRagPipeline


logger = logging.getLogger("shiftguard.rag_service")


class RagService:
    """Handles evidence retrieval and RAG orchestration strictly separated from predictive decisions."""

    def __init__(self, settings: Settings, registry: ShiftGuardRegistry) -> None:
        self.settings = settings
        self.registry = registry
        p7_cfg = settings.load_phase7_json()
        ret_cfg = p7_cfg.get("retrieval") or {}
        gen_cfg = p7_cfg.get("generation") or {}

        provider = settings.llm_provider if settings.llm_provider != "none" else str(gen_cfg.get("provider", "none"))
        allow_ext = bool(settings.allow_external_llm and gen_cfg.get("allow_external_llm", True))
        self.pipeline = ShiftGuardRagPipeline(
            retriever=registry.retriever,
            provider=provider,
            model_name=settings.llm_model or gen_cfg.get("model"),
            allow_external_llm=allow_ext,
            api_key=settings.openai_api_key,
            timeout_sec=int(gen_cfg.get("timeout_sec", 15)),
            min_relevance_threshold=float(ret_cfg.get("min_relevance_threshold", 0.08)),
        )

    def get_sources(self) -> dict[str, Any]:
        manifest_p = self.settings.evidence_manifest_path
        manifest = (
            json.loads(manifest_p.read_text(encoding="utf-8"))
            if manifest_p.is_file()
            else {"status": "missing_manifest", "source_count": 0, "sources": []}
        )
        return {
            "manifest_status": manifest.get("status", "unknown"),
            "source_count": int(manifest.get("source_count", len(manifest.get("sources", [])))),
            "index_metadata": self.registry.retriever.metadata,
            "sources": manifest.get("sources", []),
        }

    def search(
        self,
        request_id: str,
        query: str,
        top_k: int = 5,
        method: str = "hybrid",
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p7_cfg = self.settings.load_phase7_json()
        ret_cfg = p7_cfg.get("retrieval") or {}
        res = self.registry.retriever.search(
            query=query,
            top_k=top_k,
            method=method,
            filters=filters,
            min_relevance_threshold=float(ret_cfg.get("min_relevance_threshold", 0.08)),
            rrf_k=int(ret_cfg.get("hybrid_rrf_k", 60)),
            rerank_budget=int(ret_cfg.get("rerank_budget", 15)),
        )
        return {
            "request_id": request_id,
            "query": query,
            "retrieval_method_used": res["retrieval_method_used"],
            "index_version": res.get("index_version"),
            "semantic_backend": res.get("semantic_backend"),
            "latency_ms": res["latency_ms"],
            "passages": res["passages"],
            "retrieval_score_note": res.get(
                "retrieval_score_note",
                "Similarity/ranking metric only — NEVER treat as clinical confidence.",
            ),
            "research_use_only": True,
        }

    def query_rag(
        self,
        request_id: str,
        query: str,
        top_k: int = 5,
        method: str = "hybrid",
        filters: dict[str, Any] | None = None,
        retrieval_only: bool = False,
    ) -> dict[str, Any]:
        return self.pipeline.answer_query(
            query=query,
            top_k=top_k,
            method=method,
            filters=filters,
            retrieval_only=retrieval_only,
            request_id=request_id,
        )

    def generation_status(self) -> dict[str, Any]:
        configured = bool(self.pipeline.allow_external_llm and self.pipeline.api_key and self.pipeline.provider != "none")
        return {
            "external_llm_enabled": configured,
            "provider": self.pipeline.provider if configured else "local_retrieval_only_extractive",
            "model": self.pipeline.model_name if configured else None,
            "patient_data_never_sent_externally": True,
        }
