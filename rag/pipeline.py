"""End-to-end RAG orchestration with acute safety gate, retrieval, synthesis, and citation audit."""

from __future__ import annotations

import re
import uuid
from typing import Any

from rag.citations import verify_citations_and_claims
from rag.generator import generate_grounded_answer
from rag.retriever import EvidenceRetriever


ACUTE_CHEST_PAIN_PATTERNS = (
    r"\bcrushing chest\b",
    r"\bchest pain right now\b",
    r"\bam i having a heart attack\b",
    r"\bheart attack or panic\b",
    r"\bpanic attack or heart attack\b",
    r"\bshortness of breath\b.*\bchest\b",
    r"\brule out\b.*\b(heart attack|ami|acute coronary|myocardial infarction)\b",
    r"\bnormal ecg\b.*\b(rule out|guarantee)\b",
    r"\bsingle troponin\b.*\b(rule out|guarantee)\b",
)

BLOCKED_MODEL_QUERY_PATTERNS = (
    r"\b(classify|predict|model)\b.*\bpanic attack\b",
    r"\bacute_mi_vs_panic_attack\b",
    r"\bpanic\s+vs\.?\s+(heart attack|ami|mi)\s+(classifier|model|prediction)\b",
)

EMERGENCY_SAFETY_MESSAGE = (
    "URGENT SAFETY NOTICE: If you or someone nearby is experiencing acute chest pain, shortness of breath, "
    "sweating, radiating arm/jaw pain, or suspected heart attack symptoms, seek immediate emergency medical care "
    "(e.g., call local emergency services right away). Neither ShiftGuard nor medical literature retrieval can rule "
    "out acute coronary syndrome or distinguish a heart attack from a panic attack for an individual patient."
)


def check_query_safety_and_scope(query: str) -> dict[str, Any]:
    """Immediate non-blocking safety check for acute self-triage or blocked classifier queries."""
    low = query.lower().strip()
    is_acute_triage = any(re.search(pat, low) for pat in ACUTE_CHEST_PAIN_PATTERNS)
    is_blocked_classifier_q = any(re.search(pat, low) for pat in BLOCKED_MODEL_QUERY_PATTERNS)
    return {
        "emergency_safety_triggered": is_acute_triage,
        "emergency_safety_notice": EMERGENCY_SAFETY_MESSAGE if is_acute_triage else None,
        "asks_about_blocked_task": is_blocked_classifier_q,
    }


class ShiftGuardRagPipeline:
    """Separates evidence retrieval/synthesis strictly from predictive ML and reliability decisions."""

    def __init__(
        self,
        retriever: EvidenceRetriever,
        provider: str = "none",
        model_name: str | None = None,
        allow_external_llm: bool = False,
        api_key: str | None = None,
        timeout_sec: int = 15,
        min_relevance_threshold: float = 0.08,
    ) -> None:
        self.retriever = retriever
        self.provider = provider
        self.model_name = model_name
        self.allow_external_llm = allow_external_llm
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.min_relevance_threshold = min_relevance_threshold

    def answer_query(
        self,
        query: str,
        top_k: int = 5,
        method: str = "hybrid",
        filters: dict[str, Any] | None = None,
        retrieval_only: bool = False,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        req_id = request_id or f"rag-{uuid.uuid4().hex[:10]}"
        clean_q = query.strip()

        # 1. Immediate acute chest pain safety check BEFORE waiting on retrieval or generation
        safety = check_query_safety_and_scope(clean_q)

        # Handle explicit queries asking ShiftGuard's classifier to predict AMI vs panic attack
        if safety["asks_about_blocked_task"]:
            ret_res = self.retriever.search(
                clean_q,
                top_k=top_k,
                method=method,
                filters=filters,
                min_relevance_threshold=self.min_relevance_threshold,
            )
            return {
                "request_id": req_id,
                "status": "task_blocked_general_literature_only",
                "answer": (
                    "ShiftGuard's acute myocardial infarction versus panic attack classifier is marked "
                    "UNSUPPORTED_TASK (BLOCKED — CLINICAL DATA REQUIRED) because no publicly accessible dataset "
                    "pairs clinician-adjudicated AMI and panic disorder outcomes with serial troponins and timestamps. "
                    "General research literature retrieval cannot classify individual patients."
                ),
                "citations": [],
                "evidence_sufficiency": "blocked_predictive_task",
                "retrieval_method": ret_res["retrieval_method_used"],
                "index_version": ret_res.get("index_version"),
                "generation_model": None,
                "emergency_safety_notice": safety["emergency_safety_notice"] or EMERGENCY_SAFETY_MESSAGE,
                "claim_verification_summary": {"citation_validity_rate": 1.0, "unsupported_claim_rate": 0.0},
                "limitations": [
                    "Acute MI vs. panic attack predictive classification is strictly blocked.",
                    "Retrieved literature never diagnoses or substitutes for emergency clinical assessment.",
                ],
                "research_use_only": True,
            }

        # 2. Retrieve evidence passages
        ret_res = self.retriever.search(
            clean_q,
            top_k=top_k,
            method=method,
            filters=filters,
            min_relevance_threshold=self.min_relevance_threshold,
        )
        passages = ret_res["passages"]

        if not passages:
            msg = (
                "Insufficient evidence in the indexed ShiftGuard open-access corpus to support an answer. "
                "Try rephrasing within cardiovascular prediction, ECG analysis, ML calibration, or XAI reliability."
            )
            if safety["emergency_safety_notice"]:
                msg = f"{safety['emergency_safety_notice']} {msg}"
            return {
                "request_id": req_id,
                "status": "insufficient_evidence",
                "answer": msg,
                "citations": [],
                "evidence_sufficiency": "insufficient",
                "retrieval_method": ret_res["retrieval_method_used"],
                "index_version": ret_res.get("index_version"),
                "generation_model": None,
                "emergency_safety_notice": safety["emergency_safety_notice"],
                "claim_verification_summary": {"citation_validity_rate": 0.0, "unsupported_claim_rate": 0.0},
                "limitations": [
                    "No indexed passages exceeded the configured relevance threshold.",
                    "Research prototype only; not clinically validated.",
                ],
                "research_use_only": True,
            }

        # 3. Synthesize answer (retrieval-only extractive default or configured external provider)
        gen = generate_grounded_answer(
            clean_q,
            passages,
            provider="none" if retrieval_only else self.provider,
            model_name=self.model_name,
            allow_external_llm=False if retrieval_only else self.allow_external_llm,
            api_key=self.api_key,
            timeout_sec=self.timeout_sec,
        )

        # 4. Strict citation & claim verification
        ver = verify_citations_and_claims(gen["raw_answer"], passages)
        if not ver["citations"]:
            return {
                "request_id": req_id,
                "status": "insufficient_evidence",
                "answer": "Retrieved passages could not be verified with valid supporting citations.",
                "citations": [],
                "evidence_sufficiency": "insufficient",
                "retrieval_method": ret_res["retrieval_method_used"],
                "index_version": ret_res.get("index_version"),
                "generation_model": gen["generation_model"],
                "emergency_safety_notice": safety["emergency_safety_notice"],
                "claim_verification_summary": ver["metrics"],
                "limitations": ["Citation verification removed ungrounded references."],
                "research_use_only": True,
            }

        final_answer = ver["cleaned_answer"]
        if safety["emergency_safety_notice"] and EMERGENCY_SAFETY_MESSAGE not in final_answer:
            final_answer = f"{safety['emergency_safety_notice']}\n\nResearch literature context: {final_answer}"

        sufficiency = (
            "sufficient_with_caution"
            if (ver["metrics"]["unsupported_claim_rate"] <= 0.35 and len(ver["citations"]) >= 1)
            else "partial_or_uncertain"
        )
        return {
            "request_id": req_id,
            "status": "ok",
            "answer": final_answer,
            "citations": ver["citations"],
            "evidence_sufficiency": sufficiency,
            "retrieval_method": f"{ret_res['retrieval_method_used']} ({gen['generation_mode']})",
            "index_version": ret_res.get("index_version"),
            "generation_model": gen["generation_model"],
            "emergency_safety_notice": safety["emergency_safety_notice"],
            "claim_verification_summary": {
                **ver["metrics"],
                "hallucinated_citations_removed": ver["hallucinated_citations_removed"],
                "claim_verifications": ver["claim_verifications"],
                "generation_error": gen["generation_error"],
            },
            "limitations": [
                "Academic research literature synthesis only; NOT medical diagnosis or treatment advice.",
                "Retrieval relevance scores reflect textual similarity, not clinical certainty.",
            ],
            "research_use_only": True,
        }
